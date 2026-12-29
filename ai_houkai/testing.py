"""Test helpers: a dependency-free embedder and pytest fixtures.

The default store loads a real sentence-transformers model, which makes the
test suite take minutes and forces every contributor (and every CI job) to have
torch installed. :class:`FakeEmbedder` hashes text into a deterministic unit
vector instead, so a store can be built in microseconds::

    from ai_houkai.memory_system import MemoryStore
    from ai_houkai.testing import FakeEmbedder

    store = MemoryStore(path=tmp, embedding_function=FakeEmbedder())

Or, with the pytest plugin registered (see below), just take the fixture::

    def test_something(fake_store):
        fake_store.remember("hello")

The vectors are meaningless as *semantics* — hashing does not preserve meaning,
so "cat" and "kitten" are as far apart as "cat" and "tectonics". That is fine
for testing plumbing (writes, links, filters, journal, packing, surfaces) and
wrong for testing ranking *quality*; use a real model for that, and prefer
:mod:`ai_houkai.eval` with a gold set to measure it.

Determinism is the point: the same text always yields the same vector, in this
process and the next, so tests that assert on ordering stay stable.

To get the fixtures, add to ``conftest.py``::

    pytest_plugins = ["ai_houkai.testing"]
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import pytest

from ai_houkai.memory_system import HybridWeights, MemoryStore
from ai_houkai.memory_system.cards import CARD_TAG
from ai_houkai.memory_system.store import CARD_EXPANSION, GRAPH_WEIGHTS

__all__ = ["EVAL_CONFIGS", "FakeEmbedder", "LookupEmbedder", "fake_embedder",
           "fake_store", "load_eval_fixture", "make_store"]

_DEFAULT_DIM = 32


class FakeEmbedder:
    """Deterministic hash-based embedding function.

    Expands a BLAKE2b digest of the text into ``dim`` floats and L2-normalises
    them, so cosine similarity stays in [-1, 1] and identical texts embed
    identically. No model, no network, no torch.
    """

    def __init__(self, dim: int = _DEFAULT_DIM) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    def name(self) -> str:
        return f"ai_houkai.fake:{self.dim}"

    def _vector(self, text: str) -> list[float]:
        # Each 8-byte block of the digest stream yields one float in [-1, 1);
        # re-hash with a counter to reach any dim without truncating entropy.
        raw = bytearray()
        counter = 0
        while len(raw) < self.dim * 8:
            h = hashlib.blake2b(f"{counter}\x00{text}".encode("utf-8"), digest_size=64)
            raw.extend(h.digest())
            counter += 1
        vals = [
            (struct.unpack_from("<Q", raw, i * 8)[0] / 2**63) - 1.0
            for i in range(self.dim)
        ]
        norm = math.sqrt(sum(v * v for v in vals))
        if norm == 0:  # astronomically unlikely, but a zero vector breaks cosine
            vals[0] = 1.0
            norm = 1.0
        return [v / norm for v in vals]

    def __call__(self, input: Sequence[str]) -> list[list[float]]:  # noqa: A002
        return [self._vector(t) for t in input]


class LookupEmbedder:
    """An embedder that only knows the texts it was given vectors for.

    Lets a test rank with a real model's vectors without the model installed.
    Any other text raises, so a test that would silently need the model fails
    loudly instead. The store's own health probe gets a fixed unit vector.
    """

    PROBE_TEXT = "ai-houkai health probe"

    def __init__(self, vectors: "dict[str, list[float]] | str | Path", *,
                 name: str, dim: int) -> None:
        if not isinstance(vectors, dict):
            vectors = json.loads(Path(vectors).read_text(encoding="utf-8"))
        self._vectors = vectors
        self._name = name
        self.dim = dim

    def name(self) -> str:
        return self._name

    def __call__(self, input: Sequence[str]) -> list[list[float]]:  # noqa: A002
        out = []
        for text in input:
            vec = self._vectors.get(text)
            if vec is None:
                if text != self.PROBE_TEXT:
                    raise KeyError(
                        f"no recorded vector for {text!r}: this test would "
                        f"need the real embedding model")
                vec = [1.0] + [0.0] * (self.dim - 1)
            out.append(vec)
        return out


# The configurations the eval gate covers, as evaluate() keyword arguments.
# Source cards never answer a case, so every configuration leaves them out;
# "hybrid+cards" lets them nominate the chunks they stand for.
_NO_CARDS = {"exclude_tags": (CARD_TAG,)}
EVAL_CONFIGS: dict[str, dict[str, Any]] = {
    "semantic": {"default_mode": "semantic", **_NO_CARDS},
    "hybrid": {"default_mode": "hybrid", **_NO_CARDS},
    "hybrid+rrf": {"default_mode": "hybrid", "fusion": "rrf", **_NO_CARDS},
    "hybrid+entity": {"default_mode": "hybrid", "weights": HybridWeights(entity=0.15),
                      **_NO_CARDS},
    "hybrid+cards": {"default_mode": "hybrid", "expand": CARD_EXPANSION, **_NO_CARDS},
    "hybrid+graph": {"default_mode": "hybrid", "weights": GRAPH_WEIGHTS, **_NO_CARDS},
    "hybrid+confident": {"default_mode": "hybrid", "min_confidence": 0.5, **_NO_CARDS},
    "linked": {"preset": "linked", **_NO_CARDS},
}

_TIME_FIELDS = ("created_at", "last_accessed", "expires_at", "valid_from",
                "valid_until", "superseded_at")


def load_eval_fixture(directory: "str | Path", tmp_path: "str | Path", *,
                      now: float | None = None) -> MemoryStore:
    """Import an eval fixture into a fresh store under *tmp_path*.

    Every timestamp is shifted by ``now - built_at`` first: recency, expiry and
    validity are relative to the wall clock, so a fixture with fixed dates
    would rank differently as it aged. The caller closes the store.
    """
    src, tmp = Path(directory), Path(tmp_path)
    meta = json.loads((src / "baseline.json").read_text(encoding="utf-8"))
    shift = (time.time() if now is None else now) - meta["built_at"]
    shifted = tmp / "corpus.shifted.ahkai"
    with gzip.open(src / "corpus.ahkai", "rt", encoding="utf-8") as fin, \
            gzip.open(shifted, "wt", encoding="utf-8", compresslevel=1) as fout:
        fout.write(fin.readline())
        for line in fin:
            row = json.loads(line)
            for name in _TIME_FIELDS:
                if row["meta"].get(name):  # 0 means "never", not a date
                    row["meta"][name] += shift
            fout.write(json.dumps(row) + "\n")
    store = MemoryStore(
        path=str(tmp / "eval-store"), collection="eval",
        embedding_function=LookupEmbedder(
            src / "queries.json", name=meta["embedder"], dim=meta["dim"]),
        embedder_name=meta["embedder"],
    )
    # The approximate index is built by several threads, so the same corpus can
    # answer slightly differently each time. Score the ranking, not the index:
    # search wide enough to be exact.
    store.collection.modify(configuration={"hnsw": {"num_threads": 1, "ef_search": 1000}})
    summary = store.import_(str(shifted))
    if summary.errors:
        raise RuntimeError(f"eval fixture did not import: {summary.errors[:3]}")
    return store


def make_store(path, *, collection: str = "test", dim: int = _DEFAULT_DIM,
               **kwargs) -> MemoryStore:
    """Build a MemoryStore backed by :class:`FakeEmbedder` at *path*.

    Extra keyword arguments go straight to :class:`MemoryStore`, so a test can
    still set ``conflict_policy``, ``journal_enabled``, ``importance_fn``, etc.
    """
    return MemoryStore(
        path=str(path),
        collection=collection,
        embedding_function=FakeEmbedder(dim),
        **kwargs,
    )


@pytest.fixture()
def fake_embedder() -> FakeEmbedder:
    """A deterministic embedding function for direct injection."""
    return FakeEmbedder()


@pytest.fixture()
def fake_store(tmp_path) -> Iterator[MemoryStore]:
    """A throwaway MemoryStore that needs no embedding model.

    Closes the Chroma client on teardown so Windows/CI runners don't leak file
    handles between tests.
    """
    store = make_store(tmp_path / "chroma")
    try:
        yield store
    finally:
        store.client.close()
