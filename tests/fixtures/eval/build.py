"""Regenerate the eval fixture from ``corpus.txt``, ``sources/`` and
``queries.txt``.

    python tests/fixtures/eval/build.py --embedder lexical
    python tests/fixtures/eval/build.py --embedder default   # all-MiniLM-L6-v2

Writes ``corpus.ahkai``, ``queries.json``, ``goldset.jsonl`` and
``baseline.json`` next to this file. Everything but the vectors is a pure
function of those text files, so a rebuild with the same embedder is
byte-stable. See README.md.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

from ai_houkai.embed import local_embedder
from ai_houkai.eval import EvalCase, evaluate, metrics_by_tag
from ai_houkai.memory_system import EXPORT_FORMAT, EXPORT_VERSION
from ai_houkai.memory_system.cards import CARD_TAG, build_card_text, card_source
from ai_houkai.memory_system.entities import extract_entities
from ai_houkai.memory_system.ingest import chunk_text
from ai_houkai.memory_system.store import Link, Memory, content_hash
from ai_houkai.testing import EVAL_CONFIGS, load_eval_fixture

HERE = Path(__file__).resolve().parent
BUILT_AT = 1766400000.0
DAY = 86400.0
NAMESPACE = uuid.UUID("5b0f6f0e-9c39-4c43-8f0c-0d1f3f1f8b11")
NO_RESULT_COSINE = 0.35
# What kind of question a case is; each case is of exactly one kind.
#   paraphrase  the answer says it in other words
#   entity      asks about a named person, company or product
#   span        the answer is spread over neighbouring chunks of a document
#   lexical     an exact identifier: an error code, a setting, a ticket, a host
#   multihop    the answer is one link away from the memory the question matches
#   temporal    one of several reports or decisions on a subject, picked by time
#   noanswer    nothing in the corpus answers it
CATEGORIES = ("paraphrase", "entity", "span", "lexical", "multihop", "temporal", "noanswer")
_STOP = set("a an and are as at be before by can do does for from had has have how in into "
            "is it its not of on or our should that the their them they this to us was we "
            "were what when where which who why will with without you your".split())


class LexicalHashEmbedder:
    """A deterministic bag-of-words embedder: words and character trigrams
    hashed into signed buckets.

    It knows nothing about meaning, only about shared spelling. It is what the
    fixture falls back to where the real model cannot be downloaded: enough to
    make a ranking regression visible, not a measure of retrieval quality.
    """

    dim = 384

    def name(self) -> str:
        return f"ai_houkai.lexical-hash:{self.dim}"

    def _features(self, text: str):
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in _STOP:
                continue
            yield word, 1.0
            yield word[:5], 0.7
            for i in range(len(word) - 2):
                yield f"#{word[i:i + 3]}", 0.25

    def __call__(self, input):  # noqa: A002
        out = []
        for text in input:
            vec = [0.0] * self.dim
            for feature, weight in self._features(text):
                h = int.from_bytes(hashlib.blake2b(
                    feature.encode(), digest_size=8).digest(), "big")
                vec[h % self.dim] += weight if h >> 63 else -weight
            # Texts with no spelling in common would all sit at exactly zero,
            # and which of a set of ties the index returns is not repeatable.
            noise = hashlib.shake_128(text.encode()).digest(self.dim)
            vec = [v + (n - 127.5) * 3e-5 for v, n in zip(vec, noise)]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def _lines(name: str) -> list[list[str]]:
    return [[f.strip() for f in ln.split("|")]
            for ln in (HERE / name).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]


def memory_id(key: str) -> str:
    return str(uuid.uuid5(NAMESPACE, key))


def build_corpus() -> list[Memory]:
    rows = []
    for fields in _lines("corpus.txt"):
        key, mtype, tags, age, importance, text = fields[:6]
        created = BUILT_AT - float(age) * DAY
        mem = Memory(
            id=memory_id(key), text=text, type=mtype, tags=tags.split(","),
            importance=float(importance), created_at=created, last_accessed=created,
            source=f"eval:{key}", content_hash=content_hash(text))
        for flag in (fields[6].split() if len(fields) > 6 else []):
            name, _, value = flag.partition("=")
            if name == "superseded":
                mem.superseded_by = memory_id(value)
                mem.superseded_at = BUILT_AT - DAY
            elif name == "expired":
                mem.expires_at = BUILT_AT - DAY
            elif name == "untrusted":
                mem.trust = "untrusted"
            elif name == "pinned":
                mem.pinned = True
            else:
                mem.links.append(Link(to=memory_id(value), rel=name))
        rows.append(mem)
    for path in sorted((HERE / "sources").glob("*.md")):
        rows += source_rows(path)
    for mem in rows:
        mem.entities = mem.entities or extract_entities(mem.text)
    return rows


def source_rows(path: Path) -> list[Memory]:
    """A document as ``ingest(card=True)`` files it: its chunks and their card."""
    created = BUILT_AT - 20 * DAY
    texts = chunk_text(path.read_text(encoding="utf-8"), max_chars=300, min_chars=30)
    chunks = [Memory(id=memory_id(f"{path.stem}#{i}"), text=text, type="episodic",
                     importance=0.5, created_at=created, last_accessed=created,
                     source=f"text:{path.stem}", chunk_index=i,
                     content_hash=content_hash(text), entities=extract_entities(text))
              for i, text in enumerate(texts)]
    text = build_card_text(f"text:{path.stem}", chunks)
    card = Memory(id=memory_id(f"{path.stem}#card"), text=text, type="semantic",
                  tags=[CARD_TAG], importance=0.5, created_at=created, last_accessed=created,
                  source=card_source(f"text:{path.stem}"), content_hash=content_hash(text),
                  links=[Link(to=m.id, rel="derived_from") for m in chunks])
    return [*chunks, card]


def build_cases() -> list[dict]:
    cases = []
    for tags, query, answer in _lines("queries.txt"):
        case: dict = {"query": query}
        if answer == "NONE":
            case.update(expect_no_results=True, min_cosine=NO_RESULT_COSINE)
        elif "=" in answer:
            case["judgments"] = {
                memory_id(k): int(g) for k, g in
                (pair.split("=") for pair in answer.split(","))}
        else:
            case["relevant_ids"] = [memory_id(k) for k in answer.split(",")]
        case["tags"] = tags.split(",")
        kinds = [t for t in case["tags"] if t in CATEGORIES]
        if not kinds:
            case["tags"].append("noanswer" if answer == "NONE" else "paraphrase")
        elif len(kinds) > 1:
            raise SystemExit(f"{query!r} is of more than one kind: {kinds}")
        cases.append(case)
    return cases


def _round(vec) -> list[float]:
    return [round(float(v), 5) for v in vec]


def _dump(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--embedder", choices=("lexical", "default"), required=True)
    if ap.parse_args().embedder == "lexical":
        embed = LexicalHashEmbedder()
        identity = embed.name()
    else:
        identity = "all-MiniLM-L6-v2"
        embed = local_embedder(identity)

    memories, cases = build_corpus(), build_cases()
    vectors = [_round(v) for v in embed([m.text for m in memories])]
    dim = len(vectors[0])
    header = {
        "format": EXPORT_FORMAT, "version": EXPORT_VERSION, "exported_at": BUILT_AT,
        "source": {"collection": "eval", "embedding_model": identity,
                   "embedding_dim": dim, "count": len(memories)},
        "options": {"include_vectors": True, "include_superseded": True,
                    "types": None, "tags": None, "since": None},
    }
    body = "\n".join([_dump(header), *(
        _dump({"id": m.id, "text": m.text, "meta": m.to_dict(), "vector": v})
        for m, v in zip(memories, vectors))]) + "\n"
    (HERE / "corpus.ahkai").write_bytes(gzip.compress(body.encode("utf-8"), mtime=0))

    queries = [c["query"] for c in cases]
    (HERE / "queries.json").write_text("{\n" + ",\n".join(
        f"{json.dumps(q)}: {_dump(_round(v))}"
        for q, v in zip(queries, embed(queries))) + "\n}\n", encoding="utf-8")
    (HERE / "goldset.jsonl").write_text(
        "".join(_dump(c) + "\n" for c in cases), encoding="utf-8")

    meta = {"built_at": BUILT_AT, "embedder": identity, "dim": dim, "configs": {},
            "categories": {}}
    baseline = HERE / "baseline.json"
    baseline.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    gate = [EvalCase.from_dict(c) for c in cases if "test" in c["tags"]]
    with tempfile.TemporaryDirectory() as tmp:
        store = load_eval_fixture(HERE, Path(tmp))
        for name, kwargs in EVAL_CONFIGS.items():
            result = evaluate(store, gate, **kwargs)
            meta["configs"][name] = result.metrics()
            meta["categories"][name] = metrics_by_tag(gate, result, CATEGORIES)
            print(f"{name}: {result.summary()} hit={result.hit_rate_at_k:.3f} "
                  f"no-result={result.no_result_accuracy}")
            for kind, m in meta["categories"][name].items():
                print(f"    {kind:<11} n={m['n']:<3} " + " ".join(
                    f"{key.split('_')[0]}={m[key]:.3f}" for key in
                    ("hit_rate_at_k", "ndcg_at_k", "no_result_accuracy") if m[key] is not None))
        store.client.close()
    baseline.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
