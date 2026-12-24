"""Feedback nobody gave: what an agent did with what it recalled.

**Experimental**, and off by default. A store opened with
``implicit_feedback=True`` turns what an agent does after a recall into weak
feedback (see feedback.py), without the agent saying anything:

* it **opened** one of the results (asked for it by id): a quarter of a
  ``helpful``;
* it **linked** one of them to something: half a ``helpful``;
* it **stored** something that builds on one of them (an *echo*: the new text
  is close to the result's): a quarter of a ``helpful``;
* it **superseded** or **forgot** one of them: half an ``unhelpful``, said
  before the memory goes, so the copy that can come back carries it;
* it **asked again** in other words within two minutes: a tenth of an
  ``unhelpful`` for the results it had not used and did not get again.

Each is journaled as feedback marked with where it came from (``via``), so it
fades, is capped, shows in ``history`` and can be undone like any other, and
so ``houkai eval signals`` can hold it against what people said outright.

The store keeps the last recalls to know what a later call refers to: in
memory for a server, and for a process that ends with every command (the CLI,
see :func:`keep_recalls_on_disk`) in a file beside the store. That file holds
ids, times and hashes of the words asked, never a question, and nothing older
than ten minutes. The store is told of recalls and uses by the surfaces
(:meth:`note_recall`, :meth:`note_use`, :meth:`note_write`): its own methods
are also called from inside, where a read is not a choice an agent made.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from ai_houkai.sidecar import exclusive_lock, read_json, store_key, store_parent, write_json

from .textmath import _cosine_sim, _tokenize

__all__ = ["ECHO_SIMILARITY", "IMPLICIT_ACTOR", "IMPLICIT_SIGNALS", "IMPLICIT_WEIGHTS",
           "ImplicitMixin", "keep_recalls_on_disk"]

IMPLICIT_ACTOR = "implicit"
IMPLICIT_WEIGHTS = {"opened": 0.25, "linked": 0.5}
ECHO_WEIGHT = 0.25
AGAINST_WEIGHTS = {"superseded": 0.5, "forgotten": 0.5}
REASK_WEIGHT = 0.1
# Every way a signal is drawn: what it says, and how much of one it is.
IMPLICIT_SIGNALS = {
    **{how: ("helpful", weight) for how, weight in IMPLICIT_WEIGHTS.items()},
    "echoed": ("helpful", ECHO_WEIGHT),
    **{how: ("unhelpful", weight) for how, weight in AGAINST_WEIGHTS.items()},
    "reasked": ("unhelpful", REASK_WEIGHT),
}
USES = tuple(how for how in IMPLICIT_SIGNALS if how not in ("echoed", "reasked"))
ECHO_SIMILARITY = 0.6       # how close a new memory is to a result it builds on; not measured
WINDOW_SECONDS = 600.0      # how long after a recall a use still refers to it
REASK_SECONDS = 120.0
REASK_OVERLAP = 0.5         # shared words over all words, for "the same question again"
TOP = 5                     # results of a recall an agent can be taken to have read
PACK_TOP = 20               # of a pack: it was all put before the agent
KEEP = 64                   # recalls remembered

log = logging.getLogger(__name__)


def _hashed(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16]


@dataclass
class _Recall:
    at: float
    query: str               # "" for one read back from the file: it is not kept there
    words: frozenset[str]    # hashes of the words asked
    ids: tuple[str, ...]
    scope: str               # a hash of the scope it was asked in
    used: set[str] = field(default_factory=set)
    reasked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"at": self.at, "words": sorted(self.words), "ids": list(self.ids),
                "scope": self.scope, "used": sorted(self.used), "reasked": self.reasked}

    @classmethod
    def from_dict(cls, raw: Any) -> "_Recall | None":
        try:
            return cls(float(raw["at"]), "", frozenset(map(str, raw["words"])),
                       tuple(map(str, raw["ids"])), str(raw["scope"]),
                       set(map(str, raw["used"])), bool(raw["reasked"]))
        except (KeyError, TypeError, ValueError):
            return None


def recalls_path(store_path: str | Path, collection: str) -> Path:
    return store_parent(store_path) / f"recalls.{store_key(store_path, collection)}.json"


def keep_recalls_on_disk(store: Any) -> None:
    """Have *store* keep its last recalls in a file beside it, so that one
    process can credit what another showed. For the CLI, where every command
    is a process; a server keeps them in memory. Does nothing unless the store
    learns from use."""
    if store._implicit:
        store._implicit_file = recalls_path(store.path, store.collection_name)


class ImplicitMixin:
    """Feedback from use, mixed into :class:`MemoryStore`."""

    def _init_implicit(self, enabled: bool) -> None:
        self._implicit = bool(enabled)
        self._implicit_lock = threading.Lock()
        self._implicit_recalls: deque[_Recall] = deque(maxlen=KEEP)
        self._implicit_file: Path | None = None
        self._implicit_counts = dict.fromkeys(IMPLICIT_SIGNALS, 0)

    @contextmanager
    def _recalls(self) -> Iterator["deque[_Recall]"]:
        """The last recalls, to read and change. With a file, it is read and
        written under its lock, and what is too old to matter is left out."""
        with self._implicit_lock:
            path = self._implicit_file
            if path is None:
                yield self._implicit_recalls
                return
            with exclusive_lock(path.with_name(path.name + ".lock")):
                horizon = time.time() - WINDOW_SECONDS
                raw = (read_json(path) or {}).get("recalls")
                found = [_Recall.from_dict(r) for r in raw] if isinstance(raw, list) else []
                window = deque((r for r in found if r is not None and r.at >= horizon),
                               maxlen=KEEP)
                self._implicit_recalls = window
                try:
                    yield window
                finally:
                    if window or path.exists():
                        write_json(path, {"recalls": [r.to_dict() for r in window]})

    def note_recall(self, query: str, memory_ids: Iterable[str], *, pack: bool = False,
                    narrowed: bool = False) -> None:
        """Tell the store that an agent was shown *memory_ids*, best first,
        for *query*: a recall, or a *pack* (which an agent reads more of).
        *narrowed* says the search was limited by a filter, so that finding
        little is no sign of a gap. Does nothing unless the store learns from
        use or opens gaps by itself."""
        if self.read_only or not isinstance(query, str):
            return
        ids = tuple(dict.fromkeys(memory_ids))
        if not narrowed:
            self._gap_missed(query, ids[:TOP])  # type: ignore[attr-defined]
        if not self._implicit:
            return
        ids = ids[:PACK_TOP if pack else TOP]
        now, scope = time.time(), _hashed(repr(self._scope))
        words = frozenset(_hashed(w) for w in _tokenize(query))
        with self._recalls() as recalls:
            again = [r for r in recalls
                     if not r.reasked and r.scope == scope and now - r.at <= REASK_SECONDS
                     and r.words != words and words and r.words
                     and len(r.words & words) / len(r.words | words) >= REASK_OVERLAP]
            for earlier in again:
                earlier.reasked = True
            passed = [(r.query, [i for i in r.ids if i not in r.used and i not in ids])
                      for r in again]
            recalls.append(_Recall(now, query, words, ids, scope))
        for asked, left in passed:
            self._implicit_signal(left, asked, "reasked")

    def note_use(self, memory_ids: Iterable[str], how: str = "opened") -> int:
        """Tell the store what an agent did with memories: it ``opened`` or
        ``linked`` them, or is about to have them ``superseded`` or
        ``forgotten`` (say so before, while they are there). Those a recall of
        the last ten minutes showed it are credited, once per recall; returns
        how many were. Does nothing unless the store learns from use."""
        if how not in USES:
            raise ValueError(f"how must be one of {sorted(USES)}, got {how!r}")
        if not self._implicit or self.read_only:
            return 0
        return self._implicit_credit(memory_ids, how)

    def note_write(self, memory_ids: Iterable[str]) -> int:
        """Tell the store that an agent stored *memory_ids*. A result of a
        recall of the last ten minutes that one of them builds on (its text is
        within :data:`ECHO_SIMILARITY`) is credited as ``echoed``; returns how
        many were. Embeds nothing. Does nothing unless the store learns from
        use."""
        if not self._implicit or self.read_only:
            return 0
        new = list(dict.fromkeys(memory_ids))
        now, scope = time.time(), _hashed(repr(self._scope))
        with self._recalls() as recalls:
            shown = {i for r in recalls if r.scope == scope and now - r.at <= WINDOW_SECONDS
                     for i in r.ids if i not in r.used} - set(new)
        if not new or not shown:
            return 0
        try:
            vectors = self._stored_vectors([*new, *shown])  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 — the write it follows has happened
            log.warning("could not look for what the new memories build on", exc_info=True)
            return 0
        mine = [vectors[i] for i in new if i in vectors]
        built_on = [i for i in sorted(shown) if i in vectors and any(
            _cosine_sim(vectors[i], v) >= ECHO_SIMILARITY for v in mine)]
        return self._implicit_credit(built_on, "echoed")

    def _implicit_credit(self, memory_ids: Iterable[str], how: str) -> int:
        now, scope = time.time(), _hashed(repr(self._scope))
        credited: list[tuple[str, str]] = []
        with self._recalls() as recalls:
            for mid in dict.fromkeys(memory_ids):
                for shown in reversed(recalls):
                    if shown.scope == scope and now - shown.at <= WINDOW_SECONDS \
                            and mid in shown.ids:
                        if mid not in shown.used:
                            shown.used.add(mid)
                            credited.append((mid, shown.query))
                        break
        for mid, asked in credited:
            self._implicit_signal([mid], asked, how)
        return len(credited)

    def _implicit_signal(self, ids: list[str], query: str, how: str) -> None:
        if not ids:
            return
        signal, weight = IMPLICIT_SIGNALS[how]
        with self.as_actor(IMPLICIT_ACTOR):
            rated = self.feedback(ids, signal, weight=weight, query=query or None,  # type: ignore[arg-type]
                                  via=f"implicit:{how}")
        self._implicit_counts[how] += len(rated)

    def _implicit_drop(self, memory_ids: Iterable[str]) -> None:
        """Forget that these memories were ever shown (they are being erased)."""
        gone = set(memory_ids)
        if self._implicit_file is None:
            # Erased by a process that keeps no file; one may still be there.
            path = recalls_path(self.path, self.collection_name)
            if path.exists():
                with exclusive_lock(path.with_name(path.name + ".lock")):
                    raw = (read_json(path) or {}).get("recalls")
                    kept = [r for r in raw if isinstance(r, dict) and gone.isdisjoint(
                        map(str, r.get("ids") or ()))] if isinstance(raw, list) else []
                    write_json(path, {"recalls": kept})
        with self._recalls() as recalls:
            kept_here = [r for r in recalls if gone.isdisjoint(r.ids)]
            recalls.clear()
            recalls.extend(kept_here)

    def implicit_status(self) -> dict[str, Any]:
        """Whether the store learns from use, and what this process has
        drawn from it since it started."""
        with self._recalls() as recalls:
            known = len(recalls)
        return {"enabled": self._implicit, "recalls": known,
                "signals": dict(self._implicit_counts)}
