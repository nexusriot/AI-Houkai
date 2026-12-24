"""Feedback nobody gave: what an agent did with what it recalled.

**Experimental**, and off by default. A store opened with
``implicit_feedback=True`` turns three things an agent does after a recall
into weak feedback (see feedback.py), without the agent saying anything:

* it **opened** one of the results (asked for it by id): a quarter of a
  ``helpful``;
* it **linked** one of them to something: half a ``helpful``;
* it **asked again** in other words within two minutes: a tenth of an
  ``unhelpful`` for the results it had not used and did not get again.

Each is journaled as feedback marked with where it came from (``via``), so it
fades, is capped, shows in ``history`` and can be undone like any other, and
so ``houkai eval signals`` can hold it against what people said outright.

The store only keeps the last recalls of this process, in memory, to know
what a later call refers to. It is told of them by the surfaces
(:meth:`note_recall`, :meth:`note_use`): the store's own methods are also
called from inside, where a read is not a choice an agent made.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from .textmath import _tokenize

__all__ = ["IMPLICIT_ACTOR", "IMPLICIT_WEIGHTS", "ImplicitMixin"]

IMPLICIT_ACTOR = "implicit"
IMPLICIT_WEIGHTS = {"opened": 0.25, "linked": 0.5}
REASK_WEIGHT = 0.1
WINDOW_SECONDS = 600.0      # how long after a recall a use still refers to it
REASK_SECONDS = 120.0
REASK_OVERLAP = 0.5         # shared words over all words, for "the same question again"
TOP = 5                     # results of a recall an agent can be taken to have read
KEEP = 64                   # recalls remembered


@dataclass
class _Recall:
    at: float
    query: str
    words: frozenset[str]
    ids: tuple[str, ...]
    scope: str
    used: set[str] = field(default_factory=set)
    reasked: bool = False


class ImplicitMixin:
    """Feedback from use, mixed into :class:`MemoryStore`."""

    def _init_implicit(self, enabled: bool) -> None:
        self._implicit = bool(enabled)
        self._implicit_lock = threading.Lock()
        self._implicit_recalls: deque[_Recall] = deque(maxlen=KEEP)
        self._implicit_counts = {"opened": 0, "linked": 0, "reasked": 0}

    def note_recall(self, query: str, memory_ids: Iterable[str]) -> None:
        """Tell the store that an agent was shown *memory_ids*, best first,
        for *query*. Does nothing unless the store learns from use."""
        if not self._implicit or self.read_only or not isinstance(query, str):
            return
        now, scope = time.time(), repr(self._scope)
        words = frozenset(_tokenize(query))
        ids = tuple(dict.fromkeys(memory_ids))[:TOP]
        with self._implicit_lock:
            again = [r for r in self._implicit_recalls
                     if not r.reasked and r.scope == scope and now - r.at <= REASK_SECONDS
                     and r.words != words and words and r.words
                     and len(r.words & words) / len(r.words | words) >= REASK_OVERLAP]
            for earlier in again:
                earlier.reasked = True
            passed = [(r.query, [i for i in r.ids if i not in r.used and i not in ids])
                      for r in again]
            self._implicit_recalls.append(_Recall(now, query, words, ids, scope))
        for asked, left in passed:
            self._implicit_signal(left, "unhelpful", REASK_WEIGHT, asked, "reasked")

    def note_use(self, memory_ids: Iterable[str], how: str = "opened") -> int:
        """Tell the store that an agent ``opened`` or ``linked`` memories.
        Those a recall of the last ten minutes showed it are credited, once
        per recall; returns how many were. Does nothing unless the store
        learns from use."""
        if how not in IMPLICIT_WEIGHTS:
            raise ValueError(f"how must be one of {sorted(IMPLICIT_WEIGHTS)}, got {how!r}")
        if not self._implicit or self.read_only:
            return 0
        now, scope = time.time(), repr(self._scope)
        credited: list[tuple[str, str]] = []
        with self._implicit_lock:
            for mid in dict.fromkeys(memory_ids):
                for shown in reversed(self._implicit_recalls):
                    if shown.scope == scope and now - shown.at <= WINDOW_SECONDS \
                            and mid in shown.ids:
                        if mid not in shown.used:
                            shown.used.add(mid)
                            credited.append((mid, shown.query))
                        break
        for mid, asked in credited:
            self._implicit_signal([mid], "helpful", IMPLICIT_WEIGHTS[how], asked, how)
        return len(credited)

    def _implicit_signal(self, ids: list[str], signal: str, weight: float, query: str,
                         how: str) -> None:
        if not ids:
            return
        with self.as_actor(IMPLICIT_ACTOR):
            rated = self.feedback(ids, signal, weight=weight, query=query,  # type: ignore[arg-type]
                                  via=f"implicit:{how}")
        self._implicit_counts[how] += len(rated)

    def _implicit_drop(self, memory_ids: Iterable[str]) -> None:
        """Forget that these memories were ever shown (they are being erased)."""
        gone = set(memory_ids)
        with self._implicit_lock:
            kept = [r for r in self._implicit_recalls if gone.isdisjoint(r.ids)]
            self._implicit_recalls.clear()
            self._implicit_recalls.extend(kept)

    def implicit_status(self) -> dict[str, Any]:
        """Whether the store learns from use, and what this process has
        drawn from it since it started."""
        return {"enabled": self._implicit, "recalls": len(self._implicit_recalls),
                "signals": dict(self._implicit_counts)}
