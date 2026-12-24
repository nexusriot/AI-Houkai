"""Whether a recalled memory helped.

``access_count`` says how often a memory was returned, not whether it was of
any use. An agent that has used what it recalled can say so here. The evidence
is kept on the memory as two weights that fade, and :attr:`Memory.utility` is
what they come to. Nothing ranks by it unless a weight is set
(``HybridWeights.utility``, ``DecayEngine(utility_weight=)``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from typing import Any, Literal

from .gateway import whole
from .journal import JournalEntry
from .models import Memory
from .validate import validate_choice

FeedbackSignal = Literal["helpful", "unhelpful", "wrong"]
FEEDBACK_SIGNALS: tuple[str, ...] = ("helpful", "unhelpful", "wrong")
FEEDBACK_HALF_LIFE_DAYS = 90.0
# All the evidence a memory can hold, so that a bounded number of opposite
# signals turns any verdict around, a mistaken or hostile one included.
FEEDBACK_EVIDENCE_CAP = 20.0
FEEDBACK_MAX_IDS = 50
WRONG_FACTOR = 3.0

__all__ = ["FEEDBACK_EVIDENCE_CAP", "FEEDBACK_HALF_LIFE_DAYS", "FEEDBACK_MAX_IDS",
           "FEEDBACK_SIGNALS", "FeedbackMixin", "FeedbackSignal", "feedback_report"]


def _fade(seconds: float) -> float:
    return math.exp(-math.log(2) * max(0.0, seconds) / 86_400.0 / FEEDBACK_HALF_LIFE_DAYS)


def feedback_report(asked: Iterable[str], rated: Iterable[Memory], signal: str) -> dict[str, Any]:
    """What became of a :meth:`FeedbackMixin.feedback` call, for a remote caller."""
    rated = list(rated)
    known = {m.id for m in rated}
    report: dict[str, Any] = {
        "rated": [{"id": m.id, "utility": round(m.utility, 4)} for m in rated],
        "unknown": [i for i in dict.fromkeys(asked) if i not in known],
    }
    if signal == "wrong" and rated:
        report["hint"] = ("A wrong memory is still there: supersede it with a corrected one, "
                          "or forget it.")
    return report


class FeedbackMixin:
    """Feedback on memories, mixed into :class:`MemoryStore`."""

    def _init_feedback(self, log_queries: bool) -> None:
        self._feedback_log_queries = bool(log_queries)

    @whole
    def feedback(self, memory_ids: Iterable[str], signal: FeedbackSignal, *,
                 weight: float = 1.0, query: str | None = None,
                 via: str | None = None) -> list[Memory]:
        """Record that memories were ``helpful``, ``unhelpful`` or ``wrong``,
        and return them as they are now. Unknown ids are left out.

        ``wrong`` counts three times as much as ``unhelpful``. Earlier evidence
        fades with a half-life of 90 days, and a memory holds no more than 20
        signals' worth. *weight* (0 to 1) makes this signal count for less.

        *query* is what was asked when the memories were recalled. It is kept,
        in the journal, only by a store opened with
        ``feedback_log_queries=True``: a question can hold anything.

        *via* says where a signal nobody gave outright came from (see
        implicit.py); it is noted in the journal.
        """
        self._refuse_if_read_only()
        validate_choice(signal, FEEDBACK_SIGNALS, "signal")
        if isinstance(memory_ids, str):
            raise ValueError("memory_ids must be a list of ids, not one string")
        ids = list(dict.fromkeys(memory_ids))
        if len(ids) > FEEDBACK_MAX_IDS:
            raise ValueError(f"at most {FEEDBACK_MAX_IDS} memories per call, not {len(ids)}")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
                or not math.isfinite(weight):
            raise ValueError("weight must be a number")
        weight = min(max(float(weight), 0.0), 1.0)
        added = weight * (WRONG_FACTOR if signal == "wrong" else 1.0)
        rows = list(self.get_many(ids).values()) if ids else []
        if not rows:
            return []

        now = time.time()
        deltas: list[dict[str, float]] = []
        for mem in rows:
            faded = _fade(now - mem.fb_at) if mem.fb_at else 1.0
            old_pos, old_neg = mem.fb_pos * faded, mem.fb_neg * faded
            pos = old_pos + (added if signal == "helpful" else 0.0)
            neg = old_neg + (0.0 if signal == "helpful" else added)
            scale = min(1.0, FEEDBACK_EVIDENCE_CAP / (pos + neg)) if pos + neg else 1.0
            mem.fb_pos, mem.fb_neg, mem.fb_at = pos * scale, neg * scale, now
            deltas.append({"pos": mem.fb_pos - old_pos, "neg": mem.fb_neg - old_neg})
        self._write_feedback(rows)

        meta: dict[str, Any] = {"signal": signal, "weight": weight}
        if via:
            meta["via"] = str(via)
        if query and self._feedback_log_queries:
            meta["query"] = self._as_stored(query)
        self._journal_many(("feedback", mem.id, {"meta": {**meta, "delta": delta}})
                           for mem, delta in zip(rows, deltas))
        return rows

    def _write_feedback(self, mems: Iterable[Memory]) -> None:
        self._rows_patch({m.id: {"fb_pos": m.fb_pos, "fb_neg": m.fb_neg, "fb_at": m.fb_at}
                          for m in mems})

    def _undo_feedback(self, entry: JournalEntry) -> bool:
        """Take one signal back: what is left of it, not what it once was."""
        mem = self.get(entry.id)
        delta = (entry.meta or {}).get("delta")
        if mem is None or not isinstance(delta, dict):
            return False
        if any((e.meta or {}).get("of") == entry.ts and e.id == entry.id
               for e in self.journal.read(since=entry.ts, op="undo", include_archives=True)):
            return False  # taken back already
        left = _fade(mem.fb_at - entry.ts)
        mem.fb_pos = max(0.0, mem.fb_pos - float(delta.get("pos", 0.0)) * left)
        mem.fb_neg = max(0.0, mem.fb_neg - float(delta.get("neg", 0.0)) * left)
        if mem.fb_pos + mem.fb_neg < 1e-9:
            mem.fb_pos = mem.fb_neg = mem.fb_at = 0.0
        self._write_feedback([mem])
        self._journal("undo", mem.id, meta={"of": entry.ts, "of_op": entry.op})
        return True

    def feedback_status(self) -> dict[str, Any]:
        """How many memories carry feedback, and their mean utility
        (``None`` without any)."""
        res = self.collection.get(where={"fb_at": {"$gt": 0.0}}, include=["metadatas"])
        rated = [Memory.from_record(i, "", m).utility
                 for i, m in zip(res["ids"], res["metadatas"])]
        return {"rated": len(rated),
                "mean_utility": round(sum(rated) / len(rated), 4) if rated else None}
