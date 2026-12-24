"""Known gaps: things the store knows it does not know.

An agent that looked and found nothing can say so with :meth:`gap_open`. The
question is kept as a memory of its own, tagged ``gap``, so a later search for
the same thing finds "this is not known" instead of nothing, and a person can
list what is still open.

A gap is closed by being superseded by its answer (:meth:`gap_resolve`). That
reuses what superseding already does: the answer points back at the question,
the closed gap leaves the working set, ``restore`` reopens it, and it reopens
by itself if the answer is forgotten.

**Experimental**, and off by default: a store opened with ``gap_threshold``
closes a gap by itself when a memory is stored whose text is that close to the
question. Whether a threshold is right for a store is measured, not assumed:
:meth:`gap_replay` plays the gaps people closed by hand through it.

Also experimental and off by default: a store opened with ``gap_on_miss``
opens a gap by itself when a recall an agent made shows nothing that close to
what was asked. Such a gap carries the tag ``auto``, and ``gap_status`` says
how many of them were ever answered, which is the measure of whether opening
them is worth it.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable, Literal, Sequence

from .cards import CARD_TAG
from .models import Memory, content_hash
from .textmath import _cosine_sim
from .validate import validate_choice

__all__ = ["GAP_ACTOR", "GAP_AUTO_TAG", "GAP_MISS", "GAP_SOURCE", "GAP_TAG", "GAP_THRESHOLD",
           "GapsMixin", "gap_report"]

GAP_TAG = "gap"
GAP_SOURCE = "gap"
GAP_ACTOR = "gaps"          # who the journal says closed a gap, when the store did
GAP_THRESHOLD = 0.65        # what `gap_resolve = true` means in a config file
GAP_AUTO_TAG = "auto"       # on a gap the store opened by itself
GAP_MISS = 0.3              # what `gap_on_miss = true` means; not measured
GAP_STATUSES = ("open", "resolved", "all")
MAX_AUTO_OPEN = 200         # gaps opened by the store and still open: no more are added
MISS_WORDS = (3, 60)        # a question worth tracking has this many words
MAX_CHECKED = 500           # open gaps looked at per write, newest first
VECTOR_BATCH = 500          # vectors read from the store at a time

log = logging.getLogger(__name__)


def _scope_of(mem: Memory) -> tuple[str, str, str]:
    return mem.owner_id, mem.agent_id, mem.session_id


def narrowed(*filters: Any) -> bool:
    """Whether a search was limited by any of *filters* (its type, tag,
    source, dates and so on): finding little is then no sign of a gap."""
    return any(f not in (None, "", (), [], False) for f in filters)


def is_gap(mem: Memory) -> bool:
    return mem.source == GAP_SOURCE and GAP_TAG in mem.tags


def gap_report(gap: Memory) -> dict[str, Any]:
    """A gap as a remote caller sees it."""
    return {"id": gap.id, "question": gap.text,
            "status": "resolved" if gap.superseded_by else "open",
            "answered_by": gap.superseded_by or None, "opened_at": gap.created_at,
            "resolved_at": gap.superseded_at or None, "asked": gap.access_count + 1,
            "tags": [t for t in gap.tags if t != GAP_TAG]}


class GapsMixin:
    """Tracked unknowns, mixed into :class:`MemoryStore`."""

    def _init_gaps(self, threshold: float | None, on_miss: float | None = None) -> None:
        for name, value in (("gap_threshold", threshold), ("gap_on_miss", on_miss)):
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))
                                      or not 0.0 < value <= 1.0):
                raise ValueError(f"{name} must be a number above 0 and at most 1, or None")
        self._gap_threshold = None if threshold is None else float(threshold)
        self._gap_on_miss = None if on_miss is None else float(on_miss)

    def _gap_missed(self, query: str, shown: Sequence[str]) -> Memory | None:
        """Open a gap for *query* if the recall that showed *shown* found
        nothing close to it; returns the gap. Never fails the recall."""
        floor = self._gap_on_miss
        if floor is None or self.read_only:  # type: ignore[attr-defined]
            return None
        question = query.strip()
        if not MISS_WORDS[0] <= len(question.split()) <= MISS_WORDS[1]:
            return None
        try:
            if shown:
                asked = self._query_embedding(question)  # type: ignore[attr-defined]
                held = self._stored_vectors(shown).values()
                if any(_cosine_sim(asked, v) >= floor for v in held):
                    return None
            mine = [g for g in self._gap_rows() if not g.superseded_by]
            if sum(1 for g in mine if GAP_AUTO_TAG in g.tags) >= MAX_AUTO_OPEN:
                return None
            with self.as_actor(GAP_ACTOR):  # type: ignore[attr-defined]
                return self.gap_open(question, tags=[GAP_AUTO_TAG])[0]
        except Exception:  # noqa: BLE001 — the recall it follows has been answered
            log.warning("could not open a gap for a recall that found nothing", exc_info=True)
            return None

    def gap_open(self, question: str, *, tags: Iterable[str] = (),
                 importance: float | None = None) -> tuple[Memory, bool]:
        """Record that *question* has no answer here; returns the gap and
        whether it is new. Asking an open one again counts as one more asking
        (``access_count``) and stores nothing."""
        if isinstance(tags, str):
            raise ValueError("tags must be a list, not one string")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")
        digest = content_hash(self._as_stored(question.strip()))
        for gap in self._gap_rows():
            if not gap.superseded_by and gap.content_hash == digest:
                self._touch(gap)
                return gap, False
        return self.remember(question, "semantic", [GAP_TAG, *(t for t in tags if t != GAP_TAG)],
                             importance, GAP_SOURCE, on_conflict="ignore"), True

    def gap_list(self, status: Literal["open", "resolved", "all"] = "open", *,
                 limit: int = 50) -> list[Memory]:
        """Gaps, newest first: those still ``open``, the ``resolved``, or ``all``."""
        validate_choice(status, GAP_STATUSES, "status")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a whole number >= 0")
        rows = [g for g in self._gap_rows()
                if status == "all" or bool(g.superseded_by) == (status == "resolved")]
        return rows[:limit]

    def gap_resolve(self, gap_id: str, answer_id: str) -> Memory:
        """Close a gap: memory *answer_id* answers it. Returns the gap as it
        is now. ``restore(gap_id)`` reopens it."""
        gap, answer = self.get(gap_id), self.get(answer_id)
        if gap is None or not is_gap(gap):
            raise KeyError(f"no gap {gap_id!r}")
        if answer is None:
            raise KeyError(f"answer_id {answer_id!r} not found")
        if is_gap(answer):
            raise ValueError("a gap is answered by a memory, not by another gap")
        self.supersede(gap.id, answer.id)
        return self.get(gap.id) or gap

    def gap_matches(self, text: str, *, threshold: float | None = None) -> list[tuple[Memory, float]]:
        """The open gaps *text* would close at *threshold* (the store's own,
        or 0.65), closest first, each with how close it is. Changes nothing."""
        limit = self._gap_limit(threshold)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must not be empty")
        gaps, vectors = self._open_gaps()
        if not gaps:
            return []
        [mine] = self._document_vectors([self._as_stored(text.strip())])
        scored = [(g, _cosine_sim(mine, v)) for g, v in zip(gaps, vectors)]
        return sorted(((g, round(s, 4)) for g, s in scored if s >= limit),
                      key=lambda pair: -pair[1])

    def gap_status(self) -> dict[str, Any]:
        """How many gaps are open and closed, and whether the store closes
        them by itself."""
        rows = self._gap_rows()
        closed = sum(1 for g in rows if g.superseded_by)
        auto = [g for g in rows if GAP_AUTO_TAG in g.tags]
        return {"open": len(rows) - closed, "resolved": closed,
                "auto_resolve": self._gap_threshold is not None,
                "threshold": self._gap_threshold,
                "auto_open": self._gap_on_miss is not None, "miss": self._gap_on_miss,
                "auto_opened": {"open": sum(1 for g in auto if not g.superseded_by),
                                "resolved": sum(1 for g in auto if g.superseded_by)}}

    def _gap_limit(self, threshold: float | None) -> float:
        if threshold is None:
            return self._gap_threshold if self._gap_threshold is not None else GAP_THRESHOLD
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) \
                or not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be a number above 0 and at most 1")
        return float(threshold)

    def _gap_rows(self) -> list[Memory]:
        res = self.collection.get(where={"source": GAP_SOURCE}, include=["documents", "metadatas"])
        now = time.time()
        rows = [self._record(i, d, m) for i, d, m in
                zip(res["ids"], res["documents"], res["metadatas"])]
        rows = [g for g in rows if GAP_TAG in g.tags and not (g.expires_at and g.expires_at <= now)]
        return sorted(rows, key=lambda g: g.created_at, reverse=True)

    def _open_gaps(self) -> tuple[list[Memory], list[list[float]]]:
        """The open gaps, newest first, and their vectors."""
        gaps = [g for g in self._gap_rows() if not g.superseded_by][:MAX_CHECKED]
        if not gaps:
            return [], []
        by_id = self._stored_vectors(g.id for g in gaps)
        gaps = [g for g in gaps if g.id in by_id]
        return gaps, [by_id[g.id] for g in gaps]

    def _stored_vectors(self, ids: Iterable[str]) -> dict[str, list[float]]:
        """The vectors the store holds for *ids*; nothing is embedded."""
        ids, found = list(dict.fromkeys(ids)), {}
        for start in range(0, len(ids), VECTOR_BATCH):
            res = self.collection.get(ids=ids[start:start + VECTOR_BATCH], include=["embeddings"])
            embs = [] if res["embeddings"] is None else res["embeddings"]
            found.update((i, [float(x) for x in v]) for i, v in zip(res["ids"], embs))
        return found

    def _gaps_answered(self, mems: Sequence[Memory],
                       vectors: Sequence[Sequence[float]] | None = None) -> None:
        """Close the open gaps that one of the rows just written answers.

        The rows are stored and journaled by now, so nothing here may fail
        the write: a caller told of an error would store them again.
        """
        if self._gap_threshold is None or self.read_only:
            return
        try:
            self._close_gaps(mems, vectors)
        except Exception:
            log.warning("could not look for gaps the new memories answer", exc_info=True)

    def _close_gaps(self, mems: Sequence[Memory],
                    vectors: Sequence[Sequence[float]] | None) -> None:
        now = time.time()
        # Only what the store was told to trust closes a question by itself: a
        # page that was fetched, or a tool's output, must not be able to.
        new = [(n, m) for n, m in enumerate(mems)
               if m.source != GAP_SOURCE and CARD_TAG not in m.tags and not m.superseded_by
               and m.trust == "trusted" and not (m.expires_at and m.expires_at <= now)]
        if not new:
            return
        gaps, gap_vectors = self._open_gaps()
        if not gaps:
            return
        if vectors is None:
            held = self._stored_vectors(m.id for _, m in new)
        else:
            held = {m.id: list(vectors[n]) for n, m in new}
        pairs = []
        for gap, gap_vector in zip(gaps, gap_vectors):
            # An answer in another scope is one the asker cannot read.
            scored = [(_cosine_sim(gap_vector, held[m.id]), m) for _, m in new
                      if m.id in held and _scope_of(m) == _scope_of(gap)]
            if not scored:
                continue
            score, answer = max(scored, key=lambda pair: pair[0])
            if score >= self._gap_threshold:
                pairs.append((gap.id, answer.id))
        if pairs:
            with self.as_actor(GAP_ACTOR):
                self._supersede_pairs(pairs)

    def gap_replay(self, *, threshold: float | None = None,
                   since: float | None = None) -> dict[str, Any]:
        """What closing gaps automatically at *threshold* would have done to
        the gaps people closed by hand, read from the journal. Changes nothing
        and embeds nothing: the vectors are the ones the store holds.

        For each such gap, the memories stored between its opening and its
        closing are gone through in order, as the store would have met them:
        ``right`` when the first one close enough is the answer that was
        chosen, ``wrong`` when it is another, ``missed`` when none is.
        ``precision`` is right / (right + wrong) and ``recall`` is right over
        all three. A gap answered by a memory older than itself is counted
        apart (``answered_earlier``): nothing stored could have closed it.

        *since* counts only the gaps closed from then on; what was stored
        while they were open is read however far back that goes.
        """
        limit = self._gap_limit(threshold)
        opened: dict[str, tuple[float, str]] = {}
        stored: list[tuple[float, str]] = []
        closed: dict[str, tuple[float, str]] = {}
        for e in self.journal.read(include_archives=True):
            row = e.after or {}
            if e.op in ("remember", "snapshot") and row.get("source") == GAP_SOURCE:
                opened[e.id] = (float(row.get("created_at") or e.ts), str(row.get("text") or ""))
            elif e.op == "remember" and CARD_TAG not in (row.get("tags") or ()):
                stored.append((e.ts, e.id))
            elif e.op == "supersede" and e.actor != GAP_ACTOR:
                closed[e.id] = (e.ts, str((e.meta or {}).get("new_id") or ""))
            elif e.op == "restore":
                closed.pop(e.id, None)
        closed = {gap: at for gap, at in closed.items()
                  if gap in opened and (since is None or at[0] >= since)}
        out: dict[str, Any] = {"threshold": limit, "gaps": 0, "right": 0, "wrong": 0,
                               "missed": 0, "answered_earlier": 0}
        alive = self.get_many({i for _, i in stored} | {a for _, a in closed.values()})
        vectors = self._stored_vectors([*alive, *closed])
        for gap_id, (closed_at, answer_id) in closed.items():
            opened_at, question = opened[gap_id]
            if answer_id not in vectors or gap_id not in vectors or not question:
                continue
            between = [i for ts, i in stored if opened_at <= ts <= closed_at and i in vectors]
            if answer_id not in between:
                out["answered_earlier"] += 1
                continue
            out["gaps"] += 1
            first = next((i for i in between
                          if _cosine_sim(vectors[gap_id], vectors[i]) >= limit), None)
            out["right" if first == answer_id else "missed" if first is None else "wrong"] += 1
        closed_n = out["right"] + out["wrong"]
        out["precision"] = round(out["right"] / closed_n, 4) if closed_n else None
        out["recall"] = round(out["right"] / out["gaps"], 4) if out["gaps"] else None
        return out
