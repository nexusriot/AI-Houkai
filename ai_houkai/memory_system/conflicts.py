"""Finding duplicates and contradictions."""

from __future__ import annotations

import heapq
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Iterable, Iterator

from .models import Conflict, ConflictFn, Memory
from .textmath import _cosine_with_norms, _negation_diff, _norm, _similar_pair_candidates

# Conflict scans: neighbours looked at per memory, and memories per query.
_CONFLICT_POOL = 12
_CONFLICT_BATCH = 128


class ConflictsMixin:
    """Conflict detection, mixed into :class:`MemoryStore`."""

    def find_conflicts(
        self,
        memory_id: str | None = None,
        *,
        threshold: float | None = None,
        limit: int | None = None,
    ) -> list[Conflict]:
        """Find duplicate / contradiction pairs.

        *limit* keeps only the strongest *limit* pairs (most similar first) and
        bounds memory while scanning: a pairwise scan's OUTPUT grows as n² too,
        and 1000 near-identical rows produced ~500k pairs. ``None`` keeps every
        pair in scan order (the historical behaviour).

        If *memory_id* is given, check that specific memory against all
        others.  Otherwise scan pairwise over the whole store (requires
        embeddings). The pair count is still O(n²), but a vectorised
        prefilter does that part in native code and only near pairs reach
        the per-pair rules below.
        """
        thr = threshold if threshold is not None else self._conflict_threshold

        if memory_id is not None:
            mem = self.get(memory_id)
            if mem is None:
                return []
            found = self._check_conflicts(
                mem, thr, vector=self._emb_for_ids([mem.id]).get(mem.id))
            if limit is not None:
                found = sorted(found, key=lambda c: -c.similarity)[:max(limit, 1)]
            return found

        # Global pairwise scan
        res = self._get_with_vectors(
            include=["embeddings", "documents", "metadatas"])
        ids   = res.get("ids") or []
        docs  = res.get("documents") or []
        metas = res.get("metadatas") or []
        raw   = res.get("embeddings")
        embs  = [] if raw is None else [list(e) for e in raw]

        memories = [self._record(i, d, m) for i, d, m in zip(ids, docs, metas)]
        seen: set[frozenset] = set()
        conflicts: list[Conflict] = []
        heap: list[tuple[float, int, Conflict]] = []
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1")

        cands = _similar_pair_candidates(embs[:len(memories)], thr)
        norms = [_norm(e) for e in embs]
        for i, mem_a in enumerate(memories):
            if mem_a.superseded_by or i >= len(embs):
                continue
            js = range(i + 1, len(memories)) if cands is None else cands.get(i, ())
            for j in js:
                mem_b = memories[j]
                if mem_b.superseded_by or j >= len(embs):
                    continue
                if mem_a.type != mem_b.type:
                    continue
                pair = frozenset([mem_a.id, mem_b.id])
                if pair in seen:
                    continue
                sim = _cosine_with_norms(embs[i], embs[j], norms[i], norms[j])
                if sim < thr:
                    continue
                # Tag overlap guard
                if (mem_a.tags and mem_b.tags
                        and not (set(mem_a.tags) & set(mem_b.tags))):
                    continue
                seen.add(pair)
                if (mem_a.polarity != 0 and mem_b.polarity != 0
                        and mem_a.polarity != mem_b.polarity):
                    kind, reason = "contradiction", "polarity_diff"
                elif _negation_diff(mem_a.text, mem_b.text):
                    kind, reason = "contradiction", "negation_diff"
                elif self._contradiction_fn and self._contradiction_fn(mem_a, mem_b):
                    kind, reason = "contradiction", "custom_fn"
                else:
                    kind, reason = "duplicate", "similarity"
                c = Conflict(a=mem_a, b=mem_b, similarity=round(sim, 4),
                             kind=kind, reason=reason)
                if limit is None:
                    conflicts.append(c)
                else:
                    # Min-heap of the best `limit`; the counter breaks ties so
                    # Conflict objects are never compared.
                    item = (c.similarity, len(seen), c)
                    if len(heap) < limit:
                        heapq.heappush(heap, item)
                    elif item[0] > heap[0][0]:
                        heapq.heapreplace(heap, item)

        if limit is not None:
            return [c for _, _, c in sorted(heap, key=lambda t: (-t[0], t[1]))]
        return conflicts

    def _pair_verdict(self, a: Memory, b: Memory, sim: float, threshold: float,
                      contradiction_fn: ConflictFn | None = None) -> tuple[str, str] | None:
        """``(kind, reason)`` when two memories this similar conflict, else
        ``None``: of one type, tags not disjoint, and close enough."""
        if a.type != b.type or sim < threshold:
            return None
        if a.tags and b.tags and not (set(a.tags) & set(b.tags)):
            return None
        cfn = contradiction_fn or self._contradiction_fn
        if a.polarity != 0 and b.polarity != 0 and a.polarity != b.polarity:
            return "contradiction", "polarity_diff"
        if _negation_diff(a.text, b.text):
            return "contradiction", "negation_diff"
        if cfn and cfn(a, b):
            return "contradiction", "custom_fn"
        return "duplicate", "similarity"

    def _contradictions_among(self, mems: Sequence[Memory]) -> list[Conflict]:
        """The pairs of *mems* that contradict each other, in their order.

        For a handful of memories about to be shown together: their stored
        vectors are read once and every pair is compared, which a block of
        fifty lines affords and a collection does not.
        """
        vectors = self._emb_for_ids([m.id for m in mems])
        norms = {mid: _norm(v) for mid, v in vectors.items()}
        found: list[Conflict] = []
        for at, a in enumerate(mems):
            for b in mems[at + 1:]:
                if a.id == b.id or a.id not in vectors or b.id not in vectors:
                    continue
                sim = _cosine_with_norms(vectors[a.id], vectors[b.id], norms[a.id], norms[b.id])
                verdict = self._pair_verdict(a, b, sim, self._conflict_threshold)
                if verdict is not None and verdict[0] == "contradiction":
                    found.append(Conflict(a=a, b=b, similarity=round(sim, 4),
                                          kind="contradiction", reason=verdict[1]))
        return found

    def _check_conflicts(
        self,
        mem: Memory,
        threshold: float,
        contradiction_fn: ConflictFn | None = None,
        *,
        stored: bool = True,
        vector: list[float] | None = None,
    ) -> list[Conflict]:
        """Conflicts between *mem* and what is already in the collection.

        The scan matches on ``mem.text``, not on its id, so it works whether or
        not *mem* has been written yet. ``stored`` says which: it is True for
        every post-write scan (the self-match is skipped below), and False for
        the pre-write check that ``on_conflict="raise"`` runs. The floor moves
        with it — counting *mem* itself, "only me" is 1; not counting it, an
        empty store is 0, and a store holding exactly one other memory must
        still be scanned rather than waved through.
        """
        # No count() first: Chroma returns at most what exists, and a store
        # holding only *mem* answers with just its self-match, skipped below.
        if vector is None:
            vector = self._query_embedding(mem.text)
        [(_, near)] = self._nearest_rows([mem], {mem.id: vector})
        return self._conflicts_among(mem, near, threshold, contradiction_fn)

    def _nearest_rows(
        self, mems: Sequence[Memory], vectors: Mapping[str, list[float]],
    ) -> Iterator[tuple[Memory, list[tuple[Memory, float]]]]:
        """Each of *mems* with its nearest rows and their similarity, asking
        for many of them per request."""
        for start in range(0, len(mems), _CONFLICT_BATCH):
            part = mems[start:start + _CONFLICT_BATCH]
            res = self._vector_query(
                query_embeddings=[vectors[m.id] for m in part],
                n_results=_CONFLICT_POOL,
                include=["documents", "metadatas", "distances"],
            )
            for at, mem in enumerate(part):
                yield mem, [
                    (self._record(mid, doc, meta), 1.0 - dist) for mid, doc, meta, dist in
                    zip(res["ids"][at], res["documents"][at],
                        res["metadatas"][at], res["distances"][at])]

    def _conflicts_among(
        self,
        mem: Memory,
        near: Iterable[tuple[Memory, float]],
        threshold: float,
        contradiction_fn: ConflictFn | None = None,
        superseded: Collection[str] = (),
    ) -> list[Conflict]:
        """Which of the rows *near* it *mem* conflicts with. *superseded* are
        ids replaced since those rows were read."""
        conflicts: list[Conflict] = []
        for candidate, sim in near:
            if candidate.id == mem.id:
                continue
            if candidate.superseded_by or candidate.id in superseded:
                continue
            # A lapsed row is hidden from recall/list and waiting for
            # purge_expired, so it must not clash with a new write: under
            # on_conflict="raise" it would reject the write with a conflict the
            # caller cannot see or resolve, and under "supersede" it would
            # re-label a memory that is already on its way out.
            # _find_by_content_hash skips expired rows for the same reason.
            if candidate.expires_at and candidate.expires_at <= time.time():
                continue
            verdict = self._pair_verdict(mem, candidate, sim, threshold, contradiction_fn)
            if verdict is None:
                continue
            kind, reason = verdict
            conflicts.append(Conflict(
                a=mem, b=candidate,
                similarity=round(sim, 4),
                kind=kind, reason=reason,
            ))
        return conflicts
