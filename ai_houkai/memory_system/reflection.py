"""Reflection engine — cluster episodic memories and synthesise semantic ones.

Algorithm
1. Fetch all candidate memories (``types``, default episodic) with their
   stored HNSW embeddings.
2. Compute pairwise cosine similarity.
3. Greedy single-linkage clustering: seed on the highest-importance memory,
   absorb neighbours above `similarity_threshold`, repeat until exhausted.
4. For each cluster with ≥ min_cluster_size members, call `summarizer()` and
   store a new semantic memory tagged with "reflection".
5. consolidate behaviour (default False):
     False        — leave source episodics untouched
     True         — soft-delete: mark sources as superseded_by the summary
                    and add a "derived_from" link from summary → source
     "hard"       — hard-delete: remove source episodics (old behaviour)

Summarizer
By default an extractive summarizer is used (no LLM required): it orders
memories by importance, joins their texts, and trims to 512 chars.

    def my_llm_summarizer(memories: list[Memory]) -> str:
        prompt = "\\n".join(m.text for m in memories)
        return call_llm(f"Summarise: {prompt}")

    engine = ReflectionEngine(store, summarizer=my_llm_summarizer)

Usage
    from ai_houkai.memory_system import MemoryStore, ReflectionEngine

    store  = MemoryStore(...)
    engine = ReflectionEngine(store)

    plan    = engine.reflect(dry_run=True)        # preview without writing
    created = engine.reflect(consolidate=True)    # reflect + soft-delete sources
    created = engine.reflect(consolidate="hard")  # reflect + hard-delete sources
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Callable, Iterable, Literal

from contextlib import ExitStack, nullcontext

from .facts import FACT_TAG
from .store import _PREFILTER_SLACK, Memory, MemoryStore, _np
from .trust import worst_trust

# Summaries stored, and embedded, in one request.
_WRITE_TOGETHER = 32


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _unit_rows(embeddings: list[list[float]]) -> "Any | None":
    """The embeddings scaled to length 1, or None without NumPy."""
    if _np is None or not embeddings:
        return None
    rows = _np.asarray(embeddings, dtype=_np.float64)
    norms = _np.linalg.norm(rows, axis=1, keepdims=True)
    return _np.divide(rows, norms, out=_np.zeros_like(rows), where=norms > 0)


def _level_of(mem: "Memory") -> int:
    """Reflection tier of a memory: 0 for a raw one, N for a ``level:N`` tag.

    Encoded as a tag rather than a metadata field so it round-trips through
    export/import and old archives read as level 0.
    """
    for tag in mem.tags:
        if tag.startswith("level:"):
            try:
                return int(tag.split(":", 1)[1])
            except ValueError:
                continue
    return 0


def _default_summarizer(memories: "list[Memory]") -> str:
    """Extractive: most-important first, concatenated, capped at 512 chars."""
    ordered = sorted(memories, key=lambda m: m.importance, reverse=True)
    body = " | ".join(m.text for m in ordered)
    prefix = f"[Reflection ×{len(memories)}] "
    return (prefix + body)[: 512]


class ReflectionEngine:
    """Cluster episodic memories and condense them into semantic ones."""

    def __init__(
        self,
        store: "MemoryStore",
        similarity_threshold: float = 0.75,
        min_cluster_size: int = 2,
        summarizer: Callable[["list[Memory]"], str] | None = None,
        types: tuple[str, ...] = ("episodic",),
        max_level: int = 1,
    ) -> None:
        """
        types
            Which memory types to cluster. Historically hard-coded to
            ``("episodic",)``, which meant semantic memories — including
            reflections themselves — never consolidated, so a long-lived store
            accumulated summaries without bound, and ``feedback`` /
            ``procedural`` never benefited at all.
        max_level
            How many tiers of reflection-of-reflections to allow. Each summary
            is tagged ``level:N``; a cluster whose members are already at
            ``max_level`` is skipped. 1 (default) reproduces the old behaviour
            — summaries are produced but never re-summarised. Raise it to build
            a hierarchy; the cap is what stops runaway re-summarisation from
            eating the store.
        """
        self.store = store
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.summarizer = summarizer or _default_summarizer
        self.types = tuple(types)
        self.max_level = max(1, max_level)

    def reflect(
        self,
        dry_run: bool = False,
        consolidate: bool | Literal["hard"] = False,
        groups: "list[list[Memory]] | None" = None,
    ) -> "list[Memory]":
        """Cluster episodic memories and create semantic reflections.

        Parameters
        dry_run
            If True, return candidate Memory objects without writing anything.
        consolidate
            False  — leave sources untouched (default).
            True   — soft-delete: supersede sources and link summary → source
                     with rel="derived_from". Sources remain in the store but
                     are hidden from default recall/list_recent queries.
            "hard" — hard-delete: permanently remove source episodics (old
                     behaviour, data is lost).
        groups
            What :meth:`clusters` returned, to summarise exactly those instead
            of clustering again.

        Returns
        Newly created (or candidate) semantic Memory objects, one per cluster.
        """
        if groups is None:
            groups = self.clusters()
        created: "list[Memory]" = []
        pending: list[tuple[dict[str, Any], list[Memory]]] = []
        # A conflict check or a cap is about each summary on its own.
        alone = self.store._conflict_policy != "ignore" or self.store._quota_max

        def store_pending() -> None:
            batch, pending[:] = list(pending), []
            if batch:
                created.extend(self._write_summaries(batch, consolidate))

        ctx = self.store.as_actor("reflection") if not dry_run else nullcontext()
        # What was summarised is written even if a later summary fails.
        with ctx, ExitStack() as unwritten:
            unwritten.callback(store_pending)
            for group in groups:
                text  = self.summarizer(group)

                # The new summary sits one tier above its deepest member, so a
                # hierarchy can be walked (and re-reflected) by level.
                level = max((_level_of(m) for m in group), default=0) + 1
                level_tag = f"level:{level}"
                all_tags: list[str] = ["reflection", level_tag]
                seen: set[str] = {"reflection", level_tag}
                for m in group:
                    for tag in m.tags:
                        # Do not inherit the members' level tags: the summary
                        # has its own tier.
                        if tag.startswith("level:") or tag in seen:
                            continue
                        all_tags.append(tag)
                        seen.add(tag)

                importance = round(
                    sum(m.importance for m in group) / len(group), 3
                )

                # A summary is only as trustworthy as its least trustworthy
                # source. Without this, reflecting over content the agent did
                # not author launders it into a "trusted" memory that
                # min_trust="trusted" will happily return — the exact hole the
                # trust tier exists to close. Mirrors the polarity rule in
                # _cluster, which refuses to blend contradictory members.
                trust = worst_trust(m.trust for m in group)

                # A consolidated summary takes over its sources' standing-
                # instruction slot: soft consolidate supersedes them (and a
                # superseded row leaves the working set), hard consolidate
                # deletes them outright — either way the pin would be lost.
                # Without consolidation the sources stay live and pinned, so
                # pinning the summary too would put two rows in the working set
                # for one instruction.
                pinned = bool(consolidate) and any(m.pinned for m in group)

                if dry_run:
                    candidate = Memory(
                        id=str(uuid.uuid4()),
                        text=text,
                        type="semantic",
                        tags=all_tags,
                        importance=importance,
                        source="reflection/dry-run",
                        trust=trust,
                        pinned=pinned,
                    )
                    created.append(candidate)
                else:
                    pending.append(({
                        "text": text, "type": "semantic", "tags": all_tags,
                        "importance": importance, "source": "reflection",
                        "trust": trust, "pinned": pinned}, group))
                    if alone or len(pending) >= _WRITE_TOGETHER:
                        store_pending()

        return created

    def _write_summaries(self, pending: "list[tuple[dict[str, Any], list[Memory]]]",
                         consolidate: bool | str) -> "list[Memory]":
        """Store summaries, embedded together, and retire what they sum up."""
        store = self.store
        members = [m.id for _, group in pending for m in group]
        # Room is made first, and not from the memories being summarised.
        store._make_room(len(pending), keep=members)
        with store._quota_waived():
            if len(pending) == 1:
                new = [store.remember(**pending[0][0])]
            else:
                new = store.remember_many([item for item, _ in pending])
        if consolidate == "hard":
            store.forget_many(members)
        elif consolidate:
            store._supersede_pairs([(m.id, mem.id) for mem, (_, group) in zip(new, pending)
                                    for m in group], derived=True)
        return new

    def clusters(self) -> "list[list[Memory]]":
        """Return detected clusters without writing anything (for inspection)."""
        mems, embeddings = self._fetch_candidates()
        if len(mems) < self.min_cluster_size:
            return []
        return [
            [mems[i] for i in idx_list]
            for idx_list in self._cluster(mems, embeddings)
        ]

    def _fetch_candidates(
        self,
    ) -> "tuple[list[Memory], list[list[float]]]":
        # A single-element $in is rejected by some Chroma versions, and the
        # common case is one type, so build the narrowest clause that works.
        where: dict = ({"type": self.types[0]} if len(self.types) == 1
                       else {"type": {"$in": list(self.types)}})
        res = self.store._get_with_vectors(
            where=where,
            include=["embeddings", "documents", "metadatas"],
        )
        ids   = res.get("ids") or []
        docs  = res.get("documents") or []
        metas = res.get("metadatas") or []
        raw   = res.get("embeddings")
        embs  = [] if raw is None else raw  # numpy arrays are truthy-ambiguous

        # Skip episodics that were already consolidated (superseded by an
        # earlier reflection). Otherwise every run re-clusters the same
        # sources: with consolidate=False it emits duplicate summaries, and
        # with consolidate=soft it re-supersedes them under a fresh summary.
        now = time.time()
        mems: list[Memory] = []
        kept_embs: list[list[float]] = []
        for i, d, m, e in zip(ids, docs, metas, embs):
            mem = self.store._record(i, d, m)
            if mem.superseded_by:
                continue
            # A summary of facts would lose what makes them facts.
            if FACT_TAG in mem.tags or mem.fact_predicate:
                continue
            # An expired memory is on its way out — hidden from recall/list and
            # waiting for purge_expired to reclaim it. Folding it in would copy
            # its text into a fresh summary that has no TTL of its own, so a
            # deliberate lifetime would be laundered into a permanent row. Same
            # rule as the trust inheritance below: a summary must not grant its
            # sources more reach than they had.
            if mem.expires_at and mem.expires_at <= now:
                continue
            # A memory already at the deepest allowed tier must not be folded
            # into yet another summary — that is the runaway case max_level
            # exists to stop.
            if _level_of(mem) >= self.max_level:
                continue
            mems.append(mem)
            kept_embs.append([float(x) for x in e])
        return mems, kept_embs

    def _cluster(
        self,
        mems: "list[Memory]",
        embeddings: list[list[float]],
    ) -> list[list[int]]:
        """Greedy single-linkage: seed on highest importance, absorb neighbours."""
        n = len(mems)
        used  = [False] * n
        order = sorted(range(n), key=lambda i: mems[i].importance, reverse=True)
        result: list[list[int]] = []
        # Compared one pair at a time in Python this took most of a second for a
        # few hundred memories. The matrix only rules pairs out; what is close
        # to the threshold is still decided by the exact sum.
        units = _unit_rows(embeddings)

        def near(seed: int) -> "Iterable[int]":
            if units is None:
                return range(n)
            return _np.nonzero(units @ units[seed]
                               >= self.similarity_threshold - _PREFILTER_SLACK)[0].tolist()

        for seed in order:
            if used[seed]:
                continue
            cluster = [seed]
            used[seed] = True
            # The cluster's effective polarity: the first non-zero polarity
            # absorbed. Comparing against the seed alone would let a neutral
            # seed bridge a +1 and a -1 into one blended summary.
            cluster_polarity = mems[seed].polarity
            for j in near(seed):
                if used[j]:
                    continue
                # Never merge memories with explicitly opposite polarities:
                # a positive and a negative memory describe contradictory states.
                j_polarity = mems[j].polarity
                if cluster_polarity != 0 and j_polarity != 0 and cluster_polarity != j_polarity:
                    continue
                if _cosine(embeddings[seed], embeddings[j]) >= self.similarity_threshold:
                    cluster.append(j)
                    used[j] = True
                    if cluster_polarity == 0:
                        cluster_polarity = j_polarity
            if len(cluster) >= self.min_cluster_size:
                result.append(cluster)

        return result
