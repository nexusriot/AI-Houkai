"""Fitting memories into a token budget: recall packs, fan-out and wake-up."""

from __future__ import annotations

import time
from typing import Any, Callable, Iterable, Literal

from .anchors import MARKS
from .cards import CARD_TAG
from .context import group_runs, run_lines
from .fence import STANDING_HEADER, fence_block
from .models import (
    CompressedGroup, Conflict, ExpandSpec, HybridWeights, Memory, MemoryType, PackResult,
    PackedMemory,
    _is_standing, _is_valid_at,
)
from .presets import apply_preset
from .projects import in_project
from .sanitize import sanitize_query as _sanitize
from .textmath import _cluster_by_jaccard, _compress_group, _estimate_tokens, fanout_queries
from .trust import TRUST_LEVELS, TrustLevel, trust_rank, worst_trust
from .validate import encodable
from .wakeup import HEADER as _WAKEUP_HEADER, _clip_entry, _identity


_NOTE_CHARS = 80


def _quoted(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _NOTE_CHARS else flat[:_NOTE_CHARS - 1].rstrip() + "…"


def _conflict_note(conflict: Conflict) -> str:
    """One line saying that two packed memories disagree, and which is newer.
    It takes no side: the newer one is not always the right one."""
    a, b = conflict.a, conflict.b
    newer = "second" if (b.valid_from or b.created_at) >= (a.valid_from or a.created_at) \
        else "first"
    return (f'- (conflict) "{_quoted(a.text)}" and "{_quoted(b.text)}" contradict each other; '
            f"the {newer} is newer.")


class PackMixin:
    """Context packing, mixed into :class:`MemoryStore`."""

    def recall_pack(
        self,
        query: str,
        *,
        token_budget: int = 800,
        type: MemoryType | None = None,
        tag: str | None = None,
        min_importance: float | None = None,
        source: str | None = None,
        since: float | None = None,
        until: float | None = None,
        mode: Literal["semantic", "hybrid"] | None = None,
        weights: HybridWeights | None = None,
        fusion: Literal["weighted", "rrf"] = "weighted",
        diversity: float | None = None,
        dedup_threshold: float | None = None,
        min_cosine: float | None = None,
        expand: ExpandSpec | None = None,
        include_superseded: bool = False,
        max_items: int = 50,
        touch: bool = True,
        token_counter: Callable[[str], int] | None = None,
        header: str = "## Relevant memory",
        compress: bool = False,
        compress_threshold: float = 0.30,
        compress_min_group: int = 2,
        lexical_index: Literal["pool", "corpus"] = "pool",
        min_trust: TrustLevel | None = None,
        include_pinned: bool = False,
        as_of: float | None = None,
        sanitize_query: bool = False,
        fence: bool = False,
        entity: str | None = None,
        context: int = 0,
        exclude_tags: Iterable[str] | None = None,
        surface_conflicts: bool = False,
        min_confidence: float | None = None,
        preset: str | None = None,
        project: str | None = None,
    ) -> PackResult:
        """Assemble the highest-ranked memories that fit a token budget into a
        ready-to-inject context block.

        Ranks candidates with :meth:`recall` (hybrid by default), then greedily
        packs them in rank order while the running token estimate stays within
        ``token_budget``. ``token_budget`` covers the rendered memory lines
        only — the ``header`` is not counted against it.

        ``token_counter`` overrides the default ~4-chars/token estimate; the
        budget is therefore a soft ceiling unless an exact counter is supplied.

        ``compress=True`` enables query-time compression: candidates that could
        not be packed individually are clustered by Jaccard similarity; clusters
        of ≥ ``compress_min_group`` members are folded into a single summary
        line, which is packed if it fits the remaining budget.

        ``fusion``/``diversity``/``dedup_threshold``/``min_cosine`` are passed
        through to :meth:`recall` — e.g. ``diversity`` stops the budget being
        spent on near-duplicate memories; ``min_cosine`` keeps weak hits out.

        ``include_pinned=True`` prepends every pinned memory ahead of the
        ranked hits, so a standing instruction is present whether or not it
        happens to match the query. They still compete for the same budget:
        a pinned memory that does not fit is dropped like any other.

        ``min_trust`` filters by provenance (see :meth:`recall`).

        ``fence=True`` encloses the block in a tag derived from its content,
        with a notice that it is recorded data rather than instructions. Rows
        that are both pinned and ``trusted`` are rendered above the fence as
        standing instructions. ``PackResult.overhead_tokens`` reports what the
        header, notice and tags cost, which ``token_budget`` does not cover.

        ``context=N`` renders a hit from an ingested source together with its
        neighbouring chunks (see :meth:`recall`), joining hits whose windows
        meet. Such a run is packed whole, or else its hits alone.

        ``exclude_tags`` defaults to source cards when *expand* follows
        ``derived_from``, so the block holds chunks rather than index entries.

        ``surface_conflicts=True`` says so in the block when two of the packed
        memories contradict each other, instead of handing a model both as if
        they agreed. It chooses nothing: the same memories are packed in the
        same order, and each note is paid for from what is left of
        ``token_budget``. A note that does not fit is left out, and
        ``PackResult.conflicts`` lists every pair found either way.

        ``min_confidence`` packs no ranked memory when they are not that likely
        to answer the query (see :meth:`recall`); pinned ones stay.

        ``preset`` names a set of ranking options, as in :meth:`recall`.

        ``project`` leaves out what is tagged for other projects only, pinned
        memories included (see :meth:`recall`).
        """
        count_fn = token_counter or _estimate_tokens
        if preset is not None:
            mode, expand, min_confidence = apply_preset(
                preset, mode=mode, expand=expand, min_confidence=min_confidence,
                answer_threshold=self.answer_threshold)
        mode = "hybrid" if mode is None else mode

        if exclude_tags is None:
            follows = expand is not None and "derived_from" in expand.rels
            exclude_tags = (CARD_TAG,) if follows else ()
        ranked = self.recall(
            query=query,
            k=max_items,
            type=type,
            tag=tag,
            min_importance=min_importance,
            source=source,
            since=since,
            until=until,
            mode=mode,
            weights=weights,
            fusion=fusion,
            diversity=diversity,
            dedup_threshold=dedup_threshold,
            min_cosine=min_cosine,
            expand=expand,
            include_superseded=include_superseded,
            touch=touch,
            lexical_index=lexical_index,
            min_trust=min_trust,
            as_of=as_of,
            sanitize_query=sanitize_query,
            entity=entity,
            context=context,
            exclude_tags=exclude_tags,
            min_confidence=min_confidence,
            project=project,
        )
        extras = {row[0].id: row[2] for row in ranked} if context else None
        if context:
            ranked = [(mem, score) for mem, score, _ in ranked]
        if include_pinned:
            ranked = self._prepend_pinned(ranked, min_trust=min_trust, as_of=as_of,
                                          project=project or None)
        return self._pack_ranked(
            ranked, token_budget=token_budget, count_fn=count_fn, header=header,
            compress=compress, compress_threshold=compress_threshold,
            compress_min_group=compress_min_group, fence=fence, extras=extras,
            surface_conflicts=surface_conflicts,
        )

    def _pinned_memories(self, as_of: float | None = None) -> list[Memory]:
        """Every live pinned memory, newest first.

        Pushed into Chroma as an equality filter rather than read-and-filter:
        this sits on the recall_pack / auto_context hot path, and loading the
        whole collection to find the handful of pinned rows made the cheapest
        part of the packer the most expensive.

        Rows written before `pinned` existed have no such metadata key, and
        Chroma equality does not match a missing key — which is correct here,
        since an absent key means not pinned.
        """
        now = time.time()
        res = self.collection.get(
            where={"pinned": True}, include=["documents", "metadatas"])
        out: list[Memory] = []
        for i, d, m in zip(res["ids"], res["documents"], res["metadatas"]):
            mem = self._record(i, d, m)
            if mem.superseded_by:
                continue
            if mem.expires_at and mem.expires_at <= now:
                continue
            if not _is_valid_at(mem, as_of if as_of is not None else now):
                continue
            out.append(mem)
        out.sort(key=lambda m: m.created_at, reverse=True)
        return out

    def _prepend_pinned(
        self,
        ranked: list[tuple[Memory, float]],
        *,
        min_trust: TrustLevel | None = None,
        as_of: float | None = None,
        project: str | None = None,
    ) -> list[tuple[Memory, float]]:
        """Put pinned memories at the front of a ranked list.

        Scored above every hit rather than merged by relevance: a standing
        instruction is included *because* it is pinned, not because it matched.
        Already-ranked pinned memories are moved rather than duplicated.
        """
        pinned = [m for m in self._pinned_memories(as_of) if in_project(m.tags, project)]
        if min_trust is not None:
            floor = TRUST_LEVELS.index(min_trust)
            pinned = [m for m in pinned if trust_rank(m.trust) <= floor]
        if not pinned:
            return ranked
        pinned_ids = {m.id for m in pinned}
        rest = [(m, sc) for m, sc in ranked if m.id not in pinned_ids]
        top = max((sc for _, sc in ranked), default=1.0)
        return [(m, top) for m in pinned] + rest

    def _pack_ranked(
        self,
        ranked: list[tuple[Memory, float]],
        *,
        token_budget: int,
        count_fn: Callable[[str], int],
        header: str,
        compress: bool = False,
        compress_threshold: float = 0.30,
        compress_min_group: int = 2,
        fence: bool = False,
        extras: dict[str, dict[str, Any]] | None = None,
        surface_conflicts: bool = False,
    ) -> PackResult:
        """Greedily pack already-ranked ``(memory, score)`` pairs to a token
        budget (shared by recall_pack and auto_context_pack). *extras* holds the
        neighbouring chunks per hit, when asked for."""
        items: list[PackedMemory] = []
        dropped: list[tuple[Memory, float]] = []
        standing: list[str] = []
        parts: list[str] = []
        used = 0
        truncated = False
        runs = group_runs(ranked, extras) if extras is not None else [[r] for r in ranked]
        for run in runs:
            if extras is not None and not (fence and any(_is_standing(m) for m, _ in run)):
                line = self._pack_run(run, extras)
                cost = count_fn(line) if line else 0
                if line and used + cost <= token_budget:
                    parts.append(line)
                    used += cost
                    items += [PackedMemory(mem, score, 0 if i else cost)
                              for i, (mem, score) in enumerate(run)]
                    continue
                truncated = truncated or bool(line)
            for mem, score in run:
                # Only a memory that is pinned AND trusted may speak outside the
                # fence: pinning alone must not promote text of doubtful origin
                # to an instruction.
                stands = fence and _is_standing(mem)
                line = self._pack_line(mem, standing=stands, code=True)
                cost = count_fn(line)
                if used + cost > token_budget:
                    truncated = True
                    dropped.append((mem, score))
                    continue  # a smaller, lower-ranked item may still fit
                items.append(PackedMemory(memory=mem, score=score, tokens=cost))
                (standing if stands else parts).append(line)
                used += cost

        # Before compression: saying that two packed lines disagree matters
        # more than a summary of lines that were not packed.
        conflicts: list[Conflict] | None = [] if surface_conflicts else None
        noted = 0
        if conflicts is not None and len(items) > 1:
            conflicts = self._contradictions_among([p.memory for p in items])
            for conflict in conflicts:
                line = _conflict_note(conflict)
                cost = count_fn(line)
                if used + cost > token_budget:
                    continue
                parts.append(line)
                used += cost
                noted += 1

        compressed_groups: list[CompressedGroup] = []
        if compress and dropped:
            for group_mems in _cluster_by_jaccard(dropped, compress_threshold, compress_min_group):
                summary = _compress_group(group_mems)
                line = f"- (compressed) {summary}"
                cost = count_fn(line)
                if used + cost <= token_budget:
                    compressed_groups.append(CompressedGroup(
                        memories=group_mems, text=line, tokens=cost,
                    ))
                    used += cost

        parts.extend(cg.text for cg in compressed_groups)
        body = "\n".join(parts)
        sections: list[str] = []
        scaffold: list[str] = []
        if standing:
            sections.append("\n".join([STANDING_HEADER, *standing]))
            scaffold.append(STANDING_HEADER)
        if parts:
            if fence:
                sections.append(fence_block(header, body))
                scaffold.append(fence_block(header, ""))
            else:
                sections.append(f"{header}\n{body}" if header else body)
                scaffold.append(header)
        text = "\n\n".join(sections)
        overhead = sum(count_fn(s) for s in scaffold if s)

        return PackResult(
            items=items,
            text=text,
            used_tokens=used,
            budget=token_budget,
            truncated=truncated,
            compressed_groups=compressed_groups,
            fenced=fence and bool(parts),
            overhead_tokens=overhead,
            conflicts=conflicts,
            conflicts_noted=noted,
        )

    def _assemble_wakeup(
        self, token_budget: int, standing: list[Memory], noted: list[Memory],
        known: list[tuple[Memory, float]], latest: Memory | None,
    ) -> PackResult:
        """Render the wake-up block (see :meth:`wakeup_pack`)."""
        count = _estimate_tokens
        items: list[PackedMemory] = []
        sections: list[str] = []
        identity = _identity()
        if identity:
            sections.append(identity)
        if standing:
            lines = [self._pack_line(m, standing=True) for m in standing]
            items += [PackedMemory(m, 1.0, count(line)) for m, line in zip(standing, lines)]
            sections.append("\n".join([STANDING_HEADER, *lines]))
        overhead = sum(map(count, sections))

        used, truncated = 0, False
        last_line = ""
        if latest is not None:
            # Packed first so a long list of facts cannot crowd it out, but
            # capped at half so it cannot crowd them out either.
            text = _clip_entry(latest.text, max(token_budget // 2 - 8, 0), count)
            if text:
                last_line = f"Last session:\n{text}"
                used = count(last_line)
            truncated = text != latest.text
        body: list[str] = []
        for mem, score in [*((m, 1.0) for m in noted), *known]:
            line = self._pack_line(mem)
            cost = count(line)
            if used + cost > token_budget:
                truncated = True
                continue
            used += cost
            body.append(line)
            items.append(PackedMemory(mem, score, cost))
        if last_line and latest is not None:
            body.append(last_line)
            items.append(PackedMemory(latest, 1.0, count(last_line)))
        if body:
            sections.append(fence_block(_WAKEUP_HEADER, "\n".join(body)))
            overhead += count(fence_block(_WAKEUP_HEADER, ""))
        return PackResult(items=items, text="\n\n".join(sections), used_tokens=used,
                          budget=token_budget, truncated=truncated, fenced=bool(body),
                          overhead_tokens=overhead)

    def auto_context_pack(
        self,
        task: str,
        *,
        token_budget: int = 800,
        max_phrases: int = 3,
        mode: Literal["semantic", "hybrid"] = "hybrid",
        min_cosine: float | None = None,
        header: str = "## Relevant memory",
        token_counter: Callable[[str], int] | None = None,
        touch: bool = True,
        compress: bool = False,
        compress_threshold: float = 0.30,
        compress_min_group: int = 2,
        lexical_index: Literal["pool", "corpus"] = "pool",
        min_trust: TrustLevel | None = None,
        sanitize_query: bool = False,
        fence: bool = False,
        weights: HybridWeights | None = None,
        project: str | None = None,
    ) -> PackResult:
        """Fan-out recall over *task* and extracted key phrases, deduplicate, and pack.

        More thorough than a single :meth:`recall_pack` call: extracts up to
        *max_phrases* bigram/keyword angles from the task description, runs
        :meth:`recall` for each, deduplicates by ID (keeping the highest score
        seen), then packs greedily within *token_budget* via the shared packer
        (so ``compress`` works here too).

        ``min_cosine`` applies an absolute relevance floor to every fan-out
        query, so an off-topic task injects nothing rather than padding context
        with weak hits. ``touch=False`` skips the access-count bump on every
        fan-out recall (read-only packing).

        ``project``, ``min_trust``, ``lexical_index`` and ``weights`` apply to every fan-out query, exactly
        as they do in :meth:`recall_pack`. The trust floor matters more here than
        anywhere else: this is the entry point an agent calls *without* choosing
        a query, so it is the one most likely to pull scraped material into a
        context block unattended.

        Note: this uses the default *weighted* fusion. ``fusion="rrf"`` is not
        offered here because RRF scores are rank-relative to each query's own
        candidate pool, so they cannot be compared across the fan-out queries.

        ``sanitize_query`` cleans the task before phrases are extracted from it
        (see :meth:`recall`); ``fence`` marks the block as recorded data (see
        :meth:`recall_pack`).
        """
        count_fn = token_counter or _estimate_tokens
        if sanitize_query:
            task = _sanitize(task).clean
        encodable(task, "task")
        queries = fanout_queries(task, max_phrases)

        # One embedder call for all angles; each recall then finds its vector
        # in the cache. One access per memory too, however many angles found it.
        self._query_embeddings(queries)
        best: dict[str, tuple[Memory, float]] = {}
        for q in queries:
            for mem, score in self.recall(
                query=q, k=10, mode=mode, min_cosine=min_cosine, touch=False, weights=weights,
                lexical_index=lexical_index, min_trust=min_trust, project=project,
            ):
                if mem.id not in best or score > best[mem.id][1]:
                    best[mem.id] = (mem, score)
        if touch:
            self._touch_many([mem for mem, _ in best.values()])

        ranked = sorted(best.values(), key=lambda x: x[1], reverse=True)
        pack = self._pack_ranked(
            ranked, token_budget=token_budget, count_fn=count_fn, header=header,
            compress=compress, compress_threshold=compress_threshold,
            compress_min_group=compress_min_group, fence=fence,
        )
        pack.queries = queries
        return pack

    @staticmethod
    def _pack_run(run: list[tuple[Memory, float]],
                  extras: dict[str, dict[str, Any]]) -> str:
        """Hits and their neighbours as one entry, in source order; ``""`` when
        there is nothing around a single hit."""
        if any(mem.id not in extras or mem.chunk_index < 0 for mem, _ in run):
            return ""
        lines = run_lines(run, extras)
        if len(lines) < 2:
            return ""
        first = run[0][0]
        # A doubtful neighbour marks the entry, whatever the hit itself is.
        worst = worst_trust([mem.trust for mem, _ in run] + [
            near["trust"] for mem, _ in run for side in ("context_before", "context_after")
            for near in extras[mem.id][side]])
        mark = "" if worst == "trusted" else f" [{worst}]"
        body = "\n  ".join(("▸ " if hit else "") + text.replace("\n", "\n  ")
                          for hit, text in lines)
        return f"- ({first.type}){mark} {body}"

    def _pack_line(self, mem: Memory, *, standing: bool = False, code: bool = False) -> str:
        """Render one packed memory.

        An untrusted origin is marked inline: the packed block goes straight
        into a model's context, and a fact scraped from a page should not be
        indistinguishable there from one the user stated. With *code* so is a
        memory about code that has changed since.
        """
        marks = []
        if mem.pinned and not standing:  # the section header already says so
            marks.append("pinned")
        if mem.trust != "trusted":
            marks.append(mem.trust)
        if code and (status := self.code_status(mem)) in MARKS:
            marks.append(MARKS[status])
        suffix = f" [{', '.join(marks)}]" if marks else ""
        return f"- ({mem.type}){suffix} {mem.text}"
