"""AsyncMemoryStore — async wrapper around MemoryStore.

All blocking ChromaDB operations run in a single-threaded
``ThreadPoolExecutor`` so concurrent async callers are serialised and the
store never sees races.  The executor is owned by the instance and shut down
in ``close()`` / ``aclose()`` / ``async with``.

Usage::

    from ai_houkai.memory_system import AsyncMemoryStore

    async with AsyncMemoryStore(path=".chroma") as store:
        mem = await store.remember("Python favours duck typing.", type="semantic")
        hits = await store.recall("typing", k=3)

Or without async-context-manager::

    store = AsyncMemoryStore(path=".chroma")
    mem = await store.remember("hello")
    await store.aclose()

The underlying ``MemoryStore`` is accessible via ``store.sync`` for
operations that have not yet been wrapped (pass-through via ``run()``)::

    result = await store.run(store.sync.export, "/tmp/backup.ahkai")
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, TypeVar

from .store import (
    Conflict,
    ConflictFn,
    ExpandSpec,
    ExportSummary,
    Graph,
    HybridWeights,
    ImportSummary,
    Memory,
    MemoryStore,
    MemoryType,
    PackResult,
    RebuildSummary,
    RememberItem,
    Reranker,
    Scope,
    TrustLevel,
)
from .curation import TagRename, TrashEntry, Version
from .autolinks import MAX_LINKS, MAX_PER_MEMORY
from .corecall import MIN_COUNT
from .journal import CompactSummary
from .distill import MAX_FACTS
from .cards import TopicsFn
from .confidence import AnswerConfidence
from .diary import CheckpointResult
from .entities import EntityRegistry
from .facts import TIMELINE_LIMIT, FactQuery, FactResult
from .feedback import FeedbackSignal
from .anchors import CodeReport
from .sync import SyncReport
from .backup import BackupSummary
from .journal import JournalEntry
from .link_index import LinkIndexReport
from .quota import Eviction
from .sources import IngestResult, SourceStatus, StalePolicy
from .timeline import ChangeInclude, ChangePage
from ai_houkai.llm import LLM
from ai_houkai.transcripts import NormalizedTranscript

_T = TypeVar("_T")


class AsyncMemoryStore:
    """Async wrapper around :class:`MemoryStore`.

    Every public method is a coroutine that offloads the underlying
    synchronous ChromaDB call to a dedicated single-threaded executor,
    keeping the event loop unblocked.
    """

    def __init__(
        self,
        path: str = "./.chroma",
        collection: str = "ai_houkai",
        embedding_model: str = "all-MiniLM-L6-v2",
        *,
        # The sync store's embedder/reranker knobs. They were missing here, so an
        # async caller could not plug in its own (or a hosted) embedder at all.
        embedding_function: "Callable[[list[str]], list[list[float]]] | None" = None,
        reranker: Reranker | None = None,
        conflict_policy: Literal["ignore", "warn", "supersede", "raise"] = "ignore",
        conflict_threshold: float = 0.80,
        contradiction_fn: ConflictFn | None = None,
        hybrid_weights: HybridWeights | None = None,
        importance_fn: "Callable[[str, str, list[str]], float] | None" = None,
        entity_fn: "Callable[[str], list[str]] | None" = None,
        actor: str = "lib",
        journal_enabled: bool = True,
        journal_path: str | None = None,
        journal_rotate_mb: int = 64,
        journal_keep_days: int = 90,
        touch_flush_interval: float = 0.0,
        embedder_name: str | None = None,
        allow_embedder_mismatch: bool = False,
        read_only: bool = False,
        unclean_exit: Literal["raise", "report"] = "raise",
        max_memories: int | None = None,
        quota_policy: Literal["reject", "decay", "lru"] | None = None,
        quota_headroom: float = 0.9,
        quota_protect_types: Collection[str] = ("procedural",),
        quota_decay: Mapping[str, float] | None = None,
        feedback_log_queries: bool = False,
        corecall: bool = False,
        gap_threshold: float | None = None,
        gap_on_miss: float | None = None,
        implicit_feedback: bool = False,
        answer_threshold: float | None = None,
        privacy: Literal["off", "tag", "redact"] = "off",
        pii_kinds: Iterable[str] | None = None,
        encryption_key: str | None = None,
        code_root: str | Path | None = None,
        scope: "Scope | Mapping[str, Any] | None" = None,
    ) -> None:
        self.sync = MemoryStore(
            scope=scope,
            path=path,
            collection=collection,
            embedding_model=embedding_model,
            embedding_function=embedding_function,
            reranker=reranker,
            conflict_policy=conflict_policy,
            conflict_threshold=conflict_threshold,
            contradiction_fn=contradiction_fn,
            hybrid_weights=hybrid_weights,
            importance_fn=importance_fn,
            entity_fn=entity_fn,
            actor=actor,
            journal_enabled=journal_enabled,
            journal_path=journal_path,
            journal_rotate_mb=journal_rotate_mb,
            journal_keep_days=journal_keep_days,
            touch_flush_interval=touch_flush_interval,
            embedder_name=embedder_name,
            allow_embedder_mismatch=allow_embedder_mismatch,
            read_only=read_only,
            unclean_exit=unclean_exit,
            max_memories=max_memories,
            quota_policy=quota_policy,
            quota_headroom=quota_headroom,
            quota_protect_types=quota_protect_types,
            quota_decay=quota_decay,
            feedback_log_queries=feedback_log_queries,
            corecall=corecall,
            gap_threshold=gap_threshold,
            gap_on_miss=gap_on_miss,
            implicit_feedback=implicit_feedback,
            answer_threshold=answer_threshold,
            privacy=privacy,
            pii_kinds=pii_kinds,
            encryption_key=encryption_key,
            code_root=code_root,
        )
        # Single thread: ChromaDB (SQLite) is not thread-safe under writes.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="houkai")

    async def aclose(self) -> None:
        """Flush pending work and release resources."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self.sync.flush_touches)
        await loop.run_in_executor(self._executor, self.sync.client.close)
        self._executor.shutdown(wait=True)

    def close(self) -> None:
        """Synchronous close — use in non-async teardown.

        Drain the executor BEFORE closing the client: any queued job would
        otherwise run against a closed ChromaDB connection. (aclose() gets
        the same ordering for free — its close runs FIFO in the executor.)"""
        self._executor.shutdown(wait=True)
        self.sync.flush_touches()  # deferred access bumps are not lost on close
        self.sync.client.close()

    async def __aenter__(self) -> "AsyncMemoryStore":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def run(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        """Run any synchronous callable in the store's executor and await it.

        Use this to call sync-only methods not yet wrapped below::

            await store.run(store.sync.export, "/tmp/out.ahkai")
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: fn(*args, **kwargs),
        )

    async def remember(
        self,
        text: str,
        type: MemoryType = "semantic",
        tags: Iterable[str] = (),
        importance: float | None = None,
        source: str | None = None,
        *,
        polarity: int = 0,
        expires_at: float | None = None,
        ttl_seconds: float | None = None,
        on_conflict: Literal["ignore", "warn", "supersede", "raise"] | None = None,
        contradiction_fn: ConflictFn | None = None,
        pinned: bool = False,
        trust: TrustLevel = "trusted",
        idempotent: bool = False,
        valid_from: float | None = None,
        valid_until: float | None = None,
        entities: Iterable[str] | None = None,
        anchors: Iterable[str | Mapping[str, Any]] | None = None,
    ) -> Memory:
        return await self.run(
            self.sync.remember,
            text,
            type,
            tags,
            importance,
            source,
            polarity=polarity,
            expires_at=expires_at,
            ttl_seconds=ttl_seconds,
            pinned=pinned,
            trust=trust,
            idempotent=idempotent,
            valid_from=valid_from,
            valid_until=valid_until, entities=entities, anchors=anchors,
            on_conflict=on_conflict,
            contradiction_fn=contradiction_fn,
        )

    async def remember_many(
        self,
        items: "Iterable[str | RememberItem | Mapping[str, Any]]",
        *,
        batch_size: int = 256,
        on_conflict: Literal["ignore", "warn", "supersede"] | None = None,
        contradiction_fn: ConflictFn | None = None,
        idempotent: bool = False,
    ) -> list[Memory]:
        return await self.run(
            self.sync.remember_many,
            items,
            batch_size=batch_size,
            on_conflict=on_conflict,
            contradiction_fn=contradiction_fn,
            idempotent=idempotent,
        )

    async def forget(self, memory_id: str) -> bool:
        return await self.run(self.sync.forget, memory_id)

    async def forget_many(self, memory_ids: Iterable[str]) -> int:
        return await self.run(self.sync.forget_many, memory_ids)

    async def edit(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        type: MemoryType | None = None,
        tags: Iterable[str] | None = None,
        importance: float | None = None,
        polarity: int | None = None,
        expires_at: float | None = None,
        source: str | None = MemoryStore._UNSET,
        pinned: bool | None = None,
        trust: TrustLevel | None = None,
        valid_from: float | None = None,
        valid_until: float | None = None,
        entities: Iterable[str] | None = None,
        anchors: Iterable[str | Mapping[str, Any]] | None = None,
    ) -> Memory:
        """Update fields of an existing memory in place — see MemoryStore.edit."""
        return await self.run(
            self.sync.edit, memory_id,
            text=text, type=type, tags=tags, importance=importance,
            polarity=polarity, expires_at=expires_at, source=source,
            pinned=pinned, trust=trust,
            valid_from=valid_from, valid_until=valid_until, entities=entities, anchors=anchors,
        )

    async def nuke(self) -> int:
        """Delete every memory in the current collection. Returns the count deleted."""
        return await self.run(self.sync.nuke)

    async def recall(
        self,
        query: str,
        k: int = 5,
        type: MemoryType | None = None,
        tag: str | None = None,
        min_importance: float | None = None,
        *,
        source: str | None = None,
        since: float | None = None,
        until: float | None = None,
        mode: Literal["semantic", "hybrid"] | None = None,
        weights: HybridWeights | None = None,
        fusion: Literal["weighted", "rrf"] = "weighted",
        diversity: float | None = None,
        dedup_threshold: float | None = None,
        min_cosine: float | None = None,
        overfetch: int = 4,
        expand: ExpandSpec | None = None,
        include_superseded: bool = False,
        include_expired: bool = False,
        reranker: Reranker | None = None,
        touch: bool = True,
        explain: bool = False,
        min_trust: TrustLevel | None = None,
        lexical_index: Literal["pool", "corpus"] = "pool",
        as_of: float | None = None,
        sanitize_query: bool = False,
        entity: str | None = None,
        context: int = 0,
        exclude_tags: Iterable[str] = (),
        min_confidence: float | None = None,
        preset: str | None = None,
        project: str | None = None,
    ) -> list[tuple[Memory, float]] | list[tuple[Memory, float, dict[str, Any]]]:
        return await self.run(
            self.sync.recall,
            query,
            k,
            type,
            tag,
            min_importance,
            source=source,
            since=since,
            until=until,
            mode=mode,
            weights=weights,
            fusion=fusion,
            diversity=diversity,
            dedup_threshold=dedup_threshold,
            min_cosine=min_cosine,
            overfetch=overfetch,
            expand=expand,
            include_superseded=include_superseded,
            include_expired=include_expired,
            reranker=reranker,
            touch=touch,
            min_trust=min_trust,
            lexical_index=lexical_index,
            as_of=as_of,
            sanitize_query=sanitize_query,
            entity=entity,
            context=context,
            exclude_tags=exclude_tags,
            min_confidence=min_confidence,
            preset=preset,
            project=project,
            explain=explain,
        )

    async def answer_confidence(
        self, query: str, results: Iterable[Memory | Sequence[Any]], *,
        sanitize_query: bool = False,
    ) -> AnswerConfidence:
        return await self.run(self.sync.answer_confidence, query, results,
                              sanitize_query=sanitize_query)

    async def recall_pack(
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
        min_trust: TrustLevel | None = None,
        lexical_index: Literal["pool", "corpus"] = "pool",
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
        return await self.run(
            self.sync.recall_pack,
            query,
            token_budget=token_budget,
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
            max_items=max_items,
            touch=touch,
            token_counter=token_counter,
            header=header,
            compress=compress,
            compress_threshold=compress_threshold,
            compress_min_group=compress_min_group,
            min_trust=min_trust,
            lexical_index=lexical_index,
            include_pinned=include_pinned,
            as_of=as_of,
            sanitize_query=sanitize_query,
            fence=fence,
            entity=entity,
            context=context,
            exclude_tags=exclude_tags,
            surface_conflicts=surface_conflicts,
            min_confidence=min_confidence,
            preset=preset,
            project=project,
        )

    async def auto_context_pack(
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
        return await self.run(
            self.sync.auto_context_pack,
            task,
            token_budget=token_budget,
            max_phrases=max_phrases,
            mode=mode,
            min_cosine=min_cosine,
            header=header,
            token_counter=token_counter,
            touch=touch,
            compress=compress,
            compress_threshold=compress_threshold,
            compress_min_group=compress_min_group,
            lexical_index=lexical_index,
            min_trust=min_trust,
            sanitize_query=sanitize_query,
            fence=fence,
            weights=weights,
            project=project,
        )

    async def feedback(self, memory_ids: Iterable[str], signal: FeedbackSignal, *,
                       weight: float = 1.0, query: str | None = None,
                       via: str | None = None) -> list[Memory]:
        """Record whether recalled memories helped — see MemoryStore.feedback."""
        return await self.run(self.sync.feedback, memory_ids, signal, weight=weight, query=query,
                              via=via)

    async def note_recall(self, query: str, memory_ids: Iterable[str], *, pack: bool = False,
                          narrowed: bool = False) -> None:
        await self.run(self.sync.note_recall, query, memory_ids, pack=pack, narrowed=narrowed)

    async def note_write(self, memory_ids: Iterable[str]) -> int:
        return await self.run(self.sync.note_write, memory_ids)

    async def note_use(self, memory_ids: Iterable[str], how: str = "opened") -> int:
        return await self.run(self.sync.note_use, memory_ids, how)

    async def implicit_status(self) -> dict[str, Any]:
        return await self.run(self.sync.implicit_status)

    async def gap_open(self, question: str, *, tags: Iterable[str] = (),
                       importance: float | None = None) -> tuple[Memory, bool]:
        return await self.run(self.sync.gap_open, question, tags=tags, importance=importance)

    async def gap_list(self, status: Literal["open", "resolved", "all"] = "open", *,
                       limit: int = 50) -> list[Memory]:
        return await self.run(self.sync.gap_list, status, limit=limit)

    async def gap_resolve(self, gap_id: str, answer_id: str) -> Memory:
        return await self.run(self.sync.gap_resolve, gap_id, answer_id)

    async def gap_matches(self, text: str, *,
                          threshold: float | None = None) -> list[tuple[Memory, float]]:
        return await self.run(self.sync.gap_matches, text, threshold=threshold)

    async def gap_status(self) -> dict[str, Any]:
        return await self.run(self.sync.gap_status)

    async def gap_replay(self, *, threshold: float | None = None,
                         since: float | None = None) -> dict[str, Any]:
        return await self.run(self.sync.gap_replay, threshold=threshold, since=since)

    async def feedback_status(self) -> dict[str, Any]:
        return await self.run(self.sync.feedback_status)

    async def get(self, memory_id: str) -> Memory | None:
        return await self.run(self.sync.get, memory_id)

    async def get_many(self, memory_ids: Iterable[str]) -> dict[str, Memory]:
        return await self.run(self.sync.get_many, memory_ids)

    async def find_by_content_hash(self, text: str) -> Memory | None:
        return await self.run(self.sync.find_by_content_hash, text)

    async def list_recent(
        self,
        limit: int = 20,
        *,
        include_superseded: bool = False,
        include_expired: bool = False,
        before: float | None = None,
    ) -> list[Memory]:
        """Newest-first memories — see MemoryStore.list_recent.

        ``before`` is the keyset cursor that makes paging a large store viable.
        """
        return await self.run(
            self.sync.list_recent,
            limit,
            include_superseded=include_superseded,
            include_expired=include_expired,
            before=before,
        )

    async def purge_expired(
        self, *, now: float | None = None, dry_run: bool = False
    ) -> list[Memory]:
        return await self.run(self.sync.purge_expired, now=now, dry_run=dry_run)

    async def metrics(self) -> dict[str, Any]:
        return await self.run(self.sync.metrics)

    async def history(
        self, memory_id: str, *, include_archives: bool = True
    ) -> list[JournalEntry]:
        return await self.run(
            self.sync.history, memory_id, include_archives=include_archives)

    async def state_at(
        self, timestamp: float, *, include_archives: bool = True
    ) -> list[Memory]:
        return await self.run(
            self.sync.state_at, timestamp, include_archives=include_archives)

    async def get_at(
        self, memory_id: str, timestamp: float, *, include_archives: bool = True
    ) -> Memory | None:
        return await self.run(
            self.sync.get_at, memory_id, timestamp,
            include_archives=include_archives)

    async def count(self) -> int:
        return await self.run(self.sync.count)

    async def touch(self, memories: Iterable[Memory]) -> None:
        return await self.run(self.sync.touch, list(memories))

    async def flush_touches(self) -> int:
        return await self.run(self.sync.flush_touches)

    async def probe_embedding(
        self, text: str = "ai-houkai health probe"
    ) -> dict[str, Any]:
        return await self.run(self.sync.probe_embedding, text)

    async def enter_read_only(self) -> None:
        """Refuse every change from here on — see MemoryStore.enter_read_only."""
        await self.run(self.sync.enter_read_only)

    async def embedder_status(self) -> dict[str, Any]:
        return await self.run(self.sync.embedder_status)

    async def readiness(self, *, cache_ttl: float = 0.0, deadline: float | None = None,
                        failure_ttl: float = 0.0) -> dict[str, Any]:
        return await self.run(self.sync.readiness, cache_ttl=cache_ttl,
                              deadline=deadline, failure_ttl=failure_ttl)

    async def link(self, src_id: str, dst_id: str, rel: str = "related") -> None:
        await self.run(self.sync.link, src_id, dst_id, rel)

    async def unlink(self, src_id: str, dst_id: str, rel: str | None = None) -> int:
        return await self.run(self.sync.unlink, src_id, dst_id, rel)

    async def neighbors(
        self,
        memory_id: str,
        *,
        rel: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
        depth: int = 1,
    ) -> list[tuple[Memory, str]]:
        return await self.run(
            self.sync.neighbors,
            memory_id,
            rel=rel,
            direction=direction,
            depth=depth,
        )

    async def subgraph(
        self,
        memory_ids: Iterable[str],
        *,
        depth: int = 1,
        direction: Literal["out", "in", "both"] = "out",
    ) -> Graph:
        return await self.run(self.sync.subgraph, memory_ids, depth=depth,
                              direction=direction)

    async def links_reindex(self, *, check: bool = False) -> LinkIndexReport:
        """Index incoming links — see MemoryStore.links_reindex."""
        return await self.run(self.sync.links_reindex, check=check)

    async def links_status(self) -> dict[str, Any]:
        return await self.run(self.sync.links_status)

    async def find_conflicts(
        self,
        memory_id: str | None = None,
        *,
        threshold: float | None = None,
        limit: int | None = None,
    ) -> list[Conflict]:
        return await self.run(
            self.sync.find_conflicts,
            memory_id,
            threshold=threshold,
            limit=limit,
        )

    async def supersede(self, old_id: str, new_id: str) -> None:
        await self.run(self.sync.supersede, old_id, new_id)

    async def restore(self, memory_id: str) -> bool:
        return await self.run(self.sync.restore, memory_id)

    async def export(
        self,
        path: str,
        *,
        include_vectors: bool = True,
        include_superseded: bool = False,
        types: Iterable[MemoryType] | None = None,
        tags: Iterable[str] | None = None,
        since: float | None = None,
        encrypt: bool | None = None,
    ) -> ExportSummary:
        return await self.run(
            self.sync.export,
            path,
            include_vectors=include_vectors,
            include_superseded=include_superseded,
            types=types,
            tags=tags,
            since=since,
            encrypt=encrypt,
        )

    async def backup(
        self,
        dest: str | Path,
        *,
        collections: Iterable[str] | None = None,
        include_superseded: bool = True,
        lock_timeout: float = 30.0,
        lock: bool = True,
        tar: bool = False,
        label: str = "",
        auto: bool = False,
    ) -> BackupSummary:
        """Write the whole store to an archive — see MemoryStore.backup."""
        return await self.run(
            self.sync.backup, dest, collections=collections,
            include_superseded=include_superseded, lock_timeout=lock_timeout, lock=lock,
            tar=tar, label=label, auto=auto)

    async def vector_index_ok(self) -> bool:
        return await self.run(self.sync.vector_index_ok)

    async def unindexed(self) -> list[str]:
        return await self.run(self.sync.unindexed)

    async def repair_vectors(self) -> int:
        return await self.run(self.sync.repair_vectors)

    async def rebuild_vectors(
        self,
        *,
        batch_size: int = 256,
        backup_path: str | None = None,
    ) -> RebuildSummary:
        return await self.run(
            self.sync.rebuild_vectors,
            batch_size=batch_size,
            backup_path=backup_path,
        )

    async def import_(
        self,
        path: str,
        *,
        on_conflict: Literal["skip", "overwrite", "rename", "error"] = "skip",
        regenerate_vectors: bool = False,
        dry_run: bool = False,
        evict: bool = False,
        key: str | None = None,
    ) -> ImportSummary:
        return await self.run(
            self.sync.import_,
            path,
            on_conflict=on_conflict,
            regenerate_vectors=regenerate_vectors,
            dry_run=dry_run,
            evict=evict,
            key=key,
        )

    async def eviction_plan(self, until: int | None = None, *,
                            keep: Collection[str] = ()) -> list[Eviction]:
        return await self.run(self.sync.eviction_plan, until, keep=keep)

    async def evict(self, until: int | None = None) -> list[Eviction]:
        return await self.run(self.sync.evict, until)

    async def quota_status(self) -> dict[str, Any] | None:
        return await self.run(self.sync.quota_status)

    async def changes(self, since: int = 0, *, limit: int = 500,
                      include: ChangeInclude = "ids") -> ChangePage:
        """What happened after a journal number — see MemoryStore.changes."""
        return await self.run(self.sync.changes, since, limit=limit, include=include)

    async def undo(self, entry: JournalEntry) -> bool:
        return await self.run(self.sync.undo, entry)

    async def merge(self, target_id: str, other_id: str, *,
                    separator: str = "\n\n") -> Memory:
        """Fold one memory into another — see MemoryStore.merge."""
        return await self.run(self.sync.merge, target_id, other_id,
                              separator=separator)

    async def versions(self, memory_id: str, *,
                       include_archives: bool = True) -> list[Version]:
        return await self.run(self.sync.versions, memory_id,
                              include_archives=include_archives)

    async def list_tags(self, *, include_superseded: bool = False
                        ) -> list[tuple[str, int]]:
        return await self.run(self.sync.list_tags,
                              include_superseded=include_superseded)

    async def rename_tag(self, old: str, new: str) -> TagRename:
        return await self.run(self.sync.rename_tag, old, new)

    async def merge_tags(self, sources: Iterable[str], into: str) -> TagRename:
        return await self.run(self.sync.merge_tags, sources, into)

    async def delete_tag(self, tag: str) -> TagRename:
        return await self.run(self.sync.delete_tag, tag)

    async def find_path(self, from_id: str, to_id: str, *,
                        max_depth: int = 6) -> list[Memory]:
        return await self.run(self.sync.find_path, from_id, to_id,
                              max_depth=max_depth)

    async def trash(self, memory_id: str) -> bool:
        """Soft-delete into the trash — see MemoryStore.trash."""
        return await self.run(self.sync.trash, memory_id)

    async def trash_many(self, memory_ids: Iterable[str]) -> list[str]:
        """Soft-delete several at once — see MemoryStore.trash_many."""
        return await self.run(self.sync.trash_many, memory_ids)

    async def trash_list(self) -> list[TrashEntry]:
        return await self.run(self.sync.trash_list)

    async def trash_restore(self, memory_id: str) -> Memory | None:
        return await self.run(self.sync.trash_restore, memory_id)

    async def trash_purge(self, memory_id: str | None = None) -> int:
        return await self.run(self.sync.trash_purge, memory_id)

    async def trash_purge_expired(self, ttl_days: float, *,
                                  now: float | None = None) -> int:
        return await self.run(self.sync.trash_purge_expired, ttl_days, now=now)

    async def ingest(
        self, text: str, *, source: str,
        type: str = "episodic",
        tags: Iterable[str] = (),
        importance: float | Literal["auto"] | None = None,
        trust: str = "trusted",
        chunker: Literal["markdown", "exchange"] = "markdown",
        max_chars: int | None = None,
        min_chars: int = 30,
        classify: bool = False,
        on_stale: StalePolicy = "trash",
        restore_missing: bool = False,
        batch_size: int = 256,
        dry_run: bool = False,
        max_chunks: int | None = None,
        card: bool = False,
        card_topics_fn: TopicsFn | None = None,
    ) -> IngestResult:
        """File or refresh a source — see MemoryStore.ingest."""
        return await self.run(
            self.sync.ingest, text, source=source, type=type, tags=tags,
            importance=importance, trust=trust, chunker=chunker, max_chars=max_chars,
            min_chars=min_chars, classify=classify, on_stale=on_stale,
            restore_missing=restore_missing, batch_size=batch_size, dry_run=dry_run,
            max_chunks=max_chunks, card=card, card_topics_fn=card_topics_fn)

    async def ingest_transcript(
        self, transcript: NormalizedTranscript, *,
        tags: Iterable[str] = (),
        classify: bool = False,
        on_stale: StalePolicy = "trash",
        restore_missing: bool = False,
        batch_size: int = 256,
        dry_run: bool = False,
        max_chunks: int | None = None,
        card: bool = False,
        card_topics_fn: TopicsFn | None = None,
    ) -> IngestResult:
        return await self.run(
            self.sync.ingest_transcript, transcript, tags=tags, classify=classify,
            on_stale=on_stale, restore_missing=restore_missing, batch_size=batch_size,
            dry_run=dry_run, max_chunks=max_chunks, card=card,
            card_topics_fn=card_topics_fn)

    async def source_status(self, source: str) -> SourceStatus | None:
        return await self.run(self.sync.source_status, source)

    async def list_sources(self, *, prefix: str | None = None) -> list[SourceStatus]:
        return await self.run(self.sync.list_sources, prefix=prefix)

    async def forget_source(self, source: str, *, dry_run: bool = True,
                            hard: bool = False) -> int:
        return await self.run(self.sync.forget_source, source, dry_run=dry_run, hard=hard)

    async def fact_assert(
        self, subject: str, predicate: str, obj: str, *,
        valid_from: float | None = None,
        single_valued: bool | None = None,
        importance: float | None = None,
        trust: TrustLevel = "trusted",
        source: str | None = None,
    ) -> FactResult:
        return await self.run(
            self.sync.fact_assert, subject, predicate, obj, valid_from=valid_from,
            single_valued=single_valued, importance=importance, trust=trust, source=source)

    async def fact_retract(self, subject: str, predicate: str, obj: str | None = None, *,
                           ended: float | None = None) -> int:
        return await self.run(self.sync.fact_retract, subject, predicate, obj, ended=ended)

    async def fact_query(self, subject: str | None = None, predicate: str | None = None, *,
                         as_of: float | None = None, include_history: bool = False,
                         min_trust: str | None = None) -> FactQuery:
        return await self.run(self.sync.fact_query, subject, predicate, as_of=as_of,
                              include_history=include_history, min_trust=min_trust)

    async def fact_timeline(self, subject: str, *,
                            limit: int = TIMELINE_LIMIT) -> list[Memory]:
        return await self.run(self.sync.fact_timeline, subject, limit=limit)

    async def plan_fact_normalize(self, model: LLM | None = None) -> dict[str, Any]:
        return await self.run(self.sync.plan_fact_normalize, model)

    async def apply_fact_normalize(self, plan: Mapping[str, Any], *,
                                   force: bool = False) -> dict[str, int]:
        return await self.run(self.sync.apply_fact_normalize, plan, force=force)

    async def diary_write(
        self, agent: str, entry: str, *,
        topic: str | None = None,
        project: str | None = None,
        importance: float | None = None,
        trust: TrustLevel = "trusted",
        idempotency_key: str | None = None,
    ) -> tuple[Memory, bool]:
        return await self.run(
            self.sync.diary_write, agent, entry, topic=topic, project=project,
            importance=importance, trust=trust, idempotency_key=idempotency_key)

    async def diary_read(self, agent: str, *, last_n: int = 10,
                         project: str | None = None,
                         since: float | None = None) -> list[Memory]:
        return await self.run(self.sync.diary_read, agent, last_n=last_n,
                              project=project, since=since)

    async def checkpoint(
        self, items: Iterable[str | RememberItem | Mapping[str, Any]], *,
        diary: Mapping[str, Any] | None = None,
        dedup_threshold: float = 0.90,
    ) -> CheckpointResult:
        return await self.run(self.sync.checkpoint, items, diary=diary,
                              dedup_threshold=dedup_threshold)

    async def wakeup_pack(self, *, token_budget: int = 400,
                          min_trust: TrustLevel = "reported",
                          project: str | None = None) -> PackResult:
        return await self.run(self.sync.wakeup_pack, token_budget=token_budget,
                              min_trust=min_trust, project=project)

    async def entity_registry(self) -> EntityRegistry:
        return await self.run(self.sync.entity_registry)

    async def backfill_entities(self, *, apply: bool = False) -> dict[str, Any]:
        return await self.run(self.sync.backfill_entities, apply=apply)

    async def plan_autolinks(self, *, max_links: int = MAX_LINKS,
                             max_per_memory: int = MAX_PER_MEMORY) -> dict[str, Any]:
        return await self.run(self.sync.plan_autolinks, max_links=max_links,
                              max_per_memory=max_per_memory)

    async def apply_autolinks(self, plan: Mapping[str, Any], *,
                              force: bool = False) -> dict[str, Any]:
        return await self.run(self.sync.apply_autolinks, plan, force=force)

    async def prune_autolinks(self, *, apply: bool = False,
                              corecall: bool = False) -> dict[str, Any]:
        return await self.run(self.sync.prune_autolinks, apply=apply, corecall=corecall)

    async def distill_turns(self, turns: Iterable[Any], model: LLM, *, apply: bool = False,
                            judge: bool = False, type: str = "semantic",
                            tags: Iterable[str] = (), importance: float | None = None,
                            source: str | None = None, trust: str = "reported",
                            max_facts: int = MAX_FACTS) -> dict[str, Any]:
        return await self.run(self.sync.distill_turns, turns, model, apply=apply, judge=judge,
                              type=type, tags=tags, importance=importance, source=source,
                              trust=trust, max_facts=max_facts)

    async def apply_distill(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        return await self.run(self.sync.apply_distill, plan)

    async def pii_scan(self, *, limit: int = 50,
                       kinds: Iterable[str] | None = None) -> dict[str, Any]:
        return await self.run(self.sync.pii_scan, limit=limit, kinds=kinds)

    async def erase_scope(self, scope: "Scope | Mapping[str, Any]", *, apply: bool = False,
                          verify: bool = True) -> dict[str, Any]:
        """Erase one scope everywhere — see MemoryStore.erase_scope."""
        return await self.run(self.sync.erase_scope, scope, apply=apply, verify=verify)

    async def verify_code(self, memory_ids: Iterable[str] | None = None, *,
                          root: str | Path | None = None) -> CodeReport:
        return await self.run(self.sync.verify_code, memory_ids, root=root)

    async def code_status(self, mem: Memory) -> str | None:
        return await self.run(self.sync.code_status, mem)

    async def anchor_info(self, mem: Memory) -> dict[str, Any]:
        return await self.run(self.sync.anchor_info, mem)

    async def reanchor(self, memory_ids: Iterable[str] | None = None, *,
                       root: str | Path | None = None) -> CodeReport:
        return await self.run(self.sync.reanchor, memory_ids, root=root)

    async def sync_with(self, folder: str | Path, *, dry_run: bool = False,
                        allow_deletes: bool = False, rejoin: bool = False) -> SyncReport:
        """One round of sync through *folder* — see MemoryStore.sync_with."""
        return await self.run(self.sync.sync_with, folder, dry_run=dry_run,
                              allow_deletes=allow_deletes, rejoin=rejoin)

    async def sync_status(self, folder: str | Path) -> dict[str, Any]:
        return await self.run(self.sync.sync_status, folder)

    async def compact_journal(self, *, keep_days: float = 30.0,
                              before: float | None = None) -> CompactSummary:
        return await self.run(self.sync.compact_journal, keep_days=keep_days, before=before)

    async def encrypt_journal(self, *, decrypt: bool = False) -> int:
        return await self.run(self.sync.encrypt_journal, decrypt=decrypt)

    async def corecall_stats(self) -> dict[str, Any]:
        return await self.run(self.sync.corecall_stats)

    async def plan_corecall_links(self, *, min_count: int = MIN_COUNT,
                                  max_links: int = MAX_LINKS,
                                  max_per_memory: int = MAX_PER_MEMORY) -> dict[str, Any]:
        return await self.run(self.sync.plan_corecall_links, min_count=min_count,
                              max_links=max_links, max_per_memory=max_per_memory)

    async def apply_corecall_links(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        return await self.run(self.sync.apply_corecall_links, plan)
