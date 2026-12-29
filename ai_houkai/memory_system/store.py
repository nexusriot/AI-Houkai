"""Vector-backed memory store for an AI agent.

Uses ChromaDB as the persistence + similarity layer. Each memory is a
small document with structured metadata so the agent can filter as
well as semantically search.

New in this version:
  • Memory linking — typed directed edges between memories
  • Conflict / contradiction detection — detect duplicates and contradictions
  • Hybrid retrieval — cosine + BM25 + recency + importance scoring
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import threading
import time
import uuid
import warnings
from collections import Counter, deque
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from itertools import islice, repeat
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterable, Iterator, Literal

import chromadb
from chromadb.config import Settings
from chromadb.errors import InternalError

from ai_houkai import inflight
from ai_houkai.embed import (
    OllamaEmbedder, OpenAICompatibleEmbedder, as_chroma_embedding_function, build_embedder,
    local_embedder,
)

from .autolinks import AutolinkMixin
from .corecall import CorecallMixin
from .gaps import GapsMixin
from .confidence import ConfidenceMixin
from .implicit import ImplicitMixin
from .distill import DistillMixin
from .erasure import ErasureMixin
from .cards import CardsMixin
from .context import ContextMixin
from .curation import CurationMixin
from .diary import DiaryMixin
from .entities import EntityRegistry, check_entities, extract_entities
from .embedder_guard import EmbedderGuardMixin
from .facts import FactsMixin
from .feedback import FeedbackMixin
from .freshness import FreshnessMixin
from .gateway import GatewayMixin, whole
from .identity import EmbedderRecord
from .backup import BackupMixin
from .journal import JournalEntry
from .scope import ScopeMixin
from .link_index import LinkIndexMixin
from .links import LinksMixin
from .packing import PackMixin
from .privacy import PrivacyMixin
from .quota import QuotaMixin
from .sources import SourcesMixin, delete_ledger
from .timeline import TimelineMixin
from .trust import TRUST_LEVELS, TrustLevel
from .validate import encodable, finite, unit, validate_choice as _validate_choice
from .wakeup import WakeupMixin

# The definitions behind this module live in the files below. They are imported
# here under their old names because this is where everyone looks for them.
from .conflicts import ConflictsMixin, _CONFLICT_BATCH, _CONFLICT_POOL  # noqa: F401
from .models import (  # noqa: F401
    CARD_EXPANSION, CONFLICT_POLICIES, CompressedGroup, Conflict, ConflictError, ConflictFn,
    DIRECTIONS, EXPORT_FORMAT, EXPORT_VERSION, ExpandSpec, ExportSummary, FUSIONS,
    GRAPH_WEIGHTS, Graph, HybridWeights, IMPORT_POLICIES, ImportConflictError, ImportSummary,
    LEXICAL_INDEXES,
    LINK_RELS, Link, MEMORY_TYPES, Memory, MemoryType, PackResult, PackedMemory, RECALL_MODES,
    ReadOnlyError, RebuildSummary, RememberItem, Reranker, SCOPE_FIELDS, Scope, ScopeError,
    VectorIndexError, _BULK, _READ_ONLY_MESSAGE, _REMEMBER_ITEM_FIELDS, _ReadOnlyCollection,
    _coerce_remember_item, _is_standing, _is_valid_at, _validate_tags, _validate_validity, content_hash,
)
from .portable import (  # noqa: F401
    IMPORT_MAX_LINE_CHARS, PortableMixin, _IMPORT_FLOAT_FIELDS, _import_row_problem, _is_outage,
    _usable_vector,
)
from .recall import (  # noqa: F401
    RecallMixin, _LEXICAL_MAX_TOKENS, _QUERY_EMB_MAX, _QUERY_RESULT_KEYS, _cached_query_embedding,
    _cached_query_embeddings,
)
from .textmath import (  # noqa: F401
    _BM25_B, _BM25_K1, _CJK_RE, _NEG, _PREFILTER_BLOCK, _PREFILTER_SLACK, _STOP_WORDS,
    _bm25_score_pool, _build_where, _cluster_by_jaccard, _compress_group, _cosine_sim,
    _cosine_with_norms, _count_neg, _estimate_tokens, _jaccard_sim, _negation_diff, _norm, _np,
    _similar_pair_candidates, _tokenize, extract_key_phrases, fanout_queries,
)

_log = logging.getLogger(__name__)


# Backwards-compatible alias: the local sentence-transformers loader moved to
# ai_houkai.embed when the embedder became pluggable.
_get_embed_fn = local_embedder


class MemoryStore(GatewayMixin, ScopeMixin, QuotaMixin, LinkIndexMixin, RecallMixin, PackMixin, LinksMixin, ConflictsMixin,
                  PortableMixin, BackupMixin, TimelineMixin, EmbedderGuardMixin, CurationMixin, SourcesMixin, DiaryMixin,
                  WakeupMixin, AutolinkMixin, CorecallMixin, DistillMixin, PrivacyMixin, ErasureMixin, ContextMixin, CardsMixin, FactsMixin,
                  FeedbackMixin, ConfidenceMixin, GapsMixin, ImplicitMixin, FreshnessMixin):
    """Long-term memory backed by ChromaDB with linking, conflict detection,
    and hybrid retrieval.

    This class opens the collection and holds the write path; search, links,
    export and the rest come from the mixins, one module each. A mixin reaches
    the store through ``self`` and no two define the same name.
    """

    _coerce_item = staticmethod(_coerce_remember_item)

    @staticmethod
    def _memory_from_dict(d: dict[str, Any]) -> "Memory":
        """Rebuild a Memory from its to_dict() form (used by trash_restore)."""
        return Memory.from_dict(d)

    def __init__(
        self,
        path: str = "./.chroma",
        collection: str = "ai_houkai",
        embedding_model: str = "all-MiniLM-L6-v2",
        *,
        embedding_function: "Callable[[list[str]], list[list[float]]] | None" = None,
        conflict_policy: Literal["ignore", "warn", "supersede", "raise"] = "ignore",
        conflict_threshold: float = 0.80,
        contradiction_fn: ConflictFn | None = None,
        hybrid_weights: HybridWeights | None = None,
        reranker: "Reranker | None" = None,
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
        gap_threshold: float | None = None, gap_on_miss: float | None = None,
        implicit_feedback: bool = False, answer_threshold: float | None = None,
        scope: "Scope | Mapping[str, Any] | None" = None,
        privacy: Literal["off", "tag", "redact"] = "off",
        pii_kinds: Iterable[str] | None = None,
        encryption_key: str | None = None,
    ) -> None:
        # Whose memories this store sees and writes; see scoped(). Set before
        # the collection is, which is read through it.
        self._scope = Scope.of(scope)
        self._quota_setup(max_memories, quota_policy, quota_headroom, quota_protect_types,
                          quota_decay)
        _validate_choice(conflict_policy, CONFLICT_POLICIES, "conflict_policy")
        _validate_choice(unclean_exit, ("raise", "report"), "unclean_exit")
        if not (isinstance(touch_flush_interval, (int, float))
                and math.isfinite(touch_flush_interval) and touch_flush_interval >= 0):
            raise ValueError("touch_flush_interval must be a finite number >= 0")
        self.path = path
        self.collection_name = collection
        self.embedding_model = embedding_model
        self.client = chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False))
        # Embedder resolution, most explicit first:
        #   1. an injected callable  2. AI_HOUKAI_EMBEDDER=provider:model
        #   3. the local sentence-transformers default
        # The env var lets an operator move an existing deployment onto a
        # hosted embedder without touching call sites; the injected callable
        # is what tests and embedding services use.
        injected = embedding_function is not None
        if embedding_function is None:
            embedding_function = build_embedder(os.environ.get("AI_HOUKAI_EMBEDDER", ""))
        # Whether the vectors come from the local default model, whose name
        # is `embedding_model`; any other backend is identified by its own
        # label (see _embedding_identity).
        self._uses_local_default = embedding_function is None
        # Whether that identity is a model name (stable across runs) or just
        # the name of whatever callable was injected. Only the former can be
        # compared with a recorded one; see _ensure_embedder_identity.
        self._embedder_label = embedder_name or None
        self._identity_named = bool(
            embedder_name or embedding_function is None or not injected
            or isinstance(embedding_function,
                          (OpenAICompatibleEmbedder, OllamaEmbedder)))
        self._allow_embedder_mismatch = bool(allow_embedder_mismatch) or (
            os.environ.get("AI_HOUKAI_ALLOW_EMBEDDER_MISMATCH", "") == "1")
        self._identity_checked = False
        self._identity_record: EmbedderRecord | None = None
        embed_fn = embedding_function or local_embedder(embedding_model)
        # Kept so diagnostics (readiness / doctor) can actively probe the
        # embedding backend rather than waiting for the first lazy embed —
        # the *unwrapped* callable, so probes see plain lists.
        self._embed_fn = embed_fn
        # Chroma's collection API needs more than a bare callable (embed_query
        # on the query path, name()/is_legacy in the config), so adapt anything
        # that does not already satisfy it. Kept: the query-embedding cache
        # embeds through the very function the collection would use.
        self._chroma_ef = as_chroma_embedding_function(embed_fn)
        self._mend_engine()
        self.collection = self.client.get_or_create_collection(
            name=collection,
            embedding_function=self._chroma_ef,
            metadata={"hnsw:space": "cosine"},
        )

        self._conflict_policy    = conflict_policy
        # A number of rows this store was seen to have more than: list_recent.
        # Only a hint, so rows deleted since do no harm.
        self._rows_exceed = 0
        self._conflict_threshold = conflict_threshold
        self._contradiction_fn   = contradiction_fn
        self._hybrid_weights     = hybrid_weights
        self._reranker           = reranker
        self._importance_fn      = importance_fn
        self._entity_fn          = entity_fn
        self._init_feedback(feedback_log_queries)
        self._init_corecall(corecall)
        self._init_gaps(gap_threshold, gap_on_miss)
        self._init_implicit(implicit_feedback)
        self._init_confidence(answer_threshold)
        self._init_privacy(privacy, pii_kinds)
        self._registry: tuple[int, EntityRegistry] | None = None

        # Process-local runtime metrics (not persisted; reset on restart).
        self._metric_started = time.time()
        self._metric_calls: dict[str, int] = {
            "remember": 0, "recall": 0, "forget": 0, "edit": 0, "supersede": 0,
            "link": 0, "unlink": 0, "restore": 0, "purge_expired": 0,
            "export": 0, "import": 0,
        }
        self._metric_recall_latency = {"count": 0, "total_s": 0.0, "max_s": 0.0}
        # The same per stage of a recall (query, score, rerank, …), for the
        # stages a recall went through.
        self._metric_stage_latency: dict[str, dict[str, float]] = {}
        # Bounded ring of recent recall latencies (seconds) for percentiles.
        self._metric_latency_samples: deque[float] = deque(maxlen=1024)
        # (timestamp, result) of the last ready readiness() probe — see the
        # cache_ttl arg on readiness(). Guarded by a lock so concurrent callers
        # (the store is otherwise not thread-safe, but readiness is a natural
        # target for parallel health probes) can't tear the read-modify-write.
        self._readiness_cache: tuple[float, dict[str, Any]] | None = None
        self._readiness_lock = threading.Lock()
        # (thread, result box, start) of the embedder probe a readiness()
        # deadline is waiting on; at most one runs at a time.
        self._probe_inflight: tuple[threading.Thread, dict[str, Any], float] | None = None

        # Deferred access tracking (touch_flush_interval > 0). A recall's
        # access bump is a vector-store write, and every write pays a durable
        # disk sync (~50 ms on ext4, whatever its size) — 20x the read it rides
        # on. Bumps are kept here as ABSOLUTE (last_accessed, access_count) per
        # id, applied to every memory this store reads ([_record]), and written
        # in one call by [flush_touches]: on the next touch after the interval,
        # or whenever the owner flushes (a timer, shutdown, export). Absolute
        # values make a flush idempotent and safe to land after any other
        # write; an id deleted since is skipped by the vector store.
        self._touch_flush_interval = float(touch_flush_interval)
        self._pending_touch: dict[str, tuple[float, int]] = {}
        self._touch_lock = threading.Lock()
        self._last_touch_flush = time.monotonic()

        self._actor           = actor
        self._journal_enabled = journal_enabled
        self.journal = self._open_journal(journal_path, journal_rotate_mb,
                                          journal_keep_days, encryption_key, read_only)
        if journal_enabled:
            self._watch_index()
        # Set by any write that touches a pinned memory; a server clears it
        # after refreshing the wake-up snapshot.
        self.pinned_changed = False
        self.read_only = False
        # The link index (link_index.py): its record as last read, its totals
        # as last counted, and whether an empty start was looked for.
        self._links_record_seen: tuple[tuple[int, int, int], bool] | None = None
        self._links_counted: tuple[Any, dict[str, Any]] | None = None
        self._links_start_checked = False
        self._links_distrusted = False
        # "unclean" when a process died while writing this store; known only to
        # the first store opened since.
        self.last_exit = "clean"
        if read_only:
            self.enter_read_only()
        else:
            self._check_last_exit(raising=unclean_exit == "raise")
        self._links_check_on_open()

    def _check_last_exit(self, *, raising: bool) -> None:
        """Look for a write that never finished, and what it did to the index.

        With *raising*, a damaged index is reported now rather than by the
        first recall. The marker is cleared either way, so the store can be
        opened again to rebuild it.
        """
        markers = inflight.abandoned(self.path, self.collection_name)
        if not markers:
            return
        self.last_exit = "unclean"
        lost = self._vector_index_lost()
        for marker in markers:
            marker.unlink(missing_ok=True)
        if lost and raising:
            raise VectorIndexError(
                f"a process died while writing collection {self.collection_name!r} and its "
                f"vector index is damaged; run `houkai rebuild-vectors` to rebuild it from "
                f"the stored text")

    def _writing(self) -> ContextManager[None]:
        """Marks a write that would leave the index in doubt if it were cut off."""
        if self.read_only:
            return nullcontext()
        return inflight.writing(self.path, self.collection_name)

    def enter_read_only(self) -> None:
        """Refuse every change to the collection from here on.

        Recalls stop recording access, no sidecar is written, and anything
        that would modify the collection raises :class:`ReadOnlyError`. There
        is no way back: reopen the store to write again.
        """
        self.read_only = True
        self._pending_touch.clear()
        if not isinstance(self._collection, _ReadOnlyCollection):
            self._collection = _ReadOnlyCollection(self._collection)

    def _refuse_if_read_only(self) -> None:
        """For work that writes a sidecar before it touches the collection."""
        if self.read_only:
            raise ReadOnlyError(_READ_ONLY_MESSAGE)

    @contextmanager
    def as_actor(self, name: str) -> Iterator[None]:
        """Temporarily attribute journal entries to *name* (e.g. 'reflection')."""
        previous = self._actor
        self._actor = name
        try:
            yield
        finally:
            self._actor = previous

    def _journal(
        self,
        op: str,
        mid: str,
        *,
        before: dict[str, Any] | None = None,
        after:  dict[str, Any] | None = None,
        meta:   dict[str, Any] | None = None,
    ) -> None:
        if any(row and row.get("pinned") for row in (before, after)):
            self.pinned_changed = True
        if not self._journal_enabled:
            return
        self.journal.append(JournalEntry(
            ts=time.time(), op=op, actor=self._actor, id=mid,
            before=before, after=after, meta=self._scope_meta(meta),
        ))

    def _journal_many(
        self, entries: "Iterable[tuple[str, str, Mapping[str, Any]]]",
    ) -> None:
        """:meth:`_journal` for ``(op, id, {before, after, meta})`` of several
        rows, written together."""
        entries = iter(entries)
        ts = 0.0
        while part := list(islice(entries, _BULK)):
            lines = []
            for op, mid, detail in part:
                if any(row and row.get("pinned")
                       for row in (detail.get("before"), detail.get("after"))):
                    self.pinned_changed = True
                # An undo names the entry it reverses by its time.
                ts = max(time.time(), math.nextafter(ts, math.inf))
                lines.append(JournalEntry(
                    ts=ts, op=op, actor=self._actor, id=mid, before=detail.get("before"),
                    after=detail.get("after"), meta=self._scope_meta(detail.get("meta"))))
            if self._journal_enabled:
                self.journal.append_many(lines)

    def _build_memory(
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
        pinned: bool = False,
        trust: TrustLevel = "trusted",
        valid_from: float | None = None,
        valid_until: float | None = None,
        entities: Iterable[str] | None = None,
    ) -> Memory:
        """Validate inputs and construct a :class:`Memory` — no store write, no
        journal, no conflict scan.

        Shared by :meth:`remember` and :meth:`remember_many` so both agree on
        validation, TTL resolution and importance auto-scoring.
        """
        if not isinstance(text, str) or not text.strip():
            # edit() already refuses empty text; a blank memory is unfindable
            # noise that still costs an embedding and a slot in every scan.
            raise ValueError("text must be a non-empty string")
        encodable(text, "text")
        encodable(source or "", "source")
        _validate_choice(type, MEMORY_TYPES, "type")
        _validate_choice(trust, TRUST_LEVELS, "trust")
        if polarity not in (-1, 0, 1):
            raise ValueError(f"polarity must be -1, 0, or +1 — got {polarity!r}")
        # Expiry: absolute epoch (expires_at) or relative (ttl_seconds from now).
        # 0.0 / None means "never expires". They are mutually exclusive.
        if expires_at is not None and ttl_seconds is not None:
            raise ValueError("pass at most one of expires_at, ttl_seconds")
        if ttl_seconds is not None:
            if finite(ttl_seconds, "ttl_seconds") <= 0:
                raise ValueError("ttl_seconds must be > 0")
            expires_at = time.time() + ttl_seconds
        if expires_at is not None and finite(expires_at, "expires_at") < 0:
            raise ValueError("expires_at must be >= 0")
        valid_from, valid_until = _validate_validity(valid_from, valid_until)
        tags = list(tags)
        _validate_tags(tags)
        # importance=None → auto-score when an importance_fn is configured,
        # else keep the historical 0.5 default.
        if importance is None:
            if self._importance_fn is not None:
                importance = self._importance_fn(text, type, list(tags))
            else:
                importance = 0.5
        clean, tags = self._private(text.strip(), tags)
        return Memory(
            id=str(uuid.uuid4()),
            text=clean,
            type=type,
            tags=list(tags),
            importance=unit(importance),
            source=source,
            polarity=polarity,
            expires_at=expires_at or 0.0,
            pinned=pinned,
            trust=trust,
            valid_from=valid_from,
            valid_until=valid_until,
            # Always recorded, not only when this write asked for idempotency.
            # Gating it on the flag made dedup work solely between writes that
            # BOTH opted in: an ordinary remember() followed by an
            # idempotent=True re-assertion of the same fact created a duplicate,
            # because the first row carried no hash to match against. The cost
            # is 32 bytes of metadata per memory.
            content_hash=content_hash(clean),
            entities=(self._entities_of(clean) if entities is None
                      else check_entities(entities)),
            **self._scope.as_dict(),
        )

    def entity_registry(self) -> EntityRegistry:
        """The user's entity registry, re-read when its file changes."""
        path = EntityRegistry.path_for(self.path, self.collection_name)
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            return EntityRegistry()
        if self._registry is None or self._registry[0] != stamp:
            self._registry = (stamp, EntityRegistry.load(path))
        return self._registry[1]

    def _entities_of(self, text: str, *, query: bool = False) -> list[str]:
        """Names in *text*; for a stored text only when extraction is on."""
        fn = self._entity_fn or (extract_entities if query else None)
        if fn is None:
            return []
        if fn is extract_entities:
            return extract_entities(text, registry=self.entity_registry())
        return check_entities(fn(text))

    def backfill_entities(self, *, apply: bool = False) -> dict[str, Any]:
        """Record entities on memories that have none, without re-embedding.

        Returns how many would change and the most frequent names; nothing is
        written unless *apply*.
        """
        registry = self.entity_registry()
        fn = self._entity_fn if self._entity_fn not in (None, extract_entities) else None
        found, changes = {}, []
        for mem in self._get_all_memories():
            if not mem.entities:
                names = (check_entities(fn(mem.text)) if fn
                         else extract_entities(mem.text, registry=registry))
                if names:
                    found[mem.id] = names
                    changes.append((mem.to_dict(), mem))
                    mem.entities = check_entities(names)
        if apply:
            with self.as_actor("entities"):
                self._save_edits(changes)
            self._metric_calls["edit"] += len(changes)
        top = Counter(n for names in found.values() for n in names)
        return {"memories": len(found), "applied": apply,
                "top": sorted(top.items(), key=lambda p: (-p[1], p[0]))[:20]}

    def remember(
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
    ) -> Memory:
        """Store a new memory.

        ``pinned`` marks a standing instruction: always offered to the packer,
        never pruned by decay. ``trust`` records how much the memory's *origin*
        is trusted (see :data:`TrustLevel`).

        ``idempotent=True`` makes a repeated assertion a no-op: the normalised
        text is hashed, and if an existing memory carries the same hash its
        access count is bumped and it is returned unchanged. Agents re-assert
        the same fact every session, and the alternative — a vector conflict
        scan per write — costs an embedding query and still creates a row.

        ``valid_from``/``valid_until`` record when the memory was true *in the
        world* (half-open, 0 = unbounded). That is separate from the journal,
        which records when we *learned* it: use these to say "the office moved
        in March", then ask :meth:`recall` with ``as_of`` to get the answer that
        held at a chosen moment.

        ``entities`` lists the names the memory is about. Omitted, they are
        found by the store's ``entity_fn``, if it has one.
        """
        if on_conflict is not None:
            _validate_choice(on_conflict, CONFLICT_POLICIES, "on_conflict")
        if idempotent:
            existing = self._find_by_content_hash(content_hash(self._as_stored(text.strip())))
            if existing is not None:
                self._touch(existing)
                return existing
        mem = self._build_memory(
            text, type, tags, importance, source,
            polarity=polarity, expires_at=expires_at, ttl_seconds=ttl_seconds,
            pinned=pinned, trust=trust,
            valid_from=valid_from, valid_until=valid_until, entities=entities,
        )
        policy = on_conflict if on_conflict is not None else self._conflict_policy
        cfn = contradiction_fn or self._contradiction_fn

        # "raise" REJECTS the write, so it is decided BEFORE anything is stored.
        # Scanning after the add and rolling back with forget() used to leave a
        # remember+forget pair in the journal for a memory that was never
        # stored: a misleading audit trail, remember/forget metrics counting a
        # write that did not happen, and — the real damage — undo() of that
        # forget re-creating exactly the memory the store had just refused.
        # The scan matches on TEXT, so it does not need the row to be present;
        # only the count floor shifts (see _check_conflicts' `stored`).
        vectors = None if policy == "ignore" else self._document_vectors([mem.text])
        if policy == "raise":
            conflicts = self._check_conflicts(
                mem, self._conflict_threshold, cfn, stored=False, vector=vectors[0])
            if conflicts:
                raise ConflictError(conflicts)

        self._add_built([mem], vectors)

        # warn/supersede resolve AFTER the write: supersede has to point the
        # older memories at an id that exists, and warn names the stored row.
        if policy in ("warn", "supersede"):
            conflicts = self._check_conflicts(mem, self._conflict_threshold, cfn,
                                              vector=vectors[0])
            if conflicts:
                if policy == "warn":
                    warnings.warn(
                        f"remember(): {len(conflicts)} conflict(s) detected "
                        f"for memory {mem.id!r}: "
                        + ", ".join(f"{c.kind}({c.b.id!r})" for c in conflicts),
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    self._supersede_many([c.b.id for c in conflicts], mem.id)

        return mem

    @whole
    def _add_built(self, mems: Sequence[Memory],
                   vectors: list[list[float]] | None = None) -> None:
        """Write and journal new rows; *vectors* when already embedded."""
        self._rows_add(mems, embeddings=vectors)
        self._metric_calls["remember"] += len(mems)
        self._journal_many(("remember", m.id, {"after": m.to_dict()}) for m in mems)
        self._gaps_answered(mems, vectors)

    def remember_many(
        self,
        items: "Iterable[str | RememberItem | Mapping[str, Any]]",
        *,
        batch_size: int = 256,
        on_conflict: Literal["ignore", "warn", "supersede"] | None = None,
        contradiction_fn: ConflictFn | None = None,
        idempotent: bool = False,
    ) -> list[Memory]:
        """Store many memories with batched embedding.

        Each *item* is a ``str`` (text only), a :class:`RememberItem`, or a
        mapping of remember()-style fields. Embedding is batched: every
        ``batch_size`` items are written in ONE ``collection.add``, so N
        documents cost ``ceil(N / batch_size)`` encode passes instead of N. One
        journal ``remember`` entry is written per id (so :meth:`undo` stays
        per-memory); the stored memories are returned in input order.

        Validation is all-or-nothing — a bad item raises before anything is
        written.

        Conflict handling runs *after* the write, per item, in input order:

        * ``ignore`` — no scan (fastest; the natural choice for bulk loads).
        * ``warn`` — scan every item, emit one aggregated warning.
        * ``supersede`` — earlier items win: a later near-duplicate is
          superseded by the earlier one, and an item already superseded within
          this call is skipped, so no intra-batch supersede cycles form.
        * ``raise`` is rejected — partial-batch rollback is ill-defined for a
          bulk insert; use :meth:`remember` per item if you need it.

        ``idempotent=True`` collapses re-assertions by normalised-text content
        hash, both against rows already in the store and *within* this call, so
        a batch replayed every session does not accumulate near-duplicates.
        This is where dedupe matters most — the conflict scan is per item, so a
        re-asserted batch is the expensive case. The returned list still has one
        entry per input, with duplicates mapping to the same memory, so callers
        can zip it against their input.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        policy = on_conflict if on_conflict is not None else self._conflict_policy
        _validate_choice(policy, CONFLICT_POLICIES, "on_conflict")
        if policy == "raise":
            raise ValueError(
                "on_conflict='raise' is not supported by remember_many() — "
                "bulk rollback is ill-defined; use remember() per item")

        # Build + validate every item first, so a bad item aborts before any
        # write (all-or-nothing on validation).
        built = [self._build_memory(**_coerce_remember_item(it)) for it in items]
        if not built:
            return []

        if not idempotent:
            mems = built
            fresh = built
        else:
            # Resolve each input to either an existing memory or a new one,
            # keeping one entry per input so the result zips with the caller's
            # list. `first_seen` handles intra-call duplicates, which a
            # store-only lookup would miss (nothing is written yet).
            mems = []
            fresh = []
            first_seen: dict[str, Memory] = {}
            touch: list[Memory] = []
            stored = self._find_by_content_hashes([content_hash(m.text) for m in built])
            for m in built:
                digest = content_hash(m.text)
                if digest in first_seen:
                    mems.append(first_seen[digest])
                    continue
                existing = stored.get(digest)
                if existing is not None:
                    first_seen[digest] = existing
                    mems.append(existing)
                    touch.append(existing)
                    continue
                first_seen[digest] = m
                mems.append(m)
                fresh.append(m)
            if touch:
                self._touch_many(touch)
            if not fresh:
                return mems

        vectors: dict[str, list[float]] = {}
        with self._write_lock(), self._writing(), self._room_for(len(fresh)):
            for start in range(0, len(fresh), batch_size):
                chunk = fresh[start:start + batch_size]
                given = None
                if policy != "ignore":
                    given = self._document_vectors([m.text for m in chunk])
                    vectors.update((m.id, v) for m, v in zip(chunk, given))
                self._add_built(chunk, given)

        if policy != "ignore":
            cfn = contradiction_fn or self._contradiction_fn
            flagged: list[tuple[Memory, list[Conflict]]] = []
            superseded: set[str] = set()
            # Only newly written rows are scanned: an idempotent hit was already
            # in the store, so re-scanning it would flag it against itself.
            for m, near in self._nearest_rows(fresh, vectors):
                if m.id in superseded:
                    continue
                conflicts = self._conflicts_among(
                    m, near, self._conflict_threshold, cfn, superseded)
                if not conflicts:
                    continue
                if policy == "warn":
                    flagged.append((m, conflicts))
                elif policy == "supersede":
                    self._supersede_many([c.b.id for c in conflicts], m.id)
                    superseded.update(c.b.id for c in conflicts)
            if policy == "warn" and flagged:
                detail = "; ".join(
                    f"{m.id!r}: " + ", ".join(f"{c.kind}({c.b.id!r})" for c in cs)
                    for m, cs in flagged)
                warnings.warn(
                    f"remember_many(): {len(flagged)} item(s) with conflict(s): {detail}",
                    UserWarning,
                    stacklevel=2,
                )

        return mems

    def forget(self, memory_id: str) -> bool:
        return self.forget_many([memory_id]) == 1

    def forget_many(self, memory_ids: Iterable[str]) -> int:
        """Delete several memories; returns how many existed. Each is journaled
        on its own, so each can be undone on its own."""
        return self._forget_rows(list(self.get_many(memory_ids).values()))

    @whole
    def _forget_rows(self, mems: Sequence[Memory]) -> int:
        """:meth:`forget_many` for rows just read."""
        gone: set[str] = set()
        for start in range(0, len(mems), _BULK):
            part = mems[start:start + _BULK]
            self._rows_delete(part)
            entries = []
            for mem in part:
                if mem.superseded_by in gone:
                    # Its superseder went first: undoing this deletion alone
                    # must not bring it back hidden behind a missing row.
                    entries.append(self._released(mem))
                entries.append(("forget", mem.id, {"before": mem.to_dict()}))
                gone.add(mem.id)
            self._metric_calls["forget"] += len(part)
            self._journal_many(entries)
        self._release_superseded(gone)
        return len(mems)

    def _superseded_by_rows(self, superseder_ids: Collection[str]) -> list[Memory]:
        ids, rows = list(superseder_ids), []
        for start in range(0, len(ids), _BULK):
            part = ids[start:start + _BULK]
            res = self.collection.get(
                where={"superseded_by": part[0] if len(part) == 1 else {"$in": part}},
                include=["documents", "metadatas"])
            rows += map(self._record, res["ids"], res["documents"], res["metadatas"])
        return rows

    def _release_superseded(self, deleted_ids: Collection[str]) -> int:
        """Un-supersede every row whose superseder is among *deleted_ids*.

        Superseded rows are excluded from recall, listings and conflict scans
        on the strength of their superseder; with that row deleted they would
        stay hidden forever behind an id that no longer exists. Each release
        is journaled as a ``restore`` so it is auditable and undoable.
        """
        rows = self._superseded_by_rows(deleted_ids)
        was = {m.id: (m.superseded_by, m.superseded_at) for m in rows}
        for mem in rows:
            mem.superseded_by, mem.superseded_at = "", 0.0
        self._write_metadata(rows)
        for mem in rows:
            mem.superseded_by, mem.superseded_at = was[mem.id]
        self._journal_many(map(self._released, rows))
        return len(rows)

    @staticmethod
    def _released(mem: Memory) -> tuple[str, str, dict[str, Any]]:
        """Clear *mem*'s superseded mark; the journal entry saying that its
        superseder went."""
        before, superseder = mem.to_dict(), mem.superseded_by
        mem.superseded_by, mem.superseded_at = "", 0.0
        return "restore", mem.id, {
            "before": before, "after": mem.to_dict(),
            "meta": {"superseder_id": superseder, "reason": "superseder_deleted"}}

    def _write_metadata(self, mems: Sequence[Memory]) -> None:
        self._rows_update(mems)

    @whole
    def _save_edits(self, changes: "Sequence[tuple[dict[str, Any], Memory]]",
                    meta: Mapping[str, Any] | None = None) -> None:
        """Write and journal rows whose metadata changed, given as (before, row)."""
        self._write_metadata([mem for _, mem in changes])
        self._journal_many(("edit", mem.id, {"before": before, "after": mem.to_dict(),
                                             "meta": meta}) for before, mem in changes)

    _UNSET: Any = object()  # sentinel: "leave field unchanged" where None is meaningful

    @whole
    def edit(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        type: MemoryType | None = None,
        tags: Iterable[str] | None = None,
        importance: float | None = None,
        polarity: int | None = None,
        expires_at: float | None = None,
        source: str | None = _UNSET,
        pinned: bool | None = None,
        trust: TrustLevel | None = None,
        valid_from: float | None = None,
        valid_until: float | None = None,
        entities: Iterable[str] | None = None,
    ) -> Memory:
        """Update fields of an existing memory in place, keeping its id.

        Every ``None`` (or omitted) field is left unchanged; ``source`` uses a
        sentinel so ``source=None`` explicitly clears it. Text changes re-embed
        the document. Links, superseded_by, created_at, and access tracking are
        preserved — unlike a forget()+remember() round-trip.

        The change is journaled (op ``edit``, with before/after snapshots) and
        reversible via :meth:`undo`. A call that changes nothing is a no-op:
        no write, no journal entry.

        ``valid_from``/``valid_until`` correct the interval during which the
        memory was true. Closing an interval is how a fact retires without being
        deleted: it drops out of a default recall while staying reachable via
        ``recall(as_of=T)`` for any T inside the old interval. Pass ``0`` to
        reopen an end.

        Raises KeyError if *memory_id* does not exist, ValueError on a bad
        type or polarity. ``importance`` is *clamped* to [0, 1] rather than
        rejected — the same thing :meth:`remember` does with it, so a value
        does not mean one thing on write and another on edit. ``entities``
        replaces the recorded names; otherwise a text change re-extracts them
        when the store has an ``entity_fn``.
        """
        mem = self.get(memory_id)
        if mem is None:
            raise KeyError(f"memory_id {memory_id!r} not found")
        before = mem.to_dict()

        if type is not None:
            _validate_choice(type, MEMORY_TYPES, "type")
            mem.type = type
        if polarity is not None:
            if polarity not in (-1, 0, 1):
                raise ValueError(f"polarity must be -1, 0, or +1 — got {polarity!r}")
            mem.polarity = polarity
        if importance is not None:
            mem.importance = unit(importance)
        if expires_at is not None:
            # 0.0 clears the TTL; a negative value is nonsensical.
            if finite(expires_at, "expires_at") < 0:
                raise ValueError("expires_at must be >= 0")
            mem.expires_at = float(expires_at)
        if pinned is not None:
            mem.pinned = bool(pinned)
        if trust is not None:
            _validate_choice(trust, TRUST_LEVELS, "trust")
            mem.trust = trust
        if valid_from is not None or valid_until is not None:
            # Validated as a pair against the memory's *resulting* interval, so
            # closing one end cannot silently produce until <= from.
            mem.valid_from, mem.valid_until = _validate_validity(
                mem.valid_from if valid_from is None else valid_from,
                mem.valid_until if valid_until is None else valid_until,
            )
        if tags is not None:
            new_tags = list(tags)
            _validate_tags(new_tags)
            mem.tags = new_tags
        if source is not self._UNSET:
            mem.source = encodable(source, "source") if source else source
        text_changed = False
        if text is not None:
            new_text = encodable(text, "text").strip()
            if not new_text:
                raise ValueError("text must be non-empty")
            new_text, mem.tags = self._private(new_text, mem.tags)
            text_changed = new_text != mem.text
            mem.text = new_text
            # Keep the dedup hash in step, or an edited memory would still
            # answer to its original text on the next idempotent write. Also
            # back-fills a row written before the field existed.
            if text_changed:
                mem.content_hash = content_hash(new_text)
                if self._entity_fn is not None:
                    mem.entities = self._entities_of(new_text)
        if entities is not None:
            mem.entities = check_entities(entities)

        after = mem.to_dict()
        if after == before:
            return mem  # nothing to do — keep the journal quiet

        self._rows_update([mem], reembed=text_changed)
        self._metric_calls["edit"] += 1
        self._journal("edit", memory_id, before=before, after=after)
        return mem

    @whole
    def nuke(self) -> int:
        """Delete every memory in the current collection. Returns the count deleted."""
        with self._touch_lock:
            self._pending_touch.clear()
        result = self.collection.get(include=[])
        ids = result["ids"]
        if not self.read_only and not self._scope:
            # The ledger would otherwise report every source as already filed.
            # It is the whole collection's, so a scope leaves it alone.
            delete_ledger(self.path, self.collection_name)
        elif not self.read_only:
            shutil.rmtree(self._ledger_dir(), ignore_errors=True)
        if not ids:
            return 0
        self._rows_clear(ids)
        self._journal("nuke", "*", meta={"count": len(ids)})
        return len(ids)

    def purge_expired(self, *, now: float | None = None,
                      dry_run: bool = False) -> list[Memory]:
        """Hard-delete memories whose TTL has passed. Returns those purged.

        Expired memories are already hidden from recall/list; this reclaims
        their storage. Unlike decay's ``prune`` this ignores ``protect_types``
        — an explicit TTL is a stronger signal than the decay heuristic. Each
        deletion is journaled per-row (``forget``, actor ``purge``), so it is
        auditable and individually undoable. ``dry_run`` reports without
        deleting.
        """
        self._metric_calls["purge_expired"] += 1
        t = now if now is not None else time.time()
        # Pushed into Chroma as a range query rather than loading the whole
        # collection to find the handful of rows that have lapsed. Two operators
        # on one key need an explicit $and — Chroma rejects a merged leaf.
        res = self.collection.get(
            where={"$and": [{"expires_at": {"$gt": 0}},
                            {"expires_at": {"$lte": t}}]},
            include=["documents", "metadatas"],
        )
        expired = [self._record(i, d, m) for i, d, m
                   in zip(res["ids"], res["documents"], res["metadatas"])]
        if not dry_run and expired:
            with self.as_actor("purge"):
                self._forget_rows(expired)
        return expired

    def list_recent(
        self,
        limit: int = 20,
        *,
        include_superseded: bool = False,
        include_expired: bool = False,
        before: float | None = None,
    ) -> list[Memory]:
        """Newest-first memories, most recent ``created_at`` first.

        ``before`` is a keyset cursor: pass the ``created_at`` of the last item
        from the previous page to get the next one. Paging by offset would
        re-scan the prefix each time; a cursor does not, which is what makes
        walking a large store viable.

        """
        if limit < 0:
            # memories[:-1] would return everything *except* the oldest —
            # nearly the whole store for a caller that asked for less than 0.
            raise ValueError("limit must be >= 0")
        # No count() guard: get() on an empty collection is simply empty.
        # A page needs few of the texts, so those are read once it is known.
        page = limit <= _BULK
        now_ts = time.time()

        def wanted(res: Any) -> list[Memory]:
            return [
                m for m in (
                    self._record(i, d, meta) for i, d, meta in
                    zip(res["ids"], res["documents"] or repeat(""), res["metadatas"]))
                if (include_superseded or not m.superseded_by)
                and (include_expired or not (m.expires_at and m.expires_at <= now_ts))
                and (before is None or m.created_at < before)
            ]

        memories = None
        if page and before is None and limit > 0:
            # A small store is answered by this one read; only a bigger one is
            # worth the extra trips of looking for its newest part.
            cap = 4 * limit
            if cap > self._rows_exceed:
                res = self.collection.get(limit=cap + 1, include=["metadatas"])
                if len(res["ids"]) <= cap:
                    memories = wanted(res)
                else:
                    self._rows_exceed = cap
            if memories is None:
                memories = self._newest_page(limit, wanted)
        if memories is None:
            memories = wanted(self.collection.get(
                include=["metadatas"] if page else ["documents", "metadatas"]))
        memories.sort(key=lambda m: m.created_at, reverse=True)
        memories = memories[:limit]
        if page:
            texts = self._texts([m.id for m in memories])
            memories = [m for m in memories if m.id in texts]
            for mem in memories:
                mem.text = texts[mem.id]
        return memories

    def _newest_page(self, limit: int,
                     wanted: Callable[[Any], list[Memory]]) -> list[Memory] | None:
        """Every wanted memory at least as new as the *limit*-th one, found
        without reading the whole store; None when that did not work out.

        The rows inserted last give a date that at least *limit* wanted
        memories reach, so no row older than it can be on the page. They need
        not BE the page: an import inserts old memories last, which only makes
        the date older and the second read longer.
        """
        tail = 2 * limit
        dates = sorted((m.created_at for m in wanted(self.collection.get(
            limit=tail, offset=max(self.collection.count() - tail, 0),
            include=["metadatas"]))), reverse=True)
        if len(dates) < limit:
            return None
        found = wanted(self.collection.get(
            where={"created_at": {"$gte": dates[limit - 1]}}, include=["metadatas"]))
        # Fewer: something was removed between the two reads.
        return found if len(found) >= limit else None

    def _texts(self, ids: Sequence[str]) -> dict[str, str]:
        """The text of each of *ids* that exists."""
        found: dict[str, str] = {}
        for start in range(0, len(ids), _BULK):
            res = self.collection.get(ids=list(ids[start:start + _BULK]),
                                      include=["documents"])
            found.update(zip(res["ids"], res["documents"]))
        return found

    def count(self) -> int:
        return self.collection.count()

    def _record_recall_latency(self, dt: float,
                               stages: Mapping[str, float] | None = None) -> None:
        m = self._metric_recall_latency
        m["count"] += 1
        m["total_s"] += dt
        if dt > m["max_s"]:
            m["max_s"] = dt
        self._metric_latency_samples.append(dt)
        for stage, spent in (stages or {}).items():
            s = self._metric_stage_latency.setdefault(
                stage, {"count": 0, "total_s": 0.0, "max_s": 0.0})
            s["count"] += 1
            s["total_s"] += spent
            s["max_s"] = max(s["max_s"], spent)

    def metrics(self) -> dict[str, Any]:
        """Process-local runtime metrics since this store was created.

        Complements :meth:`stats` (content aggregates) with operational
        counters and recall-latency percentiles. Per-instance and in-memory —
        not persisted, reset on restart, and not shared across processes.
        """
        lat = self._metric_recall_latency
        n = lat["count"]
        samples = sorted(self._metric_latency_samples)

        def _pct(p: float) -> float:
            if not samples:
                return 0.0
            idx = int(round((p / 100.0) * (len(samples) - 1)))
            idx = min(max(idx, 0), len(samples) - 1)
            return round(samples[idx] * 1000.0, 3)

        return {
            "uptime_seconds": round(time.time() - self._metric_started, 3),
            "count": self.count(),
            "calls": dict(self._metric_calls),
            "recall_latency_ms": {
                "count": n,
                "sum": round(lat["total_s"] * 1000.0, 3),
                "avg": round(lat["total_s"] / n * 1000.0, 3) if n else 0.0,
                "max": round(lat["max_s"] * 1000.0, 3),
                "p50": _pct(50), "p95": _pct(95), "p99": _pct(99),
            },
            # Where recalls spent their time. A stage is counted for the
            # recalls that went through it, so the counts differ.
            "recall_stage_ms": {
                stage: {"count": s["count"],
                        "sum": round(s["total_s"] * 1000.0, 3),
                        "avg": round(s["total_s"] / s["count"] * 1000.0, 3),
                        "max": round(s["max_s"] * 1000.0, 3)}
                for stage, s in sorted(self._metric_stage_latency.items())
            },
        }

    def _rehash(self, mem: Memory) -> None:
        """Recompute *mem*'s dedup hash from its current text.

        Lives on the store so curation.py can reach it through ``self``:
        ``content_hash`` is defined in this module, and importing it back from
        the mixin would close an import cycle.
        """
        mem.content_hash = content_hash(mem.text)

    def find_by_content_hash(self, text: str) -> Memory | None:
        """The live memory whose normalised text matches *text*, or None.

        The public form of the lookup ``remember(idempotent=True)`` does
        internally, so a caller can ask "do you already know this?" without
        writing — which is how the HTTP and MCP surfaces report whether a write
        actually created a row.
        """
        clean = text.strip()
        if not clean:
            return None
        return self._find_by_content_hash(content_hash(self._as_stored(clean)))

    def _find_by_content_hash(self, digest: str) -> Memory | None:
        """The live memory carrying *digest*, or None.

        A Chroma metadata equality lookup, not a vector query: exact repeats
        are the common case and must not cost an embedding round-trip.
        Superseded and expired rows are skipped — re-asserting a fact that was
        explicitly replaced should create a new memory, not resurrect the old.
        """
        return self._find_by_content_hashes([digest]).get(digest)

    def _find_by_content_hashes(self, digests: Iterable[str]) -> dict[str, Memory]:
        """:meth:`_find_by_content_hash` for several digests, by digest."""
        wanted = [d for d in dict.fromkeys(digests) if d]
        found: dict[str, Memory] = {}
        now_ts = time.time()
        for start in range(0, len(wanted), _BULK):
            part = wanted[start:start + _BULK]
            res = self.collection.get(
                where={"content_hash": part[0] if len(part) == 1 else {"$in": part}},
                include=["documents", "metadatas"])
            for mid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
                mem = self._record(mid, doc, meta)
                if mem.superseded_by:
                    continue
                if mem.expires_at and mem.expires_at <= now_ts:
                    continue
                if not _is_valid_at(mem, now_ts):
                    # Its valid-time interval has ended (or not begun): matching
                    # it would swallow a re-assertion that recall cannot see.
                    continue
                found.setdefault(mem.content_hash, mem)
        return found

    def get(self, memory_id: str) -> Memory | None:
        """Fetch one memory by exact id, or None if it does not exist.

        A plain read: no access-count bump, no journal entry, and no filtering
        — a superseded or expired memory is still returned. Use
        :meth:`recall` for ranked search and :meth:`get_at` for the state as of
        a past timestamp.
        """
        res = self.collection.get(
            ids=[memory_id],
            include=["documents", "metadatas"],
        )
        if not res["ids"]:
            return None
        return self._record(res["ids"][0], res["documents"][0], res["metadatas"][0])

    def get_many(self, memory_ids: Iterable[str]) -> dict[str, Memory]:
        """:meth:`get` for several ids in one read, as ``{id: memory}`` in the
        order asked for; ids that do not exist are left out."""
        ids = list(dict.fromkeys(memory_ids))
        found: dict[str, Memory] = {}
        for start in range(0, len(ids), _BULK):
            res = self.collection.get(ids=ids[start:start + _BULK],
                                      include=["documents", "metadatas"])
            found.update((i, self._record(i, d, m)) for i, d, m in
                         zip(res["ids"], res["documents"], res["metadatas"]))
        return {i: found[i] for i in ids if i in found}

    # Deprecated private alias for get(), kept one release for out-of-tree
    # callers (the CLI, the HTTP server and ai-houkai-service all used it
    # before it was promoted). Nothing in this repo calls it any more — the
    # suite was migrated to get() — so removing it is now a one-line change
    # whenever downstream has caught up.
    _get_by_id = get

    def _get_all_memories(self) -> list[Memory]:
        res = self.collection.get(include=["documents", "metadatas"])
        return [
            self._record(i, d, m)
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def _record(self, mid: str, text: str, meta: dict[str, Any]) -> Memory:
        """[Memory.from_record] plus any access bump still waiting to be
        flushed, so a deferred touch is invisible to every reader."""
        mem = Memory.from_record(mid, text, meta)
        if self._pending_touch:
            pending = self._pending_touch.get(mid)
            if pending is not None:
                mem.last_accessed, mem.access_count = pending
        return mem

    def touch(self, memories: Iterable[Memory]) -> None:
        """Record an access of *memories* (last_accessed = now, access_count + 1),
        as a recall does for its hits. For callers that recall with
        ``touch=False`` and only then know which hits were really used — e.g. a
        search merged across collections, which keeps the global top-k: bumping
        every collection's own top-k marked memories nobody was shown."""
        self._touch_many(list(memories))

    def flush_touches(self) -> int:
        """Write every deferred access bump in ONE vector-store call. Returns
        how many memories it wrote (0 when nothing was pending). On failure the
        bumps are kept (newer ones win) and the error is raised."""
        with self._touch_lock:
            pending, self._pending_touch = self._pending_touch, {}
            self._last_touch_flush = time.monotonic()
        if not pending:
            return 0
        ids = list(pending)
        try:
            self._rows_patch({i: {"last_accessed": pending[i][0],
                                  "access_count": pending[i][1]} for i in ids},
                             bookkeeping=True)
        except Exception:
            with self._touch_lock:
                for i, v in pending.items():
                    self._pending_touch.setdefault(i, v)
            raise
        return len(ids)

    @property
    def pending_touches(self) -> int:
        """Access bumps recorded but not yet written (see touch_flush_interval)."""
        return len(self._pending_touch)

    def _touch(self, mem: Memory) -> None:
        self._touch_many([mem])

    def _touch_many(self, mems: list[Memory]) -> None:
        """Bump access tracking for several memories in ONE Chroma write.

        A recall hitting ``k`` memories used to issue ``k`` separate updates
        (and, under the HTTP server's single lock, serialise every read behind
        them). Batching collapses that to a single read-modify-write.
        """
        if not mems or getattr(self, "read_only", False):
            return
        now = time.time()
        if self._touch_flush_interval > 0:
            with self._touch_lock:
                for mem in mems:
                    mem.last_accessed = now
                    mem.access_count += 1
                    self._pending_touch[mem.id] = (now, mem.access_count)
                due = time.monotonic() - self._last_touch_flush >= self._touch_flush_interval
            if due:
                try:
                    self.flush_touches()
                except InternalError as exc:
                    _log.warning("access times not written, trying again later: %s", exc)
            return
        for mem in mems:
            mem.last_accessed = now
            mem.access_count += 1
        try:
            self._rows_patch({m.id: {"last_accessed": now, "access_count": m.access_count}
                              for m in mems}, bookkeeping=True)
        except InternalError as exc:
            _log.warning("recall answered, but its use was not recorded: %s", exc)
