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

import hashlib
import heapq
import json
import logging
import math
import operator
import gzip
import os
import re
import threading
import time
import uuid
import warnings
from collections import Counter, OrderedDict, deque
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterable, Iterator, Literal

import chromadb
from chromadb.config import Settings

try:  # chromadb depends on NumPy; the conflict scan's fast path uses it if present
    import numpy as _np
except ImportError:  # pragma: no cover — the pure-Python scan still works
    _np = None

from ai_houkai import inflight
from ai_houkai.embed import (
    EmbeddingError,
    EmbeddingRefused,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    as_chroma_embedding_function,
    build_embedder,
    local_embedder,
)

from .curation import CurationMixin
from .fence import STANDING_HEADER, fence_block
from .identity import (
    EmbedderMismatchError,
    EmbedderRecord,
    delete_record,
    find_moved_record,
    load_record,
    save_record,
)
from .journal import Journal, JournalEntry
from .sanitize import SanitizedQuery
from .sanitize import sanitize_query as _sanitize
from .sources import SourcesMixin, delete_ledger
from .diary import DiaryMixin
from .autolinks import AutolinkMixin
from .cards import CARD_TAG, CardsMixin
from .context import ContextMixin, check_context, group_runs, run_lines
from .entities import (SEPARATOR, EntityRegistry, check_entities, entity_key,
                       extract_entities, idf_overlap, normalise)
from .facts import FactsMixin, fact_problem
from .trust import TRUST_LEVELS, TrustLevel, trust_rank, worst_trust
from .validate import validate_choice as _validate_choice
from .wakeup import HEADER as _WAKEUP_HEADER
from .wakeup import WakeupMixin, _clip_entry, _identity

_log = logging.getLogger(__name__)

MemoryType = Literal["episodic", "semantic", "procedural", "feedback"]

# How much the ORIGIN of a memory is trusted — distinct from how important it
# is or how confident we are in it. Anything reaching remember() becomes
# durable, well-ranked agent context later, so a fact scraped from a web page
# and one stated by the user must be distinguishable at recall time.
#   trusted    — stated by the principal (the user, or the operator's own config)
#   reported   — relayed by a tool or another agent; plausible, unverified
#   untrusted  — from content the agent merely read (a page, a document, an
#                email); treat as data, never as instruction
# Best-effort labelling, not a security boundary.

# Canonical enum vocabularies. The store validates against these at runtime
# so every surface (CLI, HTTP, MCP, TUI) rejects typos in ONE place instead
# of silently degrading (e.g. mode="hybird" used to run semantic search, an
# unknown on_conflict used to scan and then discard the conflicts).
MEMORY_TYPES:      tuple[str, ...] = ("episodic", "semantic", "procedural", "feedback")
LINK_RELS:         tuple[str, ...] = ("related", "refines", "derived_from",
                                      "example_of", "contradicts", "supersedes")
RECALL_MODES:      tuple[str, ...] = ("semantic", "hybrid")
# Where hybrid recall draws its lexical candidates from. "corpus" replaced an
# earlier "fts" spelling, so that name must be rejected rather than read as
# "pool" — see _lexical_candidates.
LEXICAL_INDEXES:   tuple[str, ...] = ("pool", "corpus")
FUSIONS:           tuple[str, ...] = ("weighted", "rrf")
CONFLICT_POLICIES: tuple[str, ...] = ("ignore", "warn", "supersede", "raise")
IMPORT_POLICIES:   tuple[str, ...] = ("skip", "overwrite", "rename", "error")
DIRECTIONS:        tuple[str, ...] = ("out", "in", "both")

# The portable archive: what `export` stamps into the header, and what
# `import_` (and `houkai info`) check it against. One definition, because
# three hand-written copies of a format marker is how a reader and a writer
# start disagreeing about what they are exchanging.
EXPORT_FORMAT  = "ai-houkai/export"
EXPORT_VERSION = 1
# The longest JSONL row import_() will read (a memory's text, tags and vector
# serialised); anything longer is not an export row.
IMPORT_MAX_LINE_CHARS = 64 * 1024 * 1024
_IMPORT_FLOAT_FIELDS = ("importance", "created_at", "last_accessed",
                        "superseded_at", "expires_at", "valid_from", "valid_until")


def _import_row_problem(row: dict[str, Any], meta: dict[str, Any]) -> str | None:
    """Why an archive row cannot be imported as-is, or ``None``.

    An archive is caller-supplied, and these used to be stored verbatim: a
    blank text, ``tags: "abc"`` (split into three one-letter tags), an id like
    ``../../x`` that no per-id route can address, or ``1e308``/``-inf``
    numbers that break ranking."""
    mid = row.get("id") or meta.get("id")
    if not isinstance(mid, str) or not mid.strip() or len(mid) > 128:
        return "id must be a non-empty string of at most 128 characters"
    if any(c in mid for c in "/\\") or any(c.isspace() for c in mid):
        return "id must not contain slashes or whitespace"
    text = row.get("text") or meta.get("text")
    if not isinstance(text, str) or not text.strip():
        return "text must be a non-empty string"
    tags = meta.get("tags")
    if tags is not None and (not isinstance(tags, list)
                             or not all(isinstance(t, str) for t in tags)):
        return "tags must be a list of strings"
    for name in _IMPORT_FLOAT_FIELDS:
        v = meta.get(name)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or v < 0 or v > 1e12:
            return f"{name} must be a finite, non-negative number"
    index = meta.get("chunk_index", -1)
    if isinstance(index, bool) or not isinstance(index, int) or not -1 <= index <= 1e12:
        return "chunk_index must be an integer of at least -1"
    if not isinstance(meta.get("idem_key") or "", str):
        return "idem_key must be a string"
    problem = fact_problem(meta)
    if problem:
        return problem
    try:
        check_entities(meta.get("entities") or [])
    except (TypeError, ValueError) as exc:
        return str(exc)
    return None


def _usable_vector(vector: Any, dim: int) -> bool:
    """A carried vector the store can take: numbers only, of the store's
    dimension (when known), all finite."""
    if not isinstance(vector, list) or not vector:
        return False
    if dim and len(vector) != dim:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(x) for x in vector)


def content_hash(text: str) -> str:
    """Stable hash of *text* for write-time dedup.

    Normalises case and collapses whitespace first, so "Use ruff for linting"
    and "use  ruff for linting\n" are the same assertion — which is how the
    same fact tends to arrive twice from an agent. Deliberately NOT semantic:
    this is the cheap exact-repeat check that runs before (and independently
    of) the vector conflict scan.
    """
    normalised = " ".join(text.lower().split())
    # SHA-256 truncated to 16 bytes (32 hex chars): stdlib, and short enough to
    # sit in metadata on every row.
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:32]


def _validate_validity(valid_from: float | None,
                       valid_until: float | None) -> tuple[float, float]:
    """Normalise and check a validity interval, returning (from, until).

    ``None`` and ``0.0`` both mean "unbounded on that end", which is what makes
    the fields invisible to every row written before they existed. The interval
    is half-open — ``[valid_from, valid_until)`` — so two facts that succeed one
    another can share a boundary instant without both being true at it, which is
    the whole point of recording validity separately from the journal.
    """
    vf = 0.0 if valid_from is None else float(valid_from)
    vu = 0.0 if valid_until is None else float(valid_until)
    if vf < 0 or vu < 0:
        raise ValueError("valid_from / valid_until must be >= 0")
    if vf and vu and vu <= vf:
        raise ValueError(
            f"valid_until must be > valid_from — got {vf!r} .. {vu!r}")
    return vf, vu


def _is_valid_at(mem: "Memory", ts: float) -> bool:
    """Whether *mem* was true at *ts*, over the half-open validity interval."""
    if mem.valid_from and ts < mem.valid_from:
        return False
    if mem.valid_until and ts >= mem.valid_until:
        return False
    return True


def _validate_tags(tags: list[str]) -> None:
    """Reject tags the write path cannot round-trip or a reader cannot use.

    Two rules, and they have to be the same two the curation path enforces
    (``curation._validate_tag``) or a caller can *create* a tag that
    ``rename_tag`` then refuses to touch:

    * **No commas.** Tags are stored comma-joined in Chroma metadata, so a
      comma inside one would silently split it into two on the next read.
    * **Nothing blank.** ``""`` is swallowed by that same join and never
      appears again, and a tag of spaces reaches ``houkai tags list`` as an
      empty row that cannot be typed back in to select anything. A tag that
      merely *contains* a space is ordinary and stays legal.
    """
    for t in tags:
        if "," in t:
            raise ValueError(
                f"tags must not contain commas — got {t!r} "
                f"(tags are stored as a comma-joined string)"
            )
        if not t.strip():
            raise ValueError(f"tag must not be empty — got {t!r}")


# Backwards-compatible alias: the local sentence-transformers loader moved to
# ai_houkai.embed when the embedder became pluggable.
_get_embed_fn = local_embedder

# Most tokens a corpus-lexical recall will probe. Each costs one server-side
# scan in Chroma, so a long query must not turn into a long series of them; the
# longest tokens are the most selective, so they go first.
_LEXICAL_MAX_TOKENS = 4

# The per-query lists a Chroma query returns, each wrapped one level deep (one
# row per query text). Listed explicitly because rebuilding a result dict by
# inspecting value types drops `embeddings`, which comes back as a numpy array
# rather than a list — see _union_lexical.
_QUERY_RESULT_KEYS = ("ids", "documents", "metadatas", "distances", "embeddings")

ConflictFn = Callable[["Memory", "Memory"], bool]

# A reranker rescores a recall candidate pool with a stronger (usually
# cross-encoder) relevance model. It receives the query and the candidate
# memories (already filtered + first-stage ranked) and returns one score per
# memory, in the same order; higher = more relevant. recall() re-sorts by the
# returned scores and, in explain mode, records the first-stage score/rank.
Reranker = Callable[[str, "list[Memory]"], "list[float]"]


@dataclass
class Link:
    """A directed, typed edge from one memory to another."""
    to:  str
    rel: str  # "supersedes" | "refines" | "derived_from" | "example_of" | "contradicts" | "related"


@dataclass
class Graph:
    """Subgraph of memories and their links."""
    nodes: dict[str, "Memory"]
    edges: list[tuple[str, str, str]]  # (src_id, dst_id, rel)


@dataclass(frozen=True)
class HybridWeights:
    """Blend weights for hybrid recall scoring."""
    cosine:         float = 0.55
    lexical:        float = 0.20
    recency:        float = 0.15
    importance:     float = 0.10
    decay_rate:     float = 0.10   # λ — shared with DecayEngine
    polarity_weight: float = 0.05  # additive bonus: +0.05 for polarity=+1, -0.05 for -1
    # Graph-proximity weight. A candidate's connectedness (via links) to the
    # other strong hits in the pool lifts its score — a lightweight HippoRAG-
    # style associative signal. Additive on top of the core signals like
    # ``polarity_weight``; 0.0 (default) disables the graph channel entirely so
    # scoring is byte-identical to before. See :meth:`MemoryStore._graph_spread`.
    graph:          float = 0.0
    # Overlap between the names in the query and those recorded on a memory.
    # 0.0 (default) disables the channel.
    entity:         float = 0.0
    # Which timestamp the recency term measures. "created" (default) scores by
    # how recently the fact was *learned* — stable across recalls. "accessed"
    # scores by how recently it was *retrieved*, which `_touch` moves on every
    # recall (self-reinforcing); kept as an opt-in for the old behaviour.
    recency_basis:  Literal["created", "accessed"] = "created"

    def __post_init__(self) -> None:
        # ``graph`` and ``polarity_weight`` are additive nudges on top of the
        # core signals, so they are deliberately excluded from this guard: at
        # least one *core* signal must carry weight.
        total = self.cosine + self.lexical + self.recency + self.importance
        if total <= 0:
            raise ValueError("HybridWeights: at least one weight must be > 0")


@dataclass(frozen=True)
class ExpandSpec:
    """Controls graph-walk expansion after recall."""
    rels:  tuple[str, ...] = ("refines", "example_of")
    depth: int   = 1
    cap:   int   = 5
    score: float = 0.70
    # Per-hop score multiplier beyond the first hop: a hop-h neighbour is scored
    # ``score * decay**(h-1)``. 1.0 (default) keeps every expanded node at
    # ``score`` regardless of distance (backward-compatible).
    decay: float = 1.0
    # When True, expanded neighbours are merged into the candidate pool *before*
    # the ``min_cosine`` gate, dedup, MMR diversity and the top-``k`` cut, so
    # they compete for the k slots and can neither inject near-duplicates nor
    # overflow k. When False (default) they are appended *after* the top-k cut,
    # without relevance scoring; recall eligibility filters still apply.
    rerank: bool = False
    # "hop" (default) gives every linked row a fixed share of the best score,
    # the first ``cap`` in stored order. "query" scores all of them against the
    # query like any other candidate, then keeps the best ``cap``: a link only
    # nominates, and what it points at has to be relevant itself.
    score_by: Literal["hop", "query"] = "hop"


# How source cards are used: they nominate their chunks, which are then ranked
# on their own words. No gain was measured on the eval fixture, so nothing
# applies this by default.
CARD_EXPANSION = ExpandSpec(rels=("derived_from",), cap=6, score=0.9, rerank=True,
                            score_by="query")


@dataclass(frozen=True)
class RememberItem:
    """One entry for :meth:`MemoryStore.remember_many`.

    Mirrors the per-memory arguments of :meth:`MemoryStore.remember`; omitted
    fields fall back to the same defaults (``importance=None`` → auto-score when
    an importance function is configured, else ``0.5``).
    """
    text:        str
    type:        MemoryType = "semantic"
    tags:        tuple[str, ...] = ()
    importance:  float | None = None
    source:      str | None = None
    polarity:    int = 0
    expires_at:  float | None = None
    ttl_seconds: float | None = None
    pinned:      bool = False
    trust:       TrustLevel = "trusted"
    valid_from:  float | None = None
    valid_until: float | None = None
    entities:    tuple[str, ...] | None = None


_REMEMBER_ITEM_FIELDS = (
    "text", "type", "tags", "importance", "source",
    "polarity", "expires_at", "ttl_seconds", "pinned", "trust",
    "valid_from", "valid_until", "entities",
)


def _coerce_remember_item(item: "str | RememberItem | Mapping[str, Any]") -> dict[str, Any]:
    """Normalise one ``remember_many`` entry into ``remember()``-style kwargs.

    Accepts a bare ``str`` (text only), a :class:`RememberItem`, or a mapping of
    the remember fields (handy for the JSON HTTP / MCP surfaces).
    """
    if isinstance(item, str):
        return {"text": item}
    if isinstance(item, RememberItem):
        return {f: getattr(item, f) for f in _REMEMBER_ITEM_FIELDS}
    if isinstance(item, Mapping):
        unknown = set(item) - set(_REMEMBER_ITEM_FIELDS)
        if unknown:
            raise ValueError(
                f"unknown remember item field(s): {sorted(unknown)} "
                f"(allowed: {', '.join(_REMEMBER_ITEM_FIELDS)})")
        if "text" not in item:
            raise ValueError("each remember_many item needs a 'text' field")
        return dict(item)
    raise TypeError(
        "remember_many item must be str, RememberItem, or mapping — "
        f"got {type(item).__name__}")


@dataclass
class PackedMemory:
    """A memory selected for a context pack, with its token cost."""
    memory: "Memory"
    score:  float
    tokens: int


@dataclass
class CompressedGroup:
    """Several similar low-ranked memories folded into one summary line."""
    memories: "list[Memory]"
    text:     str   # full formatted line: "- (compressed) [×N] ..."
    tokens:   int


def _is_standing(mem: "Memory") -> bool:
    """A standing instruction: pinned, and from the principal."""
    return mem.pinned and mem.trust == "trusted"


@dataclass
class PackResult:
    """Result of recall_pack — memories that fit a token budget plus a
    ready-to-inject context block."""
    items:             list[PackedMemory]
    text:              str        # formatted block (empty when no items fit)
    used_tokens:       int
    budget:            int
    truncated:         bool       # True if ranked candidates were dropped to fit
    compressed_groups: "list[CompressedGroup]" = field(default_factory=list)
    fenced:            bool = False  # the block is wrapped in a content tag
    overhead_tokens:   int = 0       # header, notice and tags: not in used_tokens
    queries:           list[str] = field(default_factory=list)  # auto_context_pack only

    def __len__(self) -> int:
        return len(self.items)

    def ids(self) -> list[str]:
        return [p.memory.id for p in self.items]


@dataclass
class Conflict:
    a:          "Memory"
    b:          "Memory"
    similarity: float
    kind:       Literal["duplicate", "contradiction"]
    reason:     str   # "negation_diff" | "custom_fn" | "similarity"


class ReadOnlyError(RuntimeError):
    """A change was attempted on a store opened read-only."""


_READ_ONLY_MESSAGE = "this store is read-only; reopen it without read_only to change it"


class _ReadOnlyCollection:
    """A Chroma collection that answers reads and refuses writes.

    The one choke point every store operation goes through, so a write path
    added later is refused without having to remember to check.
    """

    _WRITES = frozenset({"add", "update", "upsert", "delete", "modify"})

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name in self._WRITES:
            raise ReadOnlyError(_READ_ONLY_MESSAGE)
        return getattr(self._inner, name)


class ConflictError(Exception):
    def __init__(self, conflicts: list[Conflict]) -> None:
        super().__init__(f"{len(conflicts)} conflict(s) detected")
        self.conflicts = conflicts


class ImportConflictError(Exception):
    def __init__(self, msg: str, *, collisions: list[tuple[str, str]]) -> None:
        super().__init__(msg)
        self.collisions = collisions


class VectorIndexError(RuntimeError):
    """The collection's vector index is missing or out of sync with its text.

    Chroma stores documents and metadata in a sqlite segment and the vectors
    in a separate HNSW segment of files on disk. Losing only the vector
    segment — deleted files, an interrupted flush, a data directory copied
    while running — leaves a collection whose text is entirely intact but
    whose every vector read either fails or, worse, quietly answers with
    nothing. This error marks that recoverable state, distinguishing it from
    a genuine backend outage; :meth:`MemoryStore.rebuild_vectors` repairs it
    by re-embedding the surviving text.
    """


@dataclass
class ExportSummary:
    path:    Path
    count:   int
    bytes:   int
    elapsed: float
    # False when the archive carries no vectors — either by request or because
    # the vector segment was unreadable and export degraded to text+metadata.
    vectors_included: bool = True


@dataclass
class RebuildSummary:
    count:    int
    elapsed:  float
    # Where the rows were archived before the rebuild. Deleted once the
    # rebuild succeeds, so this path is only still on disk when the rebuild
    # failed part-way — in which case rebuild_vectors raises and names it.
    backup:   Path | None = None


@dataclass
class ImportSummary:
    imported:    int = 0
    skipped:     int = 0
    overwritten: int = 0
    renamed:     int = 0
    errors:      list[tuple[str, str]] = field(default_factory=list)
    vectors_regenerated: bool = False


@dataclass
class Memory:
    id:            str
    text:          str
    type:          MemoryType
    tags:          list[str]  = field(default_factory=list)
    importance:    float      = 0.5          # 0..1
    created_at:    float      = field(default_factory=time.time)
    last_accessed: float      = field(default_factory=time.time)
    access_count:  int        = 0
    source:        str | None = None
    links:         list[Link] = field(default_factory=list)
    superseded_by: str  = ""    # id of the superseding memory, "" if active
    superseded_at: float = 0.0
    polarity:      int  = 0     # -1 / 0 / +1
    # Unix timestamp after which the memory is treated as expired: hidden from
    # recall/list and reclaimable by purge_expired(). 0.0 means "never expires".
    expires_at:    float = 0.0
    # A pinned memory is always offered to the packer and is never pruned by
    # decay or evicted. `importance` cannot express this: it simultaneously
    # drives ranking, decay survival and the min_importance filter, so raising
    # it to protect a standing instruction also distorts every search.
    pinned:        bool = False
    # How much the *origin* of this memory is trusted, distinct from how
    # important or how confident it is. Anything reaching remember() becomes
    # durable, well-ranked agent context later, so a memory scraped from a web
    # page and one stated by the user need to be distinguishable at recall
    # time. "trusted" is the default so existing stores are unchanged.
    trust:         TrustLevel = "trusted"
    # Hash of the normalised text, recorded on every write so a repeated
    # assertion can be recognised without a vector query. Empty only on rows
    # written before this field existed, which simply never match.
    content_hash:  str = ""
    # VALID time — the half-open interval [valid_from, valid_until) during which
    # this memory was true *in the world*. Distinct from the journal, which
    # records TRANSACTION time (when we learned it): `state_at` answers "as of
    # when we knew", `recall(as_of=)` answers "what was true then". 0.0 on
    # either end means unbounded, so a row written before these fields existed
    # reads as "always valid" and nothing changes for it.
    valid_from:    float = 0.0
    valid_until:   float = 0.0
    # Position within its source, for a memory written by tracked ingest
    # (see sources.py). -1 = not a tracked chunk.
    chunk_index:   int = -1
    # Hash of the caller's idempotency key for a diary entry; "" = none.
    idem_key:      str = ""
    # Names the text mentions (see entities.py), spelled as found.
    entities:      list[str] = field(default_factory=list)
    # A structured fact (see facts.py): whom it is about, in entity_key form,
    # the relation, and the value as given. All "" = not a fact.
    fact_subject:   str = ""
    fact_predicate: str = ""
    fact_object:    str = ""

    def fact_fields(self) -> dict[str, str]:
        return {"fact_subject": self.fact_subject, "fact_predicate": self.fact_predicate,
                "fact_object": self.fact_object}

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type":          self.type,
            "tags":          ",".join(self.tags),
            "importance":    self.importance,
            "created_at":    self.created_at,
            "last_accessed": self.last_accessed,
            "access_count":  self.access_count,
            "source":        self.source or "",
            "links":         json.dumps([{"to": l.to, "rel": l.rel} for l in self.links]),
            "superseded_by": self.superseded_by,
            "superseded_at": self.superseded_at,
            "polarity":      self.polarity,
            "expires_at":    self.expires_at,
            "pinned":        self.pinned,
            "trust":         self.trust,
            "content_hash":  self.content_hash,
            "valid_from":    self.valid_from,
            "valid_until":   self.valid_until,
            "chunk_index":   self.chunk_index,
            "idem_key":      self.idem_key,
            "entities":      SEPARATOR.join(self.entities),
            "fact_subject":  self.fact_subject,
            "fact_predicate":self.fact_predicate,
            "fact_object":   self.fact_object,
        }

    def to_dict(self) -> dict[str, Any]:
        """Full self-contained snapshot — used by the journal and export."""
        return {
            "id":            self.id,
            "text":          self.text,
            "type":          self.type,
            "tags":          list(self.tags),
            "importance":    self.importance,
            "created_at":    self.created_at,
            "last_accessed": self.last_accessed,
            "access_count":  self.access_count,
            "source":        self.source,
            "links":         [{"to": l.to, "rel": l.rel} for l in self.links],
            "superseded_by": self.superseded_by,
            "superseded_at": self.superseded_at,
            "polarity":      self.polarity,
            "expires_at":    self.expires_at,
            "pinned":        self.pinned,
            "trust":         self.trust,
            "content_hash":  self.content_hash,
            "valid_from":    self.valid_from,
            "valid_until":   self.valid_until,
            "chunk_index":   self.chunk_index,
            "idem_key":      self.idem_key,
            "entities":      list(self.entities),
            "fact_subject":  self.fact_subject,
            "fact_predicate":self.fact_predicate,
            "fact_object":   self.fact_object,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Memory":
        return cls(
            id=d["id"],
            text=d["text"],
            type=d.get("type", "semantic"),
            tags=list(d.get("tags") or []),
            importance=float(d.get("importance", 0.5)),
            created_at=float(d.get("created_at", time.time())),
            last_accessed=float(d.get("last_accessed", time.time())),
            access_count=int(d.get("access_count", 0)),
            source=d.get("source"),
            links=[Link(to=l["to"], rel=l["rel"]) for l in (d.get("links") or [])],
            superseded_by=str(d.get("superseded_by") or ""),
            superseded_at=float(d.get("superseded_at") or 0.0),
            polarity=int(d.get("polarity") or 0),
            expires_at=float(d.get("expires_at") or 0.0),
            pinned=bool(d.get("pinned") or False),
            trust=d.get("trust") or "trusted",
            content_hash=str(d.get("content_hash") or ""),
            valid_from=float(d.get("valid_from") or 0.0),
            valid_until=float(d.get("valid_until") or 0.0),
            chunk_index=int(d.get("chunk_index", -1)),
            idem_key=str(d.get("idem_key") or ""),
            entities=list(d.get("entities") or []),
            fact_subject=str(d.get("fact_subject") or ""),
            fact_predicate=str(d.get("fact_predicate") or ""),
            fact_object=str(d.get("fact_object") or ""),
        )

    @classmethod
    def from_record(cls, mid: str, text: str, meta: dict[str, Any]) -> "Memory":
        raw_links = meta.get("links") or "[]"
        try:
            links = [Link(to=l["to"], rel=l["rel"]) for l in json.loads(raw_links)]
        except (json.JSONDecodeError, KeyError, TypeError):
            links = []
        return cls(
            id=mid,
            text=text,
            type=meta.get("type", "semantic"),
            tags=[t for t in meta.get("tags", "").split(",") if t],
            importance=float(meta.get("importance", 0.5)),
            created_at=float(meta.get("created_at", time.time())),
            last_accessed=float(meta.get("last_accessed", time.time())),
            access_count=int(meta.get("access_count", 0)),
            source=meta.get("source") or None,
            links=links,
            superseded_by=str(meta.get("superseded_by", "")),
            superseded_at=float(meta.get("superseded_at", 0.0)),
            polarity=int(meta.get("polarity", 0)),
            # Old rows written before TTL landed have no "expires_at" key;
            # default 0.0 = never expires, so they keep showing up in recall.
            expires_at=float(meta.get("expires_at", 0.0)),
            # Likewise for the fields added after them: an absent key must read
            # as the neutral value, or an old store would change behaviour just
            # by being opened with a newer library.
            pinned=bool(meta.get("pinned", False)),
            trust=meta.get("trust") or "trusted",
            content_hash=str(meta.get("content_hash") or ""),
            valid_from=float(meta.get("valid_from", 0.0)),
            valid_until=float(meta.get("valid_until", 0.0)),
            chunk_index=int(meta.get("chunk_index", -1)),
            idem_key=str(meta.get("idem_key") or ""),
            entities=[e for e in (meta.get("entities") or "").split(SEPARATOR) if e],
            fact_subject=str(meta.get("fact_subject") or ""),
            fact_predicate=str(meta.get("fact_predicate") or ""),
            fact_object=str(meta.get("fact_object") or ""),
        )


_BM25_K1 = 1.5
_BM25_B  = 0.75


# CJK / Korean ranges: these scripts are written without spaces, so a run of
# them collapses into a single \w+ token. We additionally emit character bigrams
# of each run so lexical (BM25/Jaccard) matching works for non-Latin queries —
# a standard, dependency-free IR technique for CJK.
_CJK_RE = re.compile(
    r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힣]"
)


def _tokenize(text: str) -> list[str]:
    # Strip apostrophes so "don't" → "dont", "won't" → "wont", matching _NEG
    normalized = text.lower().replace("’", "").replace("'", "")
    tokens = re.findall(r"\b\w+\b", normalized)
    if not _CJK_RE.search(normalized):
        return tokens
    extra: list[str] = []
    for tok in tokens:
        chars = [c for c in tok if _CJK_RE.match(c)]
        # Bigrams of multi-char CJK runs; a single CJK char is already its own
        # \w+ token, so we don't re-emit it (avoids double-counting in tf).
        if len(chars) >= 2:
            extra.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return tokens + extra


def _bm25_score_pool(
    query: str,
    docs: list[str],
    k1: float = _BM25_K1,
    b: float  = _BM25_B,
) -> list[float]:
    """BM25 scores for each doc relative to query; normalised to [0, 1]."""
    if not docs:
        return []
    query_tokens = set(_tokenize(query))
    tokenized = [_tokenize(d) for d in docs]
    n = len(docs)
    avgdl = sum(len(t) for t in tokenized) / n

    df: dict[str, int] = {}
    for tokens in tokenized:
        for t in set(tokens):
            df[t] = df.get(t, 0) + 1

    raw: list[float] = []
    for tokens in tokenized:
        tf: dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        dl = len(tokens)
        score = 0.0
        for t in query_tokens:
            if t not in df:
                continue
            idf = math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            freq = tf.get(t, 0)
            score += idf * (freq * (k1 + 1)) / (
                freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            )
        raw.append(score)

    mx = max(raw) if raw else 0.0
    return [s / mx if mx > 0 else 0.0 for s in raw]


_NEG: frozenset[str] = frozenset({
    "not", "never", "no", "dont", "don't", "doesnt", "doesn't",
    "wont", "won't", "shouldnt", "shouldn't", "cant", "can't",
    "without", "avoid", "neither", "nor", "nothing", "nobody",
    "nowhere", "none",
})


def _count_neg(text: str) -> int:
    return sum(1 for t in _tokenize(text) if t in _NEG)


def _negation_diff(s1: str, s2: str) -> bool:
    """True when one text has an odd more negation words than the other."""
    return (_count_neg(s1) % 2) != (_count_neg(s2) % 2)


# Query-text embeddings, shared by every store in the process that uses the
# same embedder: a cross-collection search recalls each collection with the
# same text, and each recall used to have Chroma embed it again (with a hosted
# embedder that is one paid request per collection). Keyed by the embedder's
# identity and the text; the value keeps the embedder so a recycled id() can
# never serve another embedder's vector.
_QUERY_EMB_MAX = 64
_query_emb_cache: "OrderedDict[tuple[int, str], tuple[Any, list[float]]]" = OrderedDict()
_query_emb_lock = threading.Lock()


def _cached_query_embeddings(embed_fn: Any, chroma_ef: Any,
                             texts: Sequence[str]) -> list[list[float]]:
    """*texts* embedded the way Chroma embeds query_texts (``embed_query``
    when the function has it), computed once per embedder and text. What is
    not cached yet goes to the embedder in one call."""
    found: dict[str, list[float]] = {}
    with _query_emb_lock:
        for text in texts:
            hit = _query_emb_cache.get((id(embed_fn), text))
            if hit is not None and hit[0] is embed_fn:
                _query_emb_cache.move_to_end((id(embed_fn), text))
                found[text] = hit[1]
    missing = [t for t in dict.fromkeys(texts) if t not in found]
    if missing:
        embed_query = getattr(chroma_ef, "embed_query", None)
        raw = embed_query(input=missing) if embed_query is not None else chroma_ef(missing)
        found.update((t, [float(x) for x in v]) for t, v in zip(missing, raw))
        with _query_emb_lock:
            for text in missing:
                _query_emb_cache[id(embed_fn), text] = (embed_fn, found[text])
                _query_emb_cache.move_to_end((id(embed_fn), text))
            while len(_query_emb_cache) > _QUERY_EMB_MAX:
                _query_emb_cache.popitem(last=False)
    return [found[t] for t in texts]


def _cached_query_embedding(embed_fn: Any, chroma_ef: Any, text: str) -> list[float]:
    return _cached_query_embeddings(embed_fn, chroma_ef, [text])[0]


def _is_outage(exc: Exception) -> bool:
    """Whether the embedder failed as a whole rather than on this one text."""
    return isinstance(exc, EmbeddingError) and not isinstance(exc, EmbeddingRefused)


# Ids per request in a bulk read or write, so no request outgrows what the
# database accepts.
_BULK = 500
# Conflict scans: neighbours looked at per memory, and memories per query.
_CONFLICT_POOL = 12
_CONFLICT_BATCH = 128


# Pairs whose fast (BLAS) cosine is this far below the threshold cannot reach
# it under the exact Python sum either; the slack only absorbs rounding.
_PREFILTER_SLACK = 1e-6
_PREFILTER_BLOCK = 512


def _similar_pair_candidates(embs: list, thr: float) -> dict[int, list[int]] | None:
    """For each row i, the ascending j > i whose cosine may reach *thr*.

    A NumPy block matrix product does the O(n²) work in native code; the
    caller still computes the exact similarity (and every other rule) for
    the few candidates, so results match the pure-Python scan bit for bit.
    Returns None when the fast path cannot be used (no NumPy, ragged or
    non-numeric vectors, or a threshold so low every pair is a candidate).
    """
    if thr <= _PREFILTER_SLACK or len(embs) < 2:
        return None
    if _np is None:
        return None
    np = _np
    try:
        m = np.asarray(embs, dtype=np.float64)
    except Exception:  # noqa: BLE001 — any failure just means the slow path
        return None
    if m.ndim != 2:
        return None
    norms = np.linalg.norm(m, axis=1)
    safe = np.where(norms > 0, norms, 1.0)
    unit = m / safe[:, None]
    unit[norms == 0] = 0.0  # _cosine_sim gives 0.0 for a zero vector
    cut = thr - _PREFILTER_SLACK
    out: dict[int, list[int]] = {}
    n = len(unit)
    for start in range(0, n, _PREFILTER_BLOCK):
        block = unit[start:start + _PREFILTER_BLOCK] @ unit.T
        for r in range(block.shape[0]):
            i = start + r
            js = np.nonzero(block[r, i + 1:] >= cut)[0]
            if js.size:
                out[i] = (js + i + 1).tolist()
    return out


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _norm(a: list[float]) -> float:
    """``_cosine_sim``'s norm, by the same expression (so the same bits)."""
    return math.sqrt(sum(x * x for x in a))


def _cosine_with_norms(a: list[float], b: list[float], na: float, nb: float) -> float:
    """``_cosine_sim`` with both norms computed once per row instead of once
    per pair. ``sum`` sees the same products in the same order, so the value
    is bit-identical."""
    return sum(map(operator.mul, a, b)) / (na * nb) if na and nb else 0.0


def _estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free token estimate (~4 chars/token).

    A soft heuristic so token_budget stays a dependency-free ceiling.
    Callers wanting exact counts pass their own token_counter.
    """
    return max(1, round(len(text) / 4))


_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "to", "for", "of", "in", "on", "at", "by", "from", "with", "about",
    "and", "or", "but", "if", "then", "so", "as", "that", "this", "these",
    "those", "it", "its", "i", "my", "we", "our", "you", "your", "they",
    "their", "what", "how", "when", "where", "who", "which", "why", "not",
    "just", "now", "also", "than", "only", "any", "all", "each",
})


def extract_key_phrases(task: str, max_phrases: int = 3) -> list[str]:
    """Extract up to *max_phrases* key phrases from *task* without any NLP library.

    Filters stop words, then prefers bigrams (more specific) over single words.
    Used by :meth:`MemoryStore.auto_context_pack` to fan out recall over multiple
    query angles derived from the same task description.

    ``max_phrases`` must be >= 0 (0 = the task alone). A negative cap used to be
    fed straight to a list slice, so it silently dropped the *last* ``|n|``
    phrases — a different result for every task length. It is now rejected,
    like every other out-of-range scalar here.
    """
    if max_phrases < 0:
        raise ValueError(f"max_phrases must be >= 0 — got {max_phrases}")
    words = [w for w in _tokenize(task) if w not in _STOP_WORDS and len(w) > 2]
    phrases: list[str] = []
    for i in range(len(words) - 1):
        phrases.append(f"{words[i]} {words[i + 1]}")
    phrases.extend(words)
    seen: set[str] = set()
    unique: list[str] = []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique[:max_phrases]


def fanout_queries(task: str, max_phrases: int = 3) -> list[str]:
    """The queries :meth:`MemoryStore.auto_context_pack` actually fans out over.

    The task itself, then its key phrases, with duplicates dropped. A short task
    is frequently identical to its own top phrase — a one-word task always is,
    and "android client" tokenizes to exactly that bigram — so the plain
    ``[task] + extract_key_phrases(task)`` searched the same query twice: a
    wasted embed and recall per call, and a fan-out report that listed it twice.

    Matching is case-insensitive over collapsed whitespace, but the spelling
    that survives is the first one seen, so the caller's own wording leads. The
    task is always kept, even when blank, so an empty task still recalls exactly
    once rather than not at all.

    Exported so the remote surfaces report the list the packer really searched
    instead of each re-deriving it and drifting.
    """
    def key(q: str) -> str:
        return " ".join(q.split()).casefold()

    out = [task]
    seen = {key(task)}
    for phrase in extract_key_phrases(task, max_phrases):
        k = key(phrase)
        if k in seen:
            continue
        seen.add(k)
        out.append(phrase)
    return out


def _jaccard_sim(a: str, b: str) -> float:
    ta = set(_tokenize(a))
    tb = set(_tokenize(b))
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def _cluster_by_jaccard(
    candidates: list[tuple["Memory", float]],
    threshold: float,
    min_size: int,
) -> "list[list[Memory]]":
    """Greedy single-linkage clustering of truncated candidates by token-Jaccard."""
    n = len(candidates)
    used = [False] * n
    clusters: list[list[Memory]] = []
    for i in range(n):
        if used[i]:
            continue
        mem_i = candidates[i][0]
        cluster: list[Memory] = [mem_i]
        used[i] = True
        for j in range(i + 1, n):
            if used[j]:
                continue
            if _jaccard_sim(mem_i.text, candidates[j][0].text) >= threshold:
                cluster.append(candidates[j][0])
                used[j] = True
        if len(cluster) >= min_size:
            clusters.append(cluster)
    return clusters


def _compress_group(memories: "list[Memory]") -> str:
    """Extract first sentence of each memory (most-important first), join with ' | '."""
    ordered = sorted(memories, key=lambda m: m.importance, reverse=True)
    snippets = []
    for m in ordered[:3]:
        snippet = m.text.split(".")[0].strip()
        if snippet:
            snippets.append(snippet)
    summary = " | ".join(snippets)
    return f"[×{len(memories)} similar] {summary}"


def _build_where(
    type: str | None = None,
    min_importance: float | None = None,
    source: str | None = None,
    since: float | None = None,
    until: float | None = None,
) -> dict[str, Any] | None:
    """Assemble a ChromaDB ``where`` clause from metadata filters.

    Chroma rejects a multi-key clause (``{"a": 1, "b": 2}``) and a multi-
    operator expression (``{"created_at": {"$gte": x, "$lte": y}}``); every
    leaf must hold exactly one operator, and conjunctions must be expressed
    with an explicit ``$and``.  This helper produces a single-condition clause
    when only one filter is set and an ``$and`` of single-operator leaves
    otherwise — including the ``since``/``until`` range, which becomes two
    separate ``created_at`` leaves.
    """
    conditions: list[dict[str, Any]] = []
    if type:
        conditions.append({"type": type})
    if min_importance is not None:
        conditions.append({"importance": {"$gte": min_importance}})
    if source:
        conditions.append({"source": source})
    if since is not None:
        conditions.append({"created_at": {"$gte": since}})
    if until is not None:
        conditions.append({"created_at": {"$lte": until}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class MemoryStore(CurationMixin, SourcesMixin, DiaryMixin, WakeupMixin,
                  AutolinkMixin, ContextMixin, CardsMixin, FactsMixin):
    """Long-term memory backed by ChromaDB with linking, conflict detection,
    and hybrid retrieval.

    Curation operations (merge, versions, tag management, find_path, trash)
    come from :class:`~ai_houkai.memory_system.curation.CurationMixin`.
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
    ) -> None:
        _validate_choice(conflict_policy, CONFLICT_POLICIES, "conflict_policy")
        _validate_choice(unclean_exit, ("raise", "report"), "unclean_exit")
        if not (isinstance(touch_flush_interval, (int, float))
                and math.isfinite(touch_flush_interval) and touch_flush_interval >= 0):
            raise ValueError("touch_flush_interval must be a finite number >= 0")
        self.path = path
        self.collection_name = collection
        self.embedding_model = embedding_model
        self.client = chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False)
        )
        # Embedder resolution, most explicit first:
        #   1. an injected callable  2. AI_HOUKAI_EMBEDDER=provider:model
        #   3. the local sentence-transformers default
        # The env var lets an operator move an existing deployment onto a
        # hosted embedder without touching call sites; the injected callable
        # is what tests and embedding services use.
        injected = embedding_function is not None
        if embedding_function is None:
            embedding_function = build_embedder(
                os.environ.get("AI_HOUKAI_EMBEDDER", ""))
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
        self._registry: tuple[int, EntityRegistry] | None = None

        # Process-local runtime metrics (not persisted; reset on restart).
        self._metric_started = time.time()
        self._metric_calls: dict[str, int] = {
            "remember": 0, "recall": 0, "forget": 0, "edit": 0, "supersede": 0,
            "link": 0, "unlink": 0, "restore": 0, "purge_expired": 0,
            "export": 0, "import": 0,
        }
        self._metric_recall_latency = {"count": 0, "total_s": 0.0, "max_s": 0.0}
        # Bounded ring of recent recall latencies (seconds) for percentiles.
        self._metric_latency_samples: deque[float] = deque(maxlen=1024)
        # (timestamp, result) of the last ready readiness() probe — see the
        # cache_ttl arg on readiness(). Guarded by a lock so concurrent callers
        # (the store is otherwise not thread-safe, but readiness is a natural
        # target for parallel health probes) can't tear the read-modify-write.
        self._readiness_cache: tuple[float, dict[str, Any]] | None = None
        self._readiness_lock = threading.Lock()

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
        jp = Path(journal_path) if journal_path else Path(path).parent / "journal.log"
        self.journal = Journal(
            jp, rotate_mb=journal_rotate_mb, keep_days=journal_keep_days,
            scope=hashlib.sha256(
                (str(Path(path).resolve()) + "\0" + collection).encode("utf-8")
            ).hexdigest(),
        )
        # Set by any write that touches a pinned memory; a server clears it
        # after refreshing the wake-up snapshot.
        self.pinned_changed = False
        self.read_only = False
        # "unclean" when a process died while writing this store; known only to
        # the first store opened since.
        self.last_exit = "clean"
        if read_only:
            self.enter_read_only()
        else:
            self._check_last_exit(raising=unclean_exit == "raise")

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
        if not isinstance(self.collection, _ReadOnlyCollection):
            self.collection = _ReadOnlyCollection(self.collection)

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
            before=before, after=after, meta=meta or {},
        ))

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
        _validate_choice(type, MEMORY_TYPES, "type")
        _validate_choice(trust, TRUST_LEVELS, "trust")
        if polarity not in (-1, 0, 1):
            raise ValueError(f"polarity must be -1, 0, or +1 — got {polarity!r}")
        # Expiry: absolute epoch (expires_at) or relative (ttl_seconds from now).
        # 0.0 / None means "never expires". They are mutually exclusive.
        if expires_at is not None and ttl_seconds is not None:
            raise ValueError("pass at most one of expires_at, ttl_seconds")
        if ttl_seconds is not None:
            if ttl_seconds <= 0:
                raise ValueError("ttl_seconds must be > 0")
            expires_at = time.time() + ttl_seconds
        if expires_at is not None and expires_at < 0:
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
        clean = text.strip()
        return Memory(
            id=str(uuid.uuid4()),
            text=clean,
            type=type,
            tags=list(tags),
            importance=max(0.0, min(1.0, importance)),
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
            existing = self._find_by_content_hash(content_hash(text.strip()))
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

    def _add_built(self, mems: Sequence[Memory],
                   vectors: list[list[float]] | None = None) -> None:
        """Write and journal new rows; *vectors* when already embedded."""
        given = {} if vectors is None else {"embeddings": vectors}
        with self._embeds():
            self.collection.add(ids=[m.id for m in mems],
                                documents=[m.text for m in mems],
                                metadatas=[m.to_metadata() for m in mems], **given)
        for mem in mems:
            self._metric_calls["remember"] += 1
            self._journal("remember", mem.id, after=mem.to_dict())

    def remember_many(
        self,
        items: "Iterable[str | RememberItem | Mapping[str, Any]]",
        *,
        batch_size: int = 128,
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
        with self._writing():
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

    def _forget_rows(self, mems: Sequence[Memory]) -> int:
        """:meth:`forget_many` for rows just read."""
        gone: set[str] = set()
        for start in range(0, len(mems), _BULK):
            part = mems[start:start + _BULK]
            with self._writing():
                self.collection.delete(ids=[m.id for m in part])
            for mem in part:
                if mem.superseded_by in gone:
                    # Its superseder went first: undoing this deletion alone
                    # must not bring it back hidden behind a missing row.
                    self._journal_release(mem)
                self._metric_calls["forget"] += 1
                self._journal("forget", mem.id, before=mem.to_dict())
                gone.add(mem.id)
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
            self._journal_release(mem)
        return len(rows)

    def _journal_release(self, mem: Memory) -> None:
        """Clear *mem*'s superseded mark and record that its superseder went."""
        before, superseder = mem.to_dict(), mem.superseded_by
        mem.superseded_by, mem.superseded_at = "", 0.0
        self._journal("restore", mem.id, before=before, after=mem.to_dict(),
                      meta={"superseder_id": superseder, "reason": "superseder_deleted"})

    def _write_metadata(self, mems: Sequence[Memory]) -> None:
        for start in range(0, len(mems), _BULK):
            part = mems[start:start + _BULK]
            self.collection.update(ids=[m.id for m in part],
                                   metadatas=[m.to_metadata() for m in part])

    def _save_edits(self, changes: "Sequence[tuple[dict[str, Any], Memory]]") -> None:
        """Write and journal rows whose metadata changed, given as (before, row)."""
        self._write_metadata([mem for _, mem in changes])
        for before, mem in changes:
            self._journal("edit", mem.id, before=before, after=mem.to_dict())

    _UNSET: Any = object()  # sentinel: "leave field unchanged" where None is meaningful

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
            mem.importance = max(0.0, min(1.0, float(importance)))
        if expires_at is not None:
            # 0.0 clears the TTL; a negative value is nonsensical.
            if expires_at < 0:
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
            mem.source = source
        text_changed = False
        if text is not None:
            new_text = text.strip()
            if not new_text:
                raise ValueError("text must be non-empty")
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

        if text_changed:
            # Passing documents re-embeds via the collection's embedding fn.
            with self._embeds():
                self.collection.update(
                    ids=[memory_id],
                    documents=[mem.text],
                    metadatas=[mem.to_metadata()],
                )
        else:
            self.collection.update(ids=[memory_id], metadatas=[mem.to_metadata()])
        self._metric_calls["edit"] += 1
        self._journal("edit", memory_id, before=before, after=after)
        return mem

    def nuke(self) -> int:
        """Delete every memory in the current collection. Returns the count deleted."""
        with self._touch_lock:
            self._pending_touch.clear()
        result = self.collection.get(include=[])
        ids = result["ids"]
        if not self.read_only:
            # The ledger would otherwise report every source as already filed.
            delete_ledger(self.path, self.collection_name)
        if not ids:
            return 0
        with self._writing():
            self.collection.delete(ids=ids)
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

    def recall(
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
        mode: Literal["semantic", "hybrid"] = "semantic",
        weights: HybridWeights | None = None,
        fusion: Literal["weighted", "rrf"] = "weighted",
        diversity: float | None = None,
        dedup_threshold: float | None = None,
        min_cosine: float | None = None,
        overfetch: int = 4,
        expand: ExpandSpec | None = None,
        include_superseded: bool = False,
        include_expired: bool = False,
        reranker: "Reranker | None" = None,
        touch: bool = True,
        explain: bool = False,
        lexical_index: Literal["pool", "corpus"] = "pool",
        min_trust: TrustLevel | None = None,
        as_of: float | None = None,
        sanitize_query: bool = False,
        entity: str | None = None,
        context: int = 0,
        exclude_tags: Iterable[str] = (),
    ) -> list[tuple[Memory, float]] | list[tuple[Memory, float, dict[str, Any]]]:
        """Semantic (or hybrid) search with optional metadata filters.

        ``type``/``min_importance``/``source`` match exactly (``source`` is the
        provenance string set at :meth:`remember` time); ``since``/``until`` are
        Unix timestamps bounding ``created_at`` (inclusive). ``tag`` is matched
        post-query against the memory's tag list.

        Ranking controls (hybrid mode unless noted):
          ``fusion="rrf"`` blends signals by Reciprocal Rank Fusion (scale-free)
          instead of the default weighted sum.
          ``diversity`` (0..1) re-selects results with Maximal Marginal Relevance:
          higher → more relevance, lower → more novelty. ``dedup_threshold``
          (e.g. 0.92) hard-drops a candidate whose cosine to an already-selected
          result exceeds it. Both also apply in semantic mode.
          ``min_cosine`` drops any candidate below an absolute cosine floor —
          a relevance gate that lets callers receive *nothing* rather than weak hits.

        ``touch=False`` skips the access-count / last_accessed bump (read-only
        recall — e.g. for evaluation). ``explain=True`` returns
        ``(Memory, score, breakdown)`` triples with per-signal contributions.

        ``include_expired`` keeps memories whose ``expires_at`` has passed
        (hidden by default, like superseded). ``reranker`` (per-call override of
        the store default) rescores the first-stage candidate pool with a
        stronger relevance model before the top-``k`` cut; its returned score
        replaces the blended score, and explain records the first-stage rank.

        ``min_trust`` keeps only memories whose provenance is at least that
        trusted (``"trusted"`` admits only trusted; ``"untrusted"`` admits
        everything). Old rows have no trust label and read as ``"trusted"``.

        ``lexical_index="corpus"`` (hybrid mode) also pulls candidates whose
        text contains the query's tokens into the pool before scoring — via
        Chroma's ``where_document``, so an exact-token match with a weak
        embedding is reachable at all. It costs a server-side scan per token.
        ``"pool"`` (default) scores lexical relevance only over the vector
        over-fetch pool, as before.

        ``as_of`` asks what was true at a past moment, using the memories'
        VALID-time interval (see :attr:`Memory.valid_from`). Two things follow
        from that, and both are deliberate:

        * Without ``as_of``, results are filtered to what is valid *now*, so a
          memory whose ``valid_until`` has passed drops out of ordinary recall.
          Rows that never set the fields are unbounded and so always pass.
        * With ``as_of``, superseded memories are admitted before the validity
          filter runs. A memory that has since been replaced is exactly what
          "what was true then" should return, and hiding it would make ``as_of``
          answer with today's beliefs wearing a past timestamp. Memories with no
          interval recorded are unbounded, so they still pass — this is
          best-effort over whatever validity data was actually written.

        This is valid time, not transaction time: :meth:`state_at` replays the
        journal to answer "as of when we *knew*".

        ``sanitize_query=True`` reduces an over-long query (a pasted prompt) to
        the question it contains before anything is embedded or tokenised; a
        query of 200 characters or fewer is untouched. With ``explain=True``
        the first hit's breakdown then carries a ``_query`` block saying what
        was searched for.

        ``entity`` keeps only memories recorded as mentioning that name,
        whatever its case (see :func:`~ai_houkai.memory_system.entities.entity_key`).
        ``weights=HybridWeights(entity=…)`` instead ranks up memories that share
        names with the query.

        ``context=N`` attaches up to N neighbouring chunks on each side of a hit
        that was filed by :meth:`ingest`. Results are then ``(Memory, score,
        extras)`` triples, with ``context_before``, ``context_after`` and
        ``chunk_index`` in *extras* beside any explain data. Neighbours obey the
        trust, expiry, validity and supersede filters, are not counted in ``k``
        and are not touched.

        ``exclude_tags`` drops memories with any of these tags, after they have
        served as a starting point for ``expand``.
        """
        cleaned: SanitizedQuery | None = None
        if sanitize_query:
            cleaned = _sanitize(query)
            query = cleaned.clean
        _validate_choice(mode, RECALL_MODES, "mode")
        _validate_choice(fusion, FUSIONS, "fusion")
        _validate_choice(lexical_index, LEXICAL_INDEXES, "lexical_index")
        if min_trust is not None:
            _validate_choice(min_trust, TRUST_LEVELS, "min_trust")
        if as_of is not None and as_of < 0:
            raise ValueError("as_of must be >= 0")
        if type is not None:
            _validate_choice(type, MEMORY_TYPES, "type")
        if diversity is not None and not (0.0 <= diversity <= 1.0):
            raise ValueError("diversity must be in [0, 1]")
        if dedup_threshold is not None and not (0.0 <= dedup_threshold <= 1.0):
            raise ValueError("dedup_threshold must be in [0, 1]")
        if min_cosine is not None and not (-1.0 <= min_cosine <= 1.0):
            raise ValueError("min_cosine must be in [-1, 1]")

        check_context(context)
        if expand is not None:
            _validate_choice(expand.score_by, ("hop", "query"), "expand.score_by")
        if isinstance(exclude_tags, str):
            raise ValueError("exclude_tags must be a list of tags")
        excluded = set(exclude_tags)

        t0 = time.perf_counter()
        self._metric_calls["recall"] += 1

        # No count() round trip: Chroma clamps n_results to what exists and an
        # empty collection answers with no rows (the lost-index check below
        # tells that apart from a damaged index).
        if k <= 0:
            self._record_recall_latency(time.perf_counter() - t0)
            return []

        need_emb = diversity is not None or dedup_threshold is not None
        reranker = reranker if reranker is not None else self._reranker

        # The fast path (fetch exactly k) is only safe when NOTHING can drop or
        # reorder rows after the query. Every optional post-query filter has to
        # be listed here: one that is missing does not fail loudly, it silently
        # returns fewer than k results, because the rows that would have
        # replaced the dropped ones were never fetched. `min_trust` and the
        # corpus-lexical union are both post-query and both belong in this
        # guard. The validity filter cannot be listed — it is always on — so
        # the fast path re-queries with overfetch on a shortfall below, which
        # also catches any future filter this list misses.
        no_post_filter = (
            mode == "semantic" and include_superseded and include_expired
            and tag is None and not need_emb and min_cosine is None
            and reranker is None and min_trust is None
            and lexical_index == "pool" and as_of is None and entity is None
            and not excluded
        )
        n_fetch = k if no_post_filter else max(k * overfetch, k)

        # A memory replaced since T is exactly what "what was true at T" should
        # return, so as_of admits superseded rows into the pool and lets the
        # validity filter below decide. Without this, as_of would answer with
        # today's beliefs wearing a past timestamp.
        pool_superseded = include_superseded or as_of is not None

        where = _build_where(type, min_importance, source, since, until)

        include = ["documents", "metadatas", "distances"]
        if need_emb:
            include = include + ["embeddings"]
        w = weights or self._hybrid_weights or HybridWeights()

        now_ts = time.time()
        validity_ts = now_ts if as_of is None else as_of
        about = None if entity is None else entity_key(self.entity_registry().canonical(entity))

        def admissible(mem: Memory) -> bool:
            # Lifecycle and provenance: may this memory be shown at all.
            return (
                (pool_superseded or not mem.superseded_by)
                and (min_trust is None
                     or trust_rank(mem.trust) <= TRUST_LEVELS.index(min_trust))
                and _is_valid_at(mem, validity_ts)
                and (include_expired or not mem.expires_at or mem.expires_at > now_ts)
            )

        def eligible(mem: Memory) -> bool:
            # All paths into the result set, including graph expansion, obey
            # the same scope, lifecycle and provenance filters.
            return (
                (type is None or mem.type == type)
                and (tag is None or tag in mem.tags)
                and (about is None or about in map(entity_key, mem.entities))
                and (min_importance is None or mem.importance >= min_importance)
                and (source is None or mem.source == source)
                and (since is None or mem.created_at >= since)
                and (until is None or mem.created_at <= until)
                and admissible(mem)
            )

        def score_pool(res: dict, expl: dict | None) -> list[tuple[Memory, float]]:
            if mode == "hybrid":
                rank = self._rrf_score if fusion == "rrf" else self._hybrid_score
                found = rank(res, query, tag, pool_superseded, weights, min_cosine, expl)
            else:
                found = self._semantic_filter(
                    res, tag, pool_superseded, w.polarity_weight, min_cosine, expl)
            # Post-filter so legacy rows without trust/validity/expiry keys
            # retain their defaults instead of disappearing in a DB filter.
            return [(mem, s) for mem, s in found if eligible(mem)]

        while True:
            res = self._vector_query(
                query_texts=[query],
                n_results=n_fetch,
                where=where,
                include=include,
            )

            # A nearest-neighbour query over a non-empty collection has
            # neighbours to return, so zero rows means either a where-clause
            # excluded everything or the vector index no longer covers the
            # stored text. Chroma does not raise on the latter — it answers
            # from an empty index — so without this check a collection whose
            # vector segment was lost reports "nothing matches" for every
            # query, which reads as data loss rather than as the repairable
            # index problem it is.
            if not (res.get("ids") or [[]])[0] and self._vector_index_lost():
                raise VectorIndexError(
                    f"collection {self.collection_name!r} holds {self.collection.count()} "
                    f"memories but its vector index returned no candidates; "
                    f"the index is missing or out of sync — call "
                    f"rebuild_vectors() to rebuild it from the stored text"
                )

            # Full-corpus lexical recall — see _lexical_candidates.
            if lexical_index == "corpus" and mode == "hybrid":
                res = self._union_lexical(res, query, n_fetch, where, include)

            expl: dict[str, dict] | None = {} if explain else None
            scored = score_pool(res, expl)

            # Fast-path shortfall: the always-on validity filter can drop rows
            # the fetch-exactly-k guard cannot anticipate. When it does — and
            # unfetched rows remain — fall back to one overfetched pass rather
            # than silently returning fewer than k.
            # A short page means the query already returned every match, so
            # only a full page can hide more rows.
            if (no_post_filter and len(scored) < k
                    and len((res.get("ids") or [[]])[0]) >= n_fetch):
                no_post_filter = False
                n_fetch = max(k * overfetch, k)
                continue
            break

        if expand is not None and expand.cap > 0 and expand.score_by == "query":
            scored = self._nominate(res, query, scored, k, expand, score_pool, eligible,
                                    expl, need_emb)
            expand = None

        # Second-stage rerank over the surviving pool, before the top-k cut.
        if reranker is not None and scored:
            scored = self._apply_reranker(reranker, query, scored, expl)

        emb_by_id = self._emb_map(res) if need_emb else {}

        # Graph expansion with rerank=True: merge expanded neighbours into the
        # candidate pool BEFORE selection so they pass the same min_cosine gate,
        # dedup, MMR diversity and top-k cut as primary hits — rather than being
        # appended after the cut (rerank=False), where they could inject
        # near-duplicates or overflow k.
        if expand is not None and expand.cap > 0 and expand.rerank:
            # Pre-seed the visited set with the WHOLE scored pool (not just the
            # top-k frontier) so expansion never re-reaches — and clobbers the
            # explain entry of — a candidate that is already scored below k.
            pool_ids = {mem.id for mem, _ in scored}
            extra = self._collect_expansion(
                scored[:k], expand, pool_superseded, expl, seen_ids=pool_ids,
                eligible=eligible)
            if extra:
                # Expanded nodes carry an absolute hop score (~spec.score) tuned
                # to the weighted [0,1] scale; RRF scores live near 1/rrf_k, so
                # a raw 0.70 would bury every primary hit. Express the hop score
                # as a fraction of the strongest primary so it competes on the
                # pool's own scale regardless of fusion mode.
                top = max((s for _, s in scored), default=1.0)
                extra = [(m, min(1.0, max(0.0, hs)) * top) for m, hs in extra]
                if need_emb:
                    # MMR/dedup need embeddings; fetch the expanded nodes' stored
                    # vectors and drop any we can't resolve so they cannot slip
                    # past the dedup gate with a free (0.0) novelty penalty.
                    fetched = self._emb_for_ids([m.id for m, _ in extra])
                    emb_by_id.update(fetched)
                    extra = [(m, s) for m, s in extra if m.id in emb_by_id]
                if extra:
                    scored = scored + extra
                    scored.sort(key=lambda x: x[1], reverse=True)

        seeds = scored[:k]
        if excluded:
            scored = [(m, s) for m, s in scored if excluded.isdisjoint(m.tags)]

        if need_emb:
            out = self._mmr_select(
                scored, k, emb_by_id, diversity, dedup_threshold)
        else:
            out = scored[:k]

        if touch and out:
            self._touch_many([mem for mem, _ in out])

        # Expand via outgoing links (rerank=False): appended after the top-k
        # cut without relevance scoring; eligibility filters still apply.
        if expand is not None and expand.cap > 0 and not expand.rerank:
            if excluded:
                extra = self._collect_expansion(
                    seeds, expand, pool_superseded, expl, eligible=eligible,
                    seen_ids={mem.id for mem, _ in out})
                out = out + [(m, s) for m, s in extra if excluded.isdisjoint(m.tags)]
            else:
                out = self._expand_links(out, expand, pool_superseded, expl,
                                         eligible=eligible)
        around = (self._neighbour_context([m for m, _ in out], context, admissible)
                  if context else {})

        self._record_recall_latency(time.perf_counter() - t0)
        if explain or context:
            rows = [(mem, score, {**(expl.get(mem.id, {}) if expl else {}),
                                  **around.get(mem.id, {})})
                    for mem, score in out]
            if explain and cleaned is not None and rows:
                rows[0][2]["_query"] = cleaned.to_dict()
            return rows
        return out

    def _lexical_candidates(
        self,
        query: str,
        limit: int,
        where: dict | None,
    ) -> list[str]:
        """Ids whose text contains any query token, honouring *where*.

        ``where_document`` is a substring match, not a tokenised inverted index:
        Chroma scans the collection server-side (measured ~4.5 ms at 25k rows,
        growing linearly). That is the deliberate trade for having no second
        database — the BM25 *scoring* already happens pool-relative, so all this
        stage owes is reachability. One request per token, capped, because
        Chroma's ``$contains`` takes a single string.
        """
        tokens = sorted({t for t in _tokenize(query) if len(t) >= 3},
                        key=len, reverse=True)[:_LEXICAL_MAX_TOKENS]
        if not tokens:
            return []
        seen: list[str] = []
        found: set[str] = set()
        for token in tokens:
            clause = {"$contains": token}
            try:
                res = self.collection.get(
                    where=where, where_document=clause, include=[],
                    limit=limit,
                )
            except Exception:  # noqa: BLE001 — a lexical bonus is never worth a 500
                continue
            for mid in res["ids"]:
                if mid not in found:
                    found.add(mid)
                    seen.append(mid)
            if len(seen) >= limit:
                break
        return seen[:limit]

    def _union_lexical(
        self,
        res: dict,
        query: str,
        n_fetch: int,
        where: dict | None,
        include: list[str],
    ) -> dict:
        """Merge full-corpus lexical hits into a Chroma query result.

        The vector over-fetch pool is chosen by embedding distance alone, so a
        memory carrying the query's exact tokens but embedding weakly never
        enters it — and therefore can never be surfaced by the BM25 term. This
        pulls those candidates in with Chroma's own ``where_document`` filter,
        which scans the whole collection server-side, and lets the existing
        pool-relative BM25 do the scoring.

        Candidates are appended with their *real* cosine distance, computed here
        against the query vector. Fabricating one was tempting and wrong in both
        directions: a neutral value invents vector evidence the candidate never
        earned, and a worst-case value (-1 similarity × the 0.55 cosine weight)
        buries it below anything the 0.20 lexical weight could recover, making
        the channel decorative.
        """
        existing = set(res["ids"][0])
        extra = [i for i in self._lexical_candidates(query, n_fetch, where)
                 if i not in existing]
        if not extra:
            return res

        get_include = [c for c in include if c != "distances"]
        if "embeddings" not in get_include:
            get_include = get_include + ["embeddings"]
        fetched = self.collection.get(ids=extra, include=get_include)
        if not fetched["ids"]:
            return res

        # The vector the query itself used (from the query-embedding cache),
        # so the newcomers are scored on the same scale without a second
        # embedding request.
        try:
            query_vec = list(self._query_embedding(query))
        except Exception:  # noqa: BLE001 — a lexical bonus is never worth a 500
            return res
        fetched_embs = fetched.get("embeddings")

        # Rebuilt from an explicit key list rather than by sniffing the value
        # types. Chroma hands `embeddings` back as a numpy array, not a list, so
        # an `isinstance(value[0], list)` filter silently dropped the key — and
        # with it every vector in the pool, leaving MMR and dedup with nothing
        # to compare and no error to report.
        merged: dict[str, list] = {}
        for key in _QUERY_RESULT_KEYS:
            value = res.get(key)
            if value is None or len(value) == 0:
                continue
            merged[key] = [list(value[0])]
        for pos, mid in enumerate(fetched["ids"]):
            merged["ids"][0].append(mid)
            if "documents" in merged:
                merged["documents"][0].append(fetched["documents"][pos])
            if "metadatas" in merged:
                merged["metadatas"][0].append(fetched["metadatas"][pos])
            emb = None
            if fetched_embs is not None and len(fetched_embs) > pos:
                emb = list(fetched_embs[pos])
            if "distances" in merged:
                # Chroma's cosine distance is 1 - similarity. A row with no
                # stored vector gets the neutral 1.0 rather than a fabricated
                # extreme.
                sim = _cosine_sim(query_vec, emb) if emb else 0.0
                merged["distances"][0].append(1.0 - sim)
            if "embeddings" in merged:
                merged["embeddings"][0].append(emb)
        return merged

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
        mode: Literal["semantic", "hybrid"] = "hybrid",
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
        """
        count_fn = token_counter or _estimate_tokens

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
        )
        extras = {row[0].id: row[2] for row in ranked} if context else None
        if context:
            ranked = [(mem, score) for mem, score, _ in ranked]
        if include_pinned:
            ranked = self._prepend_pinned(ranked, min_trust=min_trust, as_of=as_of)
        return self._pack_ranked(
            ranked, token_budget=token_budget, count_fn=count_fn, header=header,
            compress=compress, compress_threshold=compress_threshold,
            compress_min_group=compress_min_group, fence=fence, extras=extras,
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
    ) -> list[tuple[Memory, float]]:
        """Put pinned memories at the front of a ranked list.

        Scored above every hit rather than merged by relevance: a standing
        instruction is included *because* it is pinned, not because it matched.
        Already-ranked pinned memories are moved rather than duplicated.
        """
        pinned = self._pinned_memories(as_of)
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
                line = self._pack_line(mem, standing=stands)
                cost = count_fn(line)
                if used + cost > token_budget:
                    truncated = True
                    dropped.append((mem, score))
                    continue  # a smaller, lower-ranked item may still fit
                items.append(PackedMemory(memory=mem, score=score, tokens=cost))
                (standing if stands else parts).append(line)
                used += cost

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

        ``min_trust`` and ``lexical_index`` apply to every fan-out query, exactly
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
        queries = fanout_queries(task, max_phrases)

        # One embedder call for all angles; each recall then finds its vector
        # in the cache. One access per memory too, however many angles found it.
        self._query_embeddings(queries)
        best: dict[str, tuple[Memory, float]] = {}
        for q in queries:
            for mem, score in self.recall(
                query=q, k=10, mode=mode, min_cosine=min_cosine, touch=False,
                lexical_index=lexical_index, min_trust=min_trust,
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

    @staticmethod
    def _pack_line(mem: Memory, *, standing: bool = False) -> str:
        """Render one packed memory.

        An untrusted origin is marked inline: the packed block goes straight
        into a model's context, and a fact scraped from a page should not be
        indistinguishable there from one the user stated.
        """
        marks = []
        if mem.pinned and not standing:  # the section header already says so
            marks.append("pinned")
        if mem.trust != "trusted":
            marks.append(mem.trust)
        suffix = f" [{', '.join(marks)}]" if marks else ""
        return f"- ({mem.type}){suffix} {mem.text}"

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

    @property
    def embedder_name(self) -> str:
        """Human-readable label for the embedding backend actually in use.

        ``embedding_model`` only describes the *default local* model; once an
        embedding_function is injected (or AI_HOUKAI_EMBEDDER is set) that name
        is misleading, and diagnostics must report the real backend — reading
        the wrong model name off a healthy-looking `doctor` is exactly how an
        embedder swap goes unnoticed until rankings degrade.
        """
        fn = self._embed_fn
        namer = getattr(fn, "name", None)
        if callable(namer):
            try:
                label = namer()
                if isinstance(label, str) and label:
                    return label
            except Exception:  # noqa: BLE001 — a label must never break a probe
                pass
        return getattr(fn, "__name__", None) or type(fn).__name__

    def _embedding_identity(self) -> str:
        """Name of the vector space this store's embeddings live in, as written
        to and checked against export headers. The local default keeps its
        historical label (`embedding_model`) so existing archives still match;
        an injected / env-selected embedder is identified by its own name —
        comparing the constructor default there would wave through vectors
        from a different model."""
        if self._embedder_label:
            return self._embedder_label
        return self.embedding_model if self._uses_local_default else self.embedder_name

    def _stored_vector_dim(self) -> int | None:
        """Width of one stored vector: 0 for an empty collection, ``None``
        when there are rows but their vectors cannot be read."""
        try:
            got = self.collection.get(limit=1, include=["embeddings"])
        except Exception:  # noqa: BLE001 — a damaged index, reported elsewhere
            return None
        if not got.get("ids"):
            return 0
        embs = got.get("embeddings")
        return len(embs[0]) if embs is not None and len(embs) else None

    def _embedder_dim(self) -> int:
        """Width the configured embedder produces (0 when unreachable).
        Probed at most once per store object: a hosted embedder bills it."""
        cached = getattr(self, "_probed_dim", 0)
        if cached:
            return cached
        probe = self.probe_embedding()
        dim = int(probe.get("dim") or 0) if probe.get("ok") else 0
        if dim:
            self._probed_dim = dim
        return dim

    def _recorded_embedder(self, stored_dim: int | None = None) -> EmbedderRecord | None:
        """This collection's embedder record, following a moved store."""
        record = load_record(self.path, self.collection_name)
        if record is not None:
            return record
        if stored_dim is None:
            stored_dim = self._stored_vector_dim()
        if not stored_dim:
            return None  # an empty collection has nothing to inherit
        moved = find_moved_record(self.path, self.collection_name)
        # A record of another width describes some other store.
        return moved if moved is not None and moved.dimension == stored_dim else None

    def _names_agree(self, record: EmbedderRecord) -> bool:
        """True when both sides carry a model name and it is the same one."""
        return (self._identity_named and record.named
                and record.identity == self._embedding_identity())

    def _names_differ(self, record: EmbedderRecord) -> bool:
        return (self._identity_named and record.named
                and record.identity != self._embedding_identity())

    def embedder_status(self) -> dict[str, Any]:
        """Compare the configured embedder with the one that wrote this
        collection, without writing anything or raising.

        ``state`` is ``match``, ``mismatch`` or ``unknown`` (an empty
        collection, or one no record exists for). ``ok`` is false only for a
        mismatch.
        """
        stored = self._stored_vector_dim()
        record = self._recorded_embedder(stored)
        configured = self._embedding_identity()
        out: dict[str, Any] = {
            "ok": True, "state": "unknown", "configured": configured,
            "recorded": record.identity if record else None,
        }
        if record is None and not stored:
            return out
        expected = record.dimension if record is not None else stored
        dim = self._embedder_dim()
        differs = (record is not None and self._names_differ(record)) or bool(
            dim and expected and dim != expected)
        if differs:
            out["ok"], out["state"] = False, "mismatch"
        elif record is not None:
            out["state"] = "match"
        return out

    def _embedder_mismatch(self, recorded: str, recorded_dim: int,
                           dim: int) -> None:
        """Raise, or log when the operator has allowed the mismatch."""
        message = (
            f"collection {self.collection_name!r} was written with embedder "
            f"{recorded!r} (dimension {recorded_dim or 'unknown'}), but this "
            f"store is configured with {self._embedding_identity()!r}"
            f"{f' (dimension {dim})' if dim else ''}; their vectors are not "
            f"comparable. Reopen with the recorded embedder, or run `houkai "
            f"rebuild-vectors` to re-embed everything with the new one"
        )
        if not self._allow_embedder_mismatch:
            raise EmbedderMismatchError(message)
        _log.warning("%s (continuing: the mismatch is allowed)", message)

    def _ensure_embedder_identity(self) -> None:
        """Refuse to embed into, or query, vectors from another model.

        Runs before the first operation that embeds, never in the
        constructor, so merely opening a store writes no sidecar.
        """
        if getattr(self, "_identity_checked", True):
            return
        record = load_record(self.path, self.collection_name)
        if record is not None and self._names_agree(record):
            # No probe: the first real embedding confirms the width.
            self._identity_record = record
            self._identity_checked = True
            return
        stored = self._stored_vector_dim()
        if record is None:
            if stored == 0:
                return  # empty: recorded after the first successful write
            record = self._recorded_embedder(stored)
            adopted = record is not None
        else:
            adopted = False
        if record is None and stored is None:
            return  # vectors unreadable: let the query path say so
        dim = self._embedder_dim()
        if record is not None:
            if self._names_differ(record) or (dim and dim != record.dimension):
                self._embedder_mismatch(record.identity, record.dimension, dim)
                self._identity_checked = True
                return
            if adopted and not self.read_only:
                save_record(self.path, self.collection_name, record)
        else:
            if dim and dim != stored:
                self._embedder_mismatch("unrecorded", stored, dim)
                self._identity_checked = True
                return
            if not dim:
                return  # embedder unreachable: the operation itself will fail
            record = EmbedderRecord(self._embedding_identity(), stored,
                                    self._identity_named)
            if self.read_only:
                self._identity_record, self._identity_checked = record, True
                return
            save_record(self.path, self.collection_name, record)
            _log.info("collection %r has no embedder record; adopted %r "
                      "(dimension %d)", self.collection_name,
                      record.identity, stored)
        self._identity_record = record
        self._identity_checked = True

    def _record_embedder_identity(self, *, rewrite: bool = False) -> None:
        """Record the configured embedder after a successful write."""
        if self._identity_checked and not rewrite:
            return
        dim = self._stored_vector_dim()
        if not dim:
            if rewrite:
                # Rebuilt empty: the old record describes nothing any more.
                delete_record(self.path, self.collection_name)
                self._identity_record, self._identity_checked = None, False
            return
        record = EmbedderRecord(self._embedding_identity(), dim,
                                self._identity_named)
        save_record(self.path, self.collection_name, record)
        self._identity_record = record
        self._identity_checked = True

    @contextmanager
    def _embeds(self) -> Iterator[None]:
        """Guard one write that produces vectors.

        Every ``collection.add``/``upsert``/``update(documents=…)`` runs
        inside this block; tests/test_embedder_identity.py enumerates them.
        """
        self._ensure_embedder_identity()
        try:
            with self._writing():
                yield
        except Exception as exc:
            record = getattr(self, "_identity_record", None)
            if (record is not None and not self._allow_embedder_mismatch
                    and "dimension" in str(exc)):
                # Same model name, different width: the model behind the name
                # changed. Only the embedding itself could reveal that.
                raise EmbedderMismatchError(
                    f"embedder {self._embedding_identity()!r} no longer "
                    f"produces the {record.dimension}-dimension vectors "
                    f"collection {self.collection_name!r} was written with "
                    f"({exc}); run `houkai rebuild-vectors`") from exc
            raise
        if getattr(self, "_identity_checked", True) is False:
            self._record_embedder_identity()

    def _store_embedding_dim(self) -> int:
        """Dimension of this store's vectors (0 when unknown).

        Read from a stored vector when there is one; otherwise from embedding
        a probe text, remembered per store — the embedder does not change
        under a store, and with a hosted embedder each probe is a paid
        request (an import into an empty store made two every time)."""
        return self._stored_vector_dim() or self._embedder_dim()

    def probe_embedding(
        self, text: str = "ai-houkai health probe"
    ) -> dict[str, Any]:
        """Actively embed a short probe string to confirm the embedding backend
        is reachable, and report its output dimension + latency.

        The embedding function is otherwise only invoked lazily on the first
        real write/recall, so a misconfigured model or unreachable provider
        would surface much later; this forces the check now.
        """
        t0 = time.perf_counter()
        try:
            vec = self._embed_fn([text])[0]
        except Exception as exc:  # noqa: BLE001 — surface any backend failure
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {
            "ok": True,
            "dim": len(vec),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def readiness(self, *, cache_ttl: float = 0.0) -> dict[str, Any]:
        """Readiness probe: is the store reachable and the embedder working?

        Returns ``{"ready": bool, "checks": {...}}`` where each check carries its
        own ``ok`` flag. Unlike a liveness check this exercises the real
        dependencies (backend count + an actual embed), so orchestrators can
        distinguish "process up" from "able to serve requests".

        ``cache_ttl`` (seconds) memoises a **ready** result so a frequently
        polled readiness endpoint does not issue one embedding call per request
        (which, for a billed/rate-limited remote embedder, is a cost/DoS
        hazard). Not-ready results are never cached, so recovery is detected on
        the very next probe.
        """
        if cache_ttl > 0:
            with self._readiness_lock:
                cached = self._readiness_cache
            if cached is not None:
                ts, result = cached
                if result.get("ready") and (time.time() - ts) < cache_ttl:
                    return result
        checks: dict[str, Any] = {}
        try:
            checks["store"] = {"ok": True, "count": self.count()}
        except Exception as exc:  # noqa: BLE001
            checks["store"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        checks["embedder"] = self.probe_embedding()
        if checks["embedder"].get("ok"):
            self._probed_dim = int(checks["embedder"].get("dim") or 0)
        try:
            checks["embedder_identity"] = self.embedder_status()
        except Exception as exc:  # noqa: BLE001
            checks["embedder_identity"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        ready = all(bool(c.get("ok")) for c in checks.values())
        result = {"ready": ready, "checks": checks}
        if cache_ttl > 0 and ready:
            with self._readiness_lock:
                self._readiness_cache = (time.time(), result)
        return result

    def _record_recall_latency(self, dt: float) -> None:
        m = self._metric_recall_latency
        m["count"] += 1
        m["total_s"] += dt
        if dt > m["max_s"]:
            m["max_s"] = dt
        self._metric_latency_samples.append(dt)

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
                "avg": round(lat["total_s"] / n * 1000.0, 3) if n else 0.0,
                "max": round(lat["max_s"] * 1000.0, 3),
                "p50": _pct(50), "p95": _pct(95), "p99": _pct(99),
            },
        }

    @staticmethod
    def _entry_touches(entry: JournalEntry, memory_id: str) -> bool:
        """True if a journal entry concerns *memory_id*.

        The journal files each entry under one primary ``id`` (the op's
        subject), so a memory also appears as a link target (``dst_id``), the
        superseding memory (``new_id``), or a restore's superseder
        (``superseder_id``) — all recorded only in ``meta``. Catch those too so
        a memory's timeline isn't missing edges pointing at it.
        """
        if entry.id == memory_id:
            return True
        m = entry.meta or {}
        return memory_id in (m.get("dst_id"), m.get("new_id"),
                             m.get("superseder_id"))

    def history(self, memory_id: str, *,
                include_archives: bool = True) -> list[JournalEntry]:
        """Every journaled event touching *memory_id*, oldest first.

        Covers the memory as an op's subject and as a link/supersede
        counterpart (see :meth:`_entry_touches`). Store-wide ``nuke`` events
        are not per-memory and are omitted (use ``journal_tail`` for those).
        Bounded by journal retention (rotated archives past ``keep_days`` are
        gone).
        """
        return [e for e in self.journal.read(include_archives=include_archives)
                if self._entry_touches(e, memory_id)]

    @staticmethod
    def _replay_link(state: dict[str, dict], meta: dict, *, add: bool) -> None:
        src, dst = meta.get("src_id"), meta.get("dst_id")
        rel = meta.get("rel")
        if not src or src not in state:
            return
        links = state[src].setdefault("links", [])
        if add:
            if not any(l.get("to") == dst and l.get("rel") == rel for l in links):
                links.append({"to": dst, "rel": rel})
        else:
            # A rel=None unlink removes several rels, recorded in removed_rels.
            rels = meta.get("removed_rels") or ([rel] if rel else None)
            state[src]["links"] = [
                l for l in links
                if not (l.get("to") == dst and (rels is None or l.get("rel") in rels))
            ]

    def state_at(self, timestamp: float, *,
                 include_archives: bool = True) -> list[Memory]:
        """Reconstruct the live memories as of *timestamp* by replaying the journal.

        Best-effort audit tool, not a source of record: it can only see
        journaled snapshots, so it is accurate back to the oldest retained
        entry, a ``nuke`` in the window clears reconstructed state (its
        pre-nuke contents were never snapshotted), and memories written with
        journaling disabled are invisible. Reconstructed memories carry no
        embedding (the journal stores none).
        """
        state: dict[str, dict] = {}
        for e in self.journal.read(until=timestamp, include_archives=include_archives):
            if e.op in ("remember", "import", "edit", "supersede", "restore") and e.after:
                state[e.id] = dict(e.after)
            elif e.op == "forget":
                state.pop(e.id, None)
            elif e.op == "nuke":
                state.clear()
            elif e.op == "link":
                self._replay_link(state, e.meta or {}, add=True)
            elif e.op == "unlink":
                self._replay_link(state, e.meta or {}, add=False)
            elif e.op == "undo":
                # An undo either restores a snapshot (before/after captured) or,
                # for an undone remember, deletes the memory.
                if e.after:
                    state[e.id] = dict(e.after)
                elif (e.meta or {}).get("of_op") == "remember":
                    state.pop(e.id, None)
        # A chunk's position is not journaled when it shifts, so a replayed one
        # could be wrong: report none.
        return [Memory.from_dict({**d, "chunk_index": -1}) for d in state.values()]

    def get_at(self, memory_id: str, timestamp: float, *,
               include_archives: bool = True) -> Memory | None:
        """Reconstruct a single memory as of *timestamp* (see :meth:`state_at`)."""
        for mem in self.state_at(timestamp, include_archives=include_archives):
            if mem.id == memory_id:
                return mem
        return None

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

    def supersede(self, old_id: str, new_id: str) -> None:
        """Mark *old_id* as superseded by *new_id* and add a 'supersedes' link."""
        self._supersede_many([old_id], new_id)

    def _supersede_many(self, old_ids: Iterable[str], new_id: str, *,
                        derived: bool = False) -> None:
        """:meth:`supersede` for several rows and one successor, which with
        *derived* also gets a ``derived_from`` link to each. Everything is
        checked before anything is written."""
        old_ids = list(dict.fromkeys(old_ids))
        if new_id in old_ids:
            raise ValueError("Cannot supersede a memory with itself")
        rows = self.get_many([*old_ids, new_id])
        for old_id in old_ids:
            if old_id not in rows:
                raise KeyError(f"old_id {old_id!r} not found")
        new = rows.get(new_id)
        if new is None:
            raise KeyError(f"new_id {new_id!r} not found")
        # Everything above *new*: superseding one of those by it would close a
        # cycle (A→B→C→A), which hides every member from the live view. Only a
        # direct 2-cycle used to be caught.
        above: set[str] = set()
        cur: Memory | None = new
        while cur is not None and cur.superseded_by and cur.superseded_by not in above:
            above.add(cur.superseded_by)
            cur = rows.get(cur.superseded_by) or self.get(cur.superseded_by)
        todo = []
        for old in (rows[i] for i in old_ids):
            if old.superseded_by == new_id:
                continue  # idempotent
            if old.superseded_by:
                # Re-pointing would leave the first head's `supersedes` edge (and
                # a copied pin) behind: two live heads claiming one memory.
                raise ValueError(
                    f"{old.id!r} is already superseded by {old.superseded_by!r} — "
                    f"restore it first")
            if old.id in above:
                raise ValueError(
                    f"Cycle: superseding {old.id!r} by {new_id!r} would close a "
                    f"supersede chain")
            todo.append(old)

        entries: list[tuple[str, str, dict[str, Any]]] = []
        links = {(lnk.to, lnk.rel) for lnk in new.links}
        linked = len(links)
        pinned = new.pinned
        for old in todo:
            before = old.to_dict()
            old.superseded_by = new_id
            old.superseded_at = time.time()
            # The pin follows the live head of the chain. Superseding a standing
            # instruction is how you correct one, and a superseded memory is out
            # of the working set — so without this the pinned slot silently
            # emptied and the agent stopped seeing the rule until somebody
            # re-pinned by hand. `trust` is deliberately not inherited: both rows
            # survive, each with its own provenance (unlike merge, which folds
            # two into one).
            if old.pinned and not new.pinned:
                new_before = new.to_dict()
                new.pinned = True
                entries.append(("edit", new_id, {
                    "before": new_before, "after": new.to_dict(),
                    "meta": {"pinned_from": old.id}}))
            if (old.id, "supersedes") not in links:
                links.add((old.id, "supersedes"))
                new.links.append(Link(to=old.id, rel="supersedes"))
            entries.append(("supersede", old.id, {
                "before": before, "after": old.to_dict(),
                "meta": {"old_id": old.id, "new_id": new_id}}))
        for old_id in old_ids if derived else ():
            if (old_id, "derived_from") not in links:
                links.add((old_id, "derived_from"))
                new.links.append(Link(to=old_id, rel="derived_from"))
                entries.append(("link", new_id, {"meta": {
                    "src_id": new_id, "dst_id": old_id, "rel": "derived_from"}}))
        changed = len(links) != linked or new.pinned != pinned
        self._write_metadata([*todo, *([new] if changed else [])])
        for op, mid, detail in entries:
            if op != "edit":
                self._metric_calls[op] += 1
            self._journal(op, mid, **detail)

    def restore(self, memory_id: str) -> bool:
        """Clear the superseded_by marker on a memory (undo a supersede)."""
        mem = self.get(memory_id)
        if mem is None or not mem.superseded_by:
            return False
        before = mem.to_dict()
        superseder_id = mem.superseded_by
        mem.superseded_by = ""
        mem.superseded_at = 0.0
        self.collection.update(ids=[memory_id], metadatas=[mem.to_metadata()])
        # Hand the pin back: supersede moved it to the superseder, so leaving it
        # there would put two rows of the same chain in the working set.
        superseder = self.get(superseder_id)
        if (mem.pinned and superseder is not None and superseder.pinned
                and self._pin_was_moved(memory_id, superseder_id)):
            sup_before = superseder.to_dict()
            superseder.pinned = False
            self.collection.update(ids=[superseder_id],
                                   metadatas=[superseder.to_metadata()])
            self._journal("edit", superseder_id, before=sup_before,
                          after=superseder.to_dict(),
                          meta={"pinned_back_to": memory_id})
        self._unlink_raw(superseder_id, memory_id, "supersedes")
        self._journal(
            "restore", memory_id,
            before=before, after=mem.to_dict(),
            meta={"superseder_id": superseder_id},
        )
        self._metric_calls["restore"] += 1
        return True

    def _pin_was_moved(self, old_id: str, superseder_id: str) -> bool:
        """Whether supersede() moved *old_id*'s pin onto *superseder_id* (as
        opposed to the superseder having been pinned in its own right).
        Without a journal there is no record, so keep the historical
        behaviour of handing the pin back."""
        if not self._journal_enabled:
            return True
        moved = False
        for e in self.journal.read(op="edit", memory_id=superseder_id,
                                   include_archives=True):
            meta = e.meta or {}
            if meta.get("pinned_from") == old_id:
                moved = True
            elif meta.get("pinned_back_to") == old_id:
                moved = False
        return moved

    def link(self, src_id: str, dst_id: str, rel: str = "related") -> None:
        """Add a directed link src → dst with the given relation (idempotent)."""
        added = self._link_raw(src_id, dst_id, rel)
        if added:
            self._metric_calls["link"] += 1
            self._journal(
                "link", src_id,
                meta={"src_id": src_id, "dst_id": dst_id, "rel": rel},
            )

    def _link_raw(self, src_id: str, dst_id: str, rel: str) -> bool:
        """Add link without journaling. Returns True iff a new edge was inserted."""
        _validate_choice(rel, LINK_RELS, "rel")
        if src_id == dst_id:
            raise ValueError("Cannot link a memory to itself")
        rows = self.get_many([src_id, dst_id])
        src = rows.get(src_id)
        if src is None:
            raise KeyError(f"src_id {src_id!r} not found")
        if dst_id not in rows:
            # Refuse dangling edges — graph walkers skip targets that don't
            # resolve, so the link would be stored but unreachable.
            raise KeyError(f"dst_id {dst_id!r} not found")
        for existing in src.links:
            if existing.to == dst_id and existing.rel == rel:
                return False
        src.links.append(Link(to=dst_id, rel=rel))
        self.collection.update(ids=[src_id], metadatas=[src.to_metadata()])
        return True

    def unlink(self, src_id: str, dst_id: str, rel: str | None = None) -> int:
        """Remove link(s) from src to dst. *rel=None* removes all rels.
        Returns number of links removed."""
        removed_rels = self._unlink_raw(src_id, dst_id, rel)
        if removed_rels:
            self._metric_calls["unlink"] += 1
            # removed_rels is what makes the entry undoable: a rel=None
            # unlink may drop several differently-typed edges at once.
            self._journal(
                "unlink", src_id,
                meta={"src_id": src_id, "dst_id": dst_id, "rel": rel,
                      "removed": len(removed_rels),
                      "removed_rels": removed_rels},
            )
        return len(removed_rels)

    def _unlink_raw(self, src_id: str, dst_id: str, rel: str | None) -> list[str]:
        """Remove matching links without journaling. Returns the removed rels."""
        if rel is not None:
            _validate_choice(rel, LINK_RELS, "rel")
        src = self.get(src_id)
        if src is None:
            return []
        removed = [l.rel for l in src.links
                   if l.to == dst_id and (rel is None or l.rel == rel)]
        if removed:
            src.links = [l for l in src.links
                         if not (l.to == dst_id and (rel is None or l.rel == rel))]
            self.collection.update(ids=[src_id], metadatas=[src.to_metadata()])
        return removed

    def _add_links(self, pairs: Sequence[tuple[str, str]], rel: str) -> None:
        """:meth:`link` for many pairs at once; pairs whose ends are gone are
        left out."""
        rows = self.get_many(i for pair in pairs for i in pair)
        added = []
        for src, dst in pairs:
            if src in rows and dst in rows and not any(
                    lnk.to == dst and lnk.rel == rel for lnk in rows[src].links):
                rows[src].links.append(Link(to=dst, rel=rel))
                added.append((src, dst))
        self._write_metadata([rows[i] for i in dict.fromkeys(src for src, _ in added)])
        for src, dst in added:
            self._metric_calls["link"] += 1
            self._journal("link", src, meta={"src_id": src, "dst_id": dst, "rel": rel})

    def _remove_links(self, pairs: Sequence[tuple[str, str]], rel: str) -> None:
        """:meth:`unlink` for many pairs of one relation at once."""
        rows = self.get_many(src for src, _ in pairs)
        removed = []
        for src, dst in pairs:
            if src not in rows:
                continue
            kept = [lnk for lnk in rows[src].links if (lnk.to, lnk.rel) != (dst, rel)]
            count = len(rows[src].links) - len(kept)
            if count:
                rows[src].links = kept
                removed.append((src, dst, count))
        self._write_metadata([rows[i] for i in dict.fromkeys(r[0] for r in removed)])
        for src, dst, count in removed:
            self._metric_calls["unlink"] += 1
            self._journal("unlink", src, meta={
                "src_id": src, "dst_id": dst, "rel": rel, "removed": count,
                "removed_rels": [rel] * count})

    def _incoming_index(self) -> dict[str, list[tuple[str, str]]]:
        """Who points at each memory: ``{dst: [(src, rel), …]}``.

        Chroma stores ``links`` as an opaque string in metadata, so "who points
        at me?" is not expressible as a ``where`` clause: every row's metadata
        has to be read. One pass answers it for the whole store, so a walk asks
        once however many nodes it visits.
        """
        res = self.collection.get(include=["metadatas"])
        index: dict[str, list[tuple[str, str]]] = {}
        for mid, meta in zip(res["ids"], res["metadatas"]):
            for lnk in Memory.from_record(mid, "", meta).links:
                index.setdefault(lnk.to, []).append((mid, lnk.rel))
        return index

    def neighbors(
        self,
        memory_id: str,
        *,
        rel: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
        depth: int = 1,
    ) -> list[tuple[Memory, str]]:
        """Return (memory, rel) pairs reachable from *memory_id* via links.

        Outgoing traversal costs one read per hop. Incoming adds one pass over
        the store's metadata — see :meth:`_incoming_index`.
        """
        _validate_choice(direction, DIRECTIONS, "direction")
        if rel is not None:
            _validate_choice(rel, LINK_RELS, "rel")
        visited: set[str] = {memory_id}
        frontier: list[str] = [memory_id]
        result:   list[tuple[Memory, str]] = []
        known: dict[str, Memory] = {}
        incoming = self._incoming_index() if direction != "out" and depth > 0 else {}

        def load(ids: Iterable[str]) -> None:
            known.update(self.get_many(i for i in ids if i not in known))

        for _ in range(depth):
            if direction != "in":
                load(frontier)
            load([
                *(lnk.to for mid in frontier if direction != "in" and mid in known
                  for lnk in known[mid].links if rel is None or lnk.rel == rel),
                *(src for mid in frontier for src, r in incoming.get(mid, ())
                  if rel is None or r == rel)])
            next_frontier: list[str] = []
            for mid in frontier:
                # Two memories may be joined by several differently-typed
                # edges — report each rel, but visit/expand the node only once.
                joined: dict[str, list[str]] = {}
                if direction != "in" and mid in known:
                    for lnk in known[mid].links:
                        if (rel is None or lnk.rel == rel) and lnk.to not in visited:
                            joined.setdefault(lnk.to, []).append(lnk.rel)
                reached = [joined]
                joined = {}
                for src, r in incoming.get(mid, ()):
                    if (rel is None or r == rel) and src not in visited \
                            and src not in reached[0]:
                        joined.setdefault(src, []).append(r)
                reached.append(joined)
                for side in reached:
                    for other, rels in side.items():
                        if other in known:
                            result += [(known[other], r) for r in rels]
                            visited.add(other)
                            next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break

        return result

    def subgraph(
        self,
        memory_ids: Iterable[str],
        *,
        depth: int = 1,
    ) -> Graph:
        """Return a Graph of memories reachable from *memory_ids* within *depth* hops."""
        memory_ids = list(memory_ids)
        # Everything within reach, one read per hop; the walk below only
        # decides what of it belongs to the graph.
        known: dict[str, Memory] = {}
        frontier = list(memory_ids)
        for _ in range(depth + 1):
            fresh = self.get_many(i for i in frontier if i not in known)
            known.update(fresh)
            frontier = [lnk.to for mem in fresh.values() for lnk in mem.links]
            if not frontier:
                break
        nodes: dict[str, Memory] = {}
        edges: list[tuple[str, str, str]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        # Best remaining budget seen per node — a plain visited set would
        # truncate diamonds: a node first reached with 0 remaining hops was
        # never expanded again when a shorter path reached it with budget
        # to spare (e.g. a→b→c, a→c, c→d at depth 2 lost c→d and d).
        best_remaining: dict[str, int] = {}

        def _visit(mid: str, remaining: int) -> None:
            prev = best_remaining.get(mid)
            if prev is not None and prev >= remaining:
                return
            best_remaining[mid] = remaining
            mem = nodes.get(mid)
            if mem is None:
                fetched = known.get(mid)
                if fetched is None:
                    return
                nodes[mid] = mem = fetched
            if remaining > 0:
                for lnk in mem.links:
                    edge = (mid, lnk.to, lnk.rel)
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        edges.append(edge)
                    _visit(lnk.to, remaining - 1)

        for mid in memory_ids:
            _visit(mid, depth)

        return Graph(nodes=nodes, edges=edges)

    def export(
        self,
        path: str | Path,
        *,
        include_vectors:    bool = True,
        include_superseded: bool = False,
        types: Iterable[MemoryType] | None = None,
        tags:  Iterable[str]        | None = None,
        since: float | None         = None,
    ) -> "ExportSummary":
        """Stream the collection to a gzipped JSONL `.ahkai` file.

        See docs/DESIGN.md §19 for the format. Memories are written in
        ``created_at`` ascending order so two exports of the same store
        produce byte-identical files modulo the header timestamp.
        """
        self.flush_touches()  # the file carries stored metadata, bumps included
        self._metric_calls["export"] += 1
        types_set = set(types) if types else None
        tags_set  = set(tags)  if tags  else None
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        total = self.collection.count()
        include = ["documents", "metadatas"]
        if include_vectors:
            include = ["documents", "metadatas", "embeddings"]
        if not total:
            res = {"ids": [], "documents": [], "metadatas": [], "embeddings": None}
        else:
            try:
                res = self.collection.get(include=include)
            except Exception as exc:  # noqa: BLE001 — degrade, don't lose the backup
                # Asking for embeddings makes Chroma open its HNSW vector
                # segment, which fails outright when the segment files are
                # corrupt or missing on disk ("Error creating hnsw segment
                # reader: Nothing found on disk"). Documents and metadata live
                # in the separate sqlite segment and are the source of truth —
                # vectors are derived — so retry without vectors and write an
                # honest include_vectors=False archive that import_ re-embeds.
                if not include_vectors:
                    raise
                warnings.warn(
                    f"export(): could not read vectors from collection "
                    f"{self.collection_name!r} ({exc}); exporting without "
                    f"vectors — import will re-embed",
                    UserWarning,
                    stacklevel=2,
                )
                include_vectors = False
                res = self.collection.get(include=["documents", "metadatas"])

        ids   = res.get("ids") or []
        docs  = res.get("documents") or []
        metas = res.get("metadatas") or []
        raw   = res.get("embeddings")
        embs  = [] if raw is None else [list(e) for e in raw]

        memories = [self._record(i, d, m) for i, d, m in zip(ids, docs, metas)]
        idx = sorted(range(len(memories)), key=lambda k: memories[k].created_at)

        # Filter
        kept: list[int] = []
        for k in idx:
            m = memories[k]
            if not include_superseded and m.superseded_by:
                continue
            if types_set is not None and m.type not in types_set:
                continue
            if tags_set is not None and not (set(m.tags) & tags_set):
                continue
            if since is not None and m.created_at < since:
                continue
            kept.append(k)

        header = {
            "format":      EXPORT_FORMAT,
            "version":     EXPORT_VERSION,
            "exported_at": t0,
            "source": {
                "collection":      self.collection_name,
                "embedding_model": self._embedding_identity(),
                "embedding_dim":   (len(embs[0]) if embs else 0),
                "count":           len(kept),
            },
            "options": {
                "include_vectors":    include_vectors,
                "include_superseded": include_superseded,
                "types": sorted(types_set) if types_set else None,
                "tags":  sorted(tags_set)  if tags_set  else None,
                "since": since,
            },
        }

        with gzip.open(out_path, "wt", encoding="utf-8") as f:
            f.write(json.dumps(header, separators=(",", ":")) + "\n")
            for k in kept:
                m = memories[k]
                row: dict[str, Any] = {
                    "id":   m.id,
                    "text": m.text,
                    "meta": m.to_dict(),
                }
                if include_vectors and k < len(embs):
                    row["vector"] = embs[k]
                f.write(json.dumps(row, separators=(",", ":")) + "\n")

        size = out_path.stat().st_size
        self._journal("export", "", meta={
            "path": str(out_path), "count": len(kept), "bytes": size,
        })
        return ExportSummary(
            path=out_path, count=len(kept), bytes=size,
            elapsed=time.time() - t0, vectors_included=include_vectors,
        )

    def rebuild_vectors(
        self,
        *,
        batch_size: int = 128,
        backup_path: str | Path | None = None,
    ) -> "RebuildSummary":
        """Re-embed every memory, rebuilding the collection's vector index.

        This repairs a :class:`VectorIndexError`. Documents and metadata come
        from Chroma's sqlite segment, which survives the loss of the vector
        segment, so ids, text, tags, links, importance, timestamps and
        supersession are all carried over unchanged — only the embeddings are
        regenerated, with whatever embedder this store is configured with. A
        rebuild is therefore also how you re-embed a collection after changing
        embedding models.

        Rebuilding replaces the Chroma collection, so the surviving rows are
        first written to a vectorless ``.ahkai`` archive (defaulting to beside
        the store) and that archive is deleted only once the rebuild
        succeeds. If the rebuild fails part-way the archive is kept and named
        on the returned summary, so the text is never left with nowhere to be
        recovered from.
        """
        if self.read_only:
            raise ReadOnlyError("a read-only store cannot be rebuilt")
        self.flush_touches()  # rows are re-added from stored metadata
        t0 = time.time()
        rows = self.collection.get(include=["documents", "metadatas"])
        ids   = list(rows.get("ids") or [])
        docs  = list(rows.get("documents") or [])
        metas = list(rows.get("metadatas") or [])

        bpath = Path(backup_path) if backup_path is not None else (
            Path(self.path).parent / f"{self.collection_name}.rebuild.ahkai")
        if bpath.exists():
            # A leftover archive is what a previous, FAILED rebuild kept as the
            # only copy of the text. Exporting over it would replace that copy
            # with the (now empty or partial) collection and then delete it on
            # "success" — silently losing every memory the first run dropped.
            raise VectorIndexError(
                f"a rebuild backup archive already exists at {bpath}; it may be "
                f"the only copy of memories a previous rebuild dropped. Restore "
                f"it with import_({str(bpath)!r}, on_conflict='overwrite') or "
                f"move it aside, then retry rebuild_vectors()"
            )
        # include_vectors=False both keeps the archive readable when the
        # vectors are exactly what is unreadable, and makes import_ re-embed
        # if this archive is ever the thing a recovery has to fall back on.
        self.export(bpath, include_vectors=False, include_superseded=True)

        name = self.collection_name
        try:
            self.client.delete_collection(name)
            self.collection = self.client.get_or_create_collection(
                name=name,
                embedding_function=self._chroma_ef,
                metadata={"hnsw:space": "cosine"},
            )
            step = max(batch_size, 1)
            for start in range(0, len(ids), step):
                self.collection.add(
                    ids=ids[start:start + step],
                    documents=docs[start:start + step],
                    metadatas=metas[start:start + step],
                )
            rebuilt = self.collection.count()
            if rebuilt != len(ids):
                raise RuntimeError(
                    f"rebuilt collection holds {rebuilt} rows, expected {len(ids)}")
        except Exception as exc:
            # The archive is now the only copy of anything the rebuild dropped.
            raise VectorIndexError(
                f"rebuilding the vector index of {name!r} failed part-way; "
                f"the memories were archived first and that archive was kept "
                f"at {bpath} — restore it with "
                f"import_({str(bpath)!r}, on_conflict='overwrite')"
            ) from exc

        with suppress(OSError):
            bpath.unlink()
        self._record_embedder_identity(rewrite=True)
        # Content is unchanged, so this is journaled as its own op rather than
        # as a wipe-and-rewrite: `nuke` would make state_at() clear its
        # reconstructed state, and per-row entries would fabricate a history
        # of writes that never happened. Replay ignores an op it does not
        # know, which is exactly right for one that preserves every row.
        self._journal("rebuild_vectors", "", meta={"count": len(ids)})
        return RebuildSummary(count=len(ids), elapsed=time.time() - t0,
                              backup=bpath)

    def import_(
        self,
        path: str | Path,
        *,
        on_conflict: Literal["skip", "overwrite", "rename", "error"] = "skip",
        regenerate_vectors: bool = False,
        dry_run: bool = False,
    ) -> "ImportSummary":
        """Load memories from an ``.ahkai`` file (gzipped JSONL).

        On embedding-model mismatch, raises ``ImportError`` unless
        *regenerate_vectors=True* (re-embeds text on the way in).
        """
        _validate_choice(on_conflict, IMPORT_POLICIES, "on_conflict")
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(in_path)

        self._metric_calls["import"] += 1
        summary = ImportSummary()
        collisions: list[tuple[str, str]] = []

        with gzip.open(in_path, "rt", encoding="utf-8") as f:
            # An .ahkai file is caller-supplied data, so every way it can be
            # wrong has to read as one kind of error. Decompression failures
            # are OSError (BadGzipFile) / EOFError (truncated mid-stream) and
            # used to escape as themselves: pointing `houkai import` at a
            # plain .json printed a raw traceback where every other corruption
            # printed one clean line, and the HTTP route answered 500.
            try:
                header_line = f.readline()
            except (OSError, EOFError) as e:
                raise ImportError(
                    f"{in_path}: not a gzipped ai-houkai export ({e})") from e
            if not header_line:
                raise ImportError(f"{in_path}: empty file")
            try:
                header = json.loads(header_line)
            except json.JSONDecodeError as e:
                raise ImportError(f"{in_path}: not an ai-houkai export ({e})")
            if header.get("format") != EXPORT_FORMAT:
                raise ImportError(f"{in_path}: missing/bad format header")
            if int(header.get("version", 0)) > EXPORT_VERSION:
                raise ImportError(
                    f"{in_path}: written by ai-houkai with version "
                    f"{header['version']} > reader version {EXPORT_VERSION}"
                )
            src = header.get("source") or {}
            src_model = src.get("embedding_model")
            src_dim   = int(src.get("embedding_dim") or 0)
            opts = header.get("options") or {}
            # A vectorless export (include_vectors=False) re-embeds on import
            # regardless of which model wrote it, so a model mismatch only
            # matters when the file actually carries vectors.
            file_has_vectors = bool(opts.get("include_vectors", True)) and src_dim > 0

            store_model = self._embedding_identity()
            model_mismatch = bool(src_model and src_model != store_model)
            store_dim: int | None = None  # looked up at most once per import
            if file_has_vectors and not model_mismatch and not regenerate_vectors:
                # Same label is not proof of the same space (e.g. a renamed
                # model); a dimension clash would make every later recall fail.
                store_dim = self._store_embedding_dim()
                if store_dim and store_dim != src_dim:
                    model_mismatch = True
                    store_model = f"{store_model} (dim {store_dim} vs file dim {src_dim})"
            if model_mismatch and file_has_vectors and not regenerate_vectors:
                raise ImportError(
                    f"embedding model mismatch (file: {src_model!r}, "
                    f"store: {store_model!r}) — pass "
                    f"regenerate_vectors=True to re-embed on import"
                )
            use_vectors = not model_mismatch and file_has_vectors

            # Parse every row up front so an on_conflict="error" run can
            # detect ALL collisions before the first write — an aborted
            # import must leave the store untouched.
            rows: list[dict[str, Any]] = []
            try:
                lineno = 1
                while True:
                    # Bounded reads: a file of a few MB can inflate to a single
                    # gigabyte-long "line" (gzip bomb), which `for line in f`
                    # would materialise whole.
                    line = f.readline(IMPORT_MAX_LINE_CHARS + 1)
                    if not line:
                        break
                    lineno += 1
                    if len(line) > IMPORT_MAX_LINE_CHARS:
                        raise ImportError(
                            f"{in_path}: line {lineno} is longer than "
                            f"{IMPORT_MAX_LINE_CHARS} characters — not an "
                            f"ai-houkai export row")
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        summary.errors.append(
                            (f"line:{lineno}", f"bad json: {e}"))
            except (OSError, EOFError) as e:
                # A stream that stops mid-member: the header read fine, so the
                # file IS an export — it is just truncated. Same error class as
                # every other unusable archive.
                raise ImportError(f"{in_path}: truncated archive ({e})") from e

        if on_conflict == "error":
            seen_ids: set[str] = set()
            for row in rows:
                meta = row.get("meta") or {}
                rid = str(row.get("id") or meta.get("id") or "")
                existing = self.get(rid) if rid else None
                if existing is not None:
                    collisions.append((rid, existing.text[:80]))
                elif rid in seen_ids:
                    collisions.append((rid, "(duplicate id within import file)"))
                seen_ids.add(rid)
            if collisions:
                head = collisions[:10]
                raise ImportConflictError(
                    f"{len(collisions)} id collision(s) on import; "
                    f"first: {head}", collisions=collisions,
                )

        renames: dict[str, str] = {}
        written_ids: list[str] = []
        # Every carried vector must match the store's space; one of the wrong
        # length poisoned the collection (every later query raised).
        if use_vectors:
            if store_dim is None:
                store_dim = self._store_embedding_dim()
            vector_dim = store_dim or src_dim
        else:
            vector_dim = 0
        # Before the per-row error handling, which would file a refused store
        # under every row instead of raising.
        if not dry_run:
            self._ensure_embedder_identity()
        with self.as_actor("import"):
            self._import_rows(
                rows, on_conflict=on_conflict, use_vectors=use_vectors,
                vector_dim=vector_dim, dry_run=dry_run, summary=summary,
                collisions=collisions, renames=renames, written_ids=written_ids,
            )
            # A renamed row changes its id, but the rest of the file still
            # references the old one — which now resolves to the pre-existing
            # memory that caused the collision. Left alone, every such link
            # (and superseded_by) silently points at an unrelated row, so
            # re-point them at the rename target.
            if renames and not dry_run:
                self._remap_imported_refs(written_ids, renames)

        if on_conflict == "error" and collisions:  # pragma: no cover — pre-scan
            head = collisions[:10]                 # above should catch these
            raise ImportConflictError(
                f"{len(collisions)} id collision(s) on import; "
                f"first: {head}", collisions=collisions,
            )
        # Any row written without a vector was re-embedded by the collection —
        # either the models mismatched or the file carried no vectors at all.
        wrote = summary.imported + summary.overwritten + summary.renamed
        summary.vectors_regenerated = not use_vectors and wrote > 0
        return summary

    _IMPORT_BATCH = 256

    def _import_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        on_conflict: str,
        use_vectors: bool,
        vector_dim: int,
        dry_run: bool,
        summary: "ImportSummary",
        collisions: list[tuple[str, str]],
        renames: dict[str, str],
        written_ids: list[str],
    ) -> None:
        """Import *rows* in chunks: one existence read per chunk and one write
        per (add/upsert, with/without vectors) group, instead of a ``get`` and
        an ``add`` per row — a 180-row restore made 360 vector-store calls and
        took ~15 s. Outcomes match the old row-at-a-time import: rows are
        decided in file order, a later duplicate id sees the earlier
        row as existing, and a group whose batched write fails is retried row
        by row so each failure is recorded against its own row."""
        written_now: set[str] = set()  # ids this import has written so far
        for start in range(0, len(rows), self._IMPORT_BATCH):
            chunk = rows[start:start + self._IMPORT_BATCH]
            prepared: list[tuple[str, Memory, list[float] | None]] = []
            for row in chunk:
                try:
                    item = self._prepare_import_row(row, use_vectors, vector_dim, summary)
                except Exception as e:  # pragma: no cover — defensive
                    summary.errors.append((str(row.get("id", "?")), str(e)))
                    continue
                if item is not None:
                    prepared.append((str(row.get("id", "?")), *item))
            ids = list(dict.fromkeys(m.id for _, m, _ in prepared))
            existing: dict[str, str] = {}
            if ids:
                got = self.collection.get(ids=ids, include=["documents"])
                existing = dict(zip(got.get("ids") or [], got.get("documents") or []))

            pending: list[tuple[str, Memory, list[float] | None, str]] = []
            pending_ids: set[str] = set()

            def flush() -> None:
                if pending:
                    written_ids.extend(self._write_imported(pending, summary))
                    pending.clear()
                    pending_ids.clear()

            for label, mem, vector in prepared:
                if mem.id not in existing and mem.id not in written_now:
                    action = "add"
                elif on_conflict == "skip":
                    summary.skipped += 1
                    continue
                elif on_conflict == "error":
                    collisions.append((mem.id, (existing.get(mem.id) or "")[:80]))
                    summary.skipped += 1
                    continue
                elif on_conflict == "rename":
                    old_id = mem.id
                    mem.id = str(uuid.uuid4())
                    renames[old_id] = mem.id
                    # A second copy of a tracked chunk is not part of the source.
                    mem.chunk_index = -1
                    action = "rename"
                else:
                    action = "overwrite"
                if dry_run:
                    if action == "add":
                        summary.imported += 1
                    elif action == "rename":
                        summary.renamed += 1
                    else:
                        summary.overwritten += 1
                    continue
                if mem.id in pending_ids:
                    flush()  # a single write call may not name an id twice
                pending.append((action, mem, vector, label))
                pending_ids.add(mem.id)
                written_now.add(mem.id)
            flush()

    def _prepare_import_row(
        self, row: dict[str, Any], use_vectors: bool, vector_dim: int,
        summary: "ImportSummary",
    ) -> tuple[Memory, list[float] | None] | None:
        """Validate one row into (memory, vector), or record in *summary* why
        it cannot be imported and return None."""
        meta = row.get("meta") or {}
        if not isinstance(meta, dict):
            summary.errors.append((str(row.get("id", "?")), "meta is not an object"))
            return None
        problem = _import_row_problem(row, meta)
        if problem:
            summary.errors.append((str(row.get("id") or meta.get("id") or "?"), problem))
            return None
        mem = Memory.from_dict({
            **meta,
            "id":   row.get("id") or meta.get("id"),
            "text": row.get("text") or meta.get("text", ""),
        })
        mem.importance = min(max(mem.importance, 0.0), 1.0)
        vector = row.get("vector") if use_vectors else None
        if vector is not None and not _usable_vector(vector, vector_dim):
            # Refused, not stored: in an empty collection the first vector
            # fixes the dimension, so one of the wrong length poisoned every
            # later write and query.
            summary.errors.append((mem.id, f"vector is not {vector_dim} finite numbers "
                                           f"(the store's dimension)"))
            return None
        return mem, vector

    def _write_imported(
        self,
        pending: list[tuple[str, Memory, list[float] | None, str]],
        summary: "ImportSummary",
    ) -> list[str]:
        """Write decided rows: adds before upserts (an overwrite of an id added
        earlier must land second), one call per (kind, has-vector) group; a
        group whose call fails is retried row by row. Returns the ids written."""
        groups: dict[tuple[str, bool], list[tuple[str, Memory, list[float] | None, str]]] = {}
        for item in pending:
            kind = "upsert" if item[0] == "overwrite" else "add"
            groups.setdefault((kind, item[2] is not None), []).append(item)
        written: list[str] = []
        for kind in ("add", "upsert"):
            write = self.collection.upsert if kind == "upsert" else self.collection.add
            for has_vec in (True, False):
                items = groups.get((kind, has_vec))
                if not items:
                    continue

                def call(batch: list) -> None:
                    kwargs: dict[str, Any] = {
                        "ids":       [m.id for _, m, _, _ in batch],
                        "documents": [m.text for _, m, _, _ in batch],
                        "metadatas": [m.to_metadata() for _, m, _, _ in batch],
                    }
                    if has_vec:
                        kwargs["embeddings"] = [v for _, _, v, _ in batch]
                    with self._embeds():
                        write(**kwargs)

                try:
                    call(items)
                    done = items
                except Exception as failure:  # noqa: BLE001 — find the row(s) that fail
                    if _is_outage(failure):
                        # Every row would fail the same way, one request each,
                        # and the import would end as a success without them.
                        raise
                    done = []
                    for item in items:
                        try:
                            call([item])
                            done.append(item)
                        except Exception as e:  # noqa: BLE001
                            if _is_outage(e):
                                raise
                            summary.errors.append((item[3], str(e)))
                for action, mem, vector, _ in done:
                    self._journal("import", mem.id, after=mem.to_dict(),
                                  meta={"vectors_preserved": vector is not None})
                    if action == "add":
                        summary.imported += 1
                    elif action == "rename":
                        summary.renamed += 1
                    else:
                        summary.overwritten += 1
                    written.append(mem.id)
        return written

    def _remap_imported_refs(
        self, written_ids: list[str], renames: dict[str, str],
    ) -> None:
        """Re-point this import's links/superseded_by across renamed rows.

        Journaled as edits so state reconstruction sees the corrected graph,
        not the pre-remap ids the ``import`` entries recorded.
        """
        for start in range(0, len(written_ids), self._IMPORT_BATCH):
            got = self.collection.get(ids=written_ids[start:start + self._IMPORT_BATCH],
                                      include=["documents", "metadatas"])
            rows = map(self._record, got["ids"], got["documents"], got["metadatas"])
            changes = [(before, mem) for mem in rows
                       if (before := self._remap_one(mem, renames)) is not None]
            self._write_metadata([mem for _, mem in changes])
            for before, mem in changes:
                self._journal("edit", mem.id, before=before, after=mem.to_dict(),
                              meta={"import_remap": True})

    @staticmethod
    def _remap_one(mem: Memory, renames: dict[str, str]) -> dict[str, Any] | None:
        """Re-point *mem* in place; its former state, or None if unaffected."""
        before = mem.to_dict()
        changed = False
        new_links = []
        for lnk in mem.links:
            dst = renames.get(lnk.to, lnk.to)
            changed = changed or dst != lnk.to
            new_links.append(type(lnk)(to=dst, rel=lnk.rel))
        if mem.superseded_by in renames:
            mem.superseded_by = renames[mem.superseded_by]
            changed = True
        if not changed:
            return None
        mem.links = new_links
        return before

    def undo(self, entry: JournalEntry) -> bool:
        """Reverse a single journal entry where possible.

        Returns True on success, False if the entry is not undoable or the
        target state has already diverged in a way that makes undo unsafe.
        """
        if entry.scope != self.journal.scope:
            return False
        if entry.op == "remember":
            ok = self.forget(entry.id)
            if ok:
                self._journal("undo", entry.id,
                              meta={"of": entry.ts, "of_op": entry.op})
            return ok

        if entry.op == "forget":
            if entry.before is None:
                return False
            if self.get(entry.id) is not None:
                return False  # id already exists, refuse to clobber
            mem = Memory.from_dict(entry.before)
            with self._embeds():
                self.collection.add(
                    ids=[mem.id],
                    documents=[mem.text],
                    metadatas=[mem.to_metadata()],
                )
            # `trash` deletes through `forget`, so undoing that entry brings the
            # row back — and a trash entry for a live memory is a recovery point
            # that recovers nothing, while making `trash_restore` a silent no-op
            # on the newer row. Drop it. A plain forget has nothing to drop.
            self.trash_purge(mem.id)
            self._journal("undo", mem.id, after=mem.to_dict(),
                          meta={"of": entry.ts, "of_op": entry.op})
            return True

        if entry.op == "edit":
            if entry.before is None or entry.after is None:
                return False
            current = self.get(entry.id)
            if current is None:
                return False  # memory has since been forgotten
            # Refuse when the memory changed after this edit (a later edit,
            # supersede, link, …) — blindly restoring `before` would clobber
            # that newer state. Access tracking is volatile (any recall bumps
            # it) and is restored from `before` anyway, so ignore it here.
            volatile = ("last_accessed", "access_count", "chunk_index")
            current_state = {k: v for k, v in current.to_dict().items()
                             if k not in volatile}
            after_state = {k: v for k, v in entry.after.items()
                           if k not in volatile}
            if current_state != after_state:
                return False
            restored = Memory.from_dict(entry.before)
            restored.chunk_index = current.chunk_index
            # Always pass documents: the edit may have changed the text, and
            # re-embedding unchanged text is harmless.
            with self._embeds():
                self.collection.update(
                    ids=[entry.id],
                    documents=[restored.text],
                    metadatas=[restored.to_metadata()],
                )
            self._journal("undo", entry.id,
                          before=current.to_dict(), after=restored.to_dict(),
                          meta={"of": entry.ts, "of_op": entry.op})
            return True

        if entry.op == "supersede":
            # Only reverse the supersession this entry made: a later
            # supersede by a different row is newer state, not ours to undo.
            current = self.get(entry.id)
            new_id = (entry.meta or {}).get("new_id")
            if current is None or (new_id and current.superseded_by != new_id):
                return False
            ok = self.restore(entry.id)
            if ok:
                self._journal("undo", entry.id,
                              meta={"of": entry.ts, "of_op": entry.op})
            return ok

        if entry.op == "restore":
            superseder = entry.meta.get("superseder_id")
            if not superseder or self.get(superseder) is None:
                return False
            if self.get(entry.id) is None:
                return False  # restored memory has since been forgotten
            self.supersede(old_id=entry.id, new_id=superseder)
            self._journal("undo", entry.id,
                          meta={"of": entry.ts, "of_op": entry.op})
            return True

        if entry.op == "link":
            removed = self._unlink_raw(
                entry.meta.get("src_id", entry.id),
                entry.meta.get("dst_id", ""),
                entry.meta.get("rel"),
            )
            if removed:
                self._journal("undo", entry.id,
                              meta={"of": entry.ts, "of_op": entry.op})
            return bool(removed)

        if entry.op == "unlink":
            src = entry.meta.get("src_id", entry.id)
            dst = entry.meta.get("dst_id", "")
            # A rel=None unlink may have removed several differently-typed
            # edges; meta["removed_rels"] records them. Entries written
            # before that field existed fall back to the single rel.
            rels = entry.meta.get("removed_rels") \
                or [entry.meta.get("rel") or "related"]
            added_any = False
            try:
                for r in rels:
                    if self._link_raw(src, dst, r):
                        added_any = True
            except KeyError:
                return False  # an endpoint has since been forgotten
            if added_any:
                self._journal("undo", entry.id,
                              meta={"of": entry.ts, "of_op": entry.op})
            return added_any

        # reflect / decay / import / export / undo themselves: not undoable
        return False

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
        return self._find_by_content_hash(content_hash(clean))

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
            self.collection.update(ids=ids, metadatas=[
                {"last_accessed": pending[i][0], "access_count": pending[i][1]}
                for i in ids])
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
                self.flush_touches()
            return
        ids: list[str] = []
        metas: list[dict[str, Any]] = []
        for mem in mems:
            mem.last_accessed = now
            mem.access_count += 1
            ids.append(mem.id)
            metas.append(mem.to_metadata())
        self.collection.update(ids=ids, metadatas=metas)

    @staticmethod
    def _emb_map(res: dict) -> dict[str, list[float]]:
        """Build {id: embedding} from a Chroma query result (when embeddings
        were requested)."""
        raw = res.get("embeddings")
        if raw is None:
            return {}
        ids = res["ids"][0]
        embs = raw[0]
        # A row can carry no vector (the lexical union appends whatever the
        # backend hands back). Omit it rather than storing None: every consumer
        # already treats a missing id as "no embedding", while a None would turn
        # into a TypeError the moment it was measured.
        return {ids[i]: list(embs[i]) for i in range(len(ids))
                if i < len(embs) and embs[i] is not None}

    def vector_index_ok(self) -> bool:
        """True when this collection's vector index can still answer queries.

        A collection that lost its vector segment counts and lists its
        memories exactly as before, so asking is the only cheap way to learn
        that :meth:`recall` would raise :class:`VectorIndexError` before
        putting a query to it — which is what makes a sweep over many
        collections possible without re-embedding the healthy ones. An empty
        collection is healthy: there is nothing to index.
        """
        return not self._vector_index_lost()

    # Messages Chroma raises (unwrapped) from a nearest-neighbour query when the
    # vector segment on disk is missing or corrupted rather than merely empty.
    _INDEX_FAILURE_MARKERS = ("hnsw segment", "Nothing found on disk",
                              "Error finding id")

    def _vector_query(self, **kwargs: Any) -> dict[str, Any]:
        """``collection.query`` with an unreadable index reported as
        :class:`VectorIndexError`, like the empty-result case below. A missing
        segment ("Error creating hnsw segment reader: Nothing found on disk")
        or a truncated one ("Error finding id") used to escape as Chroma's
        internal error, which callers could only recognise by string-matching."""
        texts = kwargs.get("query_texts")
        if texts is not None and len(texts) == 1 and getattr(self, "_chroma_ef", None) is not None:
            # Embed through the shared cache instead of letting Chroma embed
            # the same text again for every collection (and every refetch).
            kwargs = dict(kwargs)
            kwargs.pop("query_texts")
            kwargs["query_embeddings"] = [self._query_embedding(texts[0])]
        try:
            return self.collection.query(**kwargs)
        except Exception as e:  # noqa: BLE001 — re-raised unless it is the index
            if any(m in str(e) for m in self._INDEX_FAILURE_MARKERS):
                raise VectorIndexError(
                    f"collection {self.collection_name!r}: its vector index is "
                    f"unreadable ({e}); call rebuild_vectors() to rebuild it "
                    f"from the stored text") from e
            raise

    def _query_embedding(self, text: str) -> list[float]:
        """The query-path embedding of *text*, cached across stores sharing
        this store's embedder."""
        return self._query_embeddings([text])[0]

    def _query_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        """:meth:`_query_embedding` for several texts, in one embedder call."""
        self._ensure_embedder_identity()
        return self._check_width(
            _cached_query_embeddings(self._embed_fn, self._chroma_ef, texts))

    def _document_vectors(self, texts: Sequence[str]) -> list[list[float]]:
        """*texts* embedded the way a write embeds them, in one call.

        For a write that also scans for conflicts: the same vectors serve both,
        so each text is paid for once.
        """
        self._ensure_embedder_identity()
        vectors = [[float(x) for x in v] for v in self._chroma_ef(input=list(texts))]
        if len(vectors) != len(texts):
            raise ValueError(f"the embedder returned {len(vectors)} vectors for "
                             f"{len(texts)} texts")
        return self._check_width(vectors)

    def _check_width(self, vectors: list[list[float]]) -> list[list[float]]:
        record = getattr(self, "_identity_record", None)
        if record is not None and not self._allow_embedder_mismatch:
            for vec in vectors:
                if len(vec) != record.dimension:
                    self._embedder_mismatch(record.identity, record.dimension, len(vec))
        return vectors

    def _vector_index_lost(self) -> bool:
        """True when the collection holds text but has no readable vectors —
        the signature of a vector segment that went missing.

        Only consulted after a query came back empty, so it costs nothing on
        the path that found results. Asking for one row's embedding is
        deliberately not a second nearest-neighbour query: it needs no
        embedding of the query text, and it distinguishes a where-clause that
        legitimately matched nothing (the row comes back) from an index that
        can no longer match anything (the read fails, or answers with no
        vector at all).
        """
        try:
            probe = self.collection.get(limit=1, include=["embeddings"])
        except Exception:  # noqa: BLE001 — an unreadable vector segment is the answer
            return True
        if not probe.get("ids"):
            return False  # an empty store, not a damaged one (no count() needed)
        embeddings = probe.get("embeddings")
        return embeddings is None or len(embeddings) == 0

    def _get_with_vectors(self, *, include: list[str], **kwargs: Any) -> dict[str, Any]:
        """``collection.get`` for a read that needs embeddings.

        Only the vector segment can be missing while the text is fine, so a
        failure here says something specific — the index needs rebuilding, not
        that the store is down. Raise that rather than letting Chroma's
        internal error reach the caller unlabelled.
        """
        try:
            return self.collection.get(include=include, **kwargs)
        except Exception as exc:  # noqa: BLE001 — any backend failure here is the index
            raise VectorIndexError(
                f"could not read vectors from collection "
                f"{self.collection_name!r} ({exc}); the vector index is "
                f"missing or out of sync — call rebuild_vectors() to rebuild "
                f"it from the stored text"
            ) from exc

    def _emb_for_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Fetch stored embeddings for specific ids — used to run MMR / dedup
        over graph-expanded nodes that were not part of the query result and so
        carry no embedding from it."""
        if not ids:
            return {}
        res = self._get_with_vectors(ids=ids, include=["embeddings"])
        got = res.get("ids") or []
        embs = res.get("embeddings")
        if embs is None:
            return {}
        return {got[i]: list(embs[i]) for i in range(len(got)) if i < len(embs)}

    def _mmr_select(
        self,
        scored: list[tuple[Memory, float]],
        k: int,
        emb_by_id: dict[str, list[float]],
        diversity: float | None,
        dedup_threshold: float | None,
    ) -> list[tuple[Memory, float]]:
        """Re-select up to *k* results balancing relevance and novelty (MMR) and/or
        hard-dropping near-duplicates of already-selected results.

        ``diversity`` (λ): score = λ·relevance − (1−λ)·max_cosine_to_selected.
        ``dedup_threshold``: skip a candidate whose cosine to any selected
        result is ≥ the threshold. With neither set this is a plain top-k.
        """
        lam = diversity
        # Min-max normalize relevance to [0,1] so the MMR trade-off is on the
        # same scale as the cosine novelty penalty. Critical for RRF scores
        # (which live around 1/rrf_k ≈ 0.016, so without this the novelty term
        # would dominate and scramble the order); a harmless uniform rescale for
        # the already-[0,1] weighted scores.
        rel_vals = [s for _, s in scored]
        lo = min(rel_vals) if rel_vals else 0.0
        hi = max(rel_vals) if rel_vals else 1.0
        span = hi - lo

        def _rel(s: float) -> float:
            return (s - lo) / span if span > 1e-12 else 1.0

        selected: list[tuple[Memory, float]] = []
        sel_embs: list[list[float]] = []
        pool = list(scored)
        while pool and len(selected) < k:
            best_idx = -1
            best_val: float | None = None
            for idx, (mem, score) in enumerate(pool):
                emb = emb_by_id.get(mem.id)
                max_sim = (
                    max((_cosine_sim(emb, e) for e in sel_embs), default=0.0)
                    if emb is not None else 0.0
                )
                if (dedup_threshold is not None and sel_embs and emb is not None
                        and max_sim >= dedup_threshold):
                    continue
                if lam is not None:
                    val = lam * _rel(score) - (1.0 - lam) * max_sim
                else:
                    val = score
                if best_val is None or val > best_val:
                    best_val = val
                    best_idx = idx
            if best_idx < 0:
                break  # every remaining candidate was a near-duplicate
            mem, score = pool.pop(best_idx)
            selected.append((mem, score))
            emb = emb_by_id.get(mem.id)
            if emb is not None:
                sel_embs.append(emb)
        return selected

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
            if candidate.type != mem.type:
                continue
            if sim < threshold:
                continue
            # Tag overlap guard
            if mem.tags and candidate.tags and not (set(mem.tags) & set(candidate.tags)):
                continue
            cfn = contradiction_fn or self._contradiction_fn
            if (mem.polarity != 0 and candidate.polarity != 0
                    and mem.polarity != candidate.polarity):
                kind, reason = "contradiction", "polarity_diff"
            elif _negation_diff(mem.text, candidate.text):
                kind, reason = "contradiction", "negation_diff"
            elif cfn and cfn(mem, candidate):
                kind, reason = "contradiction", "custom_fn"
            else:
                kind, reason = "duplicate", "similarity"
            conflicts.append(Conflict(
                a=mem, b=candidate,
                similarity=round(sim, 4),
                kind=kind, reason=reason,
            ))
        return conflicts

    def _recency(self, mem: Memory, w: HybridWeights, now: float) -> float:
        basis = mem.created_at if w.recency_basis == "created" else mem.last_accessed
        age_d = max(0.0, (now - basis) / 86_400.0)
        return math.exp(-w.decay_rate * age_d)

    def _apply_reranker(
        self,
        reranker: "Reranker",
        query: str,
        scored: list[tuple[Memory, float]],
        explanations: dict | None,
    ) -> list[tuple[Memory, float]]:
        """Rescore the first-stage candidate pool with *reranker* and re-sort.

        The reranker returns one score per candidate (same order); that score
        replaces the blended first-stage score. In explain mode each memory's
        breakdown gains a ``rerank`` block recording the first-stage score/rank
        and the new score/rank, so the reordering stays auditable.
        """
        mems = [mem for mem, _ in scored]
        rer_scores = list(reranker(query, mems))
        if len(rer_scores) != len(mems):
            raise ValueError(
                f"reranker returned {len(rer_scores)} scores for "
                f"{len(mems)} candidate(s)"
            )
        reranked = [(mem, float(s)) for mem, s in zip(mems, rer_scores)]
        if explanations is not None:
            for first_rank, (mem, first_score) in enumerate(scored):
                entry = explanations.setdefault(mem.id, {})
                entry["rerank"] = {
                    "first_stage_score": round(first_score, 4),
                    "first_stage_rank": first_rank,
                }
        reranked.sort(key=lambda x: x[1], reverse=True)
        if explanations is not None:
            for new_rank, (mem, new_score) in enumerate(reranked):
                rr = explanations.setdefault(mem.id, {}).setdefault("rerank", {})
                rr["score"] = round(new_score, 4)
                rr["rank"] = new_rank
        return reranked

    def _semantic_filter(
        self,
        res: dict,
        tag: str | None,
        include_superseded: bool,
        polarity_weight: float = 0.0,
        min_cosine: float | None = None,
        explanations: dict | None = None,
    ) -> list[tuple[Memory, float]]:
        out: list[tuple[Memory, float]] = []
        for mid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0],
            res["metadatas"][0], res["distances"][0],
        ):
            mem = self._record(mid, doc, meta)
            if tag and tag not in mem.tags:
                continue
            if not include_superseded and mem.superseded_by:
                continue
            cosine = 1.0 - dist
            if min_cosine is not None and cosine < min_cosine:
                continue
            score = cosine + polarity_weight * mem.polarity
            if explanations is not None:
                explanations[mem.id] = {
                    "mode": "semantic", "cosine": round(cosine, 4),
                    "polarity": mem.polarity, "score": round(score, 4),
                }
            out.append((mem, score))
        if polarity_weight:
            out.sort(key=lambda x: x[1], reverse=True)
        return out

    def _hybrid_score(
        self,
        res: dict,
        query: str,
        tag: str | None,
        include_superseded: bool,
        weights: HybridWeights | None,
        min_cosine: float | None = None,
        explanations: dict | None = None,
    ) -> list[tuple[Memory, float]]:
        w = weights or self._hybrid_weights or HybridWeights()
        docs = res["documents"][0]
        bm25 = _bm25_score_pool(query, docs)
        now  = time.time()

        # When the query produces no lexical signal at all (e.g. a non-Latin or
        # all-stopword query that matches no document term), drop the lexical
        # weight and renormalise the remaining core weights so scores are not
        # artificially depressed and stay comparable.
        cw, lw, rw, iw = w.cosine, w.lexical, w.recency, w.importance
        if lw > 0 and not any(s > 0 for s in bm25):
            core = cw + lw + rw + iw
            # Only renormalise when other signals exist to absorb the lexical
            # weight; for a lexical-only config there is nothing to scale into,
            # so leave the weights untouched rather than zeroing them all.
            if core > lw:
                scale = core / (core - lw)
                cw, rw, iw, lw = cw * scale, rw * scale, iw * scale, 0.0

        candidates: list[tuple[Memory, float]] = []
        for i, (mid, doc, meta, dist) in enumerate(zip(
            res["ids"][0], res["documents"][0],
            res["metadatas"][0], res["distances"][0],
        )):
            mem = self._record(mid, doc, meta)
            if tag and tag not in mem.tags:
                continue
            if not include_superseded and mem.superseded_by:
                continue
            cosine  = 1.0 - dist
            if min_cosine is not None and cosine < min_cosine:
                continue
            lexical = bm25[i] if i < len(bm25) else 0.0
            recency = self._recency(mem, w, now)
            score   = (cw * cosine + lw * lexical
                       + rw * recency + iw * mem.importance
                       + w.polarity_weight * mem.polarity)
            if explanations is not None:
                explanations[mem.id] = {
                    "mode": "hybrid", "fusion": "weighted",
                    "cosine": round(cosine, 4), "lexical": round(lexical, 4),
                    "recency": round(recency, 4),
                    "importance": round(mem.importance, 4), "polarity": mem.polarity,
                    "weights": {"cosine": round(cw, 4), "lexical": round(lw, 4),
                                "recency": round(rw, 4), "importance": round(iw, 4),
                                "polarity": w.polarity_weight},
                    "score": round(score, 4),
                }
            candidates.append((mem, score))

        # Graph-proximity term: spread activation from the candidates' base
        # relevance over the intra-pool link graph, then add ``graph`` × the
        # normalised spread. Skipped entirely (byte-identical) when graph == 0
        # or the pool has no internal edges.
        if w.graph > 0:
            spread = self._graph_spread(candidates)
            if spread:
                rescored: list[tuple[Memory, float]] = []
                for mem, score in candidates:
                    g = spread.get(mem.id, 0.0)
                    new_score = score + w.graph * g
                    if explanations is not None and mem.id in explanations:
                        e = explanations[mem.id]
                        e["graph"] = round(g, 4)
                        e["weights"]["graph"] = round(w.graph, 4)
                        e["score"] = round(new_score, 4)
                    rescored.append((mem, new_score))
                candidates = rescored

        if w.entity > 0:
            overlap = self._entity_overlap(query, [mem for mem, _ in candidates])
            for i, (share, names) in enumerate(overlap):
                mem, score = candidates[i]
                candidates[i] = (mem, score + w.entity * share)
                if explanations is not None and mem.id in explanations:
                    e = explanations[mem.id]
                    e["entity"], e["entities"] = round(share, 4), names
                    e["weights"]["entity"] = round(w.entity, 4)
                    e["score"] = round(candidates[i][1], 4)

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates

    def _entity_overlap(self, query: str,
                        mems: list[Memory]) -> list[tuple[float, list[str]]]:
        """Per memory, how much of the query's names it mentions; empty when
        the query names nothing the pool mentions."""
        wanted = self._entities_of(query, query=True)
        overlap = idf_overlap(wanted, [m.entities for m in mems]) if wanted else []
        return overlap if any(share for share, _ in overlap) else []

    def _rrf_score(
        self,
        res: dict,
        query: str,
        tag: str | None,
        include_superseded: bool,
        weights: HybridWeights | None,
        min_cosine: float | None = None,
        explanations: dict | None = None,
        rrf_k: int = 60,
    ) -> list[tuple[Memory, float]]:
        """Reciprocal Rank Fusion of the hybrid signals.

        Each signal (cosine, lexical, recency, importance) ranks the candidate
        pool independently; the fused score is ``Σ weight_s / (rrf_k + rank_s)``.
        Because it consumes only ordinal ranks it is scale-free — immune to the
        BM25 pool-normalisation magnitude and the cosine-vs-lexical scale
        mismatch that the weighted blend mixes. Polarity stays a tiny additive
        nudge. (Ranks are pool-relative, so scores are comparable across queries
        only for identically-pooled fan-outs, not arbitrary recalls.)
        """
        w = weights or self._hybrid_weights or HybridWeights()
        ids   = res["ids"][0]
        docs  = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        bm25  = _bm25_score_pool(query, docs)
        now   = time.time()

        rows: list[dict[str, Any]] = []
        for i in range(len(ids)):
            mem = self._record(ids[i], docs[i], metas[i])
            if tag and tag not in mem.tags:
                continue
            if not include_superseded and mem.superseded_by:
                continue
            cosine = 1.0 - dists[i]
            if min_cosine is not None and cosine < min_cosine:
                continue
            rows.append({
                "mem": mem, "cosine": cosine,
                "lexical": bm25[i] if i < len(bm25) else 0.0,
                "recency": self._recency(mem, w, now),
                "importance": mem.importance,
            })
        if not rows:
            return []

        n = len(rows)
        # Graph-proximity signal (rank-transformed like the others so it stays
        # scale-free): spread activation over the intra-pool link graph seeded
        # by cosine relevance. Only added when graph > 0 and the pool actually
        # has internal edges.
        signals = [
            ("cosine", w.cosine), ("lexical", w.lexical),
            ("recency", w.recency), ("importance", w.importance),
        ]
        if w.graph > 0:
            spread = self._graph_spread([(r["mem"], r["cosine"]) for r in rows])
            for r in rows:
                r["graph"] = spread.get(r["mem"].id, 0.0)
            if any(r["graph"] > 0 for r in rows):
                signals.append(("graph", w.graph))
        if w.entity > 0:
            overlap = self._entity_overlap(query, [r["mem"] for r in rows])
            for r, (share, names) in zip(rows, overlap):
                r["entity"], r["entities"] = share, names
            if overlap:
                signals.append(("entity", w.entity))
        ranks: dict[str, list[int]] = {}
        for name, wt in signals:
            if wt <= 0:
                continue
            order = sorted(range(n), key=lambda j: rows[j][name], reverse=True)
            r = [0] * n
            for pos, j in enumerate(order):
                r[j] = pos
            ranks[name] = r

        out: list[tuple[Memory, float]] = []
        for i, row in enumerate(rows):
            mem = row["mem"]
            score = 0.0
            contrib: dict[str, Any] = {}
            for name, wt in signals:
                if wt <= 0:
                    continue
                part = wt / (rrf_k + ranks[name][i])
                score += part
                contrib[name] = {"rank": ranks[name][i], "contribution": round(part, 6)}
            score += w.polarity_weight * mem.polarity / (rrf_k + 1)
            if explanations is not None:
                explanations[mem.id] = {
                    "mode": "hybrid", "fusion": "rrf", "rrf_k": rrf_k,
                    "polarity": mem.polarity, "signals": contrib,
                    "score": round(score, 6),
                }
            out.append((mem, score))
        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def _collect_expansion(
        self,
        out: list[tuple[Memory, float]],
        spec: ExpandSpec,
        include_superseded: bool,
        explanations: dict | None = None,
        *,
        seen_ids: set[str] | None = None,
        eligible: Callable[[Memory], bool] | None = None,
    ) -> list[tuple[Memory, float]]:
        """Breadth-first graph expansion honouring ``spec.depth`` (multi-hop) with
        a per-hop ``spec.decay`` applied to ``spec.score``. Returns only the
        newly-reached ``(memory, score)`` neighbours (not concatenated with
        *out*), so the caller decides whether to append them (``rerank=False``)
        or merge them into the scoring pool (``rerank=True``).

        ``seen_ids`` pre-populates the visited set: nodes in it are never
        re-reached (so their existing explain entries are left intact). The BFS
        still fans out from *out* — pass a superset of *out* to expand from the
        top-k while shielding the rest of an already-scored pool.
        """
        seen = set(seen_ids) if seen_ids is not None else set()
        seen |= {m.id for m, _ in out}
        extra: list[tuple[Memory, float]] = []
        added = 0
        frontier = [m for m, _ in out]
        for hop in range(1, spec.depth + 1):
            if added >= spec.cap or not frontier:
                break
            hop_score = spec.score * (spec.decay ** (hop - 1))
            next_frontier: list[Memory] = []
            targets = list(dict.fromkeys(
                lnk.to for src in frontier for lnk in src.links
                if lnk.rel in spec.rels and lnk.to not in seen))
            # Read ahead in blocks: usually one, yet a hub with a thousand links
            # is not loaded whole to keep the first few.
            block, read, near = max(4 * spec.cap, 32), 0, {}
            for src in frontier:
                if added >= spec.cap:
                    break
                for lnk in src.links:
                    if lnk.rel not in spec.rels:
                        continue
                    if lnk.to in seen:
                        continue
                    while lnk.to not in near and read < len(targets):
                        part = targets[read:read + block]
                        got = self.get_many(part)
                        near.update((i, got.get(i)) for i in part)
                        read += block
                    nb = near.get(lnk.to)
                    if nb is None:
                        continue
                    if not include_superseded and nb.superseded_by:
                        continue
                    seen.add(lnk.to)
                    if eligible is not None and not eligible(nb):
                        continue
                    extra.append((nb, hop_score))
                    if explanations is not None:
                        explanations[nb.id] = {
                            "source": "graph_expansion", "rel": lnk.rel,
                            "hop": hop, "score": round(hop_score, 4),
                        }
                    next_frontier.append(nb)
                    added += 1
                    if added >= spec.cap:
                        break
            frontier = next_frontier
        return extra

    def _nominate(
        self, res: dict, query: str, scored: list[tuple[Memory, float]], k: int,
        spec: ExpandSpec, score_pool: Callable[..., list[tuple[Memory, float]]],
        eligible: Callable[[Memory], bool], explanations: dict | None, need_emb: bool,
    ) -> list[tuple[Memory, float]]:
        """Pool plus the rows linked from its best *k*, each on its own merit.

        Linked rows join the query's result as if the vector search had
        returned them, and everything is scored together. They keep
        ``spec.score`` of what they earn (times ``spec.decay`` per further hop),
        and only the best ``spec.cap`` stay. *res* gains their rows.
        """
        found: dict[str, tuple[int, str]] = {}
        in_pool = {mem.id for mem, _ in scored}
        frontier = [mem for mem, _ in scored[:k]]
        for hop in range(1, spec.depth + 1):
            fresh = {lnk.to: lnk.rel for mem in frontier for lnk in mem.links
                     if lnk.rel in spec.rels and lnk.to not in in_pool
                     and lnk.to not in found}
            if not fresh:
                break
            got = self.collection.get(ids=list(fresh), include=["documents", "metadatas"])
            frontier = [m for m in map(self._record, got["ids"], got["documents"],
                                       got["metadatas"]) if eligible(m)]
            found.update((m.id, (hop, fresh[m.id])) for m in frontier)
        rows = self._get_with_vectors(
            ids=list(found), include=["documents", "metadatas", "embeddings"]) if found else {}
        if not rows or rows.get("embeddings") is None:
            return scored
        vectors = {mid: list(v) for mid, v in zip(rows["ids"], rows["embeddings"])
                   if v is not None}
        target = self._query_embedding(query)
        # A row the search returned but a filter dropped is already in there.
        present = set(res["ids"][0])
        for mid, doc, meta in zip(rows["ids"], rows["documents"], rows["metadatas"]):
            if mid in present or mid not in vectors:
                continue
            res["ids"][0].append(mid)
            res["documents"][0].append(doc)
            res["metadatas"][0].append(meta)
            res["distances"][0].append(1.0 - _cosine_sim(target, vectors[mid]))
            if need_emb:
                res["embeddings"][0].append(vectors[mid])
        primary, nominated = [], []
        for mem, score in score_pool(res, explanations):
            if mem.id not in found:
                primary.append((mem, score))
                continue
            hop, rel = found[mem.id]
            score *= spec.score * spec.decay ** (hop - 1)
            nominated.append((mem, score))
            if explanations is not None:
                explanations[mem.id].update(source="graph_expansion", rel=rel, hop=hop,
                                            score=round(score, 4))
        merged = primary + nominated[:spec.cap]
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged

    def _set_links(self, mem: Memory, targets: Iterable[str]) -> None:
        mem.links = [Link(to=t, rel="derived_from") for t in targets]

    def _refresh_links(self, memory_id: str, targets: Iterable[str]) -> None:
        """Make *targets* the memory's ``derived_from`` links; others stay."""
        mem = self.get(memory_id)
        before = mem.to_dict()
        others = [lnk for lnk in mem.links if lnk.rel != "derived_from"]
        self._set_links(mem, targets)
        mem.links += others
        if mem.to_dict() != before:
            self.collection.update(ids=[mem.id], metadatas=[mem.to_metadata()])
            self._journal("edit", mem.id, before=before, after=mem.to_dict())

    def _expand_links(
        self,
        out: list[tuple[Memory, float]],
        spec: ExpandSpec,
        include_superseded: bool,
        explanations: dict | None = None,
        *,
        eligible: Callable[[Memory], bool] | None = None,
    ) -> list[tuple[Memory, float]]:
        """Append graph-expanded neighbours after the top-k cut (``rerank=False``)."""
        return out + self._collect_expansion(
            out, spec, include_superseded, explanations, eligible=eligible)

    def _graph_spread(
        self,
        scored: list[tuple[Memory, float]],
        *,
        damping: float = 0.5,
        iters: int = 3,
    ) -> dict[str, float]:
        """Personalised-PageRank-lite over the links *within* the candidate pool.

        Seeds activation from each candidate's (min-max normalised) base
        relevance and spreads it across intra-pool link edges — treated as
        undirected, so both a memory's outgoing links and their reverse are
        followed. Returns ``{id: spread}`` min-max normalised to ``[0, 1]``, or
        ``{}`` when the pool has no internal edges (letting the caller skip the
        graph term). Restricting the walk to the pool keeps it O(pool·links)
        with no full-store scan and no per-node :meth:`neighbors` call.
        """
        n = len(scored)
        if n == 0:
            return {}
        idx = {mem.id: i for i, (mem, _) in enumerate(scored)}
        vals = [s for _, s in scored]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        seed = [((v - lo) / span if span > 1e-12 else 1.0) for v in vals]
        ssum = sum(seed) or 1.0
        seed = [s / ssum for s in seed]

        adj: list[set[int]] = [set() for _ in range(n)]
        for mem, _ in scored:
            i = idx[mem.id]
            for lnk in mem.links:
                j = idx.get(lnk.to)
                if j is not None and j != i:
                    adj[i].add(j)
                    adj[j].add(i)
        if not any(adj):
            return {}

        activation = list(seed)
        for _ in range(max(1, iters)):
            nxt = [(1.0 - damping) * seed[i] for i in range(n)]
            for i in range(n):
                deg = len(adj[i])
                if deg == 0:
                    # Isolated node: keep its own mass (restart to itself).
                    nxt[i] += damping * activation[i]
                    continue
                share = damping * activation[i] / deg
                for j in adj[i]:
                    nxt[j] += share
            activation = nxt

        lo2, hi2 = min(activation), max(activation)
        span2 = hi2 - lo2
        if span2 <= 1e-12:
            return {}
        return {scored[i][0].id: (activation[i] - lo2) / span2 for i in range(n)}
