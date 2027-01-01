"""The memory layer's data model: vocabularies, records, results and errors.

Plain definitions with no store behind them. ``store.py`` re-exports every name
here, so ``from ai_houkai.memory_system.store import Memory`` keeps working.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from .entities import SEPARATOR
from .trust import TrustLevel
from .validate import encodable, finite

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
    vf = 0.0 if valid_from is None else finite(valid_from, "valid_from")
    vu = 0.0 if valid_until is None else finite(valid_until, "valid_until")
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
        encodable(t, "tag")
        if "," in t:
            raise ValueError(
                f"tags must not contain commas — got {t!r} "
                f"(tags are stored as a comma-joined string)"
            )
        if not t.strip():
            raise ValueError(f"tag must not be empty — got {t!r}")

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


@dataclass(frozen=True)
class InLink:
    """A link as its destination sees it."""
    src: str
    rel: str


def parse_inbound(meta: Mapping[str, Any]) -> list[InLink]:
    """The incoming links recorded in a row's metadata."""
    try:
        return [InLink(e["from"], e["rel"]) for e in json.loads(meta.get("links_in") or "[]")]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []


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
    # How the graph term spreads: the share of a memory's relevance passed on
    # to what it is linked with at each step, and how many steps are taken.
    # Without effect while ``graph`` is 0. One long step, as measured on the
    # multi-hop questions of the eval fixture: further steps hand the
    # relevance on to memories two links away and blur whom it came from.
    # (Through 0.45 these were fixed at 0.5 and 3.)
    graph_damping:  float = 0.85
    graph_iters:    int = 1
    # Overlap between the names in the query and those recorded on a memory.
    # 0.0 (default) disables the channel.
    entity:         float = 0.0
    # Feedback on the memory (see feedback.py): up to this much more for one
    # that helped, up to this much less for one that did not, nothing for one
    # without feedback. 0.0 (default) disables the channel.
    utility:        float = 0.0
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
        if not 0.0 <= self.graph_damping <= 1.0:
            raise ValueError("HybridWeights: graph_damping must be between 0 and 1")
        if isinstance(self.graph_iters, bool) or not isinstance(self.graph_iters, int) \
                or not 1 <= self.graph_iters <= 50:
            raise ValueError("HybridWeights: graph_iters must be a whole number from 1 to 50")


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
    # With ``rerank``: a linked row the search had already found, but ranked
    # lower than its hop score, rises to that score. When False (default) such a
    # row is left where it is, so expansion does nothing in a store small enough
    # for the search to look at all of it.
    lift: bool = False


# The graph term at the weight measured to help where answers sit one link from
# the memory a question matches (DESIGN.md §28). Not the default: it rests on
# the links being good ones.
GRAPH_WEIGHTS = HybridWeights(graph=0.15)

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
    anchors:     tuple[str | Mapping[str, Any], ...] | None = None


_REMEMBER_ITEM_FIELDS = (
    "text", "type", "tags", "importance", "source",
    "polarity", "expires_at", "ttl_seconds", "pinned", "trust",
    "valid_from", "valid_until", "entities", "anchors",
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
    # With surface_conflicts: the packed memories that contradict each other,
    # and how many of those pairs the block says so about (the rest did not
    # fit). None when it was not asked for.
    conflicts:         "list[Conflict] | None" = None
    conflicts_noted:   int = 0

    def __len__(self) -> int:
        return len(self.items)

    def ids(self) -> list[str]:
        return [p.memory.id for p in self.items]

    def conflict_info(self) -> dict[str, Any]:
        """What a response says about conflicts; nothing when not asked for."""
        if self.conflicts is None:
            return {}
        return {"conflicts": [{"a": c.a.id, "b": c.b.id, "reason": c.reason,
                               "similarity": c.similarity} for c in self.conflicts],
                "conflicts_noted": self.conflicts_noted}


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


SCOPE_FIELDS: tuple[str, ...] = ("owner_id", "agent_id", "session_id")


class ScopeError(ValueError):
    """A scope that cannot be used, or one that would leave the scope in force."""


@dataclass(frozen=True)
class Scope:
    """Whose memories an operation may see and write: a user, an agent of
    theirs, one session. ``""`` leaves that level open.

    A read within a scope returns only rows that carry every value given, and
    a write stamps them on the new row. A row without the fields, which is
    every row written before they existed, belongs to no scope: it is seen
    only by an unscoped read.
    """
    owner_id:   str = ""
    agent_id:   str = ""
    session_id: str = ""

    def __post_init__(self) -> None:
        for name in SCOPE_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ScopeError(f"{name} must be a string — got {type(value).__name__}")
            encodable(value, name)
            if value != value.strip() or len(value) > 256 or any(c < " " for c in value):
                raise ScopeError(
                    f"{name} must be at most 256 characters, with no control "
                    f"characters and no space at either end — got {value!r}")

    def __bool__(self) -> bool:
        return any(getattr(self, name) for name in SCOPE_FIELDS)

    @classmethod
    def of(cls, value: "Scope | Mapping[str, Any] | None") -> "Scope":
        """*value* as a Scope; ``None`` and absent keys leave a level open."""
        if value is None:
            return cls()
        if isinstance(value, Scope):
            return value
        if not isinstance(value, Mapping):
            raise ScopeError(f"scope must be a Scope or a mapping — got {type(value).__name__}")
        unknown = set(value) - set(SCOPE_FIELDS)
        if unknown:
            raise ScopeError(f"unknown scope field(s): {sorted(unknown)} "
                             f"(allowed: {', '.join(SCOPE_FIELDS)})")
        return cls(**{k: ("" if v is None else v) for k, v in value.items()})

    @classmethod
    def from_env(cls, environ: "Mapping[str, str] | None" = None) -> "Scope":
        """The scope a process is given: ``AI_HOUKAI_OWNER_ID``,
        ``AI_HOUKAI_AGENT_ID`` and ``AI_HOUKAI_SESSION_ID``."""
        env = os.environ if environ is None else environ
        return cls(**{name: env.get(f"AI_HOUKAI_{name.upper()}", "").strip()
                      for name in SCOPE_FIELDS})

    def as_dict(self) -> dict[str, str]:
        """The levels that are set."""
        return {name: getattr(self, name) for name in SCOPE_FIELDS if getattr(self, name)}

    def narrowed(self, inner: "Scope") -> "Scope":
        """This scope with the levels *inner* adds. A level set here cannot be
        given another value: that would be a way out of the scope."""
        merged = self.as_dict()
        for name, value in inner.as_dict().items():
            if merged.get(name, value) != value:
                raise ScopeError(
                    f"{name} is {merged[name]!r} here and cannot be changed to {value!r}")
            merged[name] = value
        return Scope(**merged)

    def matches(self, row: "Mapping[str, Any] | Memory | None") -> bool:
        """Whether *row* (a memory, its metadata or its snapshot) is inside."""
        if row is None:
            return not self
        get = row.get if isinstance(row, Mapping) else lambda name: getattr(row, name, "")
        return all((get(name) or "") == value for name, value in self.as_dict().items())

    def where(self, where: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """*where* narrowed to this scope, as a Chroma clause."""
        conditions = [{name: value} for name, value in self.as_dict().items()]
        if where:
            conditions.insert(0, where)
        if len(conditions) <= 1:
            return conditions[0] if conditions else None
        return {"$and": conditions}


class _ScopedCollection:
    """A Chroma collection as one scope sees it.

    Every read and delete is narrowed to the scope's rows here, at the one
    place all store operations go through, so an operation added later cannot
    forget to. Rows are stamped with the scope when they are built, so writes
    pass through as they are.
    """

    def __init__(self, inner: Any, scope: Scope) -> None:
        self._inner = inner
        self._scope = scope

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            kwargs["ids"] = args[0]
        kwargs["where"] = self._scope.where(kwargs.get("where"))
        return self._inner.get(**kwargs)

    def query(self, **kwargs: Any) -> Any:
        kwargs["where"] = self._scope.where(kwargs.get("where"))
        return self._inner.query(**kwargs)

    def delete(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            kwargs["ids"] = args[0]
        kwargs["where"] = self._scope.where(kwargs.get("where"))
        return self._inner.delete(**kwargs)

    def count(self) -> int:
        return len(self._inner.get(where=self._scope.where(), include=[])["ids"])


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
    # Sealed with the store's key; only a store opened with that key reads it.
    encrypted: bool = False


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
    # Whether recalling this helped (see feedback.py): the weight of what was
    # said for and against it, as of ``fb_at``. All 0.0 = nobody said.
    fb_pos:         float = 0.0
    fb_neg:         float = 0.0
    fb_at:          float = 0.0
    # Whose this is (see Scope). All "" = nobody's in particular, which is also
    # how a row written before the fields existed reads.
    owner_id:       str = ""
    agent_id:       str = ""
    session_id:     str = ""
    # The code it is about, each {repo, path, and lines + sha256, sha256 or
    # find}; see anchors.py. Empty for most, and then not stored at all.
    anchors: list[dict[str, Any]] = field(default_factory=list)
    # Who links here, as recorded when the row was read (see link_index.py).
    # Derived from the links of other rows, so it is neither written back with
    # this one, nor part of its snapshots, nor compared. ``inbound_overflow``:
    # too many to list.
    inbound: list[InLink] = field(default_factory=list, compare=False, repr=False)
    inbound_overflow: bool = field(default=False, compare=False, repr=False)
    # The (to, rel) pairs in the database when the row was read or last
    # written; None when this object did not come from there.
    stored_links: frozenset[tuple[str, str]] | None = field(
        default=None, compare=False, repr=False)

    def link_pairs(self) -> frozenset[tuple[str, str]]:
        return frozenset((lnk.to, lnk.rel) for lnk in self.links)

    @property
    def utility(self) -> float:
        """How likely this is to help, from 0 to 1, by the feedback on it;
        0.5 without any."""
        return (self.fb_pos + 1.0) / (self.fb_pos + self.fb_neg + 2.0)

    @property
    def scope(self) -> Scope:
        return Scope(self.owner_id, self.agent_id, self.session_id)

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
            "fb_pos":        self.fb_pos,
            "fb_neg":        self.fb_neg,
            "fb_at":         self.fb_at,
            # Only when set: an unscoped row is stored exactly as it was
            # before scopes existed.
            **self.scope.as_dict(),
            **({"anchors": json.dumps(self.anchors, ensure_ascii=False)} if self.anchors else {}),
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
            "fb_pos":        self.fb_pos,
            "fb_neg":        self.fb_neg,
            "fb_at":         self.fb_at,
            **self.scope.as_dict(),
            **({"anchors": [dict(a) for a in self.anchors]} if self.anchors else {}),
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
            fb_pos=float(d.get("fb_pos") or 0.0),
            fb_neg=float(d.get("fb_neg") or 0.0),
            fb_at=float(d.get("fb_at") or 0.0),
            owner_id=str(d.get("owner_id") or ""),
            agent_id=str(d.get("agent_id") or ""),
            session_id=str(d.get("session_id") or ""),
            anchors=[dict(a) for a in (d.get("anchors") or [])],
        )

    @classmethod
    def from_record(cls, mid: str, text: str, meta: dict[str, Any]) -> "Memory":
        raw_links = meta.get("links") or "[]"
        try:
            links = [Link(to=l["to"], rel=l["rel"]) for l in json.loads(raw_links)]
        except (json.JSONDecodeError, KeyError, TypeError):
            links = []
        try:
            anchors = [dict(a) for a in json.loads(meta.get("anchors") or "[]")]
        except (json.JSONDecodeError, TypeError, ValueError):
            anchors = []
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
            fb_pos=float(meta.get("fb_pos", 0.0)),
            fb_neg=float(meta.get("fb_neg", 0.0)),
            fb_at=float(meta.get("fb_at", 0.0)),
            owner_id=str(meta.get("owner_id") or ""),
            agent_id=str(meta.get("agent_id") or ""),
            session_id=str(meta.get("session_id") or ""),
            anchors=anchors,
            inbound=parse_inbound(meta) if meta.get("links_in") else [],
            inbound_overflow=bool(meta.get("links_in_overflow", False)),
            stored_links=frozenset((lnk.to, lnk.rel) for lnk in links),
        )


# Ids per request in a bulk read or write, so no request outgrows what the
# database accepts.
_BULK = 500
