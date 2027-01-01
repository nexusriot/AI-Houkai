"""Standard-library JSON HTTP server over a :class:`MemoryStore`.

Routes (all JSON in / JSON out):

    GET    /health                         liveness + memory count
    GET    /ready                           readiness — backend + embedder probe (200/503)
    GET    /stats                          store statistics
    GET    /metrics?format=                runtime counters + recall latency (json|prometheus)
    GET    /memories?limit=&include_superseded=&include_expired=
                                           recent memories (list_recent)
    POST   /memories                       store a memory (remember; ttl_seconds/expires_at)
    POST   /memories/batch                 bulk store with batched embedding (remember_many; idempotent?)
    GET    /memories/{id}                  fetch one memory
    PATCH  /memories/{id}                  edit fields in place (journaled; expires_at)
    DELETE /memories/{id}                  forget one memory
    GET    /memories/{id}/neighbors?rel=&direction=&depth=
                                           linked memories
    GET    /memories/{id}/history          full journaled timeline of one memory
    GET    /memories/{id}/at?ts=           reconstruct one memory as of a past time
    GET    /state_at?ts=                   reconstruct all live memories as of a past time
    POST   /purge_expired  {dry_run?}      hard-delete memories whose TTL passed
    GET    /recall?query=&k=&type=&tag=&min_importance=&source=&since=&until=&mode=&overfetch=&include_expired=&explain=&sanitize_query=&confidence=&min_confidence=&preset=
    POST   /recall                         same, via JSON body
    POST   /recall_pack                    token-budgeted context block (fence?, surface_conflicts?, min_confidence?, preset?)
    POST   /auto_context                   multi-angle context block (auto_context_pack; fence?)
    POST   /feedback     {ids,signal,weight?,query?} say whether recalled memories helped
    POST   /gaps         {question,tags?,importance?} record that something is not known
    GET    /gaps         ?status=open|resolved|all&limit=  what is known not to be held
    POST   /gaps/{id}/resolve {answer_id}  close a gap with the memory that answers it
    POST   /links        {src_id,dst_id,rel?}      add a directed link
    POST   /unlink       {src_id,dst_id,rel?}      remove link(s)
    POST   /supersede    {old_id,new_id}           soft-delete + supersede link
    POST   /restore      {memory_id}               clear a supersede (un-soft-delete)
    POST   /conflicts    {memory_id?,threshold?}   duplicate / contradiction scan
    POST   /subgraph     {memory_ids,depth?}       link graph reachable from ids
    POST   /undo         {ts?,seq?,memory_id?}     reverse a journaled mutation
    POST   /nuke         {confirm}                 delete every memory (guarded)
    POST   /erase        {owner_id?,agent_id?,session_id?,apply?,confirm?,verify?}  erase one scope everywhere (guarded; counts only without apply)
    GET    /privacy/scan?limit=                    which memories hold personal data (no values)
    POST   /code/verify  {ids?}                    which memories are about code that has changed
    POST   /code/reanchor {ids?}                   confirm them against the code as it is now
    POST   /journal/compact {keep_days?,before?}   fold the journal's older part into snapshots
    GET    /journal?n=&op=&since=                  audit-journal tail
    GET    /changes?since=&limit=&include=&wait=   what changed after a journal number (long-poll)
    POST   /export       {path,…}                  write a .ahkai archive (server-side path)
    POST   /import       {path,on_conflict?,…}     read a .ahkai archive (server-side path)
    POST   /backup       {path?,tar?}              back up the whole store (server-side path)
    POST   /sync         {dry_run?}                exchange changes with other machines (configured folder)
    POST   /merge        {target_id,other_id,…}    fold one memory into another
    GET    /memories/{id}/versions                 past text states from the journal
    GET    /tags?include_superseded=               tag usage counts
    POST   /tags/rename  {old,new}                 rename a tag collection-wide
    POST   /tags/merge   {sources,into}            fold several tags into one
    DELETE /tags/{tag}                             strip a tag from every memory
    POST   /find_path    {from_id,to_id,max_depth?} shortest undirected link path
    POST   /trash        {memory_id}               soft-delete (recoverable)
    GET    /trash                                  list soft-deleted memories
    POST   /trash/restore {memory_id}              bring one back
    POST   /trash/purge  {memory_id?, older_than_days?}  permanently drop (irreversible)
    POST   /ingest       {text,source,…}           file or refresh a long text (reads no file)
    GET    /sources?prefix=                        what has been ingested
    POST   /sources/forget {source,dry_run?,hard?} remove one source's memories (dry run by default)
    POST   /checkpoint   {items,diary?,…}          several memories and a diary entry in one call
    POST   /diary        {agent,entry,…}           append a diary entry
    GET    /diary?agent=&last_n=&project=&since=   an agent's latest entries
    GET    /wakeup?token_budget=&project=&min_trust=  start-of-session context
    GET    /spool                                  the client hooks' queue
    POST   /links/suggest {max_links?,max_per_memory?,basis?,min_count?}  propose links (shared names, or co-recall)
    POST   /links/apply  {plan,force?}             create the links of such a plan
    POST   /facts        {subject,predicate,object,…}  state a fact; ends the value it replaces
    POST   /facts/retract {subject,predicate,object?,ended?}  end a fact without a successor
    GET    /facts?subject=&predicate=&as_of=&include_history=&min_trust=  facts that hold
    GET    /facts/timeline?subject=&limit=         everything recorded about a subject

Optional bearer-token auth: pass ``auth_token`` (or set ``AI_HOUKAI_HTTP_TOKEN``)
and every request must carry ``Authorization: Bearer <token>``.  ``/health`` and
``/ready`` stay reachable so liveness/readiness probes work without the secret.
``/export``, ``/import``, ``/backup`` and ``/sync`` (which read/write server-side paths) additionally
require a token to be configured at all; a tokenless server refuses them.

A read-only server (``AI_HOUKAI_READ_ONLY=1`` or ``houkai serve --read-only``)
answers every route that changes something with 403 and ``code: read_only``.

The handler is intentionally framework-free: a single regex routing table maps
``(method, path)`` to small functions taking ``(store, match, query, body)``.
"""

from __future__ import annotations

import errno
import functools
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
import ipaddress
from urllib.parse import parse_qs, unquote, urlsplit

from ai_houkai.capabilities import (
    capability_for_route,
    read_only_from_env,
    refusal,
    registry,
)
from ai_houkai import spool
from ai_houkai.cli.config import (load_answer, load_code, load_corecall, load_experimental, load_feedback, load_privacy,
                                   load_quota, load_sync)
from ai_houkai import prometheus
from ai_houkai.embed import EmbeddingError, EmbeddingRefused
from ai_houkai.hooks.config import load_hooks
from ai_houkai.memory_system import ExpandSpec, HybridWeights, MemoryStore, RememberItem, Scope
from ai_houkai.memory_system.curation import MergeError
from ai_houkai.memory_system.models import SCOPE_FIELDS, ReadOnlyError
from ai_houkai.memory_system.presets import preset_expand
from ai_houkai.memory_system.sanitize import remote_default, sanitize_query
from ai_houkai.memory_system.textmath import fanout_queries
from ai_houkai.memory_system.autolinks import (MAX_LINKS, MAX_PER_MEMORY,
                                                StalePlanError)
from ai_houkai.memory_system.anchors import anchor_label
from ai_houkai.memory_system.sync import SyncError
from ai_houkai.memory_system.backup import DEFAULT_DIR, BackupBusyError, BackupError
from ai_houkai.memory_system.corecall import MIN_COUNT
from ai_houkai.memory_system.gaps import gap_report, narrowed
from ai_houkai.memory_system.context import CONTEXT_KEYS
from ai_houkai.memory_system.entities import auto_entities
from ai_houkai.memory_system.feedback import feedback_report
from ai_houkai.memory_system.facts import TIMELINE_LIMIT
from ai_houkai.memory_system.quota import QuotaExceededError
from ai_houkai.memory_system.sources import INGEST_REMOTE_MAX_CHUNKS
from ai_houkai.memory_system.spool_drain import SpoolService
from ai_houkai.memory_system.validate import finite
from ai_houkai.memory_system.store import (
    ConflictError,
    ImportConflictError,
)
from ai_houkai.timeparse import parse_timestamp

log = logging.getLogger(__name__)


class HttpError(Exception):
    """Raised by a route to short-circuit with a specific status + message."""

    def __init__(self, status: int, message: str,
                 headers: "dict[str, str] | None" = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = headers or {}


def _mem_dict(mem: Any) -> dict[str, Any]:
    return {
        **({"anchors": [{"repo": a["repo"], "at": anchor_label(a)} for a in mem.anchors]}
           if mem.anchors else {}),
        "id": mem.id,
        "text": mem.text,
        "type": mem.type,
        "tags": mem.tags,
        "importance": mem.importance,
        "source": mem.source,
        "created_at": mem.created_at,
        "last_accessed": mem.last_accessed,
        "access_count": mem.access_count,
        "utility": round(mem.utility, 4),
        "polarity": mem.polarity,
        "links": [{"to": l.to, "rel": l.rel} for l in mem.links],
        "superseded_by": mem.superseded_by or None,
        "superseded_at": mem.superseded_at or None,
        "expires_at": mem.expires_at or None,
        # Always present, never elided to null: a REST client can set these on
        # a write, so it has to be able to read them back — and "absent" would
        # be indistinguishable from "not pinned" / "unlabelled".
        "pinned": mem.pinned,
        "trust": mem.trust,
        # Valid time — when the memory was true, as opposed to when we learned
        # it. 0 on either end means unbounded.
        "valid_from": mem.valid_from,
        "valid_until": mem.valid_until,
        # Whose it is; the levels that are set, so an unscoped memory reads as
        # it always did.
        **mem.scope.as_dict(),
    }


def _hit_dict(store: MemoryStore, mem: Any, score: float,
              explanation: dict[str, Any] | None = None) -> dict[str, Any]:
    d = {**_mem_dict(mem), **store.anchor_info(mem)}
    d["score"] = round(score, 4)
    if explanation is not None:
        d["explain"] = explanation
    return d


def _qs_one(query: dict[str, list[str]], key: str) -> Optional[str]:
    vals = query.get(key)
    return vals[0] if vals else None


def _as_int(value: Optional[str], default: int) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise HttpError(400, f"'{value}' is not a valid integer") from exc


def _as_float(value: Optional[str]) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return finite(value, "value")
    except ValueError as exc:
        raise HttpError(400, f"'{value}' is not a valid number") from exc


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


# JSON-body coercers — the POST twins of _as_int/_as_float/_as_bool. A JSON
# body can carry any type (null, string, object, …), and passing those raw
# into the store used to surface as 500s where the GET path returned 400.

def _body_int(body: dict[str, Any], key: str, default: int) -> int:
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool):  # bool subclasses int — reject explicitly
        raise HttpError(400, f"{key}: {v!r} is not a valid integer")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            pass
    raise HttpError(400, f"{key}: {v!r} is not a valid integer")


def _body_float(body: dict[str, Any], key: str) -> Optional[float]:
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool):
        raise HttpError(400, f"{key}: {v!r} is not a valid number")
    if isinstance(v, (int, float, str)):
        try:
            return finite(v, key)
        except (ValueError, OverflowError):
            pass
    raise HttpError(400, f"{key}: {v!r} is not a valid number")


def _body_bool(body: dict[str, Any], key: str, default: bool = False) -> bool:
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, str):  # JSON string "false" must not be truthy
        return v.lower() in ("1", "true", "yes", "on")
    if isinstance(v, (int, float)):
        return bool(v)
    raise HttpError(400, f"{key}: {v!r} is not a valid boolean")


def _body_tags(body: dict[str, Any], key: str = "tags") -> list[str]:
    """Coerce a JSON tags value to a list of strings.

    A lone string becomes a one-element list — passing it through raw would
    iterate the string and store every character as its own tag. Anything
    other than a string / list of strings is a 400.
    """
    v = body.get(key)
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(t, str) for t in v):
        return v
    raise HttpError(400, f"{key}: must be a string or a list of strings")


def _body_text(body: dict[str, Any], key: str, default: Optional[str] = None) -> Optional[str]:
    """An optional string that may be empty; null and absent mean *default*."""
    v = body.get(key)
    if v is None:
        return default
    if not isinstance(v, str):
        raise HttpError(400, f"{key}: must be a string")
    return v


def _time(value: Any) -> Optional[float]:
    try:
        return parse_timestamp(value)
    except ValueError as exc:
        raise HttpError(400, str(exc)) from exc


def _require(body: dict[str, Any], key: str) -> str:
    if key not in body or body[key] in (None, ""):
        raise HttpError(400, f"missing required field: {key}")
    v = body[key]
    # Every required field is a string; a JSON number/list/object here used
    # to sail into the store and surface as a 500.
    if not isinstance(v, str):
        raise HttpError(400, f"{key}: must be a string")
    return v


# Each takes (store, match, query, body) and returns (status, payload).

def _health(store: MemoryStore, m, q, b):
    # Liveness only — deliberately does not leak the collection name / topology.
    return 200, {"status": "ok", "count": store.count()}


# A request names its scope in these headers; see Scope.
SCOPE_HEADERS = {"owner_id": "X-Houkai-Owner", "agent_id": "X-Houkai-Agent",
                 "session_id": "X-Houkai-Session"}


def _request_scope(headers: Any) -> Scope:
    """The scope a request asks for; narrower than the server's own or 400."""
    return Scope(**{name: _header_text(headers.get(header) or "").strip()
                    for name, header in SCOPE_HEADERS.items()})


def _header_text(value: str) -> str:
    """A header as the client wrote it. The standard library reads the bytes
    as Latin-1; a name sent as UTF-8, which is what every client sends, comes
    out as other text than the same name given to the CLI or the MCP server."""
    try:
        return value.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return value


READY_DEADLINE = 5.0


def _ready_deadline() -> float:
    """Seconds /ready waits for the embedder: ``AI_HOUKAI_READY_TIMEOUT``, or
    :data:`READY_DEADLINE` when that is unset or not a positive number."""
    try:
        value = finite(os.environ.get("AI_HOUKAI_READY_TIMEOUT", ""), "AI_HOUKAI_READY_TIMEOUT")
    except (ValueError, OverflowError):
        return READY_DEADLINE
    return value if value > 0 else READY_DEADLINE


def _ready(store: MemoryStore, m, q, b):
    # Readiness (distinct from the always-open liveness /health): exercises the
    # backend and an actual embed so orchestrators learn whether the store can
    # serve requests. 503 when any dependency check fails.
    #
    # Auth-exempt like /health, so the body is deliberately minimal: only the
    # overall flag and a per-check ok bool. Raw error strings, provider
    # latency/dim, and file paths are withheld so an unauthenticated probe can't
    # enumerate backend internals — use `houkai doctor` (local/authenticated)
    # for the detailed report. cache_ttl bounds embed calls under rapid polling,
    # failure_ttl does so while the embedder is down, and the deadline keeps an
    # embedder that never answers from holding the probe, and the store lock
    # with it.
    r = store.readiness(cache_ttl=5.0, deadline=_ready_deadline(), failure_ttl=1.0)
    safe = {
        "ready": r["ready"],
        "checks": {name: {"ok": bool(c.get("ok"))}
                   for name, c in r["checks"].items()},
    }
    return (200 if r["ready"] else 503), safe


def _stats(store: MemoryStore, m, q, b):
    return 200, {"count": store.count(), "path": store.path,
                 "collection": store.collection_name, "links": store.links_status(),
                 "feedback": store.feedback_status(),
                 **({"scope": store.scope.as_dict()} if store.scope else {}),
                 **({} if (quota := store.quota_status()) is None else {"quota": quota})}


class _Text(str):
    """A response body sent as it is, with this content type, not as JSON."""
    content_type = "text/plain; charset=utf-8"


def _metrics(store: MemoryStore, m, q, b):
    # Runtime counters + recall latency (process-local, reset on restart).
    fmt = _qs_one(q, "format") or "json"
    if fmt == "json":
        return 200, store.metrics()
    if fmt != "prometheus":
        raise HttpError(400, "format: must be json or prometheus")
    page = _Text(prometheus.render(store.metrics(), quota=store.quota_status()))
    page.content_type = prometheus.CONTENT_TYPE
    return 200, page


def _list(store: MemoryStore, m, q, b):
    limit = _as_int(_qs_one(q, "limit"), 20)
    inc = _as_bool(_qs_one(q, "include_superseded"))
    inc_exp = _as_bool(_qs_one(q, "include_expired"))
    mems = store.list_recent(limit=limit, include_superseded=inc,
                             include_expired=inc_exp)
    return 200, {"memories": [_mem_dict(x) for x in mems]}


def _purge_expired(store: MemoryStore, m, q, b):
    dry = _body_bool(b, "dry_run")
    purged = store.purge_expired(dry_run=dry)
    return 200, {"purged": len(purged), "dry_run": dry,
                 "ids": [p.id for p in purged]}


def _journal_entry_dict(e: Any) -> dict[str, Any]:
    return {"seq": e.seq, "ts": e.ts, "op": e.op, "actor": e.actor, "id": e.id,
            "before": e.before, "after": e.after, "meta": e.meta,
            "summary": e.summary()}


def _history(store: MemoryStore, m, q, b):
    mid = m.group("id")
    entries = store.history(mid)
    # Distinguish an unknown id from a live memory with no journal history.
    if not entries and store.get(mid) is None:
        raise HttpError(404, "memory not found")
    return 200, {"id": mid,
                 "history": [_journal_entry_dict(e) for e in entries]}


def _state_at(store: MemoryStore, m, q, b):
    ts = _time(_qs_one(q, "ts"))
    if ts is None:
        raise HttpError(400, "missing required field: ts")
    mems = store.state_at(ts)
    return 200, {"ts": ts, "count": len(mems),
                 "memories": [_mem_dict(x) for x in mems]}


def _get_at(store: MemoryStore, m, q, b):
    ts = _time(_qs_one(q, "ts"))
    if ts is None:
        raise HttpError(400, "missing required field: ts")
    mem = store.get_at(m.group("id"), ts)
    if mem is None:
        raise HttpError(404, "memory did not exist at that time")
    return 200, _mem_dict(mem)


def _body_entities(b: dict[str, Any]) -> "tuple[str, ...] | None":
    names = b.get("entities")
    if names is None:
        return None
    if not isinstance(names, list):
        raise HttpError(400, "entities: must be a list of strings")
    return tuple(names)


def _body_list(b: dict[str, Any], name: str) -> "tuple[Any, ...] | None":
    """A list the store validates the members of; None when absent."""
    value = b.get(name)
    if value is not None and not isinstance(value, list):
        raise HttpError(400, f"{name}: must be a list")
    return None if value is None else tuple(value)


def _evicted_since(store: MemoryStore, before: int) -> dict[str, int]:
    """How many memories a write moved out, absent when it was none."""
    n = store.quota_evicted - before
    return {"evicted": n} if n else {}


def _remember(store: MemoryStore, m, q, b):
    text = _require(b, "text")
    # Asked before the write, because remember() returns the existing row on a
    # dedupe hit and there is otherwise no way to tell it from a fresh one.
    # 201/stored:true has to mean "I created something": a client replaying a
    # batch every session was told it wrote N new rows when it wrote none.
    deduped = (_body_bool(b, "idempotent")
               and store.find_by_content_hash(text) is not None)
    evicted = store.quota_evicted
    try:
        mem = store.remember(
            text=text,
            # `or` (not a .get default) so an explicit JSON null also means
            # "use the default", matching the null convention in _edit.
            type=b.get("type") or "semantic",
            tags=_body_tags(b),
            importance=_body_float(b, "importance"),
            source=_body_text(b, "source"),
            polarity=_body_int(b, "polarity", 0),
            expires_at=_body_float(b, "expires_at"),
            ttl_seconds=_body_float(b, "ttl_seconds"),
            pinned=_body_bool(b, "pinned"),
            trust=b.get("trust") or "trusted",
            idempotent=_body_bool(b, "idempotent"),
            valid_from=_body_float(b, "valid_from"),
            valid_until=_body_float(b, "valid_until"),
            entities=_body_entities(b),
            anchors=_body_list(b, "anchors"),
            on_conflict=b.get("on_conflict"),
        )
    except ConflictError as e:
        return 409, {
            "stored": False,
            "conflicts": [
                {"kind": c.kind, "similarity": c.similarity,
                 "other_id": c.b.id, "other_text": c.b.text[:100]}
                for c in e.conflicts
            ],
        }
    if deduped:
        return 200, {"stored": False, **_mem_dict(mem)}
    store.note_write([mem.id])
    return 201, {"stored": True, **_mem_dict(mem), **_evicted_since(store, evicted)}


def _remember_many(store: MemoryStore, m, q, b):
    raw = b.get("items")
    if not isinstance(raw, list):
        raise HttpError(400, "body must include an 'items' array")
    if not raw:
        # 200, not 201: an empty batch creates nothing, which is the same rule
        # the created-id count applies below. This early return predated that
        # rule and kept claiming Created for zero creations.
        return 200, {"stored": 0, "memories": []}
    items: list[RememberItem] = []
    for i, it in enumerate(raw):
        if not isinstance(it, dict):
            raise HttpError(400, f"items[{i}]: must be an object")
        text = it.get("text")
        if not isinstance(text, str) or not text.strip():
            raise HttpError(400, f"items[{i}]: missing or empty 'text'")
        # Reuse the per-field body coercers on each item so a string tag,
        # numeric-string importance, etc. behave exactly as on POST /memories.
        items.append(RememberItem(
            text=text,
            type=it.get("type") or "semantic",
            tags=tuple(_body_tags(it)),
            importance=_body_float(it, "importance"),
            source=_body_text(it, "source"),
            polarity=_body_int(it, "polarity", 0),
            expires_at=_body_float(it, "expires_at"),
            ttl_seconds=_body_float(it, "ttl_seconds"),
            pinned=_body_bool(it, "pinned"),
            trust=it.get("trust") or "trusted",
            valid_from=_body_float(it, "valid_from"),
            valid_until=_body_float(it, "valid_until"),
            entities=_body_entities(it),
            anchors=_body_list(it, "anchors"),
        ))
    started = time.time()
    evicted = store.quota_evicted
    try:
        mems = store.remember_many(
            items,
            batch_size=_body_int(b, "batch_size", 256),
            on_conflict=b.get("on_conflict"),
            idempotent=_body_bool(b, "idempotent"),
        )
    except ValueError as e:
        # bad type/tag/policy (incl. on_conflict='raise') → 400, not 500
        raise HttpError(400, str(e))
    # `stored` is how many rows the batch CREATED. An idempotent replay returns
    # the pre-existing rows, and reporting len(mems) told the client it had
    # written N rows when it had written none. Counting distinct new ids also
    # collapses intra-batch duplicates, which map to one row.
    created = {x.id for x in mems if x.created_at >= started}
    store.note_write(created)
    status = 201 if created else 200
    return status, {"stored": len(created),
                    "memories": [_mem_dict(x) for x in mems], **_evicted_since(store, evicted)}


def _get_one(store: MemoryStore, m, q, b):
    mem = store.get(m.group("id"))
    if mem is None:
        raise HttpError(404, "memory not found")
    store.note_use([mem.id], "opened")
    return 200, {**_mem_dict(mem), **store.anchor_info(mem)}


def _forget(store: MemoryStore, m, q, b):
    store.note_use([m.group("id")], "forgotten")
    ok = store.forget(m.group("id"))
    if not ok:
        raise HttpError(404, "memory not found")
    return 200, {"forgotten": True, "id": m.group("id")}


def _edit(store: MemoryStore, m, q, b):
    if not b:
        raise HttpError(400, "empty edit: provide at least one field")
    # Uniform null semantics: null means "leave unchanged" for every field
    # except `source`, where null explicitly clears (matching the store's
    # sentinel-based edit()). An explicit [] clears tags.
    kwargs: dict[str, Any] = {}
    if b.get("text") is not None:
        kwargs["text"] = _body_text(b, "text")
    if b.get("type") is not None:
        kwargs["type"] = b["type"]
    if b.get("tags") is not None:
        kwargs["tags"] = _body_tags(b)
    if b.get("importance") is not None:
        kwargs["importance"] = _body_float(b, "importance")
    if b.get("polarity") is not None:
        kwargs["polarity"] = _body_int(b, "polarity", 0)
    if b.get("pinned") is not None:
        kwargs["pinned"] = _body_bool(b, "pinned")
    if b.get("trust") is not None:
        kwargs["trust"] = b["trust"]
    if b.get("valid_from") is not None:
        kwargs["valid_from"] = _body_float(b, "valid_from")
    if b.get("valid_until") is not None:
        kwargs["valid_until"] = _body_float(b, "valid_until")
    if b.get("entities") is not None:
        kwargs["entities"] = _body_entities(b)
    if b.get("anchors") is not None:
        kwargs["anchors"] = _body_list(b, "anchors")
    if b.get("expires_at") is not None:
        # null = unchanged; an explicit 0 clears the TTL.
        kwargs["expires_at"] = _body_float(b, "expires_at")
    if "source" in b:
        kwargs["source"] = _body_text(b, "source")
    if not kwargs:
        raise HttpError(400, "no editable fields in body")
    try:
        mem = store.edit(m.group("id"), **kwargs)
    except KeyError:
        raise HttpError(404, "memory not found")
    return 200, _mem_dict(mem)


def _neighbors(store: MemoryStore, m, q, b):
    # neighbors() can't distinguish "no links" from "no such memory" — check
    # existence first so a typo'd id is a 404, consistent with GET /memories/{id}.
    if store.get(m.group("id")) is None:
        raise HttpError(404, "memory not found")
    hits = store.neighbors(
        m.group("id"),
        rel=_qs_one(q, "rel"),
        direction=_qs_one(q, "direction") or "both",
        depth=_as_int(_qs_one(q, "depth"), 1),
    )
    return 200, {"neighbors": [{**_mem_dict(mem), "rel": rel} for mem, rel in hits]}


def _weights_from_body(b: dict[str, Any]) -> "HybridWeights | None":
    """HybridWeights from the body's ``graph``, ``entity_weight`` and ``utility_weight``, or None to
    use the store default. Only these add-on channels are exposed over HTTP; the
    core weights keep the dataclass defaults."""
    graph, entity = _body_float(b, "graph"), _body_float(b, "entity_weight")
    utility = _body_float(b, "utility_weight")
    if graph is None and entity is None and utility is None:
        return None
    return HybridWeights(graph=graph or 0.0, entity=entity or 0.0, utility=utility or 0.0)


def _expand_from_body(b: dict[str, Any]) -> "ExpandSpec | None":
    """Build ExpandSpec from a body ``expand`` object, or None for no
    expansion. Unspecified fields fall back to those of the ``preset``, or
    to ExpandSpec defaults."""
    exp = b.get("expand")
    if exp is None:
        return None
    if not isinstance(exp, dict):
        raise HttpError(400, "expand: must be an object")
    kwargs: dict[str, Any] = {}
    rels = exp.get("rels")
    if isinstance(rels, list) and rels:
        kwargs["rels"] = tuple(str(r) for r in rels)
    if exp.get("depth") is not None:
        kwargs["depth"] = _body_int(exp, "depth", 1)
    if exp.get("cap") is not None:
        kwargs["cap"] = _body_int(exp, "cap", 0)
    if exp.get("score") is not None:
        kwargs["score"] = _body_float(exp, "score")
    if exp.get("decay") is not None:
        kwargs["decay"] = _body_float(exp, "decay")
    if exp.get("rerank") is not None:
        kwargs["rerank"] = _body_bool(exp, "rerank")
    if exp.get("score_by") is not None:
        kwargs["score_by"] = str(exp["score_by"])
    if exp.get("lift") is not None:
        kwargs["lift"] = _body_bool(exp, "lift")
    return preset_expand(_opt_str(b, "preset"), kwargs)


def _body_exclude(b: dict[str, Any]) -> Optional[list[str]]:
    tags = b.get("exclude_tags")
    if tags is not None and not (isinstance(tags, list)
                                 and all(isinstance(t, str) for t in tags)):
        raise HttpError(400, "exclude_tags: must be a list of strings")
    return tags


_NARROWING = ("type", "tag", "min_importance", "source", "since", "until", "entity", "as_of",
              "exclude_tags", "include_superseded", "include_expired", "project")


def _recall_params(q, b):
    """Pull recall arguments from a query string (GET) or JSON body (POST)."""
    if b:
        get = b.get
        return {
            "query": _require(b, "query"),
            "k": _body_int(b, "k", 5),
            "type": get("type"),
            "tag": _body_text(b, "tag"),
            "min_importance": _body_float(b, "min_importance"),
            "source": _body_text(b, "source"),
            "since": _time(get("since")),
            "until": _time(get("until")),
            "mode": get("mode") or None,
            "overfetch": _body_int(b, "overfetch", 4),
            "include_superseded": _body_bool(b, "include_superseded"),
            "include_expired": _body_bool(b, "include_expired"),
            "explain": _body_bool(b, "explain"),
            # Advanced retrieval tuning is POST-body-only (nested/typed values
            # don't map cleanly onto a query string): fusion, MMR diversity, dedup, the min_cosine gate,
            # the graph-proximity weight, and graph-walk expansion (incl.
            # rerank gating).
            "fusion": get("fusion") or "weighted",
            "diversity": _body_float(b, "diversity"),
            "dedup_threshold": _body_float(b, "dedup_threshold"),
            "min_cosine": _body_float(b, "min_cosine"),
            "weights": _weights_from_body(b),
            "expand": _expand_from_body(b),
            "lexical_index": get("lexical_index") or "pool",
            "min_trust": get("min_trust"),
            "as_of": _body_float(b, "as_of"),
            # touch=False lets eval/monitoring traffic recall without
            # inflating access counters, which feed decay reinforcement.
            "touch": _body_bool(b, "touch", True),
            "sanitize_query": _body_bool(b, "sanitize_query", remote_default()),
            "entity": _opt_str(b, "entity"),
            "context": _body_int(b, "context", 0),
            "exclude_tags": _body_exclude(b) or (),
            "min_confidence": _body_float(b, "min_confidence"),
            "preset": _opt_str(b, "preset"),
            "project": _opt_str(b, "project"),
        }
    query = _qs_one(q, "query")
    if not query:
        raise HttpError(400, "missing required field: query")
    return {
        "query": query,
        "k": _as_int(_qs_one(q, "k"), 5),
        "type": _qs_one(q, "type"),
        "tag": _qs_one(q, "tag"),
        "min_importance": _as_float(_qs_one(q, "min_importance")),
        "source": _qs_one(q, "source"),
        "since": _time(_qs_one(q, "since")),
        "until": _time(_qs_one(q, "until")),
        "mode": _qs_one(q, "mode") or None,
        "overfetch": _as_int(_qs_one(q, "overfetch"), 4),
        "include_superseded": _as_bool(_qs_one(q, "include_superseded")),
        "include_expired": _as_bool(_qs_one(q, "include_expired")),
        "explain": _as_bool(_qs_one(q, "explain")),
        # Plain scalars, so unlike the nested tuning knobs they map fine onto
        # a query string and are offered on GET too.
        "as_of": _as_float(_qs_one(q, "as_of")),
        "min_trust": _qs_one(q, "min_trust"),
        "lexical_index": _qs_one(q, "lexical_index") or "pool",
        "touch": _as_bool(_qs_one(q, "touch"), True),
        "sanitize_query": _as_bool(_qs_one(q, "sanitize_query"), remote_default()),
        "entity": _qs_one(q, "entity"),
        "context": _as_int(_qs_one(q, "context"), 0),
        "exclude_tags": [t for t in (_qs_one(q, "exclude_tags") or "").split(",") if t],
        "min_confidence": _as_float(_qs_one(q, "min_confidence")),
        "preset": _qs_one(q, "preset"),
        "project": _qs_one(q, "project"),
    }


def _recall(store: MemoryStore, m, q, b):
    p = _recall_params(q, b)
    # The store's configured reranker (if any) applies automatically; a
    # callable can't cross the JSON boundary, so it's a library/server-config
    # concern, not a per-request param.
    hits = store.recall(**p)
    wanted = _body_bool(b, "confidence") if b else _as_bool(_qs_one(q, "confidence"))
    verdict = {"confidence": store.answer_confidence(
        p["query"], hits, sanitize_query=p["sanitize_query"]).to_dict()} if wanted else {}
    if p["touch"]:   # a read that leaves no trace is not an agent at work
        store.note_recall(p["query"], [hit[0].id for hit in hits], narrowed=narrowed(
            *(p.get(name) for name in _NARROWING)))
    if p["context"] and not p["explain"]:
        return 200, {"results": [{**_hit_dict(store, mem, s), **extra} for mem, s, extra in hits],
                     **verdict}
    if p.get("explain"):
        payload: dict[str, Any] = {}
        if hits and "_query" in hits[0][2]:
            payload["query"] = hits[0][2].pop("_query")
        around = [{name: expl.pop(name) for name in CONTEXT_KEYS if name in expl}
                  for _, _, expl in hits]
        payload["results"] = [{**_hit_dict(store, mem, s, expl), **near}
                              for (mem, s, expl), near in zip(hits, around)]
        return 200, {**payload, **verdict}
    return 200, {"results": [_hit_dict(store, mem, s) for mem, s in hits], **verdict}


def _compress_threshold(body: dict[str, Any]) -> float:
    # `or 0.30` would swallow an explicit 0.0 ("cluster everything") and
    # silently substitute the default — only None may mean "default".
    v = _body_float(body, "compress_threshold")
    return 0.30 if v is None else v


def _pack_payload(res: Any) -> dict[str, Any]:
    """Shared response shape for /recall_pack and /auto_context."""
    return {
        "text": res.text,
        "used_tokens": res.used_tokens,
        "budget": res.budget,
        "truncated": res.truncated,
        "items": [
            {**_mem_dict(p.memory), "score": round(p.score, 4), "tokens": p.tokens}
            for p in res.items
        ],
        "compressed_groups": [
            {"ids": [mem.id for mem in cg.memories], "text": cg.text,
             "tokens": cg.tokens, "count": len(cg.memories)}
            for cg in res.compressed_groups
        ],
        # Only when asked for, so an unfenced response is unchanged.
        **({"fenced": True, "overhead_tokens": res.overhead_tokens}
           if res.fenced else {}),
        **res.conflict_info(),
    }


def _recall_pack(store: MemoryStore, m, q, b):
    res = store.recall_pack(
        query=_require(b, "query"),
        token_budget=_body_int(b, "token_budget", 800),
        type=b.get("type"),
        tag=_body_text(b, "tag"),
        min_importance=_body_float(b, "min_importance"),
        source=_body_text(b, "source"),
        since=_time(b.get("since")),
        until=_time(b.get("until")),
        mode=b.get("mode") or None,
        fusion=b.get("fusion") or "weighted",
        weights=_weights_from_body(b),
        diversity=_body_float(b, "diversity"),
        dedup_threshold=_body_float(b, "dedup_threshold"),
        min_cosine=_body_float(b, "min_cosine"),
        expand=_expand_from_body(b),
        lexical_index=b.get("lexical_index") or "pool",
        min_trust=b.get("min_trust"),
        as_of=_body_float(b, "as_of"),
        include_pinned=_body_bool(b, "include_pinned"),
        max_items=_body_int(b, "max_items", 50),
        include_superseded=_body_bool(b, "include_superseded"),
        header=_body_text(b, "header", "## Relevant memory"),
        compress=_body_bool(b, "compress"),
        compress_threshold=_compress_threshold(b),
        compress_min_group=_body_int(b, "compress_min_group", 2),
        touch=_body_bool(b, "touch", True),
        sanitize_query=_body_bool(b, "sanitize_query", remote_default()),
        fence=_body_bool(b, "fence"),
        entity=_opt_str(b, "entity"),
        context=_body_int(b, "context", 0),
        exclude_tags=_body_exclude(b),
        surface_conflicts=_body_bool(b, "surface_conflicts"),
        min_confidence=_body_float(b, "min_confidence"),
        preset=_opt_str(b, "preset"),
        project=_opt_str(b, "project"),
    )
    if _body_bool(b, "touch", True):
        store.note_recall(b["query"], [item.memory.id for item in res.items], pack=True,
                          narrowed=narrowed(*(b.get(name) for name in _NARROWING)))
    return 200, _pack_payload(res)


def _auto_context(store: MemoryStore, m, q, b):
    task = _require(b, "task")
    res = store.auto_context_pack(
        task=task,
        token_budget=_body_int(b, "token_budget", 800),
        max_phrases=_body_int(b, "max_phrases", 3),
        mode=b.get("mode") or "hybrid",
        min_cosine=_body_float(b, "min_cosine"),
        header=_body_text(b, "header", "## Relevant memory"),
        compress=_body_bool(b, "compress"),
        compress_threshold=_compress_threshold(b),
        compress_min_group=_body_int(b, "compress_min_group", 2),
        lexical_index=b.get("lexical_index") or "pool",
        min_trust=b.get("min_trust") or None,
        touch=_body_bool(b, "touch", True),
        sanitize_query=_body_bool(b, "sanitize_query", remote_default()),
        fence=_body_bool(b, "fence"),
        weights=_weights_from_body(b),
        project=_opt_str(b, "project"),
    )
    if _body_bool(b, "touch", True):   # a task is not a question: what it lacks is no gap
        store.note_recall(task, [item.memory.id for item in res.items], pack=True, narrowed=True)
    payload = _pack_payload(res)
    payload["queries"] = res.queries
    return 200, payload


def _feedback(store: MemoryStore, m, q, b):
    ids, signal = b.get("ids"), _require(b, "signal")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("ids must be a list of strings")
    weight = _body_float(b, "weight")
    rated = store.feedback(ids, signal, weight=1.0 if weight is None else weight,
                           query=_opt_str(b, "query"))
    return 200, feedback_report(ids, rated, signal)


def _link(store: MemoryStore, m, q, b):
    try:
        store.link(src_id=_require(b, "src_id"), dst_id=_require(b, "dst_id"),
                   rel=b.get("rel", "related"))
    except KeyError as e:
        # unknown id → 404; a bad rel/self-link (ValueError) becomes 400
        # via the dispatcher.
        raise HttpError(404, e.args[0] if e.args else str(e))
    store.note_use([b["src_id"], b["dst_id"]], "linked")
    return 200, {"ok": True}


def _gap_open(store: MemoryStore, m, q, b):
    gap, new = store.gap_open(_require(b, "question"), tags=_body_tags(b),
                              importance=_body_float(b, "importance"))
    return (201 if new else 200), {"new": new, **gap_report(gap)}


def _gap_list(store: MemoryStore, m, q, b):
    gaps = store.gap_list(_qs_one(q, "status") or "open",  # type: ignore[arg-type]
                          limit=_as_int(_qs_one(q, "limit"), 50))
    return 200, {"gaps": [gap_report(g) for g in gaps], **store.gap_status()}


def _gap_resolve(store: MemoryStore, m, q, b):
    try:
        gap = store.gap_resolve(m.group("id"), _require(b, "answer_id"))
    except KeyError as e:
        raise HttpError(404, e.args[0] if e.args else str(e))
    return 200, gap_report(gap)


def _unlink(store: MemoryStore, m, q, b):
    removed = store.unlink(src_id=_require(b, "src_id"),
                           dst_id=_require(b, "dst_id"), rel=b.get("rel"))
    return 200, {"removed": removed}


def _supersede(store: MemoryStore, m, q, b):
    try:
        store.supersede(old_id=_require(b, "old_id"), new_id=_require(b, "new_id"))
    except KeyError as e:
        # unknown id → 404; self-supersede/cycle (ValueError) becomes 400
        # via the dispatcher.
        raise HttpError(404, e.args[0] if e.args else str(e))
    store.note_use([b["old_id"]], "superseded")
    return 200, {"ok": True}


def _conflicts(store: MemoryStore, m, q, b):
    found = store.find_conflicts(memory_id=b.get("memory_id"),
                                 threshold=_body_float(b, "threshold"))
    return 200, {"conflicts": [
        {"kind": c.kind, "reason": c.reason, "similarity": c.similarity,
         "a": {"id": c.a.id, "text": c.a.text[:120], "type": c.a.type},
         "b": {"id": c.b.id, "text": c.b.text[:120], "type": c.b.type}}
        for c in found
    ]}


def _restore(store: MemoryStore, m, q, b):
    mid = _require(b, "memory_id")
    if store.get(mid) is None:
        raise HttpError(404, "memory not found")
    return 200, {"restored": store.restore(mid), "id": mid}


def _subgraph(store: MemoryStore, m, q, b):
    ids = b.get("memory_ids")
    if isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, list) or not ids:
        raise HttpError(400, "missing required field: memory_ids")
    graph = store.subgraph([str(i) for i in ids], depth=_body_int(b, "depth", 1))
    return 200, {
        "nodes": [_mem_dict(x) for x in graph.nodes.values()],
        "edges": [{"src": s, "dst": d, "rel": r} for s, d, r in graph.edges],
    }


def _undo(store: MemoryStore, m, q, b):
    """Reverse a journaled mutation: the newest, one by number or ts, or the
    newest touching a given memory."""
    ts, seq = _body_float(b, "ts"), _body_opt_int(b, "seq")
    mid = b.get("memory_id")
    if seq is not None:
        entry = store.journal.find_by_seq(seq)
        if entry is None:
            raise HttpError(404, f"no journal entry with seq={seq}")
    elif ts is not None:
        entry = store.journal.find_by_ts(ts)
        if entry is None:
            raise HttpError(404, f"no journal entry at ts={ts}")
    else:
        candidates = [e for e in store.journal.read()
                      if mid is None or store._entry_touches(e, str(mid))]
        if not candidates:
            raise HttpError(404, "no journal entry to undo")
        entry = candidates[-1]
    ok = store.undo(entry)
    return 200, {"ok": ok, "op": entry.op, "id": entry.id, "ts": entry.ts, "seq": entry.seq,
                 "actor": entry.actor}


def _nuke(store: MemoryStore, m, q, b):
    """Delete every memory. Guarded by an explicit confirm string so a stray
    DELETE can't empty the store."""
    if b.get("confirm") != "DELETE ALL":
        raise HttpError(400, 'refusing to nuke: pass {"confirm": "DELETE ALL"}')
    return 200, {"ok": True, "deleted": store.nuke()}


def _erase(store: MemoryStore, m, q, b):
    """Erase one scope from every file the store keeps. Counts only unless
    ``apply``; applying needs the confirm string, like /nuke."""
    scope = {name: _body_text(b, name) or "" for name in SCOPE_FIELDS}
    apply = _body_bool(b, "apply")
    if apply and b.get("confirm") != "ERASE":
        raise HttpError(400, 'refusing to erase: pass {"confirm": "ERASE"}')
    try:
        return 200, store.erase_scope(scope, apply=apply, verify=_body_bool(b, "verify", True))
    except ReadOnlyError as e:
        raise HttpError(409, str(e))


def _privacy_scan(store: MemoryStore, m, q, b):
    return 200, store.pii_scan(limit=max(_as_int(_qs_one(q, "limit"), 50), 0))


def _journal_compact(store: MemoryStore, m, q, b):
    keep_days = _body_float(b, "keep_days")
    try:
        summary = store.compact_journal(
            keep_days=30.0 if keep_days is None else keep_days,
            before=_time(_body_text(b, "before")))
    except ReadOnlyError as e:
        raise HttpError(409, str(e))
    return 200, summary.to_dict()


def _journal(store: MemoryStore, m, q, b):
    entries = list(store.journal.read(
        op=_qs_one(q, "op"),
        since=_time(_qs_one(q, "since")),
    ))
    n = _as_int(_qs_one(q, "n"), 20)
    if n > 0:
        entries = entries[-n:]
    return 200, {"count": len(entries),
                 "entries": [_journal_entry_dict(e) for e in entries]}


CHANGES_MAX_LIMIT = 5000
WAIT_MAX_SECONDS = 25.0
WAIT_POLL_SECONDS = 0.25
WAIT_MAX_CLIENTS = 16
_waiters = threading.BoundedSemaphore(WAIT_MAX_CLIENTS)


def _wait_for_change(store: MemoryStore, since: int, seconds: float) -> None:
    """Return once the journal has moved past *since*, or after *seconds*.

    Runs outside the store lock and looks at the journal file only, so waiting
    clients cost the others nothing.
    """
    deadline = time.monotonic() + min(seconds, WAIT_MAX_SECONDS)
    seen = None
    while True:
        try:
            stat = store.journal.path.stat()
            now = (stat.st_ino, stat.st_size)
        except OSError:
            now = (0, 0)
        if now != seen:
            seen = now
            if store.journal.head() != since:
                return
        left = deadline - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(WAIT_POLL_SECONDS, left))


def _await_change(store: MemoryStore, q) -> None:
    """The waiting half of ``GET /changes?wait=``. The dispatcher runs it
    before it takes the store lock or enters the request's scope: a wait
    inside either would hold up every other request for as long as it lasts,
    and the scope belongs to the one store object all requests share."""
    wait = _as_float(_qs_one(q, "wait")) or 0.0
    if wait <= 0:
        return
    if not _waiters.acquire(blocking=False):
        raise HttpError(429, "too many waiting clients", {"Retry-After": "1"})
    try:
        _wait_for_change(store, _as_int(_qs_one(q, "since"), 0), wait)
    finally:
        _waiters.release()


def _changes(store: MemoryStore, m, q, b):
    since = _as_int(_qs_one(q, "since"), 0)
    page = store.changes(
        since, limit=min(_as_int(_qs_one(q, "limit"), 500), CHANGES_MAX_LIMIT),
        include=_qs_one(q, "include") or "ids")
    return 200, page.to_dict()


def _str_list(b: dict[str, Any], key: str) -> "list[str] | None":
    """Coerce a body field that may be a single string or a list of strings."""
    v = b.get(key)
    if v is None:
        return None
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [str(x) for x in v]
    raise HttpError(400, f"{key}: expected a string or list of strings")


_ARCHIVE_DENIED = (
    "archive routes read/write server-side paths and require a configured "
    "auth token; use the `houkai export` / `houkai import` CLI commands for "
    "tokenless local use"
)


_BROWSER_DENIED = (
    "cross-origin browser requests are refused; call the API from a "
    "non-browser client (no Origin header)"
)
_HOST_DENIED = (
    "Host header must be an IP address or localhost when no auth token is "
    "configured (DNS-rebinding protection)"
)


_FILESYSTEM_PATHS = frozenset(
    route.split(" ", 1)[1] for cap in registry().values() if cap.filesystem
    for route in cap.routes)


def _origin_allowed(origin: str | None) -> bool:
    """Browsers attach ``Origin`` to every cross-origin fetch/XHR and to every
    non-GET request; API clients (curl, SDKs, agents) do not. A text/plain
    "simple" POST needs no CORS preflight, so without this check any web page
    the user visits could drive /nuke or /trash/purge on a loopback server.
    """
    return not origin


def _host_allowed(host: str | None, auth_token: str | None) -> bool:
    """Reject DNS-rebinding: a hostile domain re-resolved to 127.0.0.1 gives a
    page same-origin access, but its ``Host`` header still carries the hostile
    name. Tokenless servers only accept IP literals and ``localhost``; with a
    token configured a rebinding page cannot authenticate anyway.
    """
    if auth_token or not host:
        return True
    name = host.strip()
    if name.startswith("["):              # [::1]:8077
        name = name[1:].split("]", 1)[0]
    elif name.count(":") == 1:            # 127.0.0.1:8077 / localhost:8077
        name = name.split(":", 1)[0]
    name = name.rstrip(".").lower()
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def _archive_route_allowed(path: str, auth_token: str | None) -> bool:
    """Whether a route may run for this caller, given its ``filesystem`` flag.

    /export and /import reach past the store onto the server's filesystem
    (arbitrary read into the store / arbitrary .gz write), so unlike the
    store-scoped routes they are never offered without a configured token.
    A peer-address check is not a substitute: the stdlib handler accepts any
    Content-Type, so even a loopback bind is reachable by a drive-by
    cross-origin POST from a browser, and localhost proxies forward remote
    callers with a loopback peer address. Local tokenless workflows use the
    CLI, which talks to the store directly. An EMPTY token counts as
    unconfigured — its "Bearer " header carries no secret.
    """
    return bool(auth_token) or path not in _FILESYSTEM_PATHS


def _on_disk(fn: Callable) -> Callable:
    """For the routes given a path of this machine: one that cannot be used is
    the caller's mistake."""
    @functools.wraps(fn)
    def route(store: MemoryStore, m, q, b):
        path = b.get("path")
        if isinstance(path, str) and path and not path.strip():
            raise HttpError(400, "path is blank")
        try:
            return fn(store, m, q, b)
        except OSError as e:
            if e.errno in (errno.ENOSPC, errno.EDQUOT, errno.EIO):
                raise
            log.warning("%s %r: %s", fn.__name__, path, e)
            raise HttpError(400, f"cannot use this path: {e.strerror or 'input/output error'}")
    return route


@_on_disk
def _export(store: MemoryStore, m, q, b):
    """Write a .ahkai archive to a server-side path. The path is resolved on
    the server; these routes require a configured auth token (see
    _archive_route_allowed)."""
    summary = store.export(
        _require(b, "path"),
        include_vectors=_body_bool(b, "include_vectors", True),
        include_superseded=_body_bool(b, "include_superseded"),
        types=_str_list(b, "types"),
        tags=_str_list(b, "tags"),
        since=_time(b.get("since")),
    )
    return 200, {"path": str(summary.path), "count": summary.count,
                 "bytes": summary.bytes, "elapsed": round(summary.elapsed, 4)}


def _code_verify(store: MemoryStore, m, q, b):
    """Needs a code root in the server's configuration: a client cannot name a
    directory to look in."""
    try:
        return 200, store.verify_code(_body_list(b, "ids")).to_dict()
    except KeyError as exc:
        raise HttpError(404, str(exc.args[0]))


def _code_reanchor(store: MemoryStore, m, q, b):
    try:
        return 200, store.reanchor(_body_list(b, "ids")).to_dict()
    except KeyError as exc:
        raise HttpError(404, str(exc.args[0]))


def _sync(store: MemoryStore, m, q, b):
    """Through the folder in the server's configuration; a client cannot name
    another."""
    folder = load_sync()
    if not folder:
        raise HttpError(400, "no sync folder is set up on this server")
    try:
        return 200, store.sync_with(folder, dry_run=_body_bool(b, "dry_run")).to_dict()
    except SyncError as exc:
        raise HttpError(409, str(exc))


@_on_disk
def _backup(store: MemoryStore, m, q, b):
    """Back up the whole store to a server-side path (requires a token, see
    _archive_route_allowed). There is no route to restore one: that needs this
    very server to be stopped."""
    path = b.get("path") or DEFAULT_DIR
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    try:
        summary = store.backup(path, tar=_body_bool(b, "tar"))
    except BackupBusyError as exc:
        return 503, {"error": str(exc), "code": "busy"}
    except BackupError as exc:
        return 400, {"error": str(exc)}
    return 200, summary.to_dict()


@_on_disk
def _import(store: MemoryStore, m, q, b):
    try:
        summary = store.import_(
            _require(b, "path"),
            on_conflict=b.get("on_conflict", "skip"),
            regenerate_vectors=_body_bool(b, "regenerate_vectors"),
            dry_run=_body_bool(b, "dry_run"),
            evict=_body_bool(b, "evict"),
        )
    except FileNotFoundError as e:
        raise HttpError(404, f"archive not found: {e}")
    except ImportConflictError as e:
        raise HttpError(409, str(e))
    except ImportError as e:
        raise HttpError(400, str(e))
    return 200, {
        "imported": summary.imported, "skipped": summary.skipped,
        "overwritten": summary.overwritten, "renamed": summary.renamed,
        "vectors_regenerated": summary.vectors_regenerated,
        "errors": [{"id": i, "error": msg} for i, msg in summary.errors],
    }


def _merge(store: MemoryStore, m, q, b):
    try:
        mem = store.merge(_require(b, "target_id"), _require(b, "other_id"),
                          separator=_body_text(b, "separator", "\n\n"))
    except MergeError as e:
        raise HttpError(404 if e.not_found else 400, str(e))
    return 200, _mem_dict(mem)


def _versions(store: MemoryStore, m, q, b):
    mid = m.group("id")
    if store.get(mid) is None:
        raise HttpError(404, "memory not found")
    return 200, {"id": mid, "versions": [
        {"ts": v.ts, "text": v.text, "tags": v.tags,
         "importance": v.importance, "source": v.source, "type": v.type}
        for v in store.versions(mid)
    ]}


def _tags(store: MemoryStore, m, q, b):
    include = _as_bool(_qs_one(q, "include_superseded"))
    return 200, {"tags": [{"tag": t, "count": n} for t, n
                          in store.list_tags(include_superseded=include)]}


def _rename_tag(store: MemoryStore, m, q, b):
    res = store.rename_tag(_require(b, "old"), _require(b, "new"))
    return 200, {"changed": res.changed, "tag": res.tag}


def _merge_tags(store: MemoryStore, m, q, b):
    sources = b.get("sources")
    if not isinstance(sources, list) or not sources:
        raise HttpError(400, "missing required field: sources")
    res = store.merge_tags([str(s) for s in sources], _require(b, "into"))
    return 200, {"changed": res.changed, "tag": res.tag}


def _delete_tag(store: MemoryStore, m, q, b):
    # The route regex matches the raw (percent-encoded) path so an encoded
    # "/" cannot change routing; decode the captured tag only after matching.
    res = store.delete_tag(unquote(m.group("tag")))
    return 200, {"changed": res.changed, "tag": res.tag}


def _find_path(store: MemoryStore, m, q, b):
    hops = store.find_path(_require(b, "from_id"), _require(b, "to_id"),
                           max_depth=_body_int(b, "max_depth", 6))
    path = []
    mems = store.get_many(mid for mid, _ in hops)
    for mid, rel in hops:
        mem = mems.get(mid)
        path.append({"id": mid, "rel": rel,
                     "text": (mem.text[:120] if mem else None)})
    return 200, {"found": bool(hops), "length": max(0, len(hops) - 1),
                 "path": path}


def _trash(store: MemoryStore, m, q, b):
    mid = _require(b, "memory_id")
    trashed = store.trash(mid)
    if not trashed:
        raise HttpError(404, "memory not found")
    return 200, {"trashed": True, "id": mid}


def _trash_list(store: MemoryStore, m, q, b):
    return 200, {"entries": [
        {"memory_id": e.memory_id, "deleted_at": e.deleted_at,
         "actor": e.actor, "text": (e.memory.get("text") or "")[:200]}
        for e in store.trash_list()
    ]}


def _trash_restore(store: MemoryStore, m, q, b):
    mem = store.trash_restore(_require(b, "memory_id"))
    if mem is None:
        raise HttpError(404, "not in the trash")
    return 200, _mem_dict(mem)


def _trash_purge(store: MemoryStore, m, q, b):
    """Drop one entry, apply a retention cutoff, or empty the trash.

    ``older_than_days`` is honoured here rather than ignored: read as a plain
    "no memory_id" request it would fall through to emptying the *whole* trash,
    so a client asking to reclaim month-old entries would irreversibly destroy
    every recoverable memory instead. The MCP tool takes the same two
    arguments, and refuses them together.
    """
    memory_id = b.get("memory_id") or None
    older_than = _body_float(b, "older_than_days")
    if memory_id is not None and older_than is not None:
        raise HttpError(400,
                        "pass either memory_id or older_than_days, not both")
    if older_than is not None:
        return 200, {"purged": store.trash_purge_expired(older_than)}
    return 200, {"purged": store.trash_purge(memory_id)}


def _body_opt_int(body: dict[str, Any], key: str) -> Optional[int]:
    return None if body.get(key) is None else _body_int(body, key, 0)


def _ingest(store: MemoryStore, m, q, b):
    limit = INGEST_REMOTE_MAX_CHUNKS
    max_chunks = _body_opt_int(b, "max_chunks")
    res = store.ingest(
        _require(b, "text"), source=_require(b, "source"),
        type=b.get("type") or "episodic", tags=_body_tags(b),
        importance=_body_float(b, "importance"), trust=b.get("trust") or "reported",
        chunker=b.get("chunker") or "markdown", max_chars=_body_opt_int(b, "max_chars"),
        min_chars=_body_int(b, "min_chars", 30), classify=_body_bool(b, "classify"),
        on_stale=b.get("on_stale") or "trash",
        restore_missing=_body_bool(b, "restore_missing"), dry_run=_body_bool(b, "dry_run"),
        card=_body_bool(b, "card"),
        max_chunks=limit if max_chunks is None else min(max_chunks, limit))
    return 200, res.to_dict()


def _sources(store: MemoryStore, m, q, b):
    return 200, {"sources": [s.to_dict() for s in
                             store.list_sources(prefix=_qs_one(q, "prefix"))]}


def _forget_source(store: MemoryStore, m, q, b):
    source, dry_run = _require(b, "source"), _body_bool(b, "dry_run", True)
    count = store.forget_source(source, dry_run=dry_run, hard=_body_bool(b, "hard"))
    return 200, {"source": source, "dry_run": dry_run,
                 ("would_remove" if dry_run else "removed"): count}


def _checkpoint(store: MemoryStore, m, q, b):
    items, diary = b.get("items") or [], b.get("diary")
    if not isinstance(items, list):
        raise HttpError(400, "items: must be a list")
    if diary is not None and not isinstance(diary, dict):
        raise HttpError(400, "diary: must be an object")
    threshold = _body_float(b, "dedup_threshold")
    res = store.checkpoint(items, diary=diary,
                           dedup_threshold=0.90 if threshold is None else threshold)
    return 200, res.to_dict()


def _opt_str(b: dict[str, Any], key: str) -> Optional[str]:
    return _require(b, key) if b.get(key) not in (None, "") else None


def _diary_write(store: MemoryStore, m, q, b):
    mem, created = store.diary_write(
        _require(b, "agent"), _require(b, "entry"), topic=_opt_str(b, "topic"),
        project=_opt_str(b, "project"), importance=_body_float(b, "importance"),
        idempotency_key=_opt_str(b, "idempotency_key"))
    return (201 if created else 200), {"stored": created, **_mem_dict(mem)}


def _diary_read(store: MemoryStore, m, q, b):
    agent = _qs_one(q, "agent")
    if not agent:
        raise HttpError(400, "missing required parameter: agent")
    mems = store.diary_read(agent, last_n=_as_int(_qs_one(q, "last_n"), 10),
                            project=_qs_one(q, "project"), since=_time(_qs_one(q, "since")))
    return 200, {"entries": [_mem_dict(mem) for mem in mems]}


def _fact_dict(mem: Any) -> dict[str, Any]:
    return {**_mem_dict(mem), **mem.fact_fields()}


def _fact_assert(store: MemoryStore, m, q, b):
    single = b.get("single_valued")
    if single is not None and not isinstance(single, bool):
        raise HttpError(400, "single_valued: must be true or false")
    res = store.fact_assert(
        _require(b, "subject"), _require(b, "predicate"), _require(b, "object"),
        valid_from=_time(b.get("valid_from")), single_valued=single,
        importance=_body_float(b, "importance"), trust=b.get("trust") or "trusted",
        source=_opt_str(b, "source"))
    return (200 if res.action == "unchanged" else 201), res.to_dict(_fact_dict)


def _fact_retract(store: MemoryStore, m, q, b):
    count = store.fact_retract(_require(b, "subject"), _require(b, "predicate"),
                               _opt_str(b, "object"), ended=_time(b.get("ended")))
    return 200, {"retracted": count}


def _fact_query(store: MemoryStore, m, q, b):
    return 200, store.fact_query(
        _qs_one(q, "subject"), _qs_one(q, "predicate"), as_of=_time(_qs_one(q, "as_of")),
        include_history=_as_bool(_qs_one(q, "include_history")),
        min_trust=_qs_one(q, "min_trust")).to_dict(_fact_dict)


def _fact_timeline(store: MemoryStore, m, q, b):
    subject = _qs_one(q, "subject")
    if not subject:
        raise HttpError(400, "missing required parameter: subject")
    mems = store.fact_timeline(subject, limit=_as_int(_qs_one(q, "limit"), TIMELINE_LIMIT))
    return 200, {"facts": [_fact_dict(mem) for mem in mems]}


def _wakeup(store: MemoryStore, m, q, b):
    pack = store.wakeup_pack(
        token_budget=_as_int(_qs_one(q, "token_budget"), 400),
        project=_qs_one(q, "project"), min_trust=_qs_one(q, "min_trust") or "reported")
    return 200, _pack_payload(pack)


def _spool(store: MemoryStore, m, q, b):
    return 200, spool.status(store.path, store.collection_name)


def _suggest_links(store: MemoryStore, m, q, b):
    basis = b.get("basis") or "entities"
    if basis == "corecall":
        return 200, store.plan_corecall_links(
            min_count=_body_int(b, "min_count", MIN_COUNT),
            max_links=_body_int(b, "max_links", MAX_LINKS),
            max_per_memory=_body_int(b, "max_per_memory", MAX_PER_MEMORY))
    if basis != "entities":
        raise HttpError(400, "basis: must be 'entities' or 'corecall'")
    return 200, store.plan_autolinks(
        max_links=_body_int(b, "max_links", MAX_LINKS),
        max_per_memory=_body_int(b, "max_per_memory", MAX_PER_MEMORY))


def _apply_links(store: MemoryStore, m, q, b):
    plan = b.get("plan")
    if not isinstance(plan, dict):
        raise HttpError(400, "plan: must be the object /links/suggest returned")
    try:
        if plan.get("kind") == "corecall":
            return 200, store.apply_corecall_links(plan)
        return 200, store.apply_autolinks(plan, force=_body_bool(b, "force"))
    except StalePlanError as exc:
        raise HttpError(409, str(exc))


# method, pattern, fn, needs_body, locked. An unlocked route runs beside the
# others, so it may only read files, never the collection.
Route = tuple[str, "re.Pattern[str]", Callable, bool, bool]

_ROUTES: list[Route] = [
    ("GET",    re.compile(r"^/health$"),                         _health,      False, True),
    ("GET",    re.compile(r"^/ready$"),                          _ready,       False, True),
    ("GET",    re.compile(r"^/stats$"),                          _stats,       False, True),
    ("GET",    re.compile(r"^/metrics$"),                        _metrics,     False, True),
    ("GET",    re.compile(r"^/memories$"),                       _list,        False, True),
    ("POST",   re.compile(r"^/memories$"),                       _remember,    True, True),
    ("POST",   re.compile(r"^/memories/batch$"),                 _remember_many, True, True),
    ("GET",    re.compile(r"^/memories/(?P<id>[^/]+)$"),         _get_one,     False, True),
    ("PATCH",  re.compile(r"^/memories/(?P<id>[^/]+)$"),         _edit,        True, True),
    ("DELETE", re.compile(r"^/memories/(?P<id>[^/]+)$"),         _forget,      False, True),
    ("GET",    re.compile(r"^/memories/(?P<id>[^/]+)/neighbors$"), _neighbors, False, True),
    ("GET",    re.compile(r"^/memories/(?P<id>[^/]+)/history$"), _history,     False, True),
    ("GET",    re.compile(r"^/memories/(?P<id>[^/]+)/at$"),      _get_at,      False, True),
    ("GET",    re.compile(r"^/state_at$"),                       _state_at,    False, True),
    ("POST",   re.compile(r"^/purge_expired$"),                  _purge_expired, True, True),
    ("GET",    re.compile(r"^/recall$"),                         _recall,      False, True),
    ("POST",   re.compile(r"^/recall$"),                         _recall,      True, True),
    ("POST",   re.compile(r"^/recall_pack$"),                    _recall_pack, True, True),
    ("POST",   re.compile(r"^/auto_context$"),                   _auto_context, True, True),
    ("POST",   re.compile(r"^/feedback$"),                       _feedback,    True, True),
    ("POST",   re.compile(r"^/gaps$"),                           _gap_open,    True, True),
    ("GET",    re.compile(r"^/gaps$"),                           _gap_list,    False, True),
    ("POST",   re.compile(r"^/gaps/(?P<id>[^/]+)/resolve$"),     _gap_resolve, True, True),
    ("POST",   re.compile(r"^/links$"),                          _link,        True, True),
    ("POST",   re.compile(r"^/unlink$"),                         _unlink,      True, True),
    ("POST",   re.compile(r"^/supersede$"),                      _supersede,   True, True),
    ("POST",   re.compile(r"^/restore$"),                        _restore,     True, True),
    ("POST",   re.compile(r"^/conflicts$"),                      _conflicts,   True, True),
    ("POST",   re.compile(r"^/subgraph$"),                       _subgraph,    True, True),
    ("POST",   re.compile(r"^/undo$"),                           _undo,        True, True),
    ("POST",   re.compile(r"^/nuke$"),                           _nuke,        True, True),
    ("POST",   re.compile(r"^/erase$"),                          _erase,       True, True),
    ("GET",    re.compile(r"^/privacy/scan$"),                   _privacy_scan, False, True),
    ("POST",   re.compile(r"^/code/verify$"),                    _code_verify, True, True),
    ("POST",   re.compile(r"^/code/reanchor$"),                  _code_reanchor, True, True),
    ("POST",   re.compile(r"^/journal/compact$"),                _journal_compact, True, True),
    ("GET",    re.compile(r"^/journal$"),                        _journal,     False, True),
    ("GET",    re.compile(r"^/changes$"),                        _changes,     False, False),
    ("POST",   re.compile(r"^/export$"),                         _export,      True, True),
    ("POST",   re.compile(r"^/import$"),                         _import,      True, True),
    ("POST",   re.compile(r"^/sync$"),                           _sync,        True, True),
    ("POST",   re.compile(r"^/backup$"),                         _backup,      True, True),
    ("POST",   re.compile(r"^/merge$"),                          _merge,       True, True),
    ("GET",    re.compile(r"^/memories/(?P<id>[^/]+)/versions$"), _versions,   False, True),
    ("GET",    re.compile(r"^/tags$"),                           _tags,        False, True),
    ("POST",   re.compile(r"^/tags/rename$"),                    _rename_tag,  True, True),
    ("POST",   re.compile(r"^/tags/merge$"),                     _merge_tags,  True, True),
    ("DELETE", re.compile(r"^/tags/(?P<tag>[^/]+)$"),            _delete_tag,  False, True),
    ("POST",   re.compile(r"^/find_path$"),                      _find_path,   True, True),
    ("POST",   re.compile(r"^/trash$"),                          _trash,       True, True),
    ("GET",    re.compile(r"^/trash$"),                          _trash_list,  False, True),
    ("POST",   re.compile(r"^/trash/restore$"),                  _trash_restore, True, True),
    ("POST",   re.compile(r"^/trash/purge$"),                    _trash_purge, True, True),
    ("POST",   re.compile(r"^/ingest$"),                         _ingest,      True, True),
    ("GET",    re.compile(r"^/sources$"),                        _sources,     False, True),
    ("POST",   re.compile(r"^/sources/forget$"),                 _forget_source, True, True),
    ("POST",   re.compile(r"^/checkpoint$"),                     _checkpoint,  True, True),
    ("POST",   re.compile(r"^/diary$"),                          _diary_write, True, True),
    ("GET",    re.compile(r"^/diary$"),                          _diary_read,  False, True),
    ("GET",    re.compile(r"^/wakeup$"),                         _wakeup,      False, True),
    ("GET",    re.compile(r"^/spool$"),                          _spool,       False, True),
    ("POST",   re.compile(r"^/links/suggest$"),                  _suggest_links, True, True),
    ("POST",   re.compile(r"^/links/apply$"),                    _apply_links, True, True),
    ("POST",   re.compile(r"^/facts$"),                          _fact_assert, True, True),
    ("POST",   re.compile(r"^/facts/retract$"),                  _fact_retract, True, True),
    ("GET",    re.compile(r"^/facts$"),                          _fact_query,  False, True),
    ("GET",    re.compile(r"^/facts/timeline$"),                 _fact_timeline, False, True),
]


def _embed_ahead(store: MemoryStore, fn: Callable, q: dict[str, list[str]],
                 b: dict[str, Any]) -> None:
    """Embed what a search is about to look for, before it takes the store's
    lock: the search then finds the vectors in the cache, and nobody else has
    waited for the embedding service. Anything wrong is left for the route."""
    if not getattr(store._embed_fn, "concurrent", False):
        return
    if fn is _auto_context:
        text = b.get("task")
    elif fn in (_recall, _recall_pack):
        text = b.get("query") or _qs_one(q, "query")
    else:
        return
    if not isinstance(text, str) or not text.strip():
        return
    if _body_bool(b, "sanitize_query", _as_bool(_qs_one(q, "sanitize_query"), remote_default())):
        text = sanitize_query(text).clean
    store._embed_ahead(fanout_queries(text, _body_int(b, "max_phrases", 3))
                       if fn is _auto_context else [text])


_ROUTE_PARAM = re.compile(r"\(\?P<(\w+)>[^)]*\)")

_MAX_BODY = 4 * 1024 * 1024  # 4 MiB cap on request bodies


def _route_name(method: str, pattern: "re.Pattern[str]") -> str:
    """``METHOD /path/{param}``, the form the capability registry uses."""
    path = pattern.pattern.removeprefix("^").removesuffix("$")
    path = _ROUTE_PARAM.sub(r"{\1}", path)
    return f"{method} {path}"


def build_handler(
    store: MemoryStore,
    *,
    auth_token: str | None = None,
    read_only: bool = False,
    store_lock: "threading.Lock | None" = None,
) -> type[BaseHTTPRequestHandler]:
    """Return a request-handler class bound to *store* and an optional token.

    ``read_only`` refuses every route that changes something and stops recalls
    from writing access counts.
    """
    if read_only:
        store.enter_read_only()
    # An empty token is a misconfiguration, not a credential: it would make
    # every route "protected" by a forgeable bare "Bearer " header (and count
    # as configured for the archive gate). Normalize it to no-auth.
    auth_token = auth_token or None

    # ThreadingHTTPServer dispatches each request on its own thread, but
    # MemoryStore mutations (link/unlink/supersede and the access-count bump in
    # _touch) are read-modify-write against ChromaDB and so race under
    # concurrency — concurrent writers clobber each other's updates. Serialise
    # all store access through one lock; ChromaDB already serialises internally,
    # so the throughput cost is negligible.
    store_lock = store_lock or threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "AIHoukai-HTTP"
        protocol_version = "HTTP/1.1"

        # quieter logging — one tidy line per request
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, status: int, payload: Any,
                  headers: "dict[str, str] | None" = None) -> None:
            self._drain_unread_body()
            if isinstance(payload, _Text):
                body, content_type = payload.encode("utf-8"), payload.content_type
            else:
                body, content_type = json.dumps(payload).encode("utf-8"), "application/json"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _drain_unread_body(self) -> None:
            # HTTP/1.1 keeps connections alive, so a request body that was
            # never read (404/405 path, 401 rejection, bodied GET/DELETE …)
            # stays in the socket buffer and gets parsed as the *start of the
            # next request*, desyncing every client that pools connections.
            # Read and discard it; if it's too large to drain cheaply, close
            # the connection instead.
            if self._body_consumed:
                return
            self._body_consumed = True
            try:
                length = int(self.headers.get("Content-Length", 0) or 0)
            except (TypeError, ValueError):
                length = 0
            if length <= 0:
                return
            if length > _MAX_BODY:
                self.close_connection = True
                return
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)

        def _authorized(self, path: str) -> bool:
            if auth_token is None or path in ("/health", "/ready"):
                return True
            header = self.headers.get("Authorization", "")
            # Constant-time compare so a wrong token can't be recovered by
            # timing. Compare BYTES: the str overload raises TypeError on
            # non-ASCII input, which would crash the request thread with no
            # response instead of returning 401.
            return hmac.compare_digest(
                header.encode("utf-8"), f"Bearer {auth_token}".encode("utf-8")
            )

        def _read_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            if length > _MAX_BODY:
                raise HttpError(413, "request body too large")
            raw = self.rfile.read(length)
            self._body_consumed = True
            try:
                data = json.loads(raw or b"{}")
            except (ValueError, RecursionError) as exc:
                raise HttpError(400, f"invalid JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise HttpError(400, "JSON body must be an object")
            if b"\\u" in raw:
                try:
                    json.dumps(data, ensure_ascii=False).encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise HttpError(400, "JSON body has half of a surrogate pair, "
                                         "which is not text") from exc
            return data

        def _dispatch(self) -> None:
            self._body_consumed = False
            parts = urlsplit(self.path)
            path = parts.path.rstrip("/") or "/"
            query = parse_qs(parts.query)

            if not _origin_allowed(self.headers.get("Origin")):
                self._send(403, {"error": _BROWSER_DENIED})
                return

            if not _host_allowed(self.headers.get("Host"), auth_token):
                self._send(403, {"error": _HOST_DENIED})
                return

            if not self._authorized(path):
                self._send(401, {"error": "unauthorized"})
                return

            if not _archive_route_allowed(path, auth_token):
                self._send(403, {"error": _ARCHIVE_DENIED})
                return

            # HEAD is GET without a body (_send suppresses it) — without this
            # mapping every HEAD, including HEAD /health probes, was a 405.
            command = "GET" if self.command == "HEAD" else self.command

            allowed: list[str] = []
            for method, pattern, fn, needs_body, locked in _ROUTES:
                match = pattern.match(path)
                if not match:
                    continue
                allowed.append(method)
                if method != command:
                    continue
                cap = capability_for_route(_route_name(method, pattern))
                refused = cap and refusal(cap, read_only=read_only)
                if refused:
                    self._send(403, refused)
                    return
                try:
                    body = self._read_body() if needs_body else {}
                    _embed_ahead(store, fn, query, body)
                    scope = _request_scope(self.headers)
                    if not locked:
                        _await_change(store, query)
                    # The scope is the store's while the request runs, and the
                    # store is one object for every request: nothing enters a
                    # scope, an empty one included, except under the lock.
                    with store_lock, store.scoped(scope):
                        status, payload = fn(store, match, query, body)
                    self._send(status, payload)
                except HttpError as e:
                    self._send(e.status, {"error": e.message}, e.headers)
                except QuotaExceededError as e:
                    self._send(507, e.to_dict())
                except EmbeddingRefused as e:
                    self._send(400, {"error": str(e)})
                except EmbeddingError as e:
                    # Not a fault of this server, and worth another try.
                    log.warning("%s %s: %s", method, path, e)
                    self._send(503, {"error": "the embedding service is not available"})
                except ValueError as e:
                    # Store-level validation (bad mode/type/rel/polarity …)
                    # is caller error, not an internal fault.
                    self._send(400, {"error": str(e)})
                except Exception:  # noqa: BLE001 — surface as 500, keep serving
                    # Don't leak internals (exception type/message/trace) to the
                    # client; the request id finds the traceback in the log.
                    rid = uuid.uuid4().hex[:12]
                    log.exception("request %s failed: %s %s", rid, method, path)
                    self._send(500, {"error": "internal server error",
                                     "request_id": rid})
                return

            if allowed:
                self._send(405, {"error": "method not allowed"},
                           {"Allow": ", ".join(sorted(set(allowed)))})
            else:
                self._send(404, {"error": "not found"})

        # all verbs funnel through one dispatcher
        do_GET = _dispatch
        do_POST = _dispatch
        do_PATCH = _dispatch
        do_DELETE = _dispatch
        do_HEAD = _dispatch
        do_PUT = _dispatch
        do_OPTIONS = _dispatch

        def send_error(self, code: int, message: str | None = None,
                       explain: str | None = None) -> None:
            """What the standard library refuses by itself (an unknown method, a
            malformed request line) is answered in JSON like everything else."""
            self.close_connection = True
            self._body_consumed = True
            self._send(int(code), {"error": message or HTTPStatus(code).phrase})

    return Handler


class _Server(ThreadingHTTPServer):
    # The stdlib default listen backlog is 5, so a burst of simultaneous
    # connections gets reset by the kernel (ECONNRESET) before accept(). Raise
    # it so concurrent clients are queued rather than dropped. daemon_threads
    # lets the process exit promptly without joining in-flight workers.
    request_queue_size = 128
    daemon_threads = True
    store: MemoryStore
    store_lock: threading.Lock


def make_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8077,
    store: MemoryStore | None = None,
    path: str = "./.chroma",
    collection: str = "ai_houkai",
    auth_token: str | None = None,
    read_only: bool = False,
) -> ThreadingHTTPServer:
    """Construct (but do not start) a threaded HTTP server.

    Pass an existing *store* to reuse it, or let one be created from *path* /
    *collection*.  The store's actor is set to ``"http"`` so journal entries are
    attributable to this front-end.
    """
    if store is None:
        store = MemoryStore(path=path, collection=collection, actor="http",
                            entity_fn=auto_entities(), scope=Scope.from_env(),
                            **load_quota(), **load_feedback(), **load_corecall(),
                            **load_experimental(), **load_answer(), **load_code(),
                            **load_privacy())
    lock = threading.Lock()
    handler = build_handler(store, auth_token=auth_token, read_only=read_only,
                            store_lock=lock)
    httpd = _Server((host, port), handler)
    httpd.store, httpd.store_lock = store, lock
    return httpd


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8077,
    store: MemoryStore | None = None,
    path: str = "./.chroma",
    collection: str = "ai_houkai",
    auth_token: str | None = None,
    read_only: bool = False,
) -> None:
    """Create and run the HTTP server until interrupted (blocking)."""
    httpd = make_server(
        host=host, port=port, store=store, path=path,
        collection=collection, auth_token=auth_token, read_only=read_only,
    )
    load_model = getattr(httpd.store._embed_fn, "load", None)
    if load_model:
        load_model()  # now, not while the first caller waits
    hooks = load_hooks()
    service = SpoolService(httpd.store, httpd.store_lock, interval=hooks.spool_interval,
                           token_budget=hooks.wakeup_token_budget).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        service.close()


def run() -> None:
    """Console-script entrypoint (``ai-houkai-serve``).

    Configured entirely through the environment so it needs no CLI deps:
      AI_HOUKAI_PATH         Chroma store path        (default ./.chroma)
      AI_HOUKAI_COLLECTION   collection name          (default ai_houkai)
      AI_HOUKAI_HTTP_HOST    bind address             (default 127.0.0.1)
      AI_HOUKAI_HTTP_PORT    bind port                (default 8077)
      AI_HOUKAI_HTTP_TOKEN   optional bearer token
      AI_HOUKAI_READ_ONLY    1 refuses every change
    """

    serve(
        host=os.environ.get("AI_HOUKAI_HTTP_HOST", "127.0.0.1"),
        port=int(os.environ.get("AI_HOUKAI_HTTP_PORT", "8077")),
        # expanduser: AI_HOUKAI_PATH=~/mem must not create a literal ./~ dir
        path=os.path.expanduser(os.environ.get("AI_HOUKAI_PATH", "./.chroma")),
        collection=os.environ.get("AI_HOUKAI_COLLECTION", "ai_houkai"),
        auth_token=os.environ.get("AI_HOUKAI_HTTP_TOKEN") or None,
        read_only=read_only_from_env(),
    )


if __name__ == "__main__":
    run()
