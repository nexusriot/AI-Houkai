"""A client for the HTTP server, on the standard library alone.

    from ai_houkai.client import HoukaiClient

    houkai = HoukaiClient("http://127.0.0.1:8077", token="...")
    mem = houkai.remember("The staging cluster runs in Frankfurt", tags=["infra"])
    for hit in houkai.recall("where is staging", k=3)["results"]:
        print(hit["score"], hit["text"])

One method per route of the server, named as the :class:`MemoryStore` method
or MCP tool that does the same. ``ROUTES`` says which method calls which route,
and ``tests/test_client.py`` holds it against ``parity.json``, so a route added
to the server without a method here fails the build.

A method takes what the route needs by name and passes any other keyword on
unchanged, so an option the server gains is usable before this file knows it.
What comes back is the server's JSON as Python values, not model objects: the
client imports nothing of the store, and so needs none of its dependencies.
"""

from __future__ import annotations

import json
import socket
from http.client import HTTPException
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

__all__ = ["ROUTES", "HoukaiClient", "HoukaiConnectionError", "HoukaiError"]

Json = Any
SCOPE_HEADERS = {"owner_id": "X-Houkai-Owner", "agent_id": "X-Houkai-Agent",
                 "session_id": "X-Houkai-Session"}
MAX_RESPONSE = 256 * 1024 * 1024

# Which method of the client calls which route.
ROUTES: dict[str, str] = {
    "health": "GET /health",
    "ready": "GET /ready",
    "stats": "GET /stats",
    "metrics": "GET /metrics",
    "list_recent": "GET /memories",
    "remember": "POST /memories",
    "remember_many": "POST /memories/batch",
    "get": "GET /memories/{id}",
    "edit": "PATCH /memories/{id}",
    "forget": "DELETE /memories/{id}",
    "neighbors": "GET /memories/{id}/neighbors",
    "history": "GET /memories/{id}/history",
    "versions": "GET /memories/{id}/versions",
    "get_at": "GET /memories/{id}/at",
    "state_at": "GET /state_at",
    "purge_expired": "POST /purge_expired",
    "recall": "POST /recall",
    "recall_get": "GET /recall",
    "recall_pack": "POST /recall_pack",
    "auto_context": "POST /auto_context",
    "feedback": "POST /feedback",
    "gap_open": "POST /gaps",
    "gap_list": "GET /gaps",
    "gap_resolve": "POST /gaps/{id}/resolve",
    "link": "POST /links",
    "unlink": "POST /unlink",
    "supersede": "POST /supersede",
    "restore": "POST /restore",
    "merge": "POST /merge",
    "find_conflicts": "POST /conflicts",
    "subgraph": "POST /subgraph",
    "find_path": "POST /find_path",
    "suggest_links": "POST /links/suggest",
    "apply_links": "POST /links/apply",
    "undo": "POST /undo",
    "nuke": "POST /nuke",
    "erase_scope": "POST /erase",
    "pii_scan": "GET /privacy/scan",
    "compact_journal": "POST /journal/compact",
    "verify_code": "POST /code/verify",
    "reanchor": "POST /code/reanchor",
    "journal_tail": "GET /journal",
    "changes": "GET /changes",
    "export": "POST /export",
    "import_": "POST /import",
    "backup": "POST /backup",
    "sync": "POST /sync",
    "list_tags": "GET /tags",
    "rename_tag": "POST /tags/rename",
    "merge_tags": "POST /tags/merge",
    "delete_tag": "DELETE /tags/{tag}",
    "trash": "POST /trash",
    "trash_list": "GET /trash",
    "trash_restore": "POST /trash/restore",
    "trash_purge": "POST /trash/purge",
    "ingest": "POST /ingest",
    "list_sources": "GET /sources",
    "forget_source": "POST /sources/forget",
    "checkpoint": "POST /checkpoint",
    "diary_write": "POST /diary",
    "diary_read": "GET /diary",
    "wakeup": "GET /wakeup",
    "spool_status": "GET /spool",
    "fact_assert": "POST /facts",
    "fact_retract": "POST /facts/retract",
    "fact_query": "GET /facts",
    "fact_timeline": "GET /facts/timeline",
}


class HoukaiError(Exception):
    """The server answered with an error.

    ``status`` is the HTTP status, ``code`` the server's own word for the
    reason where it gives one (``read_only``, ``quota``, ``busy``, …), and
    ``body`` everything it sent.
    """

    def __init__(self, status: int, message: str, body: Json = None) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message
        self.body = body
        self.code: str | None = body.get("code") if isinstance(body, Mapping) else None


class HoukaiConnectionError(HoukaiError, ConnectionError):
    """The server could not be reached, or did not answer in time."""

    def __init__(self, message: str) -> None:
        super().__init__(0, message)


class _NoRedirect(HTTPRedirectHandler):
    """A redirect would carry the token to wherever the answer pointed."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _query_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, set, frozenset)):
        return ",".join(str(v) for v in value)
    return str(value)


def _given(values: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


class HoukaiClient:
    """Talks to one ``houkai serve`` (or ``ai-houkai-serve``) process.

    *token* is the server's bearer token, if it has one. *owner_id*,
    *agent_id* and *session_id* bind every request to a scope, as the
    ``X-Houkai-*`` headers do. *timeout* is in seconds, per request.
    Proxies from the environment are not used unless *trust_env* is set: a
    memory server is usually on this machine or the private network.

    Safe to share between threads: it keeps no connection and no state.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8077", *, token: str | None = None,
                 timeout: float = 30.0, owner_id: str | None = None,
                 agent_id: str | None = None, session_id: str | None = None,
                 trust_env: bool = False) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"base_url must be an http(s) address, got {base_url!r}")
        if parts.query or parts.fragment:
            raise ValueError("base_url must not carry a query or a fragment")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._headers = {"Accept": "application/json", "User-Agent": "ai-houkai-client"}
        if token:
            if any(c in token for c in "\r\n"):
                raise ValueError("token must be a single line")
            self._headers["Authorization"] = f"Bearer {token}"
        for name, value in (("owner_id", owner_id), ("agent_id", agent_id),
                            ("session_id", session_id)):
            if value is not None:
                if not isinstance(value, str) or not value.strip() or any(
                        c in value for c in "\r\n"):
                    raise ValueError(f"{name} must be a non-empty single line")
                # http.client writes a header as Latin-1; this makes the
                # bytes on the wire the UTF-8 the server reads.
                self._headers[SCOPE_HEADERS[name]] = value.encode("utf-8").decode("latin-1")
        handlers: list[Any] = [_NoRedirect()]
        if not trust_env:
            handlers.append(ProxyHandler({}))
        self._opener = build_opener(*handlers)

    def __repr__(self) -> str:
        return f"HoukaiClient({self.base_url!r})"

    def request(self, method: str, path: str, *, query: Mapping[str, Any] | None = None,
                body: Mapping[str, Any] | None = None, timeout: float | None = None,
                accept_status: tuple[int, ...] = ()) -> Json:
        """Send one request and return the decoded answer.

        The methods below all come through here; use it directly for a route
        this client does not know yet. Raises :class:`HoukaiError` for an
        error status not in *accept_status*, :class:`HoukaiConnectionError`
        when there is no answer.
        """
        url = self.base_url + path
        pairs = [(k, _query_value(v)) for k, v in (query or {}).items() if v is not None]
        if pairs:
            url += "?" + urlencode(pairs)
        headers = dict(self._headers)
        data = None
        if body is not None:
            data = json.dumps(dict(body)).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(url, data=data, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as resp:
                return self._decode(resp.read(MAX_RESPONSE + 1), resp.headers.get_content_type())
        except HTTPError as exc:
            with exc:
                payload = self._decode(exc.read(MAX_RESPONSE + 1), exc.headers.get_content_type(),
                                       lenient=True)
            if exc.code in accept_status:
                return payload
            message = (payload.get("error") if isinstance(payload, Mapping) else None) or exc.reason
            raise HoukaiError(exc.code, str(message), payload) from None
        except (URLError, HTTPException, socket.timeout, ConnectionError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise HoukaiConnectionError(f"{method} {self.base_url}{path}: {reason}") from exc

    @staticmethod
    def _decode(raw: bytes, content_type: str, lenient: bool = False) -> Json:
        if len(raw) > MAX_RESPONSE:
            raise HoukaiError(0, "the answer is larger than this client accepts")
        text = raw.decode("utf-8", "replace")
        if content_type != "application/json":
            return text
        try:
            return json.loads(text)
        except ValueError:
            if lenient:
                return text
            raise HoukaiError(0, "the server's answer is not JSON", text[:200]) from None

    def _call(self, name: str, *, query: Mapping[str, Any] | None = None,
              body: Mapping[str, Any] | None = None, timeout: float | None = None,
              accept_status: tuple[int, ...] = (), **path: str) -> Json:
        method, template = ROUTES[name].split(" ", 1)
        for key, value in path.items():
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a non-empty string")
            template = template.replace("{%s}" % key, quote(value, safe=""))
        return self.request(method, template, query=query, body=body, timeout=timeout,
                            accept_status=accept_status)

    # Liveness and numbers

    def health(self) -> dict[str, Any]:
        return self._call("health")

    def ready(self) -> dict[str, Any]:
        """The readiness report; ``ready`` in it is false when the answer was 503."""
        return self._call("ready", accept_status=(503,))

    def stats(self) -> dict[str, Any]:
        return self._call("stats")

    def metrics(self, format: str = "json") -> "dict[str, Any] | str":
        """Counters and latencies; ``format="prometheus"`` returns the text form."""
        return self._call("metrics", query={"format": format})

    # Memories

    def remember(self, text: str, **fields: Any) -> dict[str, Any]:
        """Store a memory. *fields*: type, tags, importance, source, pinned,
        trust, ttl_seconds, expires_at, idempotent, idempotency_key, …"""
        return self._call("remember", body={"text": text, **fields})

    def remember_many(self, items: list[dict[str, Any]], **options: Any) -> dict[str, Any]:
        return self._call("remember_many", body={"items": items, **options})

    def get(self, memory_id: str) -> "dict[str, Any] | None":
        """One memory, or None when there is none with that id."""
        try:
            return self._call("get", id=memory_id)
        except HoukaiError as exc:
            if exc.status == 404:
                return None
            raise

    def list_recent(self, limit: int | None = None, **query: Any) -> dict[str, Any]:
        return self._call("list_recent", query={"limit": limit, **query})

    def edit(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        return self._call("edit", id=memory_id, body=fields)

    def forget(self, memory_id: str) -> dict[str, Any]:
        return self._call("forget", id=memory_id)

    def purge_expired(self, dry_run: bool = False) -> dict[str, Any]:
        return self._call("purge_expired", body={"dry_run": dry_run})

    # Retrieval

    def recall(self, query: str, **knobs: Any) -> dict[str, Any]:
        """Memories about *query*, best first, under ``results``. *knobs*: k,
        type, tags, mode, min_importance, since, until, explain and the other
        ranking options."""
        return self._call("recall", body={"query": query, **knobs})

    def recall_get(self, query: str, **knobs: Any) -> dict[str, Any]:
        """:meth:`recall` as a GET, for what can be said in a query string."""
        return self._call("recall_get", query={"query": query, **knobs})

    def recall_pack(self, query: str, **knobs: Any) -> dict[str, Any]:
        """A block of context about *query* that fits ``token_budget``."""
        return self._call("recall_pack", body={"query": query, **knobs})

    def auto_context(self, task: str, **knobs: Any) -> dict[str, Any]:
        return self._call("auto_context", body={"task": task, **knobs})

    def feedback(self, ids: list[str], signal: str, **fields: Any) -> dict[str, Any]:
        return self._call("feedback", body={"ids": ids, "signal": signal, **fields})

    def gap_open(self, question: str, **fields: Any) -> dict[str, Any]:
        """Record that *question* has no answer in the store."""
        return self._call("gap_open", body={"question": question, **fields})

    def gap_list(self, **query: Any) -> dict[str, Any]:
        """Known gaps. *query*: status (open, resolved, all), limit."""
        return self._call("gap_list", query=query)

    def gap_resolve(self, gap_id: str, answer_id: str) -> dict[str, Any]:
        return self._call("gap_resolve", id=gap_id, body={"answer_id": answer_id})

    # Links and lifecycle

    def link(self, src_id: str, dst_id: str, rel: str | None = None) -> dict[str, Any]:
        return self._call("link", body=_given({"src_id": src_id, "dst_id": dst_id, "rel": rel}))

    def unlink(self, src_id: str, dst_id: str, rel: str | None = None) -> dict[str, Any]:
        return self._call("unlink", body=_given({"src_id": src_id, "dst_id": dst_id, "rel": rel}))

    def neighbors(self, memory_id: str, **query: Any) -> dict[str, Any]:
        """Linked memories. *query*: rel, direction, depth."""
        return self._call("neighbors", id=memory_id, query=query)

    def subgraph(self, memory_ids: list[str], **options: Any) -> dict[str, Any]:
        return self._call("subgraph", body={"memory_ids": memory_ids, **options})

    def find_path(self, from_id: str, to_id: str, max_depth: int | None = None) -> dict[str, Any]:
        return self._call("find_path", body=_given({"from_id": from_id, "to_id": to_id,
                                                    "max_depth": max_depth}))

    def suggest_links(self, **options: Any) -> dict[str, Any]:
        return self._call("suggest_links", body=options)

    def apply_links(self, plan: dict[str, Any], force: bool = False) -> dict[str, Any]:
        return self._call("apply_links", body={"plan": plan, "force": force})

    def supersede(self, old_id: str, new_id: str) -> dict[str, Any]:
        return self._call("supersede", body={"old_id": old_id, "new_id": new_id})

    def restore(self, memory_id: str) -> dict[str, Any]:
        return self._call("restore", body={"memory_id": memory_id})

    def merge(self, target_id: str, other_id: str, **options: Any) -> dict[str, Any]:
        return self._call("merge", body={"target_id": target_id, "other_id": other_id, **options})

    def find_conflicts(self, **options: Any) -> dict[str, Any]:
        """Duplicates and contradictions. *options*: memory_id, threshold, …"""
        return self._call("find_conflicts", body=options)

    # Tags

    def list_tags(self, include_superseded: bool | None = None) -> dict[str, Any]:
        return self._call("list_tags", query={"include_superseded": include_superseded})

    def rename_tag(self, old: str, new: str) -> dict[str, Any]:
        return self._call("rename_tag", body={"old": old, "new": new})

    def merge_tags(self, sources: list[str], into: str) -> dict[str, Any]:
        return self._call("merge_tags", body={"sources": sources, "into": into})

    def delete_tag(self, tag: str) -> dict[str, Any]:
        return self._call("delete_tag", tag=tag)

    # Trash

    def trash(self, memory_id: str) -> dict[str, Any]:
        return self._call("trash", body={"memory_id": memory_id})

    def trash_list(self) -> dict[str, Any]:
        return self._call("trash_list")

    def trash_restore(self, memory_id: str) -> dict[str, Any]:
        return self._call("trash_restore", body={"memory_id": memory_id})

    def trash_purge(self, **options: Any) -> dict[str, Any]:
        """Drop from the trash for good. *options*: memory_id, older_than_days."""
        return self._call("trash_purge", body=options)

    # History

    def history(self, memory_id: str) -> dict[str, Any]:
        return self._call("history", id=memory_id)

    def versions(self, memory_id: str) -> dict[str, Any]:
        return self._call("versions", id=memory_id)

    def get_at(self, memory_id: str, ts: "float | str") -> dict[str, Any]:
        return self._call("get_at", id=memory_id, query={"ts": ts})

    def state_at(self, ts: "float | str") -> dict[str, Any]:
        return self._call("state_at", query={"ts": ts})

    def journal_tail(self, n: int | None = None, **query: Any) -> dict[str, Any]:
        """The newest journal entries. *query*: op, since."""
        return self._call("journal_tail", query={"n": n, **query})

    def changes(self, since: int = 0, *, wait: float | None = None, **query: Any) -> dict[str, Any]:
        """What changed after journal number *since*; pass the answer's ``next``
        the next time. With *wait* the server holds the request up to that many
        seconds for something to happen. *query*: limit, include."""
        timeout = None if wait is None else max(self.timeout, float(wait) + 10.0)
        return self._call("changes", query={"since": since, "wait": wait, **query},
                          timeout=timeout)

    def undo(self, **which: Any) -> dict[str, Any]:
        """Reverse a journaled change. *which*: seq, ts or memory_id."""
        return self._call("undo", body=which)

    # Sources, sessions, facts

    def ingest(self, text: str, source: str, **options: Any) -> dict[str, Any]:
        return self._call("ingest", body={"text": text, "source": source, **options})

    def list_sources(self, prefix: str | None = None) -> dict[str, Any]:
        return self._call("list_sources", query={"prefix": prefix})

    def forget_source(self, source: str, **options: Any) -> dict[str, Any]:
        """Remove what one source brought in; a dry run unless ``dry_run=False``."""
        return self._call("forget_source", body={"source": source, **options})

    def checkpoint(self, items: list[dict[str, Any]], **options: Any) -> dict[str, Any]:
        return self._call("checkpoint", body={"items": items, **options})

    def diary_write(self, agent: str, entry: str, **options: Any) -> dict[str, Any]:
        return self._call("diary_write", body={"agent": agent, "entry": entry, **options})

    def diary_read(self, agent: str, **query: Any) -> dict[str, Any]:
        return self._call("diary_read", query={"agent": agent, **query})

    def wakeup(self, **query: Any) -> dict[str, Any]:
        """Context to start a session with. *query*: token_budget, project, min_trust."""
        return self._call("wakeup", query=query)

    def spool_status(self) -> dict[str, Any]:
        return self._call("spool_status")

    def fact_assert(self, subject: str, predicate: str, object: str,
                    **options: Any) -> dict[str, Any]:
        return self._call("fact_assert", body={"subject": subject, "predicate": predicate,
                                               "object": object, **options})

    def fact_retract(self, subject: str, predicate: str, **options: Any) -> dict[str, Any]:
        return self._call("fact_retract", body={"subject": subject, "predicate": predicate,
                                                **options})

    def fact_query(self, subject: str | None = None, **query: Any) -> dict[str, Any]:
        return self._call("fact_query", query={"subject": subject, **query})

    def fact_timeline(self, subject: str, limit: int | None = None) -> dict[str, Any]:
        return self._call("fact_timeline", query={"subject": subject, "limit": limit})

    # Operator's commands

    def export(self, path: str, **options: Any) -> dict[str, Any]:
        """Write an archive at *path* on the server. Needs a server with a token."""
        return self._call("export", body={"path": path, **options})

    def import_(self, path: str, **options: Any) -> dict[str, Any]:
        return self._call("import_", body={"path": path, **options})

    def backup(self, path: str | None = None, **options: Any) -> dict[str, Any]:
        return self._call("backup", body={**_given({"path": path}), **options})

    def sync(self, dry_run: bool = False) -> dict[str, Any]:
        """Have the server exchange changes with the user's other machines,
        through the folder it is configured with."""
        return self._call("sync", body={"dry_run": dry_run})

    def verify_code(self, memory_ids: list[str] | None = None) -> dict[str, Any]:
        """Which memories are about code that has changed, by the checkout the
        server was given."""
        return self._call("verify_code", body=_given({"ids": memory_ids}))

    def reanchor(self, memory_ids: list[str] | None = None) -> dict[str, Any]:
        """Confirm these memories against the code as it is now; without ids,
        only follow lines that moved."""
        return self._call("reanchor", body=_given({"ids": memory_ids}))

    def compact_journal(self, **options: Any) -> dict[str, Any]:
        """Fold older journal history into snapshots. *options*: keep_days, before."""
        return self._call("compact_journal", body=options)

    def pii_scan(self, limit: int | None = None) -> dict[str, Any]:
        return self._call("pii_scan", query={"limit": limit})

    def erase_scope(self, *, owner_id: str | None = None, agent_id: str | None = None,
                    session_id: str | None = None, apply: bool = False,
                    confirm: str | None = None, **options: Any) -> dict[str, Any]:
        """Erase everything written within a scope. Counts only unless *apply*,
        which the server accepts with ``confirm="ERASE"``. Cannot be undone."""
        return self._call("erase_scope", body={**_given({
            "owner_id": owner_id, "agent_id": agent_id, "session_id": session_id,
            "confirm": confirm}), "apply": apply, **options})

    def nuke(self, confirm: str) -> dict[str, Any]:
        """Delete every memory of the collection; *confirm* must be ``"DELETE ALL"``."""
        return self._call("nuke", body={"confirm": confirm})
