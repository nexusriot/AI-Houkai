"""Telling a subscribed client that a resource changed.

The change feed (the journal, read by number) says what happened to the store,
whoever did it: this server, the CLI, a hook draining its queue. A watcher
follows it while somebody is subscribed and turns each change into the
addresses it touches; a client that asked about one of them is told to read it
again. Nothing is said about what changed, and nothing is replayed: a client
that was away reads again when it comes back.

Clients of the 2026 protocol subscribe with ``subscriptions/listen``, served by
the SDK from the bus this module publishes to. Older ones send
``resources/subscribe``, kept here by session.
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import quote

import anyio
import anyio.to_thread
from mcp.server.subscriptions import InMemorySubscriptionBus, ResourceUpdated, ServerEvent
from mcp.types import EmptyResult, SubscribeRequestParams, UnsubscribeRequestParams

from ai_houkai.memory_system.store import MemoryStore
from ai_houkai.memory_system.timeline import Change

log = logging.getLogger(__name__)

INTERVAL_ENV = "AI_HOUKAI_NOTIFY_INTERVAL"
DEFAULT_INTERVAL = 1.0
MIN_INTERVAL = 0.05
PAGE = 500
MAX_PAGES = 20           # per look; a larger backlog is told as "everything changed"
MAX_LEGACY = 1024        # subscriptions kept for clients of the older protocol

RECENT, STATS, WAKEUP, PINNED = (
    "houkai://recent", "houkai://stats", "houkai://wakeup", "houkai://pinned")
EVERYTHING = frozenset({RECENT, STATS, WAKEUP, PINNED})
_DIARY = "diary:"


def interval_from_env() -> float:
    """Seconds between looks at the change feed; 0 switches notifications off."""
    raw = os.environ.get(INTERVAL_ENV, "").strip()
    if not raw:
        return DEFAULT_INTERVAL
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{INTERVAL_ENV} must be a number of seconds, got {raw!r}") from None
    if value != value or value < 0:
        raise ValueError(f"{INTERVAL_ENV} must not be negative")
    return 0.0 if value == 0 else max(MIN_INTERVAL, value)


def _address(kind: str, name: Any) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    return f"houkai://{kind}/{quote(name, safe='')}"


def uris_for(change: Change) -> set[str]:
    """The resources *change* touches."""
    if change.kind == "reset":
        return set(EVERYTHING)
    if change.kind not in ("upsert", "delete", "link"):
        return set()
    rows = [r for r in (change.before, change.after) if isinstance(r, Mapping)]
    found = {STATS}
    if (one := _address("memory", change.id)) and change.id != "*":
        found.add(one)
    if change.kind == "link":
        return found
    found |= {RECENT, WAKEUP}
    for row in rows:
        if row.get("pinned"):
            found.add(PINNED)
        source = row.get("source")
        if isinstance(source, str) and source.startswith(_DIARY):
            if agent := _address("diary", source[len(_DIARY):]):
                found.add(agent)
        if subject := _address("facts", row.get("fact_subject")):
            found.add(subject)
    return found


def _connection(ctx: Any) -> Any:
    """What lasts as long as the client stays: the session a request handler
    is given is made for that one request."""
    return getattr(ctx.session, "_connection", ctx.session)


class ChangeWatcher:
    """Follows one store's change feed from where it stood when first asked.

    A store bound to a scope reads a journal that holds its own entries only,
    so a memory outside the scope is never mentioned."""

    def __init__(self) -> None:
        self.cursor: int | None = None
        self.forgotten = 0          # times told to start again
        self._followed: Any = None  # the journal the cursor counts in

    def forget(self) -> None:
        """Nobody is listening: the next look starts from the present."""
        self.cursor = None
        self.forgotten += 1

    def look(self, store: MemoryStore) -> set[str]:
        """The resources changed since the last look; none on the first."""
        followed = getattr(store.journal, "path", None)
        if followed != self._followed:
            # Another store: a number from the last one means nothing here.
            self._followed = followed
            self.cursor = None
        if self.cursor is None:
            self.cursor = store.journal.head()
            return set()
        found: set[str] = set()
        for _ in range(MAX_PAGES):
            page = store.changes(self.cursor, limit=PAGE, include="full")
            if page.reset:
                found |= EVERYTHING
            for change in page.changes:
                found |= uris_for(change)
            moved = page.next != self.cursor
            self.cursor = page.next
            if page.next >= page.head or not moved:
                return found
        self.cursor = store.journal.head()
        return found | EVERYTHING


class CountingBus(InMemorySubscriptionBus):
    """The SDK's bus, which also knows whether anybody is listening."""

    def __init__(self) -> None:
        super().__init__()
        self.listeners = 0
        self.arriving: Callable[[], None] | None = None  # called before each joins
        self._count = threading.Lock()

    def subscribe(self, listener: Callable[[ServerEvent], None]) -> Callable[[], None]:
        if self.arriving is not None:
            self.arriving()
        leave = super().subscribe(listener)
        with self._count:
            self.listeners += 1
        left = False

        def unsubscribe() -> None:
            nonlocal left
            leave()
            with self._count:
                if not left:
                    left = True
                    self.listeners -= 1

        return unsubscribe


class Notifier:
    """Publishes resource changes of the store *get_store* returns.

    *lock* is held while the store is read, as for a tool call. ``serve`` is
    the server's lifespan: the watcher runs for as long as the server does.
    """

    def __init__(self, lock: Any, get_store: Callable[[], MemoryStore] | None = None,
                 interval: Callable[[], float] = interval_from_env) -> None:
        self.bus = CountingBus()
        self.get_store = get_store
        self._lock = lock
        self._interval = interval
        self._watcher = ChangeWatcher()
        self.bus.arriving = self._arriving
        self._legacy: dict[str, weakref.WeakSet[Any]] = {}
        self._running = 0

    def install(self, lowlevel: Any) -> None:
        """Serve ``resources/subscribe`` and ``unsubscribe`` on *lowlevel*."""
        lowlevel.add_request_handler("resources/subscribe", SubscribeRequestParams,
                                     self._subscribe)
        lowlevel.add_request_handler("resources/unsubscribe", UnsubscribeRequestParams,
                                     self._unsubscribe)

    def _arriving(self) -> None:
        """Somebody is about to listen. When nobody was, what the watcher last
        saw is from before they came: without this, a client arriving sooner
        than the next look was told of changes made while nobody listened."""
        if not self.wanted:
            self._watcher.forget()

    async def _subscribe(self, ctx: Any, params: SubscribeRequestParams) -> EmptyResult:
        self._arriving()
        uri = str(params.uri)
        if uri not in self._legacy and len(self._legacy) >= MAX_LEGACY:
            self._drop_empty()
        if uri in self._legacy or len(self._legacy) < MAX_LEGACY:
            client = _connection(ctx)
            if not any(client in clients for clients in self._legacy.values()):
                # Told when the client goes, so it is not watched for after.
                stack = getattr(client, "exit_stack", None)
                if stack is not None:
                    stack.callback(self._left, weakref.ref(client))
            self._legacy.setdefault(uri, weakref.WeakSet()).add(client)
        return EmptyResult()

    def _left(self, gone: "weakref.ref[Any]") -> None:
        client = gone()
        for clients in self._legacy.values():
            if client is not None:
                clients.discard(client)
        self._drop_empty()

    async def _unsubscribe(self, ctx: Any, params: UnsubscribeRequestParams) -> EmptyResult:
        sessions = self._legacy.get(str(params.uri))
        if sessions is not None:
            sessions.discard(_connection(ctx))
            if not sessions:
                del self._legacy[str(params.uri)]
        return EmptyResult()

    def _drop_empty(self) -> None:
        for uri in [u for u, sessions in self._legacy.items() if not sessions]:
            del self._legacy[uri]

    @property
    def wanted(self) -> bool:
        """Whether any client is waiting to hear of a change."""
        return self.bus.listeners > 0 or any(self._legacy.values())

    def _look(self) -> set[str]:
        if self.get_store is None:
            return set()
        with self._lock:
            return self._watcher.look(self.get_store())

    async def publish(self, uris: Iterable[str]) -> None:
        for uri in sorted(uris):
            await self.bus.publish(ResourceUpdated(uri))
            for client in list(self._legacy.get(uri, ())):
                try:
                    await client.send_resource_updated(uri)
                except Exception:  # a client that went away
                    # Its leaving may have dropped the whole entry by now.
                    if (left := self._legacy.get(uri)) is not None:
                        left.discard(client)

    async def once(self) -> set[str]:
        """Look at the feed and tell whoever listens; returns what was told."""
        if not self.wanted:
            self._watcher.forget()
            return set()
        forgotten = self._watcher.forgotten
        uris = await anyio.to_thread.run_sync(self._look)
        if forgotten != self._watcher.forgotten:
            # Whoever was listening left and somebody else came during the
            # look: what it found happened before they arrived.
            return set()
        await self.publish(uris)
        return uris

    async def _run(self, interval: float) -> None:
        while True:
            await anyio.sleep(interval)
            try:
                await self.once()
            except Exception:  # the store may be busy, moved or locked: try again later
                log.warning("could not read the change feed", exc_info=True)
                self._watcher.forget()

    @asynccontextmanager
    async def serve(self, _server: Any = None) -> AsyncIterator[None]:
        interval = self._interval()
        if not interval or self._running:
            # Off, or already watched for another connection of this process.
            yield
            return
        self._running += 1
        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(self._run, interval)
                try:
                    yield
                finally:
                    tasks.cancel_scope.cancel()
        finally:
            self._running -= 1
