"""A subscribed MCP client is told when a resource changed."""

from __future__ import annotations

import asyncio
import warnings

import anyio
import pytest
from mcp.client import Client
from mcp.server.subscriptions import ResourceUpdated
from mcp.shared.exceptions import MCPDeprecationWarning

import ai_houkai.mcp_server.server as srv
from ai_houkai.mcp_server import notify
from ai_houkai.mcp_server.notify import (EVERYTHING, PINNED, RECENT, STATS, WAKEUP, ChangeWatcher,
                                         CountingBus, Notifier, interval_from_env, uris_for)
from ai_houkai.memory_system.timeline import Change
from ai_houkai.testing import make_store

FAST = "0.05"


@pytest.fixture()
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma")
    yield s
    s.client.close()


@pytest.fixture()
def server(tmp_path, monkeypatch):
    """The MCP server over a fresh store, looking at the feed often."""
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "db" / "chroma"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "notify")
    monkeypatch.setenv(notify.INTERVAL_ENV, FAST)
    monkeypatch.setattr(srv, "_store", None)
    yield srv
    if srv._store is not None:
        srv._store.client.close()
        srv._store = None


def change(kind, mid="m1", before=None, after=None):
    return Change(seq=1, ts=1.0, kind=kind, op="x", actor="t", id=mid, meta={},
                  before=before, after=after)


async def heard(sub, count, within=5.0):
    """The next *count* events of a subscription, as addresses."""
    got: list[str] = []
    with anyio.move_on_after(within):
        async for event in sub:
            assert isinstance(event, ResourceUpdated)
            got.append(event.uri)
            if len(got) == count:
                break
    return got


class TestAddresses:
    def test_a_new_memory(self):
        assert uris_for(change("upsert", after={"text": "x"})) == {
            "houkai://memory/m1", RECENT, STATS, WAKEUP}

    def test_a_pinned_one_on_either_side(self):
        assert PINNED in uris_for(change("upsert", after={"pinned": True}))
        assert PINNED in uris_for(change("upsert", before={"pinned": True},
                                         after={"pinned": False}))
        assert PINNED in uris_for(change("delete", before={"pinned": True}))
        assert PINNED not in uris_for(change("upsert", after={"pinned": False}))

    def test_a_diary_entry_and_a_fact(self):
        found = uris_for(change("upsert", after={"source": "diary:scribe",
                                                 "fact_subject": "Jane Doe/R&D"}))
        assert {"houkai://diary/scribe", "houkai://facts/Jane%20Doe%2FR%26D"} <= found
        assert not any("diary" in u or "facts" in u
                       for u in uris_for(change("upsert", after={"source": "text:doc",
                                                                 "fact_subject": ""})))

    def test_a_link_changes_the_memory_only(self):
        assert uris_for(change("link")) == {"houkai://memory/m1", STATS}

    def test_a_reset_changes_everything_listed(self):
        assert uris_for(change("reset", mid="*")) == EVERYTHING

    def test_a_signal_changes_nothing(self):
        assert uris_for(change("signal")) == set()

    def test_an_id_is_escaped(self):
        assert "houkai://memory/a%2Fb%20c" in uris_for(change("delete", mid="a/b c"))


class TestWatcher:
    def test_the_first_look_is_the_starting_point(self, store):
        store.remember("written before anybody listened")
        watcher = ChangeWatcher()
        assert watcher.look(store) == set() and watcher.cursor == store.journal.head()

    def test_then_it_reports_what_was_written(self, store):
        watcher = ChangeWatcher()
        watcher.look(store)
        mem = store.remember("something new", pinned=True)
        entry, _ = store.diary_write("scribe", "a day")
        assert watcher.look(store) == {
            f"houkai://memory/{mem.id}", f"houkai://memory/{entry.id}", RECENT, STATS, WAKEUP,
            PINNED, "houkai://diary/scribe"}
        assert watcher.look(store) == set(), "nothing twice"

    def test_a_change_by_another_process_is_seen(self, tmp_path, store):
        watcher = ChangeWatcher()
        watcher.look(store)
        other = make_store(tmp_path / "db" / "chroma")
        mem = other.remember("written elsewhere")
        other.client.close()
        assert f"houkai://memory/{mem.id}" in watcher.look(store)

    def test_another_collection_is_not_this_one(self, tmp_path, store):
        watcher = ChangeWatcher()
        watcher.look(store)
        other = make_store(tmp_path / "db" / "chroma", collection="other")
        other.remember("in the other collection")
        other.client.close()
        assert watcher.look(store) == set()

    def test_a_scope_hears_of_its_own_only(self, tmp_path, store):
        alice = make_store(tmp_path / "db" / "chroma", scope={"owner_id": "alice"})
        watcher = ChangeWatcher()
        watcher.look(alice)
        with store.scoped(owner_id="bob"):
            store.remember("bob's, which alice must not hear of")
        assert watcher.look(alice) == set()
        mine = alice.remember("alice's own")
        assert f"houkai://memory/{mine.id}" in watcher.look(alice)
        alice.client.close()

    def test_a_nuke_and_a_lost_place(self, store):
        watcher = ChangeWatcher()
        store.remember("x")
        watcher.look(store)
        store.nuke()
        assert watcher.look(store) == EVERYTHING
        watcher.cursor = store.journal.head() + 50
        assert watcher.look(store) == EVERYTHING and watcher.cursor == store.journal.head()

    def test_a_long_backlog_is_everything(self, store, monkeypatch):
        monkeypatch.setattr(notify, "PAGE", 2)
        monkeypatch.setattr(notify, "MAX_PAGES", 2)
        watcher = ChangeWatcher()
        watcher.look(store)
        ids = [store.remember(f"note {i}").id for i in range(9)]
        found = watcher.look(store)
        assert EVERYTHING <= found and f"houkai://memory/{ids[-1]}" not in found
        assert watcher.cursor == store.journal.head() and watcher.look(store) == set()

    def test_a_store_without_a_journal(self, tmp_path):
        quiet = make_store(tmp_path / "quiet" / "chroma", journal_enabled=False)
        watcher = ChangeWatcher()
        watcher.look(quiet)
        quiet.remember("unjournaled")
        assert watcher.look(quiet) == EVERYTHING
        quiet.client.close()


class TestSettings:
    def test_the_interval(self, monkeypatch):
        monkeypatch.delenv(notify.INTERVAL_ENV, raising=False)
        assert interval_from_env() == notify.DEFAULT_INTERVAL
        for raw, want in (("0", 0.0), ("2.5", 2.5), ("0.001", notify.MIN_INTERVAL), (" ", 1.0)):
            monkeypatch.setenv(notify.INTERVAL_ENV, raw)
            assert interval_from_env() == want
        for bad in ("soon", "-1", "nan"):
            monkeypatch.setenv(notify.INTERVAL_ENV, bad)
            with pytest.raises(ValueError, match=notify.INTERVAL_ENV):
                interval_from_env()

    def test_the_bus_counts_its_listeners(self):
        bus = CountingBus()
        leave_one, leave_two = bus.subscribe(print), bus.subscribe(print)
        assert bus.listeners == 2
        leave_one()
        leave_one()
        assert bus.listeners == 1
        leave_two()
        assert bus.listeners == 0

    def test_nobody_listening_costs_nothing(self, store):
        opened = []
        notifier = Notifier(srv.mcp.store_lock, lambda: opened.append(1) or store)
        assert asyncio.run(notifier.once()) == set() and opened == []

    def test_switched_off_it_does_not_watch(self, server, monkeypatch):
        monkeypatch.setenv(notify.INTERVAL_ENV, "0")

        async def go():
            async with Client(server.mcp) as client:
                async with client.listen(resource_subscriptions=[RECENT]) as sub:
                    await client.call_tool("remember", {"text": "nobody is told"})
                    return await heard(sub, 1, within=0.4)
        assert asyncio.run(go()) == []


class TestListening:
    """The 2026 protocol: ``subscriptions/listen``."""

    def test_a_subscriber_is_told_of_what_it_asked_about(self, server):
        async def go():
            async with Client(server.mcp) as client:
                assert client.server_capabilities.resources.subscribe is True
                async with client.listen(resource_subscriptions=[RECENT, PINNED]) as sub:
                    assert sub.honored.resource_subscriptions == [RECENT, PINNED]
                    await anyio.sleep(0.2)
                    await client.call_tool("remember", {"text": "an ordinary note"})
                    first = await heard(sub, 1)
                    await client.call_tool("remember", {"text": "a standing rule",
                                                        "pinned": True})
                    return first, sorted(await heard(sub, 2))
        first, second = asyncio.run(go())
        assert first == [RECENT], "stats and wakeup changed too, and were not asked about"
        assert second == sorted([RECENT, PINNED])

    def test_one_memory_can_be_followed(self, server):
        async def go():
            async with Client(server.mcp) as client:
                made = await client.call_tool("remember", {"text": "first wording"})
                mid = made.structured_content["id"]
                other = (await client.call_tool(
                    "remember", {"text": "another memory"})).structured_content["id"]
                async with client.listen(resource_subscriptions=[f"houkai://memory/{mid}"]) as sub:
                    await anyio.sleep(0.2)
                    await client.call_tool("edit", {"memory_id": other, "importance": 0.9})
                    await client.call_tool("edit", {"memory_id": mid, "text": "second wording"})
                    told = await heard(sub, 1)
                    [content] = (await client.read_resource(told[0])).contents
                    return mid, told, content.text
        mid, told, text = asyncio.run(go())
        assert told == [f"houkai://memory/{mid}"] and "second wording" in text

    def test_a_change_made_outside_the_server_is_told_too(self, server, tmp_path):
        async def go():
            async with Client(server.mcp) as client:
                await client.call_tool("stats", {})
                async with client.listen(resource_subscriptions=[STATS]) as sub:
                    await anyio.sleep(0.2)
                    outside = make_store(tmp_path / "db" / "chroma", collection="notify")
                    await anyio.to_thread.run_sync(outside.remember, "written by the CLI")
                    outside.client.close()
                    return await heard(sub, 1)
        assert asyncio.run(go()) == [STATS]

    def test_what_happened_before_listening_is_not_replayed(self, server):
        async def go():
            async with Client(server.mcp) as client:
                await client.call_tool("remember", {"text": "old news"})
                async with client.listen(resource_subscriptions=[RECENT]) as sub:
                    return await heard(sub, 1, within=0.5)
        assert asyncio.run(go()) == []

    @pytest.mark.parametrize("left_at", [0, 1, 5])
    def test_nor_when_they_arrive_before_the_first_look(self, server, monkeypatch, left_at):
        """Where an earlier listener left the watcher must not matter to the
        next one, however soon after the write they come (on a fast disk,
        sooner than one interval)."""
        monkeypatch.setenv(notify.INTERVAL_ENV, "0.3")
        server.get_store()
        server.mcp.notifier._watcher.cursor = left_at

        async def go():
            async with Client(server.mcp) as client:
                await client.call_tool("remember", {"text": "old news"})
                async with client.listen(resource_subscriptions=[RECENT]) as sub:
                    return await heard(sub, 1, within=0.7)
        assert asyncio.run(go()) == []

    def test_two_clients_each_get_theirs(self, server):
        async def go():
            async with Client(server.mcp) as one, Client(server.mcp) as two:
                async with one.listen(resource_subscriptions=[RECENT]) as first, \
                        two.listen(resource_subscriptions=[STATS]) as second:
                    await anyio.sleep(0.2)
                    await one.call_tool("remember", {"text": "seen by both"})
                    return await heard(first, 1), await heard(second, 1)
        assert asyncio.run(go()) == ([RECENT], [STATS])

    def test_the_watcher_stops_when_the_last_listener_leaves(self, server):
        async def go():
            async with Client(server.mcp) as client:
                async with client.listen(resource_subscriptions=[RECENT]):
                    await anyio.sleep(0.2)
                    listening = server.mcp.notifier.wanted
                await anyio.sleep(0.2)
                return listening, server.mcp.notifier.wanted
        assert asyncio.run(go()) == (True, False)


class TestOlderClients:
    """The 2025 protocol: ``resources/subscribe`` and a notification."""

    def run(self, server, steps):
        told: list[str] = []

        async def on_message(message):
            uri = getattr(getattr(message, "params", None), "uri", None)
            if uri:
                told.append(str(uri))

        async def go():
            async with Client(server.mcp, mode="legacy", message_handler=on_message) as client:
                assert client.protocol_version < "2026"
                assert client.server_capabilities.resources.subscribe is True
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", MCPDeprecationWarning)
                    await steps(client)
        asyncio.run(go())
        return told

    def test_subscribe_then_unsubscribe(self, server):
        async def steps(client):
            await client.subscribe_resource(RECENT)
            await anyio.sleep(0.2)
            made = await client.call_tool("remember", {"text": "told once"})
            await anyio.sleep(0.5)
            await client.unsubscribe_resource(RECENT)
            await client.call_tool("forget", {"memory_id": made.structured_content["id"]})
            await anyio.sleep(0.4)
        assert self.run(server, steps) == [RECENT]
        assert server.mcp.notifier.wanted is False

    def test_a_client_that_leaves_while_being_told(self, server):
        """Its leaving drops its entry; the others are still told, of this
        address and of the ones after it."""
        told: list[str] = []
        notifier = server.mcp.notifier

        class Leaving:
            async def send_resource_updated(self, uri):
                notifier._legacy.pop(uri, None)     # what the exit callback does
                raise RuntimeError("the connection closed")

        class Staying:
            async def send_resource_updated(self, uri):
                told.append(uri)

        async def go():
            leaving, staying = Leaving(), Staying()
            for uri in (RECENT, STATS):
                notifier._legacy[uri] = {leaving, staying}
            await notifier.publish([RECENT, STATS])
        try:
            asyncio.run(go())
        finally:
            notifier._legacy.clear()
        assert STATS in told

    def test_a_client_that_left_is_forgotten(self, server):
        async def steps(client):
            await client.subscribe_resource(STATS)
        assert self.run(server, steps) == []
        assert server.mcp.notifier.wanted is False

    def test_the_number_kept_is_bounded(self, server, monkeypatch):
        monkeypatch.setattr(notify, "MAX_LEGACY", 3)

        async def steps(client):
            for i in range(8):
                await client.subscribe_resource(f"houkai://memory/{i}")
            assert len(server.mcp.notifier._legacy) == 3
            await client.unsubscribe_resource("houkai://memory/0")
            await client.unsubscribe_resource("houkai://memory/never")
            assert len(server.mcp.notifier._legacy) == 2
        self.run(server, steps)
