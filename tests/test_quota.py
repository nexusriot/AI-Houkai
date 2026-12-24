"""The cap on a collection's size, and what gives way to it."""

from __future__ import annotations

import asyncio
import json
import random
import threading
import time
import urllib.error
import urllib.request

import pytest
from typer.testing import CliRunner

from ai_houkai.cli import config
from ai_houkai.cli.main import app
from ai_houkai.http_server.server import make_server
from ai_houkai.maintenance.scheduler import MaintenanceScheduler
from ai_houkai.mcp_server import server as mcp_server
from ai_houkai.memory_system import MemoryStore, QuotaExceededError
from ai_houkai.memory_system.cards import CARD_TAG
from ai_houkai.testing import FakeEmbedder

DAY = 86_400.0


@pytest.fixture()
def make(tmp_path):
    made = []

    def make(max_memories=10, policy="decay", name="quota", **kw) -> MemoryStore:
        store = MemoryStore(str(tmp_path / "store"), name, embedding_function=FakeEmbedder(),
                            max_memories=max_memories, quota_policy=policy, **kw)
        made.append(store)
        return store
    yield make
    for store in made:
        store.client.close()


def _fill(store, n, start=0):
    return [store.remember(f"memory {i}") for i in range(start, start + n)]


def _age(store, mem, days, **patch):
    store._rows_patch({mem.id: {"last_accessed": time.time() - days * DAY, **patch}})


def _left(store) -> set[str]:
    return set(store.collection.get(include=[])["ids"])


def test_off_by_default(make, monkeypatch):
    store = make(max_memories=None, policy=None)
    store.remember("the first write of all looks whether the collection is empty")

    def count(self):
        raise AssertionError("counted")
    monkeypatch.setattr(type(store.collection), "count", count)
    store.remember("one")
    store._rows_add([store._build_memory("two")])
    assert store.quota_status() is None


def test_reject(make):
    store = make(3, "reject")
    _fill(store, 3)
    before = _left(store)
    with pytest.raises(QuotaExceededError) as err:
        store.remember("one more")
    assert (err.value.used, err.value.max, err.value.needed) == (3, 3, 1)
    assert not isinstance(err.value, ValueError)
    assert _left(store) == before and store.trash_list() == []
    assert store.quota_status() == {"max": 3, "used": 3, "pct": 100.0, "policy": "reject",
                                    "evicted_total": 0, "rejected_total": 1}
    store.forget(before.pop())
    store.remember("fits again")


@pytest.mark.parametrize("policy", ["decay", "lru"])
def test_the_cap_holds_after_every_write(make, policy, monkeypatch):
    store = make(20, policy)
    passes = []
    real = store.eviction_plan
    monkeypatch.setattr(store, "eviction_plan",
                        lambda *a, **k: passes.append(real(*a, **k)) or passes[-1])
    for i in range(40):
        store.remember(f"memory {i}")
        assert store.count() <= 20
    # One pass makes room for as many writes as lie between the mark and the cap.
    assert [len(p) for p in passes] == [3] * 7
    assert store.quota_evicted == 21


def test_what_each_policy_keeps(make):
    for policy, name in (("decay", "by-decay"), ("lru", "by-lru")):
        store = make(4, policy, name, quota_headroom=1.0)
        old_important, recent_minor, old_minor, recent = _fill(store, 4)
        _age(store, old_important, 10, importance=1.0)      # decays to 0.37
        _age(store, recent_minor, 1, importance=0.1)        # 0.09
        _age(store, old_minor, 9, importance=0.5)           # 0.20
        _age(store, recent, 0.5, importance=0.5)            # 0.48
        order = [e.id for e in store.eviction_plan(0)]
        assert order == ([recent_minor.id, old_minor.id, old_important.id, recent.id]
                         if policy == "decay" else
                         [old_important.id, old_minor.id, recent_minor.id, recent.id])
        store.remember("new")
        assert order[0] not in _left(store) and set(order[1:]) < _left(store)


def test_expired_then_superseded_then_live(make):
    store = make(6)
    live, newer, first, second, lapsed = _fill(store, 5)
    store.supersede(second.id, newer.id)
    store.supersede(first.id, newer.id)
    store._rows_patch({first.id: {"superseded_at": 100.0}})
    store._rows_patch({lapsed.id: {"expires_at": 50.0}})
    plan = store.eviction_plan(0)
    assert [(e.id, e.reason) for e in plan[:3]] == [
        (lapsed.id, "expired"), (first.id, "superseded"), (second.id, "superseded")]
    assert {e.reason for e in plan[3:]} == {"decay"}
    assert store.eviction_plan(5) == []
    assert {e.id for e in store.evict(2)} == {lapsed.id, first.id, second.id}
    # What had expired is reclaimed; the others can be had back.
    assert {e.memory_id for e in store.trash_list()} == {first.id, second.id}


@pytest.mark.parametrize("seed", range(10))
def test_protected_memories_are_never_in_a_plan(make, seed):
    rng = random.Random(seed)
    for n in range(10):
        store = make(1000, rng.choice(["decay", "lru", "reject"]), f"random-{n}")
        safe = set()
        items, mems = [], []
        for i in range(rng.randrange(1, 25)):
            kind = rng.choice(["plain", "pinned", "procedural", "fact", "card"])
            mem = store._build_memory(
                f"memory {i}", "procedural" if kind == "procedural" else "semantic",
                [CARD_TAG] if kind == "card" else [])
            mem.pinned = kind == "pinned"
            if kind == "fact":
                mem.fact_subject, mem.fact_predicate, mem.fact_object = "a", "is", str(i)
            mem.expires_at = rng.choice([0.0, 0.0, 10.0])
            mem.superseded_by = rng.choice(["", "", "someone"])
            if kind != "plain":
                safe.add(mem.id)
            mems.append(mem)
            items.append(kind)
        store._rows_add(mems)
        until = rng.randrange(len(mems) + 1)
        plan = {e.id for e in store.eviction_plan(until)}
        assert not plan & safe
        assert len(plan) == min(len(mems) - until, items.count("plain"))


def test_nothing_may_go(make):
    store = make(3)
    for i in range(3):
        store.remember(f"standing {i}", pinned=True)
    with pytest.raises(QuotaExceededError):
        store.remember("no room")
    assert store.count() == 3


@pytest.mark.parametrize("policy", ["reject", "decay"])
def test_a_batch_is_written_whole_or_not_at_all(make, policy):
    store = make(5, policy)
    old = _fill(store, 3)
    with pytest.raises(QuotaExceededError):
        store.remember_many([f"batch {i}" for i in range(6)], batch_size=2)
    assert _left(store) == {m.id for m in old}
    if policy == "decay":
        new = store.remember_many([f"batch {i}" for i in range(5)], batch_size=2)
        assert _left(store) == {m.id for m in new}
    # Repeating what is there needs no room.
    assert len(store.remember_many([store.list_recent(1)[0].text], idempotent=True)) == 1


def test_evictions_can_be_undone(make):
    store = make(4)
    mems = _fill(store, 4)
    store.link(mems[1].id, mems[0].id)
    _age(store, mems[0], 50)
    _age(store, mems[1], 40)
    store.remember("one more")
    gone = store.trash_list()
    assert {e.memory_id for e in gone} == {mems[0].id, mems[1].id}
    assert {e.actor for e in gone} == {"quota"}
    assert {e.actor for e in store.journal.read(op="forget")} == {"quota"}
    # Room is not needed to put something back.
    _fill(store, 1, start=50)
    for m in mems[:2]:
        assert store.trash_restore(m.id).text == m.text
    assert store.count() == 6
    assert [m.id for m, _ in store.neighbors(mems[0].id, direction="in")] == [mems[1].id]
    entry = next(e for e in store.journal.read(op="remember") if e.id == mems[2].id)
    store.forget(mems[2].id)
    _fill(store, 1, start=60)
    assert store.undo(next(e for e in store.journal.read(op="forget") if e.id == entry.id))


def test_undo_and_restore_at_the_cap(make):
    store = make(3, "reject")
    a, b, c = _fill(store, 3)
    store.trash(a.id)
    store.forget(b.id)
    forgotten = store.journal.tail(1)[0]
    _fill(store, 2, start=10)
    assert store.trash_restore(a.id) is not None
    assert store.undo(forgotten)
    assert store.count() == 5
    with pytest.raises(QuotaExceededError):
        store.remember("still full")


def _document(n, word="line"):
    return "\n\n".join(f"# {word} {i}\n\nThis is {word} number {i}, long enough to keep."
                       for i in range(n))


def test_a_source_does_not_evict_itself(make):
    store = make(12)
    old = _fill(store, 8)
    for m in old:
        _age(store, m, 30)
    first = store.ingest(_document(6), source="text:a")
    assert first.added == 6 and set(first.ids) <= _left(store) and store.count() <= 12
    with pytest.raises(QuotaExceededError):
        store.ingest(_document(20, "other"), source="text:b")
    assert set(first.ids) <= _left(store)
    # Evicted chunks do not come back when their source is read again.
    for mid in first.ids[:3]:
        store._rows_patch({mid: {"last_accessed": 1.0}})
    assert {e.id for e in store.evict(store.count() - 3)} == set(first.ids[:3])
    again = store.ingest(_document(6) + "\n\nA new paragraph at the end of it all.",
                         source="text:a")
    assert (again.added, again.retired) == (1, 3)
    # Brought back, one of them is a memory like any other.
    assert store.trash_restore(first.ids[0]).chunk_index == -1


def test_imports(make, tmp_path):
    source = make(0, name="source")
    _fill(source, 6)
    archive = str(tmp_path / "six.ahkai")
    source.export(archive)
    store = make(8, "decay")
    mine = _fill(store, 4, start=100)
    for kw in ({}, {"dry_run": True}):
        with pytest.raises(QuotaExceededError):
            store.import_(archive, **kw)
    assert _left(store) == {m.id for m in mine} and store.quota_evicted == 0
    store.import_(archive, evict=True, dry_run=True)
    assert store.quota_evicted == 0
    assert store.import_(archive, evict=True).imported == 6
    assert store.count() <= 8 and _left(source) <= _left(store)
    # Already there: nothing new to find room for.
    assert make(8, "reject").import_(archive).skipped == 6


def test_settings(make, tmp_path, monkeypatch):
    for bad in ({"max_memories": -1}, {"max_memories": "many"}, {"max_memories": 1.5},
                {"policy": "random"}, {"quota_headroom": 0.0}, {"quota_headroom": 1.5}):
        with pytest.raises(ValueError):
            make(**bad)
    monkeypatch.setenv("AI_HOUKAI_MAX_MEMORIES", "7")
    monkeypatch.setenv("AI_HOUKAI_QUOTA_POLICY", "lru")
    assert make(None, None).quota_status()["max"] == 7
    assert make(3, "decay").quota_status()["policy"] == "decay"
    file = tmp_path / "config.toml"
    file.write_text('[quota]\nmax_memories = 9\npolicy = "decay"\nheadroom = 0.5\n'
                    'protect_types = ["semantic"]\n[maintenance.decay]\ndecay_rate = 0.5\n')
    monkeypatch.setattr(config, "_CONFIG_FILE", file)
    assert config.load_quota()["max_memories"] == "7"
    monkeypatch.delenv("AI_HOUKAI_MAX_MEMORIES")
    monkeypatch.delenv("AI_HOUKAI_QUOTA_POLICY")
    assert config.load_quota() == {
        "max_memories": 9, "quota_policy": "decay", "quota_headroom": 0.5,
        "quota_protect_types": ("semantic",), "quota_decay": {"decay_rate": 0.5}}
    store = MemoryStore(str(tmp_path / "s"), "conf", embedding_function=FakeEmbedder(),
                        **config.load_quota())
    assert store._quota_engine.decay_rate == 0.5
    store.client.close()


def test_maintenance_applies_a_lowered_cap(make, tmp_path):
    _fill(make(0), 10)
    for policy, left in (("reject", 10), ("lru", 4)):
        store = make(5, policy)
        result = MaintenanceScheduler(store, state_path=str(tmp_path / f"{policy}.json")).tick()
        assert store.count() == left and result.evicted == 10 - left
        assert ("quota evicted" in result.summary()) is (policy == "lru")


def test_http(make):
    store = make(3, "reject")
    server = make_server(port=0, store=store, auth_token=None)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        request = urllib.request.Request(base + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)
    try:
        for i in range(3):
            assert "evicted" not in post("/memories", {"text": f"memory {i}"})[1]
        status, body = post("/memories", {"text": "one more"})
        assert status == 507
        assert (body["code"], body["used"], body["max"]) == ("quota_exceeded", 3, 3)
        assert post("/memories/batch", {"items": [{"text": "x"}]})[0] == 507
        with urllib.request.urlopen(base + "/stats") as r:
            assert json.load(r)["quota"]["pct"] == 100.0
        store._quota_policy = "lru"
        assert post("/memories", {"text": "one more"})[1]["evicted"] == 2
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_mcp(make, monkeypatch):
    store = make(2, "reject")
    monkeypatch.setattr(mcp_server, "_store", store)

    def call(name, **arguments):
        return asyncio.run(mcp_server.mcp.call_tool(name, arguments)).structured_content
    assert call("remember", text="one")["stored"] is True
    call("remember", text="two")
    calls = {
        "remember": {"text": "three"}, "remember_many": {"items": [{"text": "three"}]},
        "ingest": {"text": _document(2), "source": "text:a"},
        "checkpoint": {"items": [{"text": "a thing that was learned today"}]}}
    for name, arguments in calls.items():
        answer = call(name, **arguments)
        assert (answer["stored"], answer["code"], answer["max"]) == (False, "quota_exceeded", 2)
    assert call("stats")["quota"]["used"] == 2
    store._quota_policy = "decay"
    assert call("remember", text="three")["evicted"] == 2


def test_cli(make, monkeypatch, tmp_path):
    monkeypatch.setattr("ai_houkai.memory_system.store.local_embedder", lambda m: FakeEmbedder())
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "none.toml")
    store = make(0)
    _fill(store, 5)

    def run(*args, code=0):
        result = CliRunner().invoke(app, ["-S", store.path, "-C", "quota", *args])
        assert result.exit_code == code, result.output
        return result.output
    assert "No quota" in run("quota", "status", "--format", "rich")
    assert "No quota" in run("quota", "plan", code=1)
    assert "No quota" in run("quota", "evict", code=1)
    assert "2 memories would go" in run("quota", "plan", "--to", "3")
    monkeypatch.setenv("AI_HOUKAI_MAX_MEMORIES", "5")
    assert "no room" in run("remember", "one more", code=3)
    assert "5 of 5" in run("quota", "status", "--format", "rich")
    assert json.loads(run("stats", "--format", "json"))["quota"]["pct"] == 100.0
    assert "houkai quota plan" in run("doctor")
    archive = str(tmp_path / "a.ahkai")
    run("export", archive)
    assert "Evicted 2" in run("quota", "evict", "--to", "3", "--yes")
    run("remember", "another")
    run("remember", "and another")
    assert "no room" in run("import", archive, "--yes", code=3)
    run("import", archive, "--yes", "--evict")
    assert store.count() <= 5
    assert "Nothing to evict" in run("quota", "evict", "--to", "50")


def test_room_taken_by_another_process_is_made_again(make, monkeypatch):
    """What was evicted for one write was filled by another before it got there,
    and the write was refused though more could go."""
    store, other = make(max_memories=20), make(max_memories=0)
    _fill(store, 20)
    real, rounds = store._evict_to, []

    def evict_to(until, keep):
        gone = real(until, keep)
        if len(rounds) < 2:
            _fill(other, 20 - other.count(), start=100 * (len(rounds) + 1))
        rounds.append(len(gone))
        return gone
    monkeypatch.setattr(store, "_evict_to", evict_to)
    store.remember("gets in all the same")
    assert len(rounds) == 3 and store.count() <= 20

    monkeypatch.setattr(store, "_evict_to", lambda until, keep: rounds.append(0) or [])
    _fill(other, 20 - other.count(), start=900)
    with pytest.raises(QuotaExceededError):
        store.remember("nothing may go")
    assert len(rounds) == 4, "no point in asking again"
