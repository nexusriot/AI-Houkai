"""Feedback drawn from what an agent does with a result."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from typer.testing import CliRunner

from ai_houkai.cli import config, main
from ai_houkai.cli.main import app
from ai_houkai.client import HoukaiClient
from ai_houkai.eval import cases_from_feedback, signal_agreement
from ai_houkai.http_server.server import make_server
from ai_houkai.mcp_server import server as mcp_server
from ai_houkai.memory_system import AsyncMemoryStore, MemoryStore
from ai_houkai.memory_system.implicit import (
    IMPLICIT_ACTOR, IMPLICIT_SIGNALS, IMPLICIT_WEIGHTS, KEEP, REASK_SECONDS, REASK_WEIGHT, TOP, WINDOW_SECONDS,
)
from ai_houkai.testing import FakeEmbedder


@pytest.fixture()
def make(tmp_path):
    made = []

    def make(name="implicit", **kw) -> MemoryStore:
        kw.setdefault("implicit_feedback", True)
        store = MemoryStore(str(tmp_path / "store"), name, embedding_function=FakeEmbedder(), **kw)
        made.append(store)
        return store
    yield make
    for store in made:
        store.client.close()


@pytest.fixture()
def clock(monkeypatch):
    now = [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    def step(seconds: float) -> None:
        now[0] += seconds
    return step


def _signals(store):
    return [(e.id, e.meta["signal"], e.meta["weight"], e.meta.get("via"), e.actor)
            for e in store.journal.read(op="feedback")]


def test_off_by_default(make):
    store = make(implicit_feedback=False)
    mem = store.remember("the deploy runbook")
    store.note_recall("how to deploy", [mem.id])
    assert store.note_use([mem.id]) == 0 and store.note_use([mem.id], "linked") == 0
    assert _signals(store) == [] and store.get(mem.id).utility == 0.5
    assert store.implicit_status() == {"enabled": False, "recalls": 0,
                                       "signals": dict.fromkeys(IMPLICIT_SIGNALS, 0)}


def test_opening_a_result_is_a_weak_helpful(make):
    store = make()
    shown, other = store.remember_many(["the deploy runbook", "an old note"])
    store.note_recall("how to deploy", [shown.id, other.id])
    assert store.note_use([shown.id]) == 1
    assert _signals(store) == [(shown.id, "helpful", 0.25, "implicit:opened", IMPLICIT_ACTOR)]
    got = store.get(shown.id)
    assert got.fb_pos == 0.25 and got.utility == pytest.approx(1.25 / 2.25)
    assert store.get(other.id).utility == 0.5
    assert store.implicit_status()["signals"] == {**dict.fromkeys(IMPLICIT_SIGNALS, 0), "opened": 1}


def test_linking_counts_for_more_and_each_result_once(make):
    store = make()
    a, b = store.remember_many(["the deploy runbook", "the rollback steps"])
    store.note_recall("how to deploy", [a.id, b.id])
    assert store.note_use([a.id, b.id], "linked") == 2
    assert store.note_use([a.id]) == 0 and store.note_use([a.id, b.id], "linked") == 0
    assert [s[2] for s in _signals(store)] == [0.5, 0.5]
    assert IMPLICIT_WEIGHTS == {"opened": 0.25, "linked": 0.5}
    with pytest.raises(ValueError):
        store.note_use([a.id], "admired")


def test_only_what_a_recall_showed_and_only_for_a_while(make, clock):
    store = make()
    shown, never = store.remember_many(["shown", "never shown"])
    assert store.note_use([shown.id]) == 0, "no recall yet"
    store.note_recall("a question", [shown.id])
    assert store.note_use([never.id]) == 0
    clock(WINDOW_SECONDS + 1)
    assert store.note_use([shown.id]) == 0, "too long ago to be about that recall"
    store.note_recall("a question", [shown.id])
    assert store.note_use([shown.id]) == 1
    store.note_recall("a question", [shown.id])
    assert store.note_use([shown.id]) == 1, "a new recall can be credited again"


def test_only_the_results_an_agent_reads(make):
    store = make()
    mems = store.remember_many([f"note {i}" for i in range(TOP + 2)])
    store.note_recall("notes", [m.id for m in mems])
    assert store.note_use([mems[TOP].id]) == 0 and store.note_use([mems[TOP - 1].id]) == 1


def test_asking_again_counts_against_what_was_passed_over(make, clock):
    store = make()
    used, passed, again = store.remember_many(["used", "passed over", "came back"])
    store.note_recall("where is the deploy runbook", [used.id, passed.id, again.id])
    store.note_use([used.id])
    clock(30)
    store.note_recall("where is the deploy runbook kept", [again.id])
    assert _signals(store)[1:] == [(passed.id, "unhelpful", REASK_WEIGHT, "implicit:reasked",
                                    IMPLICIT_ACTOR)]
    assert store.get(passed.id).utility < 0.5 < store.get(used.id).utility
    assert store.get(again.id).utility == 0.5
    clock(30)
    store.note_recall("where is the deploy runbook now", [again.id])
    assert len(_signals(store)) == 2, "the first asking is counted against once"


def test_what_is_not_asking_again(make, clock):
    store = make()
    mem = store.remember("a note")
    store.note_recall("where is the deploy runbook", [mem.id])
    store.note_recall("where is the deploy runbook", [])          # the same question
    store.note_recall("what is for lunch on friday", [])          # another one
    clock(REASK_SECONDS + 1)
    store.note_recall("where is the deploy runbook kept", [])     # too late
    store.note_recall("", [])
    store.note_recall(None, [])
    assert _signals(store) == []


def test_it_is_feedback_like_any_other(make):
    store = make(feedback_log_queries=True)
    mem = store.remember("the deploy runbook")
    store.note_recall("how to deploy", [mem.id])
    store.note_use([mem.id])
    [entry] = store.journal.read(op="feedback")
    assert entry.meta["query"] == "how to deploy"
    assert store.undo(entry) is not None and store.get(mem.id).utility == 0.5
    for _ in range(200):
        store.note_recall("how to deploy", [mem.id])
        store.note_use([mem.id], "linked")
    assert store.get(mem.id).fb_pos <= 20.0, "the cap on evidence holds for it too"


def test_the_question_is_kept_only_on_request(make):
    store = make()
    mem = store.remember("the deploy runbook")
    store.note_recall("how to deploy", [mem.id])
    store.note_use([mem.id])
    assert "query" not in next(iter(store.journal.read(op="feedback"))).meta


def test_a_read_only_store_learns_nothing(make):
    store = make()
    mem = store.remember("a note")
    store.note_recall("a question", [mem.id])
    store.enter_read_only()
    store.note_recall("a question again", [mem.id])
    assert store.note_use([mem.id]) == 0 and _signals(store) == []


def test_scopes_do_not_share_what_was_shown(make):
    store = make()
    with store.scoped(owner_id="alice"):
        mem = store.remember("alice's note")
        store.note_recall("a question", [mem.id])
    with store.scoped(owner_id="bob"):
        assert store.note_use([mem.id]) == 0
        store.note_recall("a question about", [])
    assert _signals(store) == []
    with store.scoped(owner_id="alice"):
        assert store.note_use([mem.id]) == 1


def test_only_the_last_recalls_are_kept(make):
    store = make()
    mems = store.remember_many([f"note {i}" for i in range(KEEP + 1)])
    for n, mem in enumerate(mems):
        store.note_recall(f"question number {n} " + "x" * n, [mem.id])
    assert store.implicit_status()["recalls"] == KEEP
    assert store.note_use([mems[0].id]) == 0 and store.note_use([mems[-1].id]) == 1


def test_an_erased_memory_is_dropped_from_what_was_shown(make):
    store = make()
    with store.scoped(owner_id="alice"):
        mem = store.remember("alice's note")
        store.note_recall("alice asked this", [mem.id])
    assert store.implicit_status()["recalls"] == 1
    store.erase_scope({"owner_id": "alice"}, apply=True)
    assert store.implicit_status()["recalls"] == 0


def test_threads_do_not_credit_twice(make):
    store = make()
    mem = store.remember("a note")
    store.note_recall("a question", [mem.id])
    credited = []
    threads = [threading.Thread(target=lambda: credited.append(store.note_use([mem.id])))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(credited) == [0] * 7 + [1]


def test_a_gold_set_is_not_made_of_what_it_checks(make):
    store = make(feedback_log_queries=True)
    said, drawn = store.remember_many(["said to help", "opened"])
    store.feedback([said.id], "helpful", query="how to deploy")
    store.note_recall("how to roll back", [drawn.id])
    store.note_use([drawn.id])
    entries = list(store.journal.read())
    known = {said.id, drawn.id}
    assert cases_from_feedback(entries, known) == [
        {"query": "how to deploy", "relevant_ids": [said.id]}]
    assert cases_from_feedback(entries, known, implicit=True)[1] == {
        "query": "how to roll back", "relevant_ids": [drawn.id]}


def test_agreement_with_what_was_said_outright(make, clock):
    store = make()
    a, b, c, d = store.remember_many(["a", "b", "c", "d"])
    store.note_recall("where is the deploy runbook", [a.id, b.id, c.id])
    store.note_use([a.id])
    store.note_use([b.id], "linked")
    clock(10)
    store.note_recall("where is the deploy runbook kept", [])     # c was passed over
    clock(10)       # an entry is known by its memory and its moment
    store.feedback([a.id], "helpful")
    store.feedback([b.id], "wrong")
    store.feedback([c.id], "unhelpful")
    store.feedback([d.id], "helpful")
    clock(10)
    taken_back = store.feedback([c.id], "helpful")
    assert taken_back and store.undo(store.journal.tail(1)[0]) is not None
    report = signal_agreement(store.journal.read())
    assert report == {
        "explicit": 4, "implicit": 3, "compared": 3, "agree": 2, "rate": 0.6667,
        "by": {"linked": {"signals": 1, "compared": 1, "agree": 0, "rate": 0.0},
               "opened": {"signals": 1, "compared": 1, "agree": 1, "rate": 1.0},
               "reasked": {"signals": 1, "compared": 1, "agree": 1, "rate": 1.0}}}
    assert signal_agreement([]) == {"explicit": 0, "implicit": 0, "by": {}, "compared": 0,
                                    "agree": 0, "rate": None}


def test_async(tmp_path):
    async def go():
        async with AsyncMemoryStore(str(tmp_path / "a"), "implicit",
                                    embedding_function=FakeEmbedder(),
                                    implicit_feedback=True) as store:
            mem = await store.remember("a note")
            await store.note_recall("a question", [mem.id])
            assert await store.note_use([mem.id]) == 1
            assert (await store.implicit_status())["signals"]["opened"] == 1
            [rated] = await store.feedback([mem.id], "helpful", via="test")
            assert rated.fb_pos == pytest.approx(1.25)
    asyncio.run(go())


def test_mcp_tools_tell_the_store(make, monkeypatch):
    store = make()
    monkeypatch.setattr(mcp_server, "_store", store)
    runbook, steps = store.remember_many(["the deploy runbook", "the rollback steps"])
    shown = [hit["id"] for hit in mcp_server.recall("deploy runbook rollback steps", k=2)]
    assert set(shown) == {runbook.id, steps.id}
    assert mcp_server.get(runbook.id)["found"]
    assert mcp_server.link(runbook.id, steps.id)["ok"]
    assert [(s[0], s[3]) for s in _signals(store)] == [
        (runbook.id, "implicit:opened"), (steps.id, "implicit:linked")]
    assert mcp_server.get("nobody") == {"found": False, "id": "nobody"}
    assert mcp_server.recall("deploy runbook", k=1, explain=True)[0]["explain"]


def test_mcp_tools_say_nothing_when_it_is_off(make, monkeypatch):
    store = make(implicit_feedback=False)
    monkeypatch.setattr(mcp_server, "_store", store)
    mem = store.remember("the deploy runbook")
    mcp_server.recall("deploy runbook", k=1)
    mcp_server.get(mem.id)
    assert _signals(store) == [] and mcp_server.get(mem.id)["utility"] == 0.5


def test_http_routes_tell_the_store(make):
    store = make()
    runbook, steps = store.remember_many(["the deploy runbook", "the rollback steps"])
    server = make_server(port=0, store=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = HoukaiClient(f"http://127.0.0.1:{server.server_address[1]}")
        assert len(client.recall("deploy runbook rollback steps", k=2)["results"]) == 2
        assert client.get(runbook.id)["id"] == runbook.id
        client.link(steps.id, runbook.id)
        assert client.recall_get("deploy runbook rollback", k=2, explain=True)["results"]
        assert client.recall("deploy runbook rollback steps", k=1, context=1)["results"]
    finally:
        server.shutdown()
        server.server_close()
    assert [(s[0], s[3]) for s in _signals(store)][:2] == [
        (runbook.id, "implicit:opened"), (steps.id, "implicit:linked")]
    assert store.get(runbook.id).utility > 0.5


@pytest.fixture()
def cli(tmp_path, monkeypatch, make):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "implicit")
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    real = main.MemoryStore
    monkeypatch.setattr(main, "MemoryStore",
                        lambda **kw: real(embedding_function=FakeEmbedder(), **kw))

    def run(*args):
        return CliRunner().invoke(app, list(args))
    return run


def test_cli_signals(make, cli):
    store = make()
    mem = store.remember("the deploy runbook")
    nothing = cli("eval", "signals")
    assert nothing.exit_code == 0 and "Nothing to compare" in nothing.output
    store.note_recall("how to deploy", [mem.id])
    store.note_use([mem.id])
    store.feedback([mem.id], "helpful")
    report = json.loads(cli("eval", "signals", "--json").stdout)
    assert report["rate"] == 1.0 and report["by"]["opened"]["compared"] == 1
    shown = cli("eval", "signals", "--since", "1d").stdout
    assert "opened" in shown and "agreement 1.00 over 1" in shown
    assert cli("eval", "signals", "--since", "whenever").exit_code != 0


@pytest.mark.parametrize("setting, env, want", [
    ("", None, False), ("implicit_feedback = true", None, True),
    ('implicit_feedback = "yes"', None, False), ("", "1", True),
    ("implicit_feedback = true", "0", False),
])
def test_configuration(tmp_path, monkeypatch, setting, env, want):
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text(setting + "\n")
    monkeypatch.delenv("AI_HOUKAI_IMPLICIT_FEEDBACK", raising=False)
    if env is not None:
        monkeypatch.setenv("AI_HOUKAI_IMPLICIT_FEEDBACK", env)
    assert config.load_experimental()["implicit_feedback"] is want
