"""Feedback on recalled memories, and what listens to it."""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import threading
import time
import urllib.error
import urllib.request

import pytest
from typer.testing import CliRunner

from ai_houkai.cli import config, main
from ai_houkai.cli.main import app
from ai_houkai.eval import EvalCase
from ai_houkai.http_server.server import make_server
from ai_houkai.mcp_server import server as mcp_server
from ai_houkai.memory_system import (
    AsyncMemoryStore, DecayEngine, HybridWeights, Memory, MemoryStore,
)
from ai_houkai.memory_system.feedback import (
    FEEDBACK_EVIDENCE_CAP, FEEDBACK_HALF_LIFE_DAYS, FEEDBACK_MAX_IDS,
)
from ai_houkai.memory_system.models import ReadOnlyError
from ai_houkai.testing import FakeEmbedder

DAY = 86_400.0
KEYS = ("fb_pos", "fb_neg", "fb_at")


@pytest.fixture()
def make(tmp_path):
    made = []

    def make(name="feedback", **kw) -> MemoryStore:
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

    def step(days: float) -> None:
        now[0] += days * DAY
    return step


def _ranked(store, query, **kw):
    return [(m.id, s) for m, s in store.recall(query, touch=False, **kw)]


def test_no_feedback_is_neutral(make):
    store = make()
    mem = store.remember("never rated")
    assert store.get(mem.id).utility == 0.5
    # A row written before the fields existed has none of them.
    meta = {k: v for k, v in mem.to_metadata().items() if k not in KEYS}
    assert Memory.from_record("old", "text", meta).utility == 0.5
    assert store.feedback_status() == {"rated": 0, "mean_utility": None}


def test_an_archive_without_the_fields_imports(make, tmp_path):
    store = make()
    mem = store.remember("from an older version")
    old = {k: v for k, v in mem.to_dict().items() if k not in KEYS}
    assert Memory.from_dict(old).utility == 0.5
    store.feedback([mem.id], "helpful")
    store.export(str(tmp_path / "a.ahkai"))
    other = make("other")
    other.import_(str(tmp_path / "a.ahkai"))
    assert other.get(mem.id).fb_pos == 1.0


def test_one_signal(make):
    store = make()
    mems = store.remember_many(["one", "two", "three"])
    for mem, signal, utility in zip(mems, ("helpful", "unhelpful", "wrong"), (2 / 3, 1 / 3, 1 / 5)):
        [rated] = store.feedback([mem.id], signal)
        assert rated.utility == pytest.approx(utility)
        assert store.get(mem.id).utility == pytest.approx(utility)


def test_evidence_fades(make, clock):
    store = make()
    mem = store.remember("fades")
    store.feedback([mem.id], "helpful")
    clock(FEEDBACK_HALF_LIFE_DAYS)
    [rated] = store.feedback([mem.id], "unhelpful")
    assert (rated.fb_pos, rated.fb_neg) == pytest.approx((0.5, 1.0))
    assert rated.fb_at == time.time()


def test_evidence_is_capped_and_can_be_turned_around(make, clock):
    store = make()
    mem = store.remember("argued about")
    for _ in range(30):
        [rated] = store.feedback([mem.id], "wrong")
        assert rated.fb_pos + rated.fb_neg <= FEEDBACK_EVIDENCE_CAP + 1e-9
    assert rated.utility == pytest.approx(1 / 22)
    needed = 0
    while rated.utility < 0.5:
        [rated] = store.feedback([mem.id], "helpful")
        needed += 1
    assert needed <= 20


def test_the_weight_is_clamped(make):
    store = make()
    mem = store.remember("weighed")
    assert store.feedback([mem.id], "helpful", weight=50)[0].fb_pos == 1.0
    assert store.feedback([mem.id], "helpful", weight=-3)[0].fb_pos == pytest.approx(1.0)


@pytest.mark.parametrize("args, kw", [
    ((["x"], "great"), {}),
    ((["x"], "helpful"), {"weight": math.nan}),
    (("one-id", "helpful"), {}),
    ((list(map(str, range(FEEDBACK_MAX_IDS + 1))), "helpful"), {}),
])
def test_a_bad_call_is_refused(make, args, kw):
    with pytest.raises(ValueError):
        make().feedback(*args, **kw)


def test_unknown_ids_are_left_out(make):
    store = make()
    mem = store.remember("known")
    assert [m.id for m in store.feedback(["nobody", mem.id, mem.id], "helpful")] == [mem.id]
    assert store.get(mem.id).fb_pos == 1.0
    assert store.feedback(["nobody"], "helpful") == store.feedback([], "helpful") == []


def test_a_read_only_store_takes_none(make):
    mem = make().remember("read only")
    with pytest.raises(ReadOnlyError):
        make(read_only=True).feedback([mem.id], "helpful")


def test_one_read_and_one_write_without_embedding(make, monkeypatch):
    store = make()
    ids = [m.id for m in store.remember_many([f"memory {i}" for i in range(FEEDBACK_MAX_IDS)])]
    calls = []
    kind = type(store.collection)
    for name in ("get", "update", "query", "upsert", "add"):
        real = getattr(kind, name)
        monkeypatch.setattr(kind, name, lambda self, *a, _name=name, _real=real, **kw: (
            calls.append(_name), _real(self, *a, **kw))[1])
    monkeypatch.setattr(FakeEmbedder, "__call__", lambda *a: pytest.fail("embedded"))
    assert len(store.feedback(ids, "helpful")) == FEEDBACK_MAX_IDS
    assert calls == ["get", "update"]


def _corpus(store):
    mems = store.remember_many([f"deploy step {i} of the release" for i in range(12)])
    store.link(mems[0].id, mems[3].id, "related")
    return mems


@pytest.mark.parametrize("fusion", ["weighted", "rrf"])
def test_at_weight_zero_feedback_changes_nothing(make, clock, fusion):
    store = make()
    mems = _corpus(store)
    kw = {"k": 12, "mode": "hybrid", "fusion": fusion}
    before = _ranked(store, "deploy release", **kw)
    store.feedback([m.id for m in mems[:4]], "helpful")
    store.feedback([m.id for m in mems[8:]], "wrong")
    assert _ranked(store, "deploy release", **kw) == before
    assert _ranked(store, "deploy release", weights=HybridWeights(utility=0.0), **kw) == before


@pytest.mark.parametrize("fusion", ["weighted", "rrf"])
def test_without_feedback_the_weight_changes_nothing(make, clock, fusion):
    store = make()
    _corpus(store)
    kw = {"k": 12, "mode": "hybrid", "fusion": fusion}
    assert (_ranked(store, "deploy release", weights=HybridWeights(utility=0.5), **kw)
            == _ranked(store, "deploy release", **kw))


@pytest.mark.parametrize("fusion", ["weighted", "rrf"])
def test_feedback_breaks_a_tie(make, clock, fusion):
    store = make()
    twins = store.remember_many(["the same text"] * 4)
    good, bad, worst = twins[2].id, twins[0].id, twins[1].id
    store.feedback([good], "helpful")
    store.feedback([bad], "unhelpful")
    store.feedback([worst], "wrong")
    # Same cosine, lexical, recency and importance: only the feedback differs.
    weights = HybridWeights(cosine=1.0, lexical=0, recency=0, importance=0, utility=5.0)
    order = [i for i, _ in _ranked(store, "the same text", mode="hybrid", fusion=fusion, k=4,
                                   weights=weights)]
    assert order[0] == good
    assert order[2:] == [bad, worst]


def test_the_swing_is_bounded(make):
    """At 0.05, feedback does not make up for a cosine lead of 0.10 / 0.55."""
    lead = 0.10 / 0.55 + 0.01
    ahead, behind = (Memory(id=t, text=t, type="semantic", created_at=1.0) for t in
                     ("ahead", "behind"))
    ahead.fb_neg, behind.fb_pos = FEEDBACK_EVIDENCE_CAP, FEEDBACK_EVIDENCE_CAP
    store = make()
    res = {"ids": [["ahead", "behind"]], "documents": [["ahead", "behind"]],
           "metadatas": [[ahead.to_metadata(), behind.to_metadata()]],
           "distances": [[0.1, 0.1 + lead]]}
    ranked = store._hybrid_score(res, "query", None, True, HybridWeights(utility=0.05))
    assert [m.id for m, _ in ranked] == ["ahead", "behind"]


def test_explain_says_so(make):
    store = make()
    mem = store.remember("explained")
    store.feedback([mem.id], "helpful")
    weights = HybridWeights(utility=0.05)
    [(_, _, why)] = store.recall("explained", explain=True, weights=weights, mode="hybrid")
    assert why["utility"] == pytest.approx(2 / 3, abs=1e-4)
    assert why["weights"]["utility"] == 0.05
    [(_, _, why)] = store.recall("explained", explain=True, weights=weights, mode="hybrid",
                                 fusion="rrf")
    assert why["signals"]["utility"]["contribution"] > 0


def test_auto_context_takes_the_weights(make):
    store = make()
    twins = store.remember_many(["release notes go out on friday"] * 2)
    store.feedback([twins[1].id], "helpful")
    pack = store.auto_context_pack("release notes", weights=HybridWeights(utility=0.5))
    assert pack.items[0].memory.id == twins[1].id


def test_journal_and_undo(make):
    store = make()
    mem = store.remember("the first text")
    store.edit(mem.id, text="the second text")
    edit = store.journal.tail(1)[0]
    store.feedback([mem.id], "helpful")
    store.feedback([mem.id], "wrong", query="what was asked")
    entry = store.journal.tail(1)[0]
    assert entry.op == "feedback" and entry.before is None and entry.after is None
    assert entry.meta["signal"] == "wrong" and entry.meta["delta"]["neg"] == pytest.approx(3.0)
    assert "asked" not in store.journal.path.read_text()

    assert store.undo(entry)
    left = store.get(mem.id)
    assert (left.fb_pos, left.fb_neg) == pytest.approx((1.0, 0.0), abs=1e-6)
    assert not store.undo(entry)

    # Feedback is not a reason to refuse undoing the edit, nor is it lost by it.
    assert store.undo(edit)
    back = store.get(mem.id)
    assert back.text == "the first text" and back.fb_pos == pytest.approx(1.0)


def test_undo_takes_back_what_is_left(make, clock):
    store = make()
    mem = store.remember("fades")
    store.feedback([mem.id], "helpful")
    first = store.journal.tail(1)[0]
    clock(FEEDBACK_HALF_LIFE_DAYS)
    store.feedback([mem.id], "helpful")
    assert store.undo(first)
    assert store.get(mem.id).fb_pos == pytest.approx(1.0)


def test_the_change_feed_reports_a_signal(make):
    store = make()
    mem = store.remember("watched")
    head = store.changes(0).head
    store.feedback([mem.id], "helpful")
    store.undo(store.journal.tail(1)[0])
    assert [(c.kind, c.id) for c in store.changes(head).changes] == [("signal", mem.id)] * 2


def test_decay_listens_when_told_to(make):
    store = make()
    good, plain, bad = store.remember_many(["good", "plain", "bad"])
    store.feedback([good.id], "helpful")
    for _ in range(10):
        store.feedback([bad.id], "wrong")
    now = time.time()
    good, plain, bad = (store.get(m.id) for m in (good, plain, bad))
    off = DecayEngine(store)
    assert off.score(good, now) == pytest.approx(off.score(bad, now), rel=1e-4)
    on = DecayEngine(store, utility_weight=1.0)
    assert on.score(good, now) > on.score(plain, now) > on.score(bad, now)
    assert on.score(plain, now) == off.score(plain, now)
    assert on.score(bad, now) == pytest.approx(0.1 * off.score(bad, now))


def test_so_does_eviction(make):
    def first_out(name, **kw):
        store = make(name, max_memories=10, quota_policy="decay", **kw)
        mems = store.remember_many([f"memory {i}" for i in range(4)])
        store._rows_patch({m.id: {"last_accessed": time.time() - i * DAY}
                           for i, m in enumerate(mems)})
        store.feedback([mems[0].id], "wrong")
        return [m.id for m in mems].index(store.eviction_plan(3)[0].id)
    assert first_out("deaf") == 3
    assert first_out("listening", quota_decay={"utility_weight": 1.0}) == 0


def test_hostile_archive_values_are_refused(make, tmp_path):
    store = make()
    store.remember("exported")
    path = tmp_path / "a.ahkai"
    store.export(str(path))
    lines = gzip.open(path, "rt").read().splitlines()
    row = json.loads(lines[1])
    row["meta"]["fb_neg"] = -2.0
    with gzip.open(path, "wt") as f:
        f.write("\n".join([lines[0], json.dumps(row), *lines[2:]]) + "\n")
    summary = make("other").import_(str(path))
    assert summary.imported == 0 and "fb_neg" in summary.errors[0][1]


def test_async_mirror(tmp_path):
    async def go():
        async with AsyncMemoryStore(str(tmp_path / "s"), "feedback",
                                    embedding_function=FakeEmbedder()) as store:
            mem = await store.remember("async")
            [rated] = await store.feedback([mem.id], "helpful")
            assert rated.fb_pos == 1.0
            assert (await store.feedback_status())["rated"] == 1
    asyncio.run(go())


def test_mcp(make, monkeypatch):
    store = make()
    monkeypatch.setattr(mcp_server, "_store", store)
    mem = store.remember("asked about")
    res = mcp_server.feedback([mem.id, "nobody"], "wrong")
    assert res["ok"] and res["unknown"] == ["nobody"] and "supersede" in res["hint"]
    assert res["rated"] == [{"id": mem.id, "utility": 0.2}]
    assert mcp_server.feedback([mem.id], "meh")["ok"] is False
    assert mcp_server.stats()["feedback"] == {"rated": 1, "mean_utility": 0.2}
    assert mcp_server.get(mem.id)["utility"] == 0.2
    plain, lowered = (mcp_server.recall("asked about", mode="hybrid", utility_weight=w)
                      for w in (None, 0.5))
    assert lowered[0]["score"] == pytest.approx(plain[0]["score"] - 0.3, abs=0.01)
    assert mcp_server.auto_context("asked about", utility_weight=0.05)["items"]


def test_http(make):
    store = make()
    mem = store.remember("asked about")
    server = make_server(port=0, store=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        def post(path, body):
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}{path}",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                return e.code, json.load(e)
        assert post("/feedback", {"ids": [mem.id], "signal": "helpful"}) == (
            200, {"rated": [{"id": mem.id, "utility": 0.6667}], "unknown": []})
        assert post("/feedback", {"ids": mem.id, "signal": "helpful"})[0] == 400
        assert post("/feedback", {"ids": [mem.id], "signal": "meh"})[0] == 400
        assert post("/recall", {"query": "asked", "utility_weight": 0.05})[0] == 200
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def cli(tmp_path, monkeypatch, make):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "feedback")
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    real = main.MemoryStore
    monkeypatch.setattr(main, "MemoryStore",
                        lambda **kw: real(embedding_function=FakeEmbedder(), **kw))

    def run(*args):
        return CliRunner().invoke(app, list(args))
    return run


def test_cli_and_harvest(make, cli, tmp_path):
    store = make()
    good, bad, gone = store.remember_many(["the deploy runbook", "an old runbook", "a third"])
    assert cli("feedback", good.id[:8], "--helpful", "--query", "how to deploy").exit_code == 0
    empty = cli("eval", "harvest", "--since", "1d")
    assert empty.exit_code == 0 and empty.stdout == ""

    (tmp_path / "config.toml").write_text("feedback_log_queries = true\n")
    said = cli("feedback", good.id[:8], "--helpful", "--query", "how to deploy", "-f", "json")
    assert json.loads(said.stdout)["rated"][0]["id"] == good.id
    cli("feedback", bad.id, "--wrong", "--query", "how to deploy")
    cli("feedback", gone.id, "--helpful", "--query", "how to deploy")
    cli("feedback", good.id, "--helpful", "--query", "where is the runbook")
    cli("feedback", bad.id, "--helpful", "--query", "taken back")
    store.undo(store.journal.tail(1)[0])
    cli("feedback", bad.id, "--wrong", "--query", "no answer known")
    store.forget(gone.id)

    out = tmp_path / "gold.jsonl"
    assert cli("eval", "harvest", "--since", "1d", "--out", str(out)).exit_code == 0
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines == [
        {"query": "how to deploy", "judgments": {good.id: 1, bad.id: 0}},
        {"query": "where is the runbook", "relevant_ids": [good.id]},
    ]
    for line in lines:
        EvalCase.from_dict(line)
    # The command that was there before still takes a file first.
    scored = cli("eval", str(out), "--utility-weight", "0.05", "--json")
    assert scored.exit_code == 0, scored.output
    assert json.loads(scored.stdout)["config"]["utility_weight"] == 0.05


def test_cli_wants_one_verdict_and_shows_it(make, cli):
    mem = make().remember("shown")
    assert cli("feedback", mem.id).exit_code == 2
    assert cli("feedback", mem.id, "--helpful", "--wrong").exit_code == 2
    assert cli("feedback", mem.id, "--unhelpful").exit_code == 0
    assert "0.33" in cli("show", mem.id).output
    assert json.loads(cli("stats", "--format", "json").stdout)["feedback"]["rated"] == 1
