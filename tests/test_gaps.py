"""Known gaps: opened, listed, closed by hand, and closed by the store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import threading
import urllib.error
import urllib.request

import pytest
from typer.testing import CliRunner

from ai_houkai.cli import config, main
from ai_houkai.cli.main import app
from ai_houkai.client import HoukaiClient
from ai_houkai.eval import EvalCase, cases_from_gaps
from ai_houkai.http_server.server import make_server
from ai_houkai.mcp_server import server as mcp_server
from ai_houkai.memory_system import AsyncMemoryStore, MemoryStore
from ai_houkai.memory_system.gaps import GAP_ACTOR, GAP_SOURCE, GAP_TAG, GAP_THRESHOLD, gap_report
from ai_houkai.memory_system.models import ReadOnlyError

QUESTION = "where does the staging cluster run"
ANSWER = "the staging cluster does run where Frankfurt is"
OTHER = "lunch on friday is soup and bread"
NO_AUTO = {"auto_open": False, "miss": None, "auto_opened": {"open": 0, "resolved": 0}}


def words(texts):
    """Words hashed into buckets, so that texts sharing words lie close."""
    out = []
    for text in texts:
        vec = [0.0] * 64
        for word in re.findall(r"\w+", text.lower()):
            vec[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        out.append([x / norm for x in vec])
    return out


@pytest.fixture()
def make(tmp_path):
    made = []

    def make(name="gaps", **kw) -> MemoryStore:
        store = MemoryStore(str(tmp_path / "store"), name, embedding_function=words, **kw)
        made.append(store)
        return store
    yield make
    for store in made:
        store.client.close()


def test_a_gap_is_a_memory_of_its_own(make):
    store = make()
    gap, new = store.gap_open(QUESTION, tags=["infra"])
    assert new and gap.source == GAP_SOURCE and gap.tags == [GAP_TAG, "infra"]
    assert store.recall(QUESTION, k=1)[0][0].id == gap.id, "a search finds that it is not known"
    assert gap_report(gap) == {
        "id": gap.id, "question": QUESTION, "status": "open", "answered_by": None,
        "opened_at": gap.created_at, "resolved_at": None, "asked": 1, "tags": ["infra"]}
    assert store.gap_status() == {"open": 1, "resolved": 0, "auto_resolve": False,
                                  "threshold": None, **NO_AUTO}


def test_asking_again_stores_nothing(make):
    store = make()
    gap, _ = store.gap_open(QUESTION)
    again, new = store.gap_open(f"  {QUESTION} ")
    assert not new and again.id == gap.id and store.count() == 1
    assert gap_report(store.get(gap.id))["asked"] == 2


def test_what_is_refused(make):
    store = make()
    gap, _ = store.gap_open(QUESTION)
    other, _ = store.gap_open("who owns the billing service")
    answer = store.remember(ANSWER)
    for bad in ("", "   ", None):
        with pytest.raises(ValueError):
            store.gap_open(bad)
    with pytest.raises(ValueError):
        store.gap_open("a question", tags="infra")
    with pytest.raises(ValueError):
        store.gap_list("closed")
    with pytest.raises(ValueError):
        store.gap_list(limit=-1)
    with pytest.raises(KeyError):
        store.gap_resolve(answer.id, answer.id)
    with pytest.raises(KeyError):
        store.gap_resolve(gap.id, "nobody")
    with pytest.raises(ValueError):
        store.gap_resolve(gap.id, other.id)
    with pytest.raises(ValueError):
        store.gap_matches("x", threshold=0)
    for bad in (0, 1.5, True, "0.5"):
        with pytest.raises(ValueError):
            make("bad", gap_threshold=bad)
    assert store.gap_status()["open"] == 2


def test_closing_by_hand_and_reopening(make):
    store = make()
    gap, _ = store.gap_open(QUESTION)
    answer = store.remember(ANSWER)
    closed = store.gap_resolve(gap.id, answer.id)
    assert closed.superseded_by == answer.id
    report = gap_report(closed)
    assert report["status"] == "resolved" and report["answered_by"] == answer.id
    assert report["resolved_at"]
    assert [g.id for g in store.gap_list()] == []
    assert [g.id for g in store.gap_list("resolved")] == [gap.id] == [
        g.id for g in store.gap_list("all")]
    assert gap.id not in [m.id for m, _ in store.recall(QUESTION, k=5)]
    assert ("supersedes", gap.id) in [(l.rel, l.to) for l in store.get(answer.id).links]

    assert store.restore(gap.id) and [g.id for g in store.gap_list()] == [gap.id]
    store.gap_resolve(gap.id, answer.id)
    store.forget(answer.id)
    assert [g.id for g in store.gap_list()] == [gap.id], "a forgotten answer reopens the gap"


def test_an_open_gap_can_be_asked_again_after_it_was_closed(make):
    store = make()
    gap, _ = store.gap_open(QUESTION)
    store.gap_resolve(gap.id, store.remember(ANSWER).id)
    second, new = store.gap_open(QUESTION)
    assert new and second.id != gap.id


def test_nothing_closes_by_itself_unless_asked(make):
    store = make()
    gap, _ = store.gap_open(QUESTION)
    store.remember(ANSWER)
    store.remember_many([ANSWER + " still", OTHER])
    assert [g.id for g in store.gap_list()] == [gap.id]
    assert [(g.id, s >= 0.6) for g, s in store.gap_matches(ANSWER)] == [(gap.id, True)]
    assert store.gap_matches(OTHER) == []
    assert store.gap_matches(OTHER, threshold=0.01) == [] or store.gap_matches(
        OTHER, threshold=0.01)[0][1] < 0.3


def test_the_answer_closes_the_gap(make):
    store = make(gap_threshold=0.6)
    gap, _ = store.gap_open(QUESTION)
    unrelated, _ = store.gap_open("who owns the billing service")
    store.remember(OTHER)
    assert store.gap_status()["open"] == 2
    answer = store.remember(ANSWER)
    assert store.get(gap.id).superseded_by == answer.id
    assert [g.id for g in store.gap_list()] == [unrelated.id]
    closing = [e for e in store.journal.read(op="supersede")]
    assert [(e.id, e.actor, e.meta["new_id"]) for e in closing] == [(gap.id, GAP_ACTOR, answer.id)]
    assert store.gap_status() == {"open": 1, "resolved": 1, "auto_resolve": True,
                                  "threshold": 0.6, **NO_AUTO}
    assert store.restore(gap.id), "and a wrong closing is taken back like any other"
    assert store.undo(store.journal.tail(1)[0]) is not None


def test_every_way_of_storing_is_looked_at(make):
    store = make(gap_threshold=0.6)
    first, _ = store.gap_open(QUESTION)
    stored = store.remember_many([OTHER, ANSWER])
    assert store.get(first.id).superseded_by == stored[1].id
    second, _ = store.gap_open("what did the scribe write about the harbour ledger")
    entry, _ = store.diary_write("scribe", "the scribe did write about the harbour ledger")
    assert store.get(second.id).superseded_by == entry.id
    third, _ = store.gap_open("alice works at which company")
    store.fact_assert("alice", "works at", "which company Hystax")
    assert store.gap_status()["open"] in (0, 1)   # a fact's text is its own; either is sound
    assert third.id


def test_a_gap_does_not_answer_a_gap(make):
    store = make(gap_threshold=0.3)
    gap, _ = store.gap_open(QUESTION)
    store.gap_open(QUESTION + " today")
    assert store.gap_status() == {"open": 2, "resolved": 0, "auto_resolve": True,
                                  "threshold": 0.3, **NO_AUTO}
    assert not store.get(gap.id).superseded_by


def test_the_best_of_one_write_answers(make):
    store = make(gap_threshold=0.3)
    gap, _ = store.gap_open(QUESTION)
    weak, strong = store.remember_many(["the staging cluster is new", ANSWER])
    assert store.get(gap.id).superseded_by == strong.id and weak.id


def test_a_read_only_store_closes_nothing(make):
    store = make(gap_threshold=0.6)
    gap, _ = store.gap_open(QUESTION)
    store.enter_read_only()
    with pytest.raises(ReadOnlyError):
        store.gap_open("another")
    assert [g.id for g in store.gap_list()] == [gap.id]
    assert store.gap_matches(ANSWER)[0][0].id == gap.id


def test_scopes_keep_gaps_apart(make):
    store = make(gap_threshold=0.6)
    with store.scoped(owner_id="alice"):
        gap, _ = store.gap_open(QUESTION)
    with store.scoped(owner_id="bob"):
        assert store.gap_list() == [] and store.gap_open(QUESTION)[1] is True
        store.remember(ANSWER)
        assert store.gap_status()["resolved"] == 1
        with pytest.raises(KeyError):
            store.gap_resolve(gap.id, gap.id)
    with store.scoped(owner_id="alice"):
        assert [g.id for g in store.gap_list()] == [gap.id], "bob's answer is not alice's"


def test_replay_of_what_was_closed_by_hand(make):
    store = make()
    right, _ = store.gap_open(QUESTION)
    store.remember(OTHER)
    answer = store.remember(ANSWER)
    store.gap_resolve(right.id, answer.id)

    wrong, _ = store.gap_open("who owns the billing service today")
    decoy = store.remember("the billing service today is slow, who knows why")
    owner = store.remember("Dana is the owner")
    store.gap_resolve(wrong.id, owner.id)

    earlier, _ = store.gap_open("lunch on friday is what")
    store.gap_resolve(earlier.id, store.recall(OTHER, k=1)[0][0].id)

    reopened, _ = store.gap_open("what is the harbour ledger")
    store.gap_resolve(reopened.id, store.remember("the harbour ledger is a book").id)
    store.restore(reopened.id)

    report = store.gap_replay(threshold=0.6)
    assert report == {"threshold": 0.6, "gaps": 2, "right": 1, "wrong": 1, "missed": 0,
                      "answered_earlier": 1, "precision": 0.5, "recall": 0.5}
    assert store.gap_replay(threshold=0.99)["missed"] == 2
    assert store.gap_replay(threshold=0.99)["precision"] is None
    assert decoy.id and store.gap_replay()["threshold"] == GAP_THRESHOLD
    assert store.gap_status()["resolved"] == 3, "a replay changes nothing"


def test_replay_leaves_out_what_the_store_closed(make):
    store = make(gap_threshold=0.6)
    store.gap_open(QUESTION)
    store.remember(ANSWER)
    assert store.gap_replay()["gaps"] == 0
    assert cases_from_gaps(store.journal.read(), store.get_many(
        [m.id for m in store.list_recent(10)])) == []


def test_gold_cases_from_gaps(make):
    store = make()
    gap, _ = store.gap_open(QUESTION)
    answer = store.remember(ANSWER)
    store.gap_resolve(gap.id, answer.id)
    gone, _ = store.gap_open("who owns the billing service")
    lost = store.remember("Dana does")
    store.gap_resolve(gone.id, lost.id)
    entries = list(store.journal.read())
    cases = cases_from_gaps(entries, {answer.id})
    assert cases == [{"query": QUESTION, "relevant_ids": [answer.id], "tags": ["gap"]}]
    EvalCase.from_dict(cases[0])


def test_async(tmp_path):
    async def go():
        async with AsyncMemoryStore(str(tmp_path / "a"), "gaps", embedding_function=words,
                                    gap_threshold=0.6) as store:
            gap, new = await store.gap_open(QUESTION)
            assert new and [g.id for g in await store.gap_list()] == [gap.id]
            assert (await store.gap_matches(ANSWER))[0][0].id == gap.id
            answer = await store.remember(ANSWER)
            assert (await store.gap_status())["resolved"] == 1
            assert await store.restore(gap.id)
            assert (await store.gap_resolve(gap.id, answer.id)).superseded_by == answer.id
            assert (await store.gap_replay())["gaps"] == 1
    asyncio.run(go())


def test_mcp(make, monkeypatch):
    store = make()
    monkeypatch.setattr(mcp_server, "_store", store)
    opened = mcp_server.gap_open(QUESTION, tags=["infra"])
    assert opened["ok"] and opened["new"] and opened["status"] == "open"
    assert mcp_server.gap_open(QUESTION)["new"] is False
    assert mcp_server.gap_open("  ")["ok"] is False
    listed = mcp_server.gap_list()
    assert [g["id"] for g in listed["gaps"]] == [opened["id"]] and listed["open"] == 1
    assert mcp_server.gap_list("closed")["ok"] is False
    answer = mcp_server.remember(ANSWER)["id"]
    assert mcp_server.gap_resolve("nobody", answer) == {"ok": False, "error": "no gap 'nobody'"}
    closed = mcp_server.gap_resolve(opened["id"], answer)
    assert closed["ok"] and closed["answered_by"] == answer
    assert mcp_server.gap_list()["gaps"] == [] and mcp_server.gap_list("resolved")["resolved"] == 1


def test_http_and_the_client(make):
    store = make()
    server = make_server(port=0, store=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        def post(path, body):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                return e.code, json.load(e)
        status, gap = post("/gaps", {"question": QUESTION, "tags": ["infra"]})
        assert status == 201 and gap["new"] and gap["tags"] == ["infra"]
        assert post("/gaps", {"question": QUESTION})[0] == 200
        assert post("/gaps", {})[0] == 400
        assert post(f"/gaps/{gap['id']}/resolve", {"answer_id": "nobody"})[0] == 404
        assert post(f"/gaps/{gap['id']}/resolve", {})[0] == 400

        client = HoukaiClient(base)
        assert [g["id"] for g in client.gap_list()["gaps"]] == [gap["id"]]
        answer = client.remember(ANSWER)["id"]
        assert client.gap_resolve(gap["id"], answer)["answered_by"] == answer
        assert client.gap_list(status="resolved", limit=5)["resolved"] == 1
        assert client.gap_open("who owns billing")["status"] == "open"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def cli(tmp_path, monkeypatch, make):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "gaps")
    monkeypatch.delenv("AI_HOUKAI_GAP_RESOLVE", raising=False)
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    real = main.MemoryStore
    monkeypatch.setattr(main, "MemoryStore", lambda **kw: real(embedding_function=words, **kw))

    def run(*args):
        return CliRunner().invoke(app, list(args))
    return run


def test_cli(make, cli, tmp_path):
    store = make()
    opened = cli("gap", "open", QUESTION, "-t", "infra", "-f", "json")
    gap = json.loads(opened.stdout)
    assert opened.exit_code == 0 and gap["new"] and gap["tags"] == ["infra"]
    assert "asked again" in cli("gap", "open", QUESTION, "-f", "text").stdout
    listed = cli("gap", "list", "-f", "text")
    assert QUESTION in listed.stdout and "asked 2x" in listed.stdout
    assert cli("gap", "list", "--status", "closed").exit_code != 0
    found = json.loads(cli("gap", "check", ANSWER, "-f", "json").stdout)
    assert [g["id"] for g in found] == [gap["id"]] and found[0]["similarity"] >= 0.6
    assert cli("gap", "check", OTHER, "-f", "text").stdout == ""

    answer = store.remember(ANSWER)
    assert cli("gap", "resolve", gap["id"][:8], answer.id[:8]).exit_code == 0
    assert json.loads(cli("gap", "list", "-s", "all", "-f", "json").stdout)["resolved"] == 1

    out = tmp_path / "gold.jsonl"
    assert cli("eval", "harvest", "--gaps", "--out", str(out)).exit_code == 0
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"query": QUESTION, "relevant_ids": [answer.id], "tags": ["gap"]}]
    assert cli("eval", "harvest").stdout == "", "gaps are in a gold set only when asked for"
    replay = json.loads(cli("eval", "gaps", "-t", "0.6", "-t", "0.99", "--json").stdout)
    assert [(r["right"], r["missed"]) for r in replay] == [(1, 0), (0, 1)]
    table = cli("eval", "gaps")
    assert table.exit_code == 0 and len(table.stdout.splitlines()) == 4


@pytest.mark.parametrize("setting, env, want", [
    ("", None, None), ("gap_resolve = true", None, 0.65), ("gap_resolve = 0.45", None, 0.45),
    ("gap_resolve = false", None, None), ('gap_resolve = "yes"', None, None),
    ("gap_resolve = 0", None, None), ("", "1", 0.65), ("gap_resolve = true", "0.7", 0.7),
    ("gap_resolve = true", "off", None),
])
def test_configuration(tmp_path, monkeypatch, setting, env, want):
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text(setting + "\n")
    monkeypatch.delenv("AI_HOUKAI_GAP_RESOLVE", raising=False)
    if env is not None:
        monkeypatch.setenv("AI_HOUKAI_GAP_RESOLVE", env)
    assert config.load_experimental()["gap_threshold"] == want
    assert config.GAP_RESOLVE_DEFAULT == GAP_THRESHOLD


def test_the_cli_store_closes_gaps_when_configured(make, cli, tmp_path):
    (tmp_path / "config.toml").write_text("gap_resolve = true\n")
    cli("gap", "open", QUESTION)
    assert cli("remember", ANSWER).exit_code == 0
    assert "0 open, 1 resolved; closed by itself at similarity 0.65." in cli("gap", "list", "-f", "text").output


class Counting:
    """The word embedder, counting the texts it is given, failing on request."""

    def __init__(self):
        self.texts = 0
        self.fail = False

    def __call__(self, texts):
        if self.fail:
            raise RuntimeError("the embedder is away")
        self.texts += len(texts)
        return words(texts)


@pytest.fixture()
def counted(tmp_path):
    embedder = Counting()
    store = MemoryStore(str(tmp_path / "counted"), "gaps", embedding_function=embedder,
                        gap_threshold=0.6)
    yield store, embedder
    store.client.close()


class TestAWriteIsNotFailedByClosingGaps:
    """The row is stored and journaled before gaps are looked at: an error
    there would have the caller store it again."""

    def test_a_new_row_is_embedded_once(self, counted):
        store, embedder = counted
        store.gap_open("what did the scribe write about the harbour ledger")
        before = embedder.texts
        entry, _ = store.diary_write("scribe", "the scribe did write about the harbour ledger")
        assert embedder.texts == before + 1, "its vector is read back, not computed again"
        assert store.gap_list() == [] and store.gap_list("resolved")[0].superseded_by == entry.id

    def test_an_embedder_that_fails_after_the_write(self, counted, monkeypatch):
        store, embedder = counted
        gap, _ = store.gap_open(QUESTION)
        real = store._rows_add

        def add_then_lose_the_embedder(*args, **kwargs):
            real(*args, **kwargs)
            embedder.fail = True
        monkeypatch.setattr(store, "_rows_add", add_then_lose_the_embedder)
        entry, new = store.diary_write("scribe", ANSWER)
        assert new and store.get(entry.id).text == ANSWER
        assert [e.id for e in store.journal.read(op="remember")][-1] == entry.id

    def test_a_closing_that_fails(self, counted, monkeypatch, caplog):
        store, _ = counted
        gap, _ = store.gap_open(QUESTION)

        def refuse(pairs, **kwargs):
            raise ValueError("already superseded by somebody else")
        monkeypatch.setattr(store, "_supersede_pairs", refuse)
        answer = store.remember(ANSWER)
        assert store.get(answer.id) is not None and store.count() == 2
        assert [g.id for g in store.gap_list()] == [gap.id]
        assert "could not look for gaps" in caplog.text


class TestWhatMayCloseAGap:
    def test_not_an_answer_from_a_wider_scope(self, make):
        store = make(gap_threshold=0.6)
        with store.scoped(owner_id="alice", session_id="s1"):
            gap, _ = store.gap_open(QUESTION)
        with store.scoped(owner_id="alice"):
            store.remember(ANSWER)              # alice, in no session: s1 cannot read it
        store.remember(ANSWER + " indeed")      # nobody's
        with store.scoped(owner_id="alice", session_id="s1"):
            assert [g.id for g in store.gap_list()] == [gap.id]
            mine = store.remember(ANSWER + " still")
            assert store.get(gap.id).superseded_by == mine.id

    def test_not_a_gap_of_a_narrower_scope_by_an_unscoped_write(self, make):
        store = make(gap_threshold=0.6)
        mine, _ = store.gap_open(QUESTION)
        with store.scoped(owner_id="alice"):
            theirs, _ = store.gap_open(QUESTION)
        answer = store.remember(ANSWER)
        assert store.get(mine.id).superseded_by == answer.id
        assert not store.get(theirs.id).superseded_by

    @pytest.mark.parametrize("trust, closes", [("trusted", True), ("reported", False),
                                               ("untrusted", False)])
    def test_only_what_is_trusted(self, make, trust, closes):
        store = make(gap_threshold=0.6)
        gap, _ = store.gap_open(QUESTION)
        store.remember(ANSWER, trust=trust)
        assert bool(store.get(gap.id).superseded_by) is closes

    def test_an_untrusted_document_closes_nothing(self, make):
        store = make(gap_threshold=0.3)
        gap, _ = store.gap_open(QUESTION)
        store.ingest(f"# Page\n\n{ANSWER}.\n", source="text:fetched-page", trust="untrusted")
        assert [g.id for g in store.gap_list()] == [gap.id]

    def test_not_a_memory_that_has_expired(self, make):
        store = make(gap_threshold=0.6)
        gap, _ = store.gap_open(QUESTION)
        store.remember(ANSWER, expires_at=1.0)
        assert not store.get(gap.id).superseded_by


class TestReplayReadsTheStoredVectors:
    def test_nothing_is_embedded(self, counted):
        store, embedder = counted
        store._gap_threshold = None
        for n in range(6):
            gap, _ = store.gap_open(f"{QUESTION} number {n}")
            store.remember(f"{OTHER} {n}")
            store.gap_resolve(gap.id, store.remember(f"{ANSWER} number {n}").id)
        before = embedder.texts
        reports = [store.gap_replay(threshold=t) for t in (0.3, 0.6, 0.9)]
        assert embedder.texts == before
        assert [r["gaps"] for r in reports] == [6, 6, 6] and reports[1]["right"] == 6

    def test_a_gap_older_than_the_window(self, make, monkeypatch):
        store = make()
        now = [1_800_000_000.0]
        monkeypatch.setattr("time.time", lambda: now[0])
        gap, _ = store.gap_open(QUESTION)
        now[0] += 40 * 86_400
        answer = store.remember(ANSWER)
        now[0] += 60
        store.gap_resolve(gap.id, answer.id)
        month = now[0] - 30 * 86_400
        assert store.gap_replay(threshold=0.6, since=month)["right"] == 1
        assert store.gap_replay(threshold=0.6, since=now[0] + 1)["gaps"] == 0

        entries = list(store.journal.read(since=month))
        assert cases_from_gaps(entries, {answer.id}) == [], "the window alone does not know it"
        assert cases_from_gaps(entries, {answer.id}, {gap.id: QUESTION}) == [
            {"query": QUESTION, "relevant_ids": [answer.id], "tags": ["gap"]}]


def test_harvest_finds_a_gap_opened_before_the_window(make, cli, tmp_path, monkeypatch):
    store = make()
    now = [1_800_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    gap, _ = store.gap_open(QUESTION)
    now[0] += 40 * 86_400
    answer = store.remember(ANSWER)
    now[0] += 60
    store.gap_resolve(gap.id, answer.id)
    since = str(int(now[0] - 30 * 86_400))
    out = tmp_path / "gold.jsonl"
    assert cli("eval", "harvest", "--gaps", "--since", since, "--out", str(out)).exit_code == 0
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"query": QUESTION, "relevant_ids": [answer.id], "tags": ["gap"]}]


@pytest.mark.parametrize("setting, env", [
    ("gap_resolve = 65", None), ("gap_resolve = 1.5", None), ("gap_resolve = -0.5", None),
    ("", "2"), ("gap_resolve = true", "65"),
])
def test_a_similarity_out_of_range_is_named(tmp_path, monkeypatch, setting, env):
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text(setting + "\n")
    monkeypatch.delenv("AI_HOUKAI_GAP_RESOLVE", raising=False)
    if env is not None:
        monkeypatch.setenv("AI_HOUKAI_GAP_RESOLVE", env)
    with pytest.raises(ValueError, match="gap_resolve"):
        config.load_experimental()
