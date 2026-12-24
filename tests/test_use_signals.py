"""What the store draws from use beyond opening and linking: packs, echoes,
superseding and forgetting, a process per command, and a gap opened by itself
when a recall finds nothing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import threading
import time

import pytest
from typer.testing import CliRunner

from ai_houkai.cli import config, main
from ai_houkai.cli.main import app
from ai_houkai.client import HoukaiClient
from ai_houkai.eval import signal_agreement
from ai_houkai.http_server.server import make_server
from ai_houkai.mcp_server import server as mcp_server
from ai_houkai.memory_system import AsyncMemoryStore, MemoryStore
from ai_houkai.memory_system import gaps as gaps_mod
from ai_houkai.memory_system.gaps import GAP_ACTOR, GAP_AUTO_TAG, GAP_MISS, GAP_TAG, narrowed
from ai_houkai.memory_system.implicit import (
    IMPLICIT_ACTOR, IMPLICIT_SIGNALS, PACK_TOP, TOP, WINDOW_SECONDS,
    keep_recalls_on_disk, recalls_path,
)
from ai_houkai.sidecar import sidecar_spec

QUESTION = "where does the staging cluster run"
ANSWER = "the staging cluster does run where Frankfurt is"
OTHER = "lunch on friday is soup and bread"
UNKNOWN = "who approves production database migrations"
RUNBOOK = "the deploy runbook lives in the ops wiki"
BUILDS_ON = "the deploy runbook lives in the ops wiki under releases"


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


class Counting:
    """The same vectors, counting how many texts were embedded."""

    def __init__(self) -> None:
        self.texts = 0

    def __call__(self, texts):
        self.texts += len(texts)
        return words(texts)


@pytest.fixture()
def make(tmp_path):
    made = []

    def make(name="use", **kw) -> MemoryStore:
        kw.setdefault("embedding_function", words)
        store = MemoryStore(str(tmp_path / "store"), name, **kw)
        made.append(store)
        return store
    yield make
    for store in made:
        store.client.close()


@pytest.fixture()
def clock(monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])

    def step(seconds: float) -> None:
        now[0] += seconds
    return step


def _signals(store):
    return [(e.id, e.meta["signal"], e.meta["weight"], e.meta.get("via"), e.actor)
            for e in store.journal.read(op="feedback")]


def _auto_gaps(store):
    return [g for g in store.gap_list("all") if GAP_AUTO_TAG in g.tags]


class TestAGapOpenedByItself:
    def test_off_unless_asked_for(self, make):
        store = make()
        store.remember(OTHER)
        store.note_recall(QUESTION, [])
        assert store.gap_list("all") == []
        assert store.gap_status()["auto_open"] is False and store.gap_status()["miss"] is None

    def test_a_recall_that_shows_nothing_close_opens_one(self, make):
        store = make(gap_on_miss=GAP_MISS)
        far = store.remember(OTHER)
        store.note_recall(QUESTION, [far.id])
        [gap] = store.gap_list()
        assert gap.text == QUESTION and gap.tags == [GAP_TAG, GAP_AUTO_TAG]
        [opening] = [e for e in store.journal.read(op="remember") if e.id == gap.id]
        assert opening.actor == GAP_ACTOR, "the journal says the store opened it"
        assert store.gap_status()["auto_opened"] == {"open": 1, "resolved": 0}
        assert store.gap_status()["auto_open"] is True and store.gap_status()["miss"] == GAP_MISS

    def test_nor_does_one_that_showed_nothing_at_all(self, make):
        store = make(gap_on_miss=GAP_MISS)
        store.note_recall(QUESTION, [])
        assert [g.text for g in store.gap_list()] == [QUESTION]

    def test_a_recall_that_found_something_close_opens_none(self, make):
        store = make(gap_on_miss=GAP_MISS)
        near, far = store.remember_many([ANSWER, OTHER])
        store.note_recall(QUESTION, [far.id, near.id])
        assert store.gap_list("all") == []

    def test_only_the_results_an_agent_read_count(self, make):
        store = make(gap_on_miss=GAP_MISS)
        far = [m.id for m in store.remember_many([f"{OTHER} number {n}" for n in range(TOP)])]
        near = store.remember(ANSWER)
        store.note_recall(QUESTION, [*far, near.id])
        assert len(store.gap_list()) == 1, "the answer was sixth: nobody reads that far"

    @pytest.mark.parametrize("query", ["staging", "staging cluster", "   ", " ".join(["word"] * 61)])
    def test_not_for_what_is_no_question(self, make, query):
        store = make(gap_on_miss=GAP_MISS)
        store.note_recall(query, [])
        assert store.gap_list("all") == []

    def test_not_for_a_search_that_was_narrowed(self, make):
        store = make(gap_on_miss=GAP_MISS)
        store.note_recall(QUESTION, [], narrowed=True)
        assert store.gap_list("all") == []
        assert narrowed(None, "", (), [], False) is False
        assert narrowed(None, "infra") and narrowed(0.5) and narrowed(["x"]) and narrowed(True)

    def test_asking_again_is_one_gap_asked_twice(self, make):
        store = make(gap_on_miss=GAP_MISS)
        store.note_recall(QUESTION, [])
        store.note_recall(QUESTION, [])
        [gap] = store.gap_list()
        assert gap.access_count == 1

    def test_no_more_than_so_many_stay_open(self, make, monkeypatch):
        monkeypatch.setattr(gaps_mod, "MAX_AUTO_OPEN", 2)
        store = make(gap_on_miss=GAP_MISS)
        by_hand, _ = store.gap_open("who owns the billing service today")
        for n in range(4):
            store.note_recall(f"what is the answer to riddle number {n}", [])
        assert len(_auto_gaps(store)) == 2 and len(store.gap_list()) == 3
        answer = store.remember("riddle zero has an answer and it is seven")
        store.gap_resolve(_auto_gaps(store)[0].id, answer.id)
        store.note_recall("what is the answer to riddle number 9", [])
        assert len([g for g in _auto_gaps(store) if not g.superseded_by]) == 2, "room again"
        assert store.gap_status()["auto_opened"] == {"open": 2, "resolved": 1}
        assert not store.get(by_hand.id).superseded_by

    def test_a_read_only_store_opens_none(self, make):
        make().remember(OTHER)
        store = make(gap_on_miss=GAP_MISS, read_only=True)
        store.note_recall(QUESTION, [])
        assert store.gap_list("all") == []

    def test_a_failure_does_not_reach_the_recall(self, make, monkeypatch, caplog):
        store = make(gap_on_miss=GAP_MISS)
        far = store.remember(OTHER)

        def broken(ids):
            raise RuntimeError("the index is away")
        monkeypatch.setattr(store, "_stored_vectors", broken)
        store.note_recall(QUESTION, [far.id])
        assert store.gap_list("all") == []
        assert "could not open a gap" in caplog.text

    def test_it_does_not_need_learning_from_use(self, make):
        store = make(gap_on_miss=GAP_MISS, implicit_feedback=False)
        store.note_recall(QUESTION, [])
        assert len(store.gap_list()) == 1 and store.implicit_status()["recalls"] == 0

    def test_opened_and_closed_with_nobody_saying_so(self, make):
        store = make(gap_on_miss=GAP_MISS, gap_threshold=0.6)
        far = store.remember(OTHER)
        store.note_recall(QUESTION, [far.id])
        [gap] = store.gap_list()
        answer = store.remember(ANSWER)
        assert store.get(gap.id).superseded_by == answer.id
        assert store.gap_status()["auto_opened"] == {"open": 0, "resolved": 1}

    def test_within_its_scope(self, make):
        store = make(gap_on_miss=GAP_MISS)
        with store.scoped(owner_id="alice"):
            store.note_recall(QUESTION, [])
            [gap] = store.gap_list()
            assert gap.owner_id == "alice"
        with store.scoped(owner_id="bob"):
            assert store.gap_list() == []

    @pytest.mark.parametrize("value", [0, -0.1, 1.5, True, "0.3"])
    def test_a_bad_floor_is_refused(self, make, value):
        with pytest.raises(ValueError, match="gap_on_miss"):
            make(gap_on_miss=value)

    @pytest.mark.parametrize("setting, env, want", [
        ("", None, None), ("gap_on_miss = true", None, GAP_MISS), ("gap_on_miss = 0.45", None, 0.45),
        ("gap_on_miss = false", None, None), ("gap_on_miss = 0", None, None), ("", "1", GAP_MISS),
        ("gap_on_miss = true", "0.2", 0.2), ("gap_on_miss = true", "off", None),
    ])
    def test_configuration(self, tmp_path, monkeypatch, setting, env, want):
        monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
        (tmp_path / "config.toml").write_text(setting + "\n")
        monkeypatch.delenv("AI_HOUKAI_GAP_ON_MISS", raising=False)
        if env is not None:
            monkeypatch.setenv("AI_HOUKAI_GAP_ON_MISS", env)
        assert config.load_experimental()["gap_on_miss"] == want
        assert config.GAP_MISS_DEFAULT == GAP_MISS

    @pytest.mark.parametrize("setting, env", [("gap_on_miss = 30", None), ("", "2"), ("", "-1")])
    def test_a_floor_out_of_range_is_named(self, tmp_path, monkeypatch, setting, env):
        monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
        (tmp_path / "config.toml").write_text(setting + "\n")
        monkeypatch.delenv("AI_HOUKAI_GAP_ON_MISS", raising=False)
        if env is not None:
            monkeypatch.setenv("AI_HOUKAI_GAP_ON_MISS", env)
        with pytest.raises(ValueError, match="gap_on_miss"):
            config.load_experimental()


class TestMoreSignals:
    def test_what_each_says(self):
        assert IMPLICIT_SIGNALS == {
            "opened": ("helpful", 0.25), "linked": ("helpful", 0.5), "echoed": ("helpful", 0.25),
            "superseded": ("unhelpful", 0.5), "forgotten": ("unhelpful", 0.5),
            "reasked": ("unhelpful", 0.1)}

    def test_an_echo(self, make):
        embedder = Counting()
        store = make(implicit_feedback=True, embedding_function=embedder)
        shown, other = store.remember_many([RUNBOOK, OTHER])
        store.note_recall("where is the deploy runbook", [shown.id, other.id])
        new = store.remember(BUILDS_ON)
        before = embedder.texts
        assert store.note_write([new.id]) == 1
        assert embedder.texts == before, "it reads the vectors the store holds"
        assert _signals(store) == [(shown.id, "helpful", 0.25, "implicit:echoed", IMPLICIT_ACTOR)]
        assert store.note_write([new.id]) == 0, "once per recall"
        assert store.implicit_status()["signals"]["echoed"] == 1

    def test_an_unrelated_memory_credits_nothing(self, make):
        store = make(implicit_feedback=True)
        shown = store.remember(RUNBOOK)
        store.note_recall("where is the deploy runbook", [shown.id])
        assert store.note_write([store.remember(OTHER).id]) == 0
        assert store.note_write([]) == 0 and store.note_write(["no-such-id"]) == 0
        assert _signals(store) == []

    def test_a_memory_is_no_echo_of_itself(self, make):
        store = make(implicit_feedback=True)
        shown = store.remember(RUNBOOK)
        store.note_recall("where is the deploy runbook", [shown.id])
        assert store.note_write([shown.id]) == 0

    def test_an_echo_needs_a_recall_and_the_switch(self, make):
        store = make(implicit_feedback=False)
        shown = store.remember(RUNBOOK)
        store.note_recall("where is the deploy runbook", [shown.id])
        assert store.note_write([store.remember(BUILDS_ON).id]) == 0
        store = make("other", implicit_feedback=True)
        assert store.note_write([store.remember(BUILDS_ON).id]) == 0

    def test_a_failure_does_not_reach_the_write(self, make, monkeypatch, caplog):
        store = make(implicit_feedback=True)
        shown = store.remember(RUNBOOK)
        store.note_recall("where is the deploy runbook", [shown.id])
        new = store.remember(BUILDS_ON)

        def broken(ids):
            raise RuntimeError("the index is away")
        monkeypatch.setattr(store, "_stored_vectors", broken)
        assert store.note_write([new.id]) == 0
        assert "could not look for what the new memories build on" in caplog.text

    @pytest.mark.parametrize("how", ["superseded", "forgotten"])
    def test_replacing_or_dropping_a_result_speaks_against_it(self, make, how):
        store = make(implicit_feedback=True)
        shown, kept = store.remember_many([RUNBOOK, OTHER])
        store.note_recall("where is the deploy runbook", [shown.id, kept.id])
        assert store.note_use([shown.id], how) == 1
        assert _signals(store) == [(shown.id, "unhelpful", 0.5, f"implicit:{how}", IMPLICIT_ACTOR)]
        assert store.get(shown.id).utility < 0.5 and store.get(kept.id).utility == 0.5

    def test_what_was_not_shown_is_not_spoken_against(self, make):
        store = make(implicit_feedback=True)
        shown, never = store.remember_many([RUNBOOK, OTHER])
        store.note_recall("where is the deploy runbook", [shown.id])
        assert store.note_use([never.id], "forgotten") == 0
        with pytest.raises(ValueError, match="how must be one of"):
            store.note_use([shown.id], "echoed")
        with pytest.raises(ValueError, match="how must be one of"):
            store.note_use([shown.id], "reasked")

    def test_more_of_a_pack_counts_as_read(self, make):
        store = make(implicit_feedback=True)
        mems = [m.id for m in store.remember_many([f"note number {n}" for n in range(PACK_TOP + 3)])]
        store.note_recall("a recall of many notes", mems)
        assert store.note_use([mems[TOP]]) == 0
        store.note_recall("a pack of many notes", mems, pack=True)
        assert store.note_use([mems[TOP], mems[PACK_TOP - 1]]) == 2
        assert store.note_use([mems[PACK_TOP]]) == 0

    def test_agreement_counts_the_new_ones_on_their_side(self, make, clock):
        store = make(implicit_feedback=True)
        a, b, c = store.remember_many([RUNBOOK, OTHER, "a third note about parcels"])
        store.note_recall("where is the deploy runbook", [a.id, b.id, c.id])
        store.note_use([a.id], "superseded")
        store.note_use([b.id], "forgotten")
        store.note_write([store.remember("a third note about parcels and stamps").id])
        clock(10)
        store.feedback([a.id], "wrong")
        store.feedback([b.id], "helpful")
        store.feedback([c.id], "helpful")
        report = signal_agreement(store.journal.read())
        assert report["by"] == {
            "echoed": {"signals": 1, "compared": 1, "agree": 1, "rate": 1.0},
            "forgotten": {"signals": 1, "compared": 1, "agree": 0, "rate": 0.0},
            "superseded": {"signals": 1, "compared": 1, "agree": 1, "rate": 1.0}}
        assert (report["compared"], report["agree"]) == (3, 2)


class TestAProcessPerCommand:
    def test_one_process_credits_what_another_showed(self, make, tmp_path):
        first = make(implicit_feedback=True)
        keep_recalls_on_disk(first)
        shown = first.remember(RUNBOOK)
        first.note_recall("where is the deploy runbook", [shown.id])
        second = make(implicit_feedback=True)
        keep_recalls_on_disk(second)
        assert second.implicit_status()["recalls"] == 1
        assert second.note_use([shown.id]) == 1
        third = make(implicit_feedback=True)
        keep_recalls_on_disk(third)
        assert third.note_use([shown.id]) == 0, "and that it was used is kept too"
        assert _signals(third) == [(shown.id, "helpful", 0.25, "implicit:opened", IMPLICIT_ACTOR)]

    def test_the_file_holds_no_question_and_no_names(self, make, tmp_path):
        store = make(implicit_feedback=True, feedback_log_queries=True)
        keep_recalls_on_disk(store)
        with store.scoped(owner_id="alice-the-owner"):
            shown = store.remember(RUNBOOK)
            store.note_recall("where is the secret deploy runbook", [shown.id])
        path = recalls_path(store.path, store.collection_name)
        raw = path.read_text()
        for word in ("secret", "deploy", "runbook", "where", "alice"):
            assert word not in raw
        [kept] = json.loads(raw)["recalls"]
        assert kept["ids"] == [shown.id] and set(kept) == {
            "at", "words", "ids", "scope", "used", "reasked"}
        assert oct(path.stat().st_mode & 0o777) == "0o600"

    def test_the_file_is_one_of_the_stores_own(self, make):
        store = make(implicit_feedback=True)
        keep_recalls_on_disk(store)
        store.note_recall("where is the deploy runbook", [store.remember(RUNBOOK).id])
        name = recalls_path(store.path, store.collection_name).name
        spec, key = sidecar_spec(name)
        assert spec.name == "recalls" and key and not spec.backup
        assert sidecar_spec(name + ".lock")[0].name == "lock"

    def test_asking_again_is_seen_across_processes(self, make, clock):
        first = make(implicit_feedback=True)
        keep_recalls_on_disk(first)
        passed = first.remember(RUNBOOK)
        first.note_recall("where is the deploy runbook", [passed.id])
        clock(30)
        second = make(implicit_feedback=True)
        keep_recalls_on_disk(second)
        second.note_recall("where is the deploy runbook kept", [])
        assert _signals(second) == [
            (passed.id, "unhelpful", 0.1, "implicit:reasked", IMPLICIT_ACTOR)]

    def test_what_is_too_old_leaves_the_file(self, make, clock):
        store = make(implicit_feedback=True)
        keep_recalls_on_disk(store)
        old = store.remember(RUNBOOK)
        store.note_recall("where is the deploy runbook", [old.id])
        clock(WINDOW_SECONDS + 1)
        assert store.note_use([old.id]) == 0
        path = recalls_path(store.path, store.collection_name)
        assert json.loads(path.read_text()) == {"recalls": []}

    def test_a_damaged_file_is_started_again(self, make):
        store = make(implicit_feedback=True)
        keep_recalls_on_disk(store)
        path = recalls_path(store.path, store.collection_name)
        path.write_text('{"recalls": [{"at": "never"}, 7, {"ids": []}]}')
        shown = store.remember(RUNBOOK)
        store.note_recall("where is the deploy runbook", [shown.id])
        assert store.note_use([shown.id]) == 1

    def test_an_erased_memory_leaves_the_file(self, make):
        writer = make(implicit_feedback=True)
        keep_recalls_on_disk(writer)
        with writer.scoped(owner_id="alice"):
            gone = writer.remember(RUNBOOK)
            writer.note_recall("where is the deploy runbook", [gone.id])
        stays = writer.remember(OTHER)
        writer.note_recall("what is for lunch on friday", [stays.id])
        eraser = make()        # one that neither learns from use nor keeps the file
        eraser.erase_scope({"owner_id": "alice"}, apply=True)
        kept = json.loads(recalls_path(writer.path, writer.collection_name).read_text())
        assert [r["ids"] for r in kept["recalls"]] == [[stays.id]]

    def test_no_file_unless_the_store_learns_from_use(self, make):
        store = make(implicit_feedback=False)
        keep_recalls_on_disk(store)
        store.note_recall("where is the deploy runbook", [store.remember(RUNBOOK).id])
        assert not recalls_path(store.path, store.collection_name).exists()

    def test_processes_at_once_do_not_credit_twice(self, make):
        stores = [make(implicit_feedback=True) for _ in range(4)]
        for store in stores:
            keep_recalls_on_disk(store)
        shown = stores[0].remember(RUNBOOK)
        stores[0].note_recall("where is the deploy runbook", [shown.id])
        credited = []
        threads = [threading.Thread(target=lambda s=s: credited.append(s.note_use([shown.id])))
                   for s in stores]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(credited) == [0, 0, 0, 1]


@pytest.fixture()
def cli(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "use")
    for name in ("AI_HOUKAI_GAP_RESOLVE", "AI_HOUKAI_GAP_ON_MISS", "AI_HOUKAI_IMPLICIT_FEEDBACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text("implicit_feedback = true\ngap_on_miss = true\n")
    real = main.MemoryStore
    monkeypatch.setattr(main, "MemoryStore", lambda **kw: real(embedding_function=words, **kw))

    def run(*args):
        result = CliRunner().invoke(app, list(args))
        assert result.exit_code == 0, result.output
        return result
    return run


class TestTheCli:
    def test_a_command_uses_what_an_earlier_one_showed(self, cli, make):
        runbook = cli("remember", RUNBOOK).stdout.strip()
        other = cli("remember", OTHER).stdout.strip()
        cli("recall", "where is the deploy runbook", "-f", "json")
        cli("show", runbook)
        cli("link", runbook, other)        # the runbook is used already: once per recall
        cli("recall", "what is for lunch on friday", "-f", "json")
        cli("forget", other, "--yes")
        store = make()
        assert [(i, s, w, via) for i, s, w, via, _ in _signals(store)] == [
            (runbook, "helpful", 0.25, "implicit:opened"),
            (other, "helpful", 0.5, "implicit:linked"),
            (other, "unhelpful", 0.5, "implicit:forgotten")]
        assert store.get(other) is None

    def test_a_pack_an_echo_and_a_replacement(self, cli, make):
        runbook = cli("remember", RUNBOOK).stdout.strip()
        cli("pack", "where is the deploy runbook", "-f", "json")
        newer = cli("remember", BUILDS_ON).stdout.strip()
        cli("pack", "where is the deploy runbook now", "-f", "json")
        cli("supersede", runbook, newer)
        vias = [(i, via) for i, _, _, via, _ in _signals(make())]
        assert (runbook, "implicit:echoed") in vias and (runbook, "implicit:superseded") in vias

    def test_a_recall_that_finds_nothing_opens_a_gap(self, cli, make):
        cli("remember", OTHER)
        cli("recall", QUESTION, "-f", "json")
        cli("recall", QUESTION, "--tag", "infra", "-f", "json")
        listed = json.loads(cli("gap", "list", "-f", "json").stdout)
        assert [g["question"] for g in listed["gaps"]] == [QUESTION]
        assert listed["gaps"][0]["asked"] == 1, "the narrowed search did not count"
        assert listed["auto_opened"] == {"open": 1, "resolved": 0}
        assert "1 opened by the store, 0 of them answered" in cli("gap", "list", "-f", "text").stderr

    def test_nothing_of_this_unless_configured(self, cli, make, tmp_path):
        (tmp_path / "config.toml").write_text("")
        runbook = cli("remember", RUNBOOK).stdout.strip()
        cli("recall", QUESTION, "-f", "json")
        cli("show", runbook)
        store = make()
        assert _signals(store) == [] and store.gap_list("all") == []
        assert not recalls_path(store.path, store.collection_name).exists()


@pytest.fixture()
def served(make):
    store = make(implicit_feedback=True, gap_on_miss=GAP_MISS)
    server = make_server(port=0, store=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield store, HoukaiClient(f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()


class TestTheServers:
    def test_http(self, served):
        store, client = served
        runbook = client.remember(RUNBOOK)["id"]
        other = client.remember(OTHER)["id"]
        client.recall_pack("where is the deploy runbook")
        newer = client.remember(BUILDS_ON)["id"]
        client.recall("what is for lunch on friday", k=2)
        client.supersede(runbook, newer)
        client.forget(other)
        vias = {(i, s, via) for i, s, _, via, _ in _signals(store)}
        assert (runbook, "helpful", "implicit:echoed") in vias
        assert (other, "unhelpful", "implicit:forgotten") in vias
        assert store.gap_list("all") == [], "each of these found what it asked for"

    def test_http_opens_a_gap_and_a_silent_read_does_not(self, served):
        store, client = served
        client.remember(OTHER)
        client.recall(QUESTION, touch=False)
        client.recall(QUESTION, tag="infra")
        client.auto_context(QUESTION)
        client.recall_pack(QUESTION, touch=False)
        assert store.gap_list("all") == [] and store.implicit_status()["recalls"] == 2
        client.recall(QUESTION)
        assert [g.text for g in store.gap_list()] == [QUESTION]
        assert client.gap_list()["auto_opened"] == {"open": 1, "resolved": 0}

    def test_mcp(self, make, monkeypatch):
        store = make(implicit_feedback=True, gap_on_miss=GAP_MISS)
        monkeypatch.setattr(mcp_server, "_store", store)
        runbook = mcp_server.remember(RUNBOOK)["id"]
        other = mcp_server.remember(OTHER)["id"]
        mcp_server.recall_pack("where is the deploy runbook")
        newer = mcp_server.remember(BUILDS_ON)["id"]
        mcp_server.recall("what is for lunch on friday", k=2)
        assert mcp_server.supersede(runbook, newer)["ok"]
        assert mcp_server.forget(other)["deleted"]
        vias = {(i, s, via) for i, s, _, via, _ in _signals(store)}
        assert (runbook, "helpful", "implicit:echoed") in vias
        assert (other, "unhelpful", "implicit:forgotten") in vias
        assert store.gap_list("all") == []
        mcp_server.recall(UNKNOWN, touch=False)
        mcp_server.recall(UNKNOWN, tag="infra")
        mcp_server.auto_context(UNKNOWN)
        assert store.gap_list("all") == []
        mcp_server.recall(UNKNOWN)
        assert [g["question"] for g in mcp_server.gap_list()["gaps"]] == [UNKNOWN]


def test_async(tmp_path):
    async def go():
        async with AsyncMemoryStore(str(tmp_path / "a"), "use", embedding_function=words,
                                    implicit_feedback=True, gap_on_miss=GAP_MISS) as store:
            shown = await store.remember(RUNBOOK)
            await store.note_recall("where is the deploy runbook", [shown.id], pack=True)
            new = await store.remember(BUILDS_ON)
            assert await store.note_write([new.id]) == 1
            await store.note_recall(UNKNOWN, [shown.id], narrowed=True)
            assert (await store.gap_status())["auto_opened"] == {"open": 0, "resolved": 0}
            await store.note_recall(UNKNOWN, [shown.id])
            assert (await store.gap_status())["auto_opened"] == {"open": 1, "resolved": 0}
    asyncio.run(go())
