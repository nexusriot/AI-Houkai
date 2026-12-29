"""``[hooks] distill``: facts from each finished session, without being asked.

The hook queues, a process of its own asks the model, the owner of the store
files the answer. The model here is a fake; nothing leaves the test.
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import tomllib
import urllib.error

import pytest
from typer.testing import CliRunner

import ai_houkai.cli.commands.spool as spool_cli
from ai_houkai import spool
from ai_houkai.cli import config as cli_config
from ai_houkai.cli.main import app
from ai_houkai.hooks import runner
from ai_houkai.hooks.config import load_hooks
from ai_houkai.memory_system.session_distill import extract_waiting
from ai_houkai.memory_system.spool_drain import SpoolService, drain
from ai_houkai.sidecar import exclusive_lock
from ai_houkai.testing import make_store

pytestmark = pytest.mark.skipif(not spool.AUTO_DRAIN, reason="needs flock")


class FakeLLM:
    endpoint = "http://localhost:0"

    def __init__(self, *facts, error=None):
        self.facts, self.error, self.asked = list(facts), error, []

    def complete(self, system, user, *, json_mode=False):
        self.asked.append(user)
        if self.error:
            raise self.error
        return json.dumps({"facts": self.facts})


class Env:
    """A private home, one transcript, and a record of what was spawned."""

    def __init__(self, tmp, monkeypatch):
        self.tmp, self._mp = tmp, monkeypatch
        self.home, self.db = tmp / "home", tmp / "db" / "chroma"
        self.home.mkdir()
        monkeypatch.setenv("HOME", str(self.home))
        monkeypatch.delenv("AI_HOUKAI_LLM", raising=False)
        monkeypatch.setenv("AI_HOUKAI_PATH", str(self.db))
        monkeypatch.setenv("AI_HOUKAI_COLLECTION", "docs")
        monkeypatch.setattr(cli_config, "_CONFIG_FILE", self.home / "none.toml")
        self.spawned = []
        for module, name in ((runner, "spawn_drain"), (runner, "spawn_distill"),
                             (spool_cli, "spawn_drain")):
            monkeypatch.setattr(module, name, lambda *a, _n=name, **k: self.spawned.append(_n))
        self.store = make_store(self.db, collection="docs")

    def config(self, body):
        path = self.home / ".config" / "ai_houkai" / "config.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("[hooks]\n" + body)

    def say(self, *texts, session="sess-1"):
        with open(self.tmp / f"{session}.jsonl", "a") as f:
            for text in texts:
                for role, body in (("user", text), ("assistant", "understood")):
                    f.write(json.dumps({"type": role, "sessionId": session, "cwd": "/work/app",
                                        "message": {"role": role, "content": body}}) + "\n")

    def end(self, capsys, session="sess-1", event="session-end"):
        payload = {"session_id": session, "cwd": "/work/app",
                   "transcript_path": str(self.tmp / f"{session}.jsonl")}
        self._mp.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode())))
        assert runner.main(["--event", event]) == 0
        return json.loads(capsys.readouterr().out)

    def waiting(self):
        return spool.waiting_sessions(self.db, "docs")

    def extract(self, llm, **kw):
        return extract_waiting(self.db, "docs", lambda: llm, **kw)

    def plans(self):
        return [json.loads(p.read_text()) for p in spool.plan_files(self.db, "docs")]

    def facts(self):
        return [m for m in self.store.list_recent(100) if m.type == "semantic"]

    def run(self, *args):
        return CliRunner().invoke(app, ["--store", str(self.db), "--collection", "docs", *args],
                                  obj=None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = Env(tmp_path, monkeypatch)
    monkeypatch.setattr("ai_houkai.cli.main.MemoryStore", lambda **k: e.store)
    yield e
    e.store.client.close()


def test_off_unless_asked_for(env, capsys):
    env.say("we moved to Lisbon")
    env.end(capsys)
    assert env.waiting() == [] and env.spawned == ["spawn_drain"]


@pytest.mark.parametrize("value", ['"yes"', "true", '""'])
def test_a_bad_mode_is_named(value):
    with pytest.raises(ValueError, match="distill"):
        load_hooks(tomllib.loads(f"[hooks]\ndistill = {value}\n"))


def test_a_finished_session_becomes_a_plan_and_writes_nothing(env, capsys):
    env.config('distill = "plan"\n')
    env.say("we moved the office to Lisbon")
    env.end(capsys)
    assert env.spawned == ["spawn_drain", "spawn_distill"]
    assert [j.kind for j in env.waiting()] == ["distill"]
    drain(env.store)                          # files the checkpoint only
    assert len(env.waiting()) == 1

    llm = FakeLLM("The office is in Lisbon.")
    res = env.extract(llm)
    assert (res.sessions, res.facts, res.queued, res.errors) == (1, 1, 1, [])
    assert "Lisbon" in llm.asked[0] and env.waiting() == []
    assert drain(env.store).errors == []
    [plan] = env.plans()
    assert plan["counts"]["add"] == 1
    assert plan["write"]["tags"] == ["project:app"] and plan["write"]["trust"] == "reported"
    assert plan["write"]["source"] == "distill:transcript:claude-code:sess-1"
    assert env.facts() == []


def test_only_the_end_of_a_session_queues_it(env, capsys):
    env.config('distill = "plan"\nsave_interval = 1\n')
    env.say("we moved the office")
    env.end(capsys, event="stop")
    env.end(capsys, event="pre-compact")
    assert env.waiting() == []


def test_apply_files_the_facts_at_once(env, capsys):
    env.config('distill = "apply"\n')
    env.say("we moved the office to Lisbon")
    env.end(capsys)
    env.extract(FakeLLM("The office is in Lisbon."))
    drain(env.store)
    [mem] = env.facts()
    assert (mem.text, mem.trust) == ("The office is in Lisbon.", "reported")
    assert env.store.history(mem.id)[0].actor == "distill"
    assert env.plans() == []


def test_a_resumed_session_is_read_from_where_it_was_left(env, capsys):
    env.config('distill = "plan"\n')
    env.say("the first topic")
    env.end(capsys)
    env.extract(FakeLLM("One."))
    env.end(capsys)                           # ended again, nothing said
    idle = FakeLLM("Never.")
    assert env.extract(idle).sessions == 0 and idle.asked == [] and env.waiting() == []
    env.say("the second topic")
    env.end(capsys)
    again = FakeLLM("Two.")
    env.extract(again)
    assert "second topic" in again.asked[0] and "first topic" not in again.asked[0]
    drain(env.store)
    assert sorted(p["facts"][0]["text"] for p in env.plans()) == ["One.", "Two."]


def test_facts_known_already_leave_no_plan(env, capsys):
    env.config('distill = "plan"\n')
    env.store.remember("The office is in Lisbon.")
    env.say("office?")
    env.end(capsys)
    env.extract(FakeLLM("The office is in Lisbon."))
    drain(env.store)
    assert env.plans() == []


def test_a_model_that_is_away_costs_no_attempt(env, capsys):
    env.config('distill = "plan"\n')
    env.say("a", session="s1")
    env.say("b", session="s2")
    env.end(capsys, session="s1")
    env.end(capsys, session="s2")
    away = FakeLLM(error=urllib.error.URLError("refused"))
    for _ in range(4):
        res = env.extract(away)
        assert "cannot reach the model" in res.errors[0]
    assert len(away.asked) == 4               # not asked again for the second
    assert [j.attempts for j in env.waiting()] == [0, 0]


def test_a_session_that_keeps_failing_blocks_no_other(env, capsys):
    env.config('distill = "plan"\n')
    env.say("a", session="s1")
    env.say("b", session="s2")
    env.end(capsys, session="s1")
    env.end(capsys, session="s2")
    (env.tmp / "s1.jsonl").unlink()
    assert env.extract(FakeLLM("B.")).sessions == 1
    env.extract(FakeLLM())
    assert env.extract(FakeLLM()).failed == 1
    assert env.waiting() == []
    assert spool.retry_failed(env.db, "docs") == 1
    assert [j.kind for j in env.waiting()] == ["distill"]


def test_a_setup_without_a_model_keeps_the_queue(env, capsys):
    env.config('distill = "plan"\n')
    env.say("a")
    env.end(capsys)
    out = env.run("spool", "distill")
    assert out.exit_code == 1 and "no model configured" in out.output
    assert "no model configured" in (env.home / ".ai_houkai" / "hooks.log").read_text()
    assert [j.attempts for j in env.waiting()] == [0]


def test_an_outside_model_needs_consent(env, capsys, monkeypatch):
    env.config('distill = "plan"\n')
    env.say("a")
    env.end(capsys)
    monkeypatch.setenv("AI_HOUKAI_LLM", "ollama:x")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://models.example.com")
    out = env.run("spool", "distill")
    assert out.exit_code == 1 and "models.example.com" in out.output
    assert len(env.waiting()) == 1


def test_personal_data_is_taken_out_before_the_model_sees_it(env, capsys):
    env.config('distill = "plan"\n')
    key = "sk-" + "abcdefghij1234567890"
    env.say(f"write to jane.doe@example.com with {key}")
    env.end(capsys)
    llm = FakeLLM()
    env.extract(llm, privacy="redact")
    assert "[REDACTED:email]" in llm.asked[0]
    assert "jane.doe" not in llm.asked[0] and key not in llm.asked[0]


def test_a_slow_model_holds_up_neither_the_drain_nor_a_second_run(env, capsys):
    env.config('distill = "plan"\n')
    env.say("a")
    env.end(capsys)
    asked, go = threading.Event(), threading.Event()

    class Slow(FakeLLM):
        def complete(self, *a, **k):
            asked.set()
            assert go.wait(30)
            return super().complete(*a, **k)

    worker = threading.Thread(target=env.extract, args=(Slow("A."),))
    worker.start()
    try:
        assert asked.wait(30)
        assert drain(env.store).processed == 1     # the checkpoint
        assert env.extract(FakeLLM("no")).skipped
    finally:
        go.set()
        worker.join(30)
    assert [j.kind for j in spool.pending(env.db, "docs")] == ["facts"]


def test_a_running_server_files_the_facts(env, capsys):
    env.config('distill = "plan"\n')
    env.say("a")
    env.end(capsys)
    env.extract(FakeLLM("A."))
    SpoolService(env.store, threading.RLock()).run_once()
    assert len(env.plans()) == 1


def test_a_client_without_a_transcript_is_told_once(env, monkeypatch, capsys):
    env.config('distill = "plan"\n')
    for event, extra in (("prompt", {"prompt": "hello"}), ("session-end", {}),
                         ("session-end", {})):
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(
            {"conversation_id": "c1", "session_id": "c1", **extra}).encode())))
        assert runner.main(["--harness", "cursor", "--event", event]) == 0
    assert env.waiting() == [] and "spawn_distill" not in env.spawned
    log = (env.home / ".ai_houkai" / "hooks.log").read_text()
    assert log.count("distill is not supported for cursor") == 1


def test_the_next_session_says_that_plans_wait(env, capsys):
    env.config('distill = "plan"\ntoast = true\n')
    env.say("a")
    env.end(capsys)
    env.extract(FakeLLM("A."))
    drain(env.store)
    out = env.end(capsys, event="session-start")
    assert "1 finished session to review" in out["systemMessage"]


class TestReview:
    @pytest.fixture
    def two(self, env, capsys):
        env.config('distill = "plan"\n')
        for session, fact in (("s1", "The office is in Lisbon."), ("s2", "Deploys run at noon.")):
            env.say("x", session=session)
            env.end(capsys, session=session)
            env.extract(FakeLLM(fact))
        drain(env.store)
        return env

    def ids(self, env):
        return {r["source"][-2:]: r["id"]
                for r in json.loads(env.run("distill", "list", "--format", "json").stdout)}

    def test_list_show_apply_discard(self, two):
        ids = self.ids(two)
        assert "1 add" in two.run("distill", "list").output
        assert "Lisbon" in two.run("distill", "show", ids["s1"]).output
        assert "Added 1" in two.run("distill", "apply", ids["s1"][:6]).output
        assert "Discarded" in two.run("distill", "discard", ids["s2"]).output
        assert self.ids(two) == {}
        assert [m.text for m in two.facts()] == ["The office is in Lisbon."]
        assert "No plan is waiting" in two.run("distill", "list").output

    def test_apply_all(self, two):
        assert two.run("distill", "apply", "--all").exit_code == 0
        assert len(two.facts()) == 2 and two.plans() == []
        assert "No plan is waiting" in two.run("distill", "apply", "--all").output

    def test_an_edited_plan_is_counted_and_applied_as_edited(self, two):
        path = next(p for p in spool.plan_files(two.db, "docs") if "Lisbon" in p.read_text())
        plan = json.loads(path.read_text())
        plan["facts"] = []
        path.write_text(json.dumps(plan))
        [row] = [r for r in json.loads(two.run("distill", "list", "--format", "json").stdout)
                 if r["id"] == path.stem]
        assert row["counts"]["add"] == 0
        assert two.run("distill", "apply", str(path)).exit_code == 0
        assert not path.exists() and two.facts() == []

    def test_what_names_no_plan_is_refused(self, two):
        for args in (["apply", "nope"], ["show", ""], ["discard", "nope"], ["apply"],
                     ["apply", "x", "--all"]):
            assert two.run("distill", *args).exit_code == 2, args
        assert len(two.plans()) == 2

    def test_status_counts_what_waits(self, two):
        two.say("more", session="s3")
        spool.enqueue(two.db, "docs", "distill", {"path": str(two.tmp / "s3.jsonl")})
        out = two.run("spool", "status").output
        assert "To distill: 1" in out and "To review:  2" in out

    def test_what_nobody_reviews_expires(self, two):
        assert spool.prune_failed(two.db, "docs", now=time.time() + 31 * 86400) == 2
        assert two.plans() == []


def test_the_command_reads_and_then_drains(env, capsys, monkeypatch):
    env.config('distill = "plan"\n')
    env.say("a")
    env.end(capsys)
    env.spawned.clear()
    monkeypatch.setattr(spool_cli, "configured_model", lambda *a, **k: FakeLLM("A."))
    with exclusive_lock(spool.spool_dir(env.db, "docs") / "distill.lock"):
        assert "Another process" in env.run("spool", "distill").output
    out = env.run("spool", "distill")
    assert "Read 1 session(s), found 1 fact(s)." in out.output
    assert env.spawned == ["spawn_drain"]
