"""``ai-houkai-hook``: what it queues, and that it never breaks a session."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ai_houkai import spool
from ai_houkai.hooks import runner
from ai_houkai.hooks.config import HooksConfig, load_hooks
from ai_houkai.memory_system.spool_drain import drain
from ai_houkai.testing import make_store

ROOT = Path(__file__).parent.parent


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A private home, a store path, and no real background process."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "db" / "chroma"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "docs")
    spawned = []
    monkeypatch.setattr(runner, "spawn_drain", lambda *a, **k: spawned.append(a))
    return Env(tmp_path, home, spawned, monkeypatch)


class Env:
    def __init__(self, tmp, home, spawned, monkeypatch):
        self.home, self.spawned, self._mp = home, spawned, monkeypatch
        self.db = tmp / "db" / "chroma"
        self.transcript = tmp / "session.jsonl"
        self.transcript.touch()

    def say(self, n, text="message"):
        with open(self.transcript, "a") as f:
            for i in range(n):
                f.write(json.dumps({"type": "user", "sessionId": "sess-1",
                                    "message": {"content": f"{text} {i}"}}) + "\n")
                f.write(json.dumps({"type": "assistant", "sessionId": "sess-1",
                                    "message": {"content": "ok"}}) + "\n")

    def config(self, body):
        path = self.home / ".config" / "ai_houkai" / "config.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("[hooks]\n" + body)

    def raw(self, event, data: bytes, capsys):
        self._mp.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
        assert runner.main(["--event", event]) == 0
        return json.loads(capsys.readouterr().out)

    def fire(self, event, capsys, **extra):
        payload = {"session_id": "sess-1", "transcript_path": str(self.transcript),
                   "cwd": "/work/My App", **extra}
        return self.raw(event, json.dumps(payload).encode(), capsys)

    def jobs(self):
        return spool.pending(self.db, "docs")


def test_a_checkpoint_every_fifteen_messages(env, capsys):
    seen = []
    for _ in range(30):
        env.say(1)
        assert env.fire("stop", capsys) == {}
        seen.append(len(env.jobs()))
    assert seen == [0] * 14 + [1] * 15 + [2]
    first = env.jobs()[0]
    assert first.kind == "checkpoint"
    assert first.payload["idempotency_key"] == "sess-1:15"
    assert first.payload["project"] == "my-app"
    head, label, *lines = first.payload["entry"].split("\n")
    assert head.startswith("CHECKPOINT ") and head.endswith("| 15 messages")
    assert label == "Recent requests:" and len(lines) == 10
    assert not env.spawned


def test_firing_twice_saves_once(env, capsys):
    env.say(15)
    env.fire("stop", capsys)
    env.fire("stop", capsys)
    assert len(env.jobs()) == 1


def test_a_reentered_stop_does_nothing(env, capsys):
    env.say(20)
    env.fire("stop", capsys, stop_hook_active=True)
    assert env.jobs() == []


def test_a_short_session_is_saved_when_it_ends(env, capsys):
    env.say(3)
    env.fire("stop", capsys)
    env.fire("session-end", capsys)
    assert [j.payload["idempotency_key"] for j in env.jobs()] == ["sess-1:3"]
    assert len(env.spawned) == 1
    assert not list((env.home / ".ai_houkai" / "hook_state").glob("*.json"))


def test_an_empty_session_leaves_nothing(env, capsys):
    env.fire("session-end", capsys)
    assert env.jobs() == []


def test_compaction_always_saves(env, capsys):
    env.say(15)
    env.fire("stop", capsys)
    env.say(1)
    env.fire("pre-compact", capsys)
    assert [j.payload["idempotency_key"] for j in env.jobs()] == ["sess-1:15", "sess-1:16"]
    assert len(env.spawned) == 1


def test_secrets_never_reach_the_spool(env, capsys):
    key = "sk-" + "abcdefghij1234567890"
    env.say(15, text=f"use {key} for")
    env.fire("stop", capsys)
    raw = "".join(p.read_text() for p in spool.spool_root().rglob("*.json"))
    assert "REDACTED" in raw and key not in raw


def test_transcripts_are_stored_only_on_request(env, capsys):
    env.say(15, text="please look at the deployment pipeline configuration")
    env.fire("stop", capsys)
    env.fire("pre-compact", capsys)
    env.fire("session-end", capsys)
    store = make_store(env.db, collection="docs")
    drain(store)
    assert store.count() > 0
    assert not [m for m in store.list_recent(100) if m.source.startswith("transcript:")]

    env.config("ingest_transcript = true\n")
    env.fire("pre-compact", capsys)
    assert "transcript" in {j.kind for j in env.jobs()}
    assert drain(store).errors == []
    assert [m for m in store.list_recent(100) if m.source.startswith("transcript:")]
    store.client.close()


def test_session_start_offers_the_snapshot(env, capsys):
    assert env.fire("session-start", capsys) == {}
    spool.write_snapshot(env.db, "docs", "## What you remember\nx")
    out = env.fire("session-start", capsys)["hookSpecificOutput"]
    assert out == {"hookEventName": "SessionStart",
                   "additionalContext": "## What you remember\nx"}
    path = spool.wakeup_path(env.db, "docs")
    path.write_text(path.read_text().replace(
        f"generated_at={path.read_text().split('generated_at=')[1].split(' ')[0]}",
        f"generated_at={int(time.time()) - 8 * 86400}"))
    assert env.fire("session-start", capsys) == {}


def test_settings(env, capsys):
    env.config("save_interval = 2\ntoast = true\nagent = \"me\"\n")
    env.say(2)
    assert env.fire("stop", capsys) == {
        "systemMessage": "memory checkpoint saved (2 messages)"}
    assert env.jobs()[0].payload["agent"] == "me"
    env.config("enabled = false\n")
    env.say(20)
    assert env.fire("stop", capsys) == {}
    assert len(env.jobs()) == 1


@pytest.mark.parametrize("table", [
    {"save_interval": 0}, {"save_interval": "5"}, {"toast": 1}, {"nope": 1},
    {"save_interval": True},
])
def test_bad_settings_are_named(table):
    with pytest.raises(ValueError, match="hooks"):
        load_hooks({"hooks": table})
    assert load_hooks({}) == HooksConfig()


@pytest.mark.parametrize("data", [b"", b"not json", b"[]", b"\xff\xfe", b"{}"])
def test_garbage_is_answered_with_nothing(env, capsys, data):
    for event in runner.EVENTS:
        assert env.raw(event, data, capsys) == {}


def test_a_missing_transcript_or_spool_is_harmless(env, capsys, monkeypatch, tmp_path):
    env.say(20)
    assert env.fire("stop", capsys, transcript_path=str(tmp_path / "gone")) == {}
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("AI_HOUKAI_SPOOL", str(tmp_path / "file" / "spool"))
    assert env.fire("stop", capsys) == {}
    assert "Traceback" in (env.home / ".ai_houkai" / "hooks.log").read_text()
    # The failed save was not recorded as done.
    monkeypatch.setenv("AI_HOUKAI_SPOOL", str(tmp_path / "spool2"))
    env.fire("stop", capsys)
    assert len(env.jobs()) == 1


def test_a_bad_argument_exits_zero(env, capsys):
    assert runner.main(["--event", "nope"]) == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_the_log_is_bounded(env):
    for _ in range(3):
        runner.log("x" * (runner.LOG_BYTES // 2 + 10))
    runner.log("last")
    logs = sorted(p.name for p in (env.home / ".ai_houkai").glob("hooks.log*"))
    assert logs == ["hooks.log", "hooks.log.1"]


def _subprocess(code, *args, **kw):
    return subprocess.run([sys.executable, *(["-c", code] if code else []), *args],
                          env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True, timeout=60, **kw)


@pytest.mark.parametrize("module", [
    "ai_houkai", "ai_houkai.spool", "ai_houkai.transcript_cursor", "ai_houkai.transcripts",
    "ai_houkai.redact", "ai_houkai.hooks.config", "ai_houkai.hooks.spawn",
    "ai_houkai.hooks.runner",
])
def test_the_hook_side_loads_no_heavy_package(module):
    proc = _subprocess(
        f"import sys, {module}\n"
        "print([m for m in ('chromadb', 'typer', 'rich', 'mcp') if m in sys.modules])")
    assert proc.stdout.strip() == "[]", proc.stderr


def test_stop_is_quick_on_a_large_transcript(env, capsys):
    """With a warm cursor the size of the file does not matter. The
    in-process part is measured; interpreter start-up is the machine's."""
    filler = (json.dumps({"type": "assistant", "message": {"content": "x" * 1000}})
              + "\n").encode() * 1000
    with open(env.transcript, "wb") as f:
        while f.tell() < 50_000_000:
            f.write(filler)
    env.fire("stop", capsys)
    env.say(1)
    best = 9.0
    for _ in range(3):
        start = time.perf_counter()
        env.fire("stop", capsys)
        best = min(best, time.perf_counter() - start)
    assert best < 0.05


def test_recorded_payloads_end_to_end(env, capsys):
    """The installed command, a drain, the diary, and the next session."""
    env.say(3, text="fix the login page")
    payload = json.dumps({"session_id": "sess-1", "transcript_path": str(env.transcript),
                          "cwd": "/work/app"})
    proc = _subprocess(None, "-m", "ai_houkai.hooks.runner", "--event", "pre-compact",
                       input=payload)
    assert (proc.returncode, proc.stdout.strip()) == (0, "{}"), proc.stderr
    store = make_store(env.db, collection="docs")
    # The detached drain it spawned may already have started on the job.
    drain(store)
    store.client.close()
    out = env.fire("session-start", capsys)
    if out:
        assert "fix the login page 2" in out["hookSpecificOutput"]["additionalContext"]
