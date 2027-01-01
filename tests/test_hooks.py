"""``ai-houkai-hook``: what it queues, and that it never breaks a session."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ai_houkai import spool
from ai_houkai.hooks import runner
from ai_houkai.hooks.config import HooksConfig, load_hooks
from ai_houkai.hooks.harness import CURSOR_CONTEXT_CHARS, HARNESSES
from ai_houkai.installers import OpenCodeInstaller, opencode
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
    env.fire("pre-compact", capsys)
    assert env.jobs() == []
    assert not env.spawned, "a process of its own, to find nothing to do"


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


def test_session_start_offers_the_snapshot_of_its_project(env, capsys):
    spool.write_snapshot(env.db, "docs", "everything",
                         projects={"my-app": "about my app"}, other="common")

    def told(cwd):
        return env.fire("session-start", capsys, cwd=cwd)["hookSpecificOutput"]["additionalContext"]

    assert told("/work/My App") == "about my app"
    assert told("/work/other") == "common"
    assert told("") == "everything"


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


FIXTURES = ROOT / "tests" / "fixtures" / "hooks"


def host_payload(host, event):
    return json.loads((FIXTURES / host / f"{event}.json").read_text())


class TestCursor:
    """Hosts that announce the prompt instead of naming a transcript."""

    CHAT = host_payload("cursor", "stop")["conversation_id"]

    def fire(self, env, capsys, host_event, data=None, **extra):
        event = HARNESSES["cursor"].events[host_event]
        raw = data if data is not None else json.dumps(
            {**host_payload("cursor", host_event), **extra}).encode()
        env._mp.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw)))
        assert runner.main(["--event", event, "--harness", "cursor"]) == 0
        return json.loads(capsys.readouterr().out)

    def ask(self, env, capsys, n, text="request"):
        for i in range(n):
            assert self.fire(env, capsys, "beforeSubmitPrompt",
                             prompt=f"{text} {i}") == {"continue": True}

    def keys(self, env):
        return [j.payload["idempotency_key"] for j in env.jobs()]

    def test_every_fixture_has_a_handler(self):
        for host in ("cursor", "opencode"):
            names = {p.stem for p in (FIXTURES / host).glob("*.json")}
            assert names and names <= set(HARNESSES[host].events)
            assert set(HARNESSES[host].events.values()) <= set(runner.EVENTS)

    def test_fifteen_prompts_make_one_checkpoint(self, env, capsys):
        self.ask(env, capsys, 14)
        assert self.fire(env, capsys, "stop") == {}
        assert env.jobs() == []
        self.ask(env, capsys, 1, text="the last")
        for _ in range(3):
            assert self.fire(env, capsys, "stop") == {}
        assert self.keys(env) == [f"{self.CHAT}:15"]
        job = env.jobs()[0].payload
        assert (job["agent"], job["project"]) == ("cursor", "app")
        assert job["entry"].endswith("- the last 0")

    def test_a_short_session_is_saved_when_it_ends(self, env, capsys):
        self.ask(env, capsys, 3)
        self.fire(env, capsys, "sessionEnd")
        self.fire(env, capsys, "sessionEnd")
        assert self.keys(env) == [f"{self.CHAT}:3"]
        assert env.spawned

    def test_a_reopened_chat_goes_on_counting(self, env, capsys):
        """Counting from zero would repeat an idempotency key, and the second
        checkpoint would be dropped as a copy of the first."""
        self.ask(env, capsys, 3)
        self.fire(env, capsys, "sessionEnd")
        self.ask(env, capsys, 3, text="later")
        self.fire(env, capsys, "sessionEnd")
        assert self.keys(env) == [f"{self.CHAT}:3", f"{self.CHAT}:6"]
        assert "request" not in env.jobs()[1].payload["entry"].split("\n", 2)[2]

    def test_ending_forgets_the_prompts_and_old_sessions(self, env, capsys):
        self.ask(env, capsys, 1, text="private words")
        states = env.home / ".ai_houkai" / "hook_state"
        old = states / "old.cursor.json"
        old.write_text("{}")
        os.utime(old, (1, 1))
        self.fire(env, capsys, "sessionEnd")
        left = list(states.iterdir())
        assert len(left) == 1 and "private" not in left[0].read_text()

    def test_compaction_saves(self, env, capsys):
        self.ask(env, capsys, 2)
        assert self.fire(env, capsys, "preCompact") == {}
        assert self.keys(env) == [f"{self.CHAT}:2"]

    def test_secrets_are_redacted_before_they_are_written(self, env, capsys):
        key = "sk-" + "abcdefghij1234567890"
        self.fire(env, capsys, "beforeSubmitPrompt", prompt=f"use {key} for this")
        written = "".join(p.read_text() for p in (env.home / ".ai_houkai").rglob("*.json"))
        assert "REDACTED" in written and key not in written

    def test_session_start_offers_the_snapshot(self, env, capsys):
        assert self.fire(env, capsys, "sessionStart") == {}
        spool.write_snapshot(env.db, "docs", "likes tabs")
        assert self.fire(env, capsys, "sessionStart") == {"additional_context": "likes tabs"}
        spool.write_snapshot(env.db, "docs", "x" * 20_000)
        out = self.fire(env, capsys, "sessionStart")["additional_context"]
        assert len(out) == CURSOR_CONTEXT_CHARS
        env._mp.setattr(time, "time", lambda now=time.time(): now + 30 * 86400)
        assert self.fire(env, capsys, "sessionStart") == {}

    @pytest.mark.parametrize("data", [
        b"", b"{bad", b"[]", b'{"prompt": 7}', b'"' + b"x" * (runner.STDIN_BYTES + 9) + b'"',
    ], ids=["empty", "malformed", "list", "no session", "oversized"])
    def test_a_prompt_is_never_held_up(self, env, capsys, data):
        assert self.fire(env, capsys, "beforeSubmitPrompt", data=data) == {"continue": True}
        assert env.jobs() == []

    def test_nor_by_a_failure_inside(self, env, capsys, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("disk full")
        monkeypatch.setattr(runner, "save_cursor", boom)
        assert self.fire(env, capsys, "beforeSubmitPrompt") == {"continue": True}
        log = (env.home / ".ai_houkai" / "hooks.log").read_text()
        assert log.count("Traceback") == 1 and "disk full" in log

    def test_nor_when_hooks_are_off(self, env, capsys):
        env.config("enabled = false\n")
        assert self.fire(env, capsys, "beforeSubmitPrompt") == {"continue": True}
        assert not (env.home / ".ai_houkai").exists()

    def test_ingest_transcript_is_refused_once(self, env, capsys):
        env.config("ingest_transcript = true\nsave_interval = 1\n")
        for _ in range(2):
            self.ask(env, capsys, 1)
            self.fire(env, capsys, "stop")
        assert {j.kind for j in env.jobs()} == {"checkpoint"}
        log = (env.home / ".ai_houkai" / "hooks.log").read_text()
        assert log.count("ingest_transcript is not supported for cursor") == 1


def test_the_command_line_names_the_store(env, capsys, tmp_path):
    env.say(3)
    env._mp.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(
        {"session_id": "s", "transcript_path": str(env.transcript)}).encode())))
    other = tmp_path / "other"
    assert runner.main(["--event", "session-end", "--store", str(other),
                        "--collection", "elsewhere"]) == 0
    assert env.jobs() == []
    assert len(spool.pending(other, "elsewhere")) == 1
    assert env.spawned == [(str(other), "elsewhere")]


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
class TestOpenCodePlugin:
    """The module the installer writes, driven by a stand-in for OpenCode."""

    HOST = """
import plugin from "./ai-houkai.js";
const listeners = {}, events = [], wait = (ms) => new Promise((r) => setTimeout(r, ms));
let wake;
const push = (e) => { events.push(e); wake?.(); };
const ctx = {
  location: { directory: "/work/app" },
  session: {
    hook: async (name, fn) => { listeners[name] = fn; },
    get: async ({ sessionID }) => (sessionID === "child" ? { parentID: "s1" } : {}),
  },
  event: { subscribe: async function* () {
    for (;;) { while (events.length) yield events.shift(); await new Promise((r) => { wake = r; }); }
  } },
};
const close = await plugin.setup(ctx);
const done = (type, id) => push({ type, data: { sessionID: id } });
"""

    @pytest.fixture
    def host(self, tmp_path):
        calls = tmp_path / "calls.jsonl"
        command = tmp_path / 'my "hook" \\ dir'
        command.mkdir()
        command /= "ai-houkai-hook"
        command.write_text(
            f"#!{sys.executable}\nimport json, sys\n"
            "event = sys.argv[sys.argv.index('--event') + 1]\n"
            f"with open({str(calls)!r}, 'a') as f:\n"
            "    f.write(json.dumps([event, json.load(sys.stdin), sys.argv[1:]]) + '\\n')\n"
            "print(json.dumps({'context': 'REMEMBERED'} if event == 'session-start' else {}))\n")
        command.chmod(0o755)

        def run(script, command=command):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(opencode, "resolve_hook_command", lambda: str(command))
                OpenCodeInstaller(memory_path='/data/a"b\\c', collection="docs",
                                  hooks_path=str(tmp_path / "ai-houkai.js")).install_hooks()
            (tmp_path / "package.json").write_text('{"type": "module"}')
            (tmp_path / "host.js").write_text(self.HOST + script + "\nprocess.exit(0);\n")
            proc = subprocess.run([NODE, "host.js"], cwd=tmp_path, capture_output=True,
                                  text=True, timeout=60)
            assert proc.returncode == 0, proc.stderr
            made = [json.loads(line) for line in calls.read_text().splitlines()] \
                if calls.exists() else []
            return made, proc.stdout
        return run

    def test_prompts_turns_and_the_end(self, host):
        prompt = json.dumps(host_payload("opencode", "prompt"))
        sid = host_payload("opencode", "prompt")["sessionID"]
        calls, _ = host(f"""
await listeners.prompt({prompt});
done("session.execution.succeeded", "{sid}");
done("session.execution.succeeded", "someone-elses");
await wait(50);
await close();
""")
        assert [c[0] for c in calls] == ["prompt", "stop", "session-end"]
        assert {c[1]["session_id"] for c in calls} == {sid}
        assert calls[0][1] == {"session_id": sid, "cwd": "/work/app",
                               "prompt": '"remember that we use tabs"'}
        assert calls[0][2][-4:] == ["--collection", "docs", "--store", '/data/a"b\\c']

    def test_context_is_fetched_once_and_added_every_turn(self, host):
        calls, out = host("""
for (let i = 0; i < 2; i++) {
  const e = { sessionID: "s1", system: [] };
  await listeners.context(e);
  console.log(JSON.stringify(e.system));
}
""")
        assert [c[0] for c in calls] == ["session-start"]
        assert out.splitlines() == ['[{"type":"text","text":"REMEMBERED"}]'] * 2

    def test_a_subagent_is_left_alone(self, host):
        calls, out = host("""
await listeners.prompt({ sessionID: "child", prompt: { text: "do it" } });
const e = { sessionID: "child", system: [] };
await listeners.context(e);
console.log(e.system.length);
await close();
""")
        assert (calls, out.strip()) == ([], "0")

    def test_nothing_is_thrown_without_the_command(self, host):
        calls, out = host("""
await listeners.prompt({});
await listeners.prompt({ sessionID: "s1", prompt: { text: "hello" } });
await listeners.context({ sessionID: "s1" });
await listeners.compaction({ sessionID: "s1", system: [] });
await close();
console.log(await plugin.setup({}) === undefined, "fine");
""", command="/nowhere/ai-houkai-hook")
        assert calls == [] and out.strip().endswith("fine")

    def test_version_one_hooks(self, host):
        calls, out = host("""
const h = await plugin.server({ directory: "/work/app", client: { session: { get: async () => ({ data: {} }) } } });
await h["chat.message"]({ sessionID: "s1" }, { parts: [
  { type: "text", text: "hello" }, { type: "text", text: "noise", synthetic: true }] });
await h.event({ event: { type: "session.idle", properties: { sessionID: "s1" } } });
const output = { system: [] };
await h["experimental.chat.system.transform"]({ sessionID: "s1" }, output);
await h["experimental.session.compacting"]({ sessionID: "s1" }, { context: [] });
await h.event({ event: { type: "session.deleted", properties: { info: { id: "s1" } } } });
console.log(output.system);
""")
        assert [c[0] for c in calls] == ["prompt", "stop", "session-start", "pre-compact",
                                         "session-end"]
        assert calls[0][1]["prompt"] == "hello" and "REMEMBERED" in out
