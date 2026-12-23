"""The hook queue: who files a job, how often, and what a crash leaves."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_houkai import spool
from ai_houkai.cli.main import app
from ai_houkai.maintenance.scheduler import MaintenanceScheduler
from ai_houkai.memory_system import spool_drain
from ai_houkai.memory_system.spool_drain import SpoolService, drain
from ai_houkai.testing import FakeEmbedder, make_store

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not spool.AUTO_DRAIN, reason="needs flock")


def checkpoint(store, n=1, entry="did things", agent="claude-code"):
    return spool.enqueue(store.path, store.collection_name, "checkpoint", {
        "agent": agent, "session_id": "s", "project": "p", "entry": f"{entry} {n}",
        "topic": None, "idempotency_key": f"s:{n}"}, dedupe_key=f"checkpoint:s:{n}")


def transcript(store, path):
    return spool.enqueue(store.path, store.collection_name, "transcript",
                         {"path": str(path), "format_hint": "claude-code",
                          "session_id": "abc", "project": "p"}, dedupe_key="transcript:abc")


def write_transcript(path, exchanges):
    rows = []
    for i in range(exchanges):
        for kind, text in (("user", f"question number {i} about the deployment pipeline"),
                           ("assistant", f"answer number {i}: the pipeline has stage {i}")):
            rows.append(json.dumps({
                "type": kind, "sessionId": "abc", "uuid": f"{kind}{i}", "cwd": "/w/p",
                "timestamp": "2026-12-01T10:00:00Z",
                "message": {"role": kind, "content": text}}))
    path.write_text("\n".join(rows) + "\n")
    return path


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


def python(code, *args, **popen):
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)],
                            env={**os.environ, "PYTHONPATH": str(ROOT)},
                            stdout=subprocess.PIPE, text=True, **popen)


def test_a_waiting_job_is_not_queued_twice(store):
    assert checkpoint(store) is not None
    assert checkpoint(store) is None
    assert checkpoint(store, 2) is not None
    assert [j.payload["idempotency_key"] for j in
            spool.pending(store.path, store.collection_name)] == ["s:1", "s:2"]


def test_unknown_kinds_are_refused(store):
    with pytest.raises(ValueError, match="kind"):
        spool.enqueue(store.path, "docs", "nope", {})


def test_drain_files_reported_diary_entries_by_the_hook(store):
    checkpoint(store)
    res = drain(store)
    assert (res.processed, res.remaining, res.errors) == (1, 0, [])
    [mem] = store.diary_read("claude-code")
    assert (mem.trust, mem.importance, mem.type) == ("reported", 0.4, "episodic")
    assert store.history(mem.id)[0].actor == "hook"
    assert "did things 1" in spool.read_snapshot(store.path, "docs", max_age=60)
    checkpoint(store)   # the same event fired again after it was filed
    drain(store)
    assert store.count() == 1


def test_a_job_that_keeps_failing_is_set_aside(store, tmp_path):
    transcript(store, tmp_path / "missing.jsonl")
    checkpoint(store)
    assert drain(store).processed == 1       # the bad job does not block the good one
    drain(store)
    assert drain(store).failed == 1
    [job] = spool.failed(store.path, "docs")
    assert job.attempts == 3 and "FileNotFoundError" in job.error
    assert spool.retry_failed(store.path, "docs") == 1
    assert spool.pending(store.path, "docs")[0].attempts == 0


def test_failed_jobs_expire(store):
    checkpoint(store)
    [job] = spool.pending(store.path, "docs")
    job.attempts = 2
    assert spool.record_failure(job, "x")
    assert spool.prune_failed(store.path, "docs") == 0
    assert spool.prune_failed(store.path, "docs", now=time.time() + 31 * 86400) == 1


def test_an_unreadable_job_is_quarantined(store):
    path = checkpoint(store)
    path.write_text("{broken")
    assert drain(store).processed == 0
    assert spool.status(store.path, "docs")["pending"] == 0


def test_a_read_only_store_never_drains(store):
    checkpoint(store)
    store.enter_read_only()
    assert drain(store).skipped
    assert spool.status(store.path, "docs")["pending"] == 1


_LOCK = """
import sys, time
from ai_houkai.sidecar import exclusive_lock
from pathlib import Path
with exclusive_lock(Path(sys.argv[1]) / "drain.lock"):
    print("held", flush=True)
    sys.stdin.readline()
"""


def test_only_one_process_drains_at_a_time(store):
    checkpoint(store)
    base = spool.spool_dir(store.path, "docs")
    other = python(_LOCK, base, stdin=subprocess.PIPE)
    try:
        assert other.stdout.readline().strip() == "held"
        assert drain(store).skipped
        assert store.count() == 0
    finally:
        other.communicate("\n", timeout=30)
    checkpoint(store, 2)
    assert drain(store).processed == 2
    assert store.count() == 2


def test_two_racing_drains_run_each_job_once(store):
    for n in range(12):
        checkpoint(store, n)
    results = []
    threads = [threading.Thread(target=lambda: results.append(drain(store)))
               for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(r.processed for r in results) == 12
    assert store.count() == 12


_KILLED = """
import os, sys
from ai_houkai.testing import make_store
from ai_houkai.memory_system.spool_drain import drain
store = make_store(sys.argv[1], collection="docs")
real = store.collection.add
def add(*a, **k):
    real(*a, **k)
    os._exit(9)
store.collection.add = add
drain(store, max_chunks=32)
"""


def test_a_killed_drain_is_finished_by_the_next(tmp_path):
    db = tmp_path / "db" / "chroma"
    source = write_transcript(tmp_path / "t.jsonl", 90)
    whole = make_store(tmp_path / "ref" / "chroma", collection="docs")
    transcript(whole, source)
    drain(whole)
    expected = sorted(m.text for m in whole.list_recent(1000))
    whole.client.close()

    first = make_store(db, collection="docs")
    transcript(first, source)
    first.client.close()
    child = python(_KILLED, db)
    child.communicate(timeout=60)
    assert child.returncode == 9
    store = make_store(db, collection="docs")
    try:
        assert 0 < store.count() < len(expected)
        assert spool.status(store.path, "docs")["pending"] == 1
        assert drain(store).remaining == 0
        assert sorted(m.text for m in store.list_recent(1000)) == expected
    finally:
        store.client.close()


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.texts = 0

    def __call__(self, input):
        self.texts += len(input)
        return super().__call__(input)


def test_a_background_pass_embeds_at_most_one_batch(tmp_path):
    store = make_store(tmp_path / "db" / "chroma", collection="docs")
    counter = CountingEmbedder()
    store.collection._embedding_function = counter
    transcript(store, write_transcript(tmp_path / "t.jsonl", 500))
    store.recall("anything")
    before = counter.texts
    store.recall("anything else")
    assert counter.texts - before <= 1                  # a read files nothing
    service = SpoolService(store, threading.RLock())
    for _ in range(3):
        rows = store.count()
        res = service.run_once()
        assert res.chunks_ingested == store.count() - rows <= spool_drain.PASS_CHUNKS
        assert res.remaining == 1
    store.client.close()


_SERVER = """
import sys, threading
from ai_houkai.testing import make_store
from ai_houkai.memory_system.spool_drain import SpoolService
store = make_store(sys.argv[1], collection="docs")
service = SpoolService(store, threading.RLock(), interval=0.2).start()
print("up", flush=True)
sys.stdin.readline()
service.close()
store.client.close()
"""


def test_a_running_server_drains_and_the_cli_leaves_it_to(tmp_path, monkeypatch):
    db = tmp_path / "db" / "chroma"
    store = make_store(db, collection="docs")
    server = python(_SERVER, db, stdin=subprocess.PIPE)
    args = ["--store", str(db), "--collection", "docs", "spool"]
    try:
        assert server.stdout.readline().strip() == "up"
        assert spool.server_present(db, "docs")
        opened = []
        with monkeypatch.context() as patch:
            patch.setattr("ai_houkai.memory_system.store.MemoryStore.__init__",
                          lambda *a, **k: opened.append(1))
            spool.enqueue(db, "docs", "transcript", {"path": "/nonexistent"})
            out = CliRunner().invoke(app, [*args, "drain"]).output
        # The server may have dealt with the job before the command looked.
        assert "running server" in out or "Nothing to drain" in out
        assert not opened
        checkpoint(store)
        stop_at = time.monotonic() + 20
        while spool.has_pending(db, "docs") and time.monotonic() < stop_at:
            time.sleep(0.05)
        assert not spool.has_pending(db, "docs")
    finally:
        server.communicate("\n", timeout=30)
    assert not spool.server_present(db, "docs")
    store.client.close()


def test_shutdown_files_checkpoints_but_not_transcripts(store, tmp_path):
    service = SpoolService(store, threading.RLock(), interval=60).start()
    deadline = time.monotonic() + 5
    while service._thread.is_alive() and time.monotonic() < deadline \
            and spool.has_pending(store.path, "docs"):
        time.sleep(0.01)
    time.sleep(0.1)                     # past its first look, now waiting
    checkpoint(store)
    transcript(store, write_transcript(tmp_path / "t.jsonl", 3))
    service.close()
    assert len(store.diary_read("claude-code")) == 1
    assert [j.kind for j in spool.pending(store.path, "docs")] == ["transcript"]
    assert not spool.server_present(store.path, "docs")


def test_cli_drain_waits_for_presence_then_gives_up(store):
    checkpoint(store)
    args = ["--store", str(store.path), "--collection", "docs", "spool"]
    run = CliRunner()
    with spool.hold_presence(store.path, "docs"):
        out = run.invoke(app, [*args, "drain", "--wait", "0.3"])
        assert out.exit_code == 0 and "running server" in out.output
        assert store.count() == 0
        status = json.loads(run.invoke(app, [*args, "status", "--format", "json"]).output)
        assert status["server_present"] and status["pending"] == 1
    out = run.invoke(app, [*args, "drain", "--wait", "0.3"])
    assert "Filed 1 job(s)" in out.output, out.output


def test_the_maintenance_tick_drains(store, tmp_path):
    checkpoint(store)
    result = MaintenanceScheduler(store, state_path=tmp_path / "state.json").tick()
    assert (result.spool_processed, result.spool_remaining) == (1, 0)
    assert "spool filed 1" in result.summary()
