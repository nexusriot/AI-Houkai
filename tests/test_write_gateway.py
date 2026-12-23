"""Every change to the collection goes through the gateway, and waits for a backup."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ai_houkai.memory_system import gateway
from ai_houkai.sidecar import write_lock

REPO = Path(__file__).resolve().parents[1]


class Spy:
    """The collection, noting any write made from outside the gateway."""

    WRITES = ("add", "update", "upsert", "delete")

    def __init__(self, inner):
        self._inner, self.seen, self.outside = inner, set(), []

    def __getattr__(self, name):
        real = getattr(self._inner, name)
        if name not in self.WRITES:
            return real

        def write(*args, **kwargs):
            self.seen.add(name)
            if not gateway.in_gateway():
                self.outside.append(name)
            return real(*args, **kwargs)
        return write


def test_every_public_write_uses_the_gateway(fake_store, tmp_path):
    s = fake_store
    spy = s.collection = Spy(s.collection)
    a, b, c, d = s.remember_many(["alpha one", "beta two", "gamma three", "delta four"])
    s.remember("alpha one", idempotent=True)
    s.recall("alpha", k=2)
    s.edit(a.id, text="alpha uno")
    s.edit(a.id, importance=0.9)
    s.undo(s.journal.tail(1)[0])
    s.link(a.id, b.id)
    s.unlink(a.id, b.id)
    s.undo(s.journal.tail(1)[0])
    s.link(b.id, c.id, "refines")
    s.supersede(c.id, d.id)
    s.restore(c.id)
    s.merge(a.id, b.id)
    s.rename_tag("x", "y")
    s.trash(d.id)
    s.trash_restore(d.id)
    s.forget(d.id)
    s.undo(s.journal.tail(1)[0])
    s.remember("short lived", ttl_seconds=0.001)
    s.purge_expired(now=time.time() + 5)
    for text in ("# One\n\nfirst paragraph that is long enough to file as a chunk\n",
                 "# Zero\n\nanother paragraph put in front of the first, also long\n\n"
                 "# One\n\nfirst paragraph that is long enough to file as a chunk\n",
                 "# Two\n\nsomething else entirely, still long enough to be filed\n"):
        s.ingest(text, source="text:doc", on_stale="keep", card=True)
    s.forget_source("text:doc", dry_run=False)
    s.diary_write("tester", "an entry")
    s.checkpoint(["one more thing to remember"])
    s.fact_assert("Ann", "works_at", "Initech")
    s.fact_assert("Ann", "works_at", "Umbrella")
    s.fact_retract("Ann", "works_at")
    s.backfill_entities(apply=True)
    s.apply_autolinks(s.plan_autolinks())
    s.export(tmp_path / "out.ahkai", include_superseded=True)
    s.import_(tmp_path / "out.ahkai", on_conflict="overwrite")
    s.import_(tmp_path / "out.ahkai", on_conflict="rename")
    s.nuke()
    assert spy.outside == []
    assert spy.seen == set(Spy.WRITES)


def test_rebuild_uses_the_gateway(fake_store, monkeypatch):
    fake_store.remember("a fact")
    real, calls = type(fake_store.collection).add, []

    def add(self, *args, **kwargs):
        calls.append(gateway.in_gateway())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(fake_store.collection), "add", add)
    fake_store.rebuild_vectors()
    assert calls == [True]


def test_no_module_writes_to_the_collection_directly():
    package = REPO / "ai_houkai"
    found = [f"{p.relative_to(package)}:{n}" for p in package.rglob("*.py")
             if p.name != "gateway.py"
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
             for w in Spy.WRITES
             if f".collection.{w}(" in line]
    assert found == []


def _blocked_by_backup(store, action) -> bool:
    """Whether *action* waits while the lock is held exclusively."""
    done = threading.Event()
    held, release = threading.Event(), threading.Event()

    def backup():
        with write_lock(store._write_lock_path, shared=False):
            held.set()
            release.wait(10)

    def write():
        action()
        done.set()

    holder, writer = threading.Thread(target=backup), threading.Thread(target=write)
    holder.start()
    assert held.wait(10)
    writer.start()
    waited = not done.wait(0.3)
    release.set()
    holder.join(10)
    writer.join(10)
    assert done.is_set()
    return waited


def test_writes_wait_for_an_exclusive_holder(fake_store):
    mem = fake_store.remember("a fact")
    assert _blocked_by_backup(fake_store, lambda: fake_store.edit(mem.id, importance=0.1))


def test_access_counters_do_not_wait(fake_store):
    mem = fake_store.remember("a fact")
    assert not _blocked_by_backup(fake_store, lambda: fake_store.touch([mem]))


class TestWriteLock:
    def test_shared_holders_do_not_exclude_each_other(self, tmp_path):
        pytest.importorskip("fcntl")
        path, inside = tmp_path / "write.x.lock", threading.Barrier(2, timeout=5)

        def hold():
            with write_lock(path):
                inside.wait()

        threads = [threading.Thread(target=hold) for _ in range(2)]
        [t.start() for t in threads]
        [t.join(10) for t in threads]
        assert not inside.broken

    def test_exclusive_times_out_against_a_writer(self, tmp_path):
        path = tmp_path / "write.x.lock"
        got = []

        def attempt():
            with write_lock(path, shared=False, timeout=0.05) as ok:
                got.append(ok)

        with write_lock(path):
            thread = threading.Thread(target=attempt)
            thread.start()
            thread.join(10)
        attempt()
        assert got == [False, True]

    def test_it_is_reentrant_in_one_thread(self, tmp_path):
        path = tmp_path / "write.x.lock"
        with write_lock(path, shared=False), write_lock(path), write_lock(path) as ok:
            assert ok
        with write_lock(path, shared=False, timeout=0.05) as ok:
            assert ok

    def test_a_steady_stream_of_writers_does_not_starve_a_backup(self, tmp_path):
        path, stop = tmp_path / "write.x.lock", threading.Event()

        def write():
            while not stop.is_set():
                with write_lock(path):
                    time.sleep(0.005)

        writers = [threading.Thread(target=write) for _ in range(4)]
        [t.start() for t in writers]
        try:
            with write_lock(path, shared=False, timeout=5) as ok:
                assert ok
        finally:
            stop.set()
            [t.join(10) for t in writers]

    def test_it_excludes_other_processes(self, tmp_path):
        pytest.importorskip("fcntl")
        path = tmp_path / "write.x.lock"
        code = ("import sys; from pathlib import Path\n"
                "from ai_houkai.sidecar import write_lock\n"
                "with write_lock(Path(sys.argv[1]), shared=False, timeout=0.05) as ok:\n"
                "    print(ok)\n")
        with write_lock(path):
            out = subprocess.run([sys.executable, "-c", code, str(path)], cwd=REPO,
                                 capture_output=True, text=True, timeout=60)
        assert out.stdout.strip() == "False", out.stderr
