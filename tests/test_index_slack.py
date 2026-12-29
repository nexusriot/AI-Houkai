"""The unused room of the vector index files holds nothing.

Chroma writes it as it was allocated, with whatever the process had in memory:
here, texts the test keeps around on purpose.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from ai_houkai import spool
from ai_houkai.memory_system import freshness
from ai_houkai.memory_system.index_slack import index_saves, scrub_index_slack
from ai_houkai.testing import make_store

ROOT = Path(__file__).parent.parent


def slack(db: Path) -> bytes:
    """Every byte of the index files that belongs to no vector."""
    parts = []
    for header in db.rglob("header.bin"):
        _, _, room, used, each = struct.unpack_from("<IQQQQ", header.read_bytes())
        for name, width in (("data_level0.bin", each), ("length.bin", 4)):
            data = header.with_name(name).read_bytes()
            assert len(data) in (room * width, used * width), "the layout is known"
            parts.append(data[used * width:])
    assert parts, "there is an index"
    return b"".join(parts)


def used(db: Path) -> int:
    return sum(struct.unpack_from("<IQQQQ", h.read_bytes())[3] for h in db.rglob("header.bin"))


@pytest.fixture
def db(tmp_path):
    return tmp_path / "db" / "chroma"


def fill(store, start, count):
    store.remember_many([{"text": f"entry number {n}"} for n in range(start, start + count)])


def test_nothing_is_left_after_the_first_write_and_after_every_save(db):
    store = make_store(db)
    store.remember("the first")
    assert not slack(db).strip(b"\0")
    seen = set()
    for start in range(0, 2400, 300):
        fill(store, start, 300)
        seen.add(used(db))
        assert not slack(db).strip(b"\0")
    store.client.close()
    assert len(seen) >= 3, "the index was saved, and saved again"


def test_without_the_clearing_there_is_something(tmp_path, monkeypatch):
    """Otherwise the test above proves nothing."""
    monkeypatch.setattr(freshness, "scrub_index_slack", lambda directory: 0)
    found = []
    for n in range(10):
        db = tmp_path / f"db{n}" / "chroma"
        store = make_store(db)
        fill(store, 0, 50)
        store.client.close()
        found.append(bool(slack(db).strip(b"\0")))
    assert any(found)


def test_every_vector_survives(db):
    """Saved, cleared, loaded by another process, added to and saved again."""
    code = ("import sys; from ai_houkai.testing import make_store\n"
            "s = make_store(sys.argv[1]); a = int(sys.argv[2])\n"
            "s.remember_many([{'text': f'entry number {n}'} for n in range(a, a + 1100)])\n"
            "s.client.close()")
    for start in (0, 1100):
        subprocess.run([sys.executable, "-c", code, str(db), str(start)], check=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)
    store = make_store(db)
    fill(store, 2200, 1100)
    assert used(db) > 2200 and not slack(db).strip(b"\0")
    wrong = [n for n in range(0, 3300, 47)
             if store.recall(f"entry number {n}", k=1)[0][0].text != f"entry number {n}"]
    store.client.close()
    assert wrong == []


def test_a_read_only_process_leaves_nothing_either(db):
    """It writes the files anew when it opens a store that is still small."""
    store = make_store(db)
    fill(store, 0, 20)
    store.client.close()
    before = index_saves(db)
    store = make_store(db, read_only=True)
    assert store.recall("entry number 3", k=1)[0][0].text == "entry number 3"
    store.client.close()
    assert index_saves(db) != before, "it did write them"
    assert not slack(db).strip(b"\0")


@pytest.mark.skipif(not spool.AUTO_DRAIN, reason="needs flock")
def test_only_a_save_is_looked_into_and_only_under_the_lock(db, monkeypatch):
    calls = []

    def note(directory):
        calls.append(directory)
        lock = next(db.parent.glob("index.*.lock"))
        probe = subprocess.run(
            [sys.executable, "-c", "import fcntl, sys\n"
             "fcntl.flock(open(sys.argv[1]), fcntl.LOCK_EX | fcntl.LOCK_NB)", str(lock)],
            capture_output=True)
        assert probe.returncode != 0
        return scrub_index_slack(directory)

    monkeypatch.setattr(freshness, "scrub_index_slack", note)
    store = make_store(db)
    store.remember("the first")
    before, saves = len(calls), index_saves(db)
    assert before >= 1
    for n in range(10):
        store.remember(f"another {n}")
        store.recall("another")
    assert len(calls) == before and index_saves(db) == saves
    store.client.close()
