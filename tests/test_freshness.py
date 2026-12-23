"""A process that is already open sees what another one writes."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading

import pytest
from chromadb.errors import InternalError

from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system import freshness
from ai_houkai.testing import FakeEmbedder

OTHER = """
import sys
from ai_houkai.memory_system import MemoryStore
from ai_houkai.testing import FakeEmbedder
store = MemoryStore(path=sys.argv[1], collection=sys.argv[2], embedding_function=FakeEmbedder())
{body}
store.client.close()
"""


def _open(tmp_path, **kw) -> MemoryStore:
    return MemoryStore(path=str(tmp_path / "chroma"), collection="shared",
                       embedding_function=FakeEmbedder(), **kw)


@pytest.fixture()
def store(tmp_path):
    s = _open(tmp_path)
    s.remember_many([f"mine {i}" for i in range(5)])
    s.recall("mine 1")
    yield s
    s.client.close()


@pytest.fixture()
def elsewhere(tmp_path):
    def run(body: str, collection: str = "shared") -> None:
        subprocess.run([sys.executable, "-c", OTHER.format(body=body),
                        str(tmp_path / "chroma"), collection], check=True, timeout=60)
    return run


@pytest.fixture()
def loads(monkeypatch):
    """Counts how often the index is loaded again."""
    seen: list[int] = []
    real = freshness.FreshnessMixin._reopen_collection
    monkeypatch.setattr(freshness.FreshnessMixin, "_reopen_collection",
                        lambda self: (seen.append(1), real(self))[1])
    return seen


def _top(store: MemoryStore, text: str) -> str:
    return store.recall(text, k=1)[0][0].text


def test_a_recall_finds_what_another_process_wrote(store, elsewhere):
    elsewhere("store.remember('theirs entirely')")
    assert _top(store, "theirs entirely") == "theirs entirely"
    elsewhere("m = store.recall('mine 3', k=1)[0][0]; store.edit(m.id, text='mine rewritten')")
    assert _top(store, "mine rewritten") == "mine rewritten"
    elsewhere("m = store.recall('mine rewritten', k=1)[0][0]; store.trash(m.id)")
    assert _top(store, "mine rewritten") != "mine rewritten"


def test_nothing_is_lost_when_both_save_the_index(store, elsewhere):
    """Chroma saves its index every 1,000 changes and forgets the changes, so a
    process with an older index would save over the other's."""
    store.remember_many([f"first {i}" for i in range(1100)])
    elsewhere("store.remember_many([f'second {i}' for i in range(1100)])")
    store.remember_many([f"third {i}" for i in range(1100)])
    assert store.unindexed() == []
    elsewhere("assert store.unindexed() == [] and store.count() == 3305")
    assert _top(store, "second 700") == "second 700"


def test_a_rebuild_elsewhere_does_not_strand_an_open_store(store, elsewhere):
    elsewhere("store.rebuild_vectors()")
    assert _top(store, "mine 2") == "mine 2"
    assert store.remember("still writing").id in {m.id for m in store.list_recent(3)}


def test_a_read_only_store_stays_read_only(tmp_path, store, elsewhere):
    reader = _open(tmp_path, read_only=True)
    elsewhere("store.rebuild_vectors(); store.remember('theirs entirely')")
    assert _top(reader, "theirs entirely") == "theirs entirely"
    with pytest.raises(Exception, match="read-only"):
        reader.collection.delete(ids=["x"])


def test_the_index_is_loaded_again_only_for_new_vectors(store, elsewhere, loads):
    for i in range(3):
        store.remember(f"own write {i}")
        store.recall("own")
    assert loads == []
    elsewhere("a, b, *_ = store.list_recent(5); store.link(a.id, b.id); "
              "store.edit(a.id, importance=0.9); store.feedback([a.id], 'helpful')")
    store.recall("own")
    assert loads == [], "links, importance and feedback have no vector"
    elsewhere("store.remember('theirs')")
    for _ in range(3):
        store.recall("own")
    assert loads == [1]


def test_stores_of_one_process_share_the_index(tmp_path, store, loads):
    other = MemoryStore(path=str(tmp_path / "chroma"), collection="second",
                        embedding_function=FakeEmbedder())
    other.remember("in the other collection")
    store.recall("mine")
    assert loads == []


def test_a_journal_that_was_replaced_counts_as_news(store, loads):
    store.journal.path.unlink()
    store.recall("mine")
    assert loads == [1]
    store.remember("carries on")
    store.recall("mine")
    assert loads == [1]


def test_reads_on_other_threads_survive_a_reload(store):
    errors: list[BaseException] = []
    stop = threading.Event()

    def read():
        while not stop.is_set():
            try:
                store.recall("mine 1", touch=False)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return
    threads = [threading.Thread(target=read) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(25):
        store._index_watch.stale = True
        store.recall("mine 2", touch=False)
    stop.set()
    for t in threads:
        t.join()
    assert errors == []


def test_without_a_journal_nothing_is_watched(tmp_path):
    s = _open(tmp_path, journal_enabled=False)
    s.remember("x")
    assert s.recall("x") and s._index_watch is None


class _Full:
    """The collection on a full disk: reads answer, writes fail."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        if name in ("add", "update", "upsert", "delete"):
            def fail(*args, **kwargs):
                raise InternalError("database or disk is full")
            return fail
        return getattr(self.inner, name)


@pytest.fixture()
def starts(store, monkeypatch):
    """Counts engine loads; ``starts.full = True`` makes them fail as well."""
    class Starts(list):
        full = False
    seen = Starts()
    server, real = store.client._server, store.client._server.start

    def start():
        seen.append(1)
        if seen.full:
            raise InternalError("database or disk is full")
        real()
    monkeypatch.setattr(server, "start", start)
    return seen


def test_the_engine_is_loaded_again_after_a_write_it_failed(store, starts):
    """Chroma leaves the transaction open, and every later call hangs."""
    real = store.collection
    store.collection = _Full(real)
    with pytest.raises(InternalError, match="full"):
        store.remember("no room")
    assert starts == [1]
    starts.full = True
    with pytest.raises(InternalError):
        store.remember("no room")
    with pytest.raises(InternalError):
        store.count()                      # an error, where it used to hang
    starts.full = False
    store.collection = real
    assert store.count() == 5
    loaded = len(starts)
    store.remember("room again")
    assert _top(store, "room again") == "room again"
    assert len(starts) == loaded


@pytest.mark.parametrize("interval", [0, 0.001])
def test_a_recall_answers_though_its_use_cannot_be_recorded(tmp_path, interval):
    s = _open(tmp_path, touch_flush_interval=interval)
    s.remember("still readable")
    s.collection = _Full(s.collection)
    s._last_touch_flush = 0.0
    assert _top(s, "still readable") == "still readable"


FULL_DISK = """
import os, sys
from ai_houkai.memory_system import MemoryStore
from ai_houkai.testing import FakeEmbedder
root = sys.argv[1]
opened = lambda: MemoryStore(path=root + "/chroma", collection="shared",
                             embedding_function=FakeEmbedder())
store = opened()
ids = [m.id for m in store.remember_many([f"before {i}" for i in range(20)])]
store.export(root + "/kept.ahkai")
archive = open(root + "/kept.ahkai", "rb").read()
fill = open(root + "/fill", "wb", buffering=0)
try:
    while True:
        fill.write(b"0" * 4096)
except OSError:
    pass
failed = 0
for write in (lambda: store.remember("x" * 20000),
              lambda: store.remember_many([f"{i}" * 9000 for i in range(50)]),
              lambda: store.edit(ids[3], text="z" * 9000),
              lambda: store.trash(ids[4]),
              lambda: store.export(root + "/kept.ahkai")):
    try:
        write()
    except Exception:
        failed += 1
assert failed == 5, failed
assert open(root + "/kept.ahkai", "rb").read() == archive, "the good archive is still there"
fill.close()
os.unlink(root + "/fill")
assert store.recall("before 7", k=1)[0][0].text == "before 7"
new = store.remember("after")
assert store.recall("after", k=1)[0][0].id == new.id
store.client.close()
store = opened()
gone = {t.memory_id for t in store.trash_list()}
assert all(i in gone or store.get(i) for i in ids) and store.unindexed() == []
print("survived")
"""


def _own_mounts() -> bool:
    return bool(shutil.which("unshare")) and subprocess.run(
        ["unshare", "-rm", "true"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _own_mounts(), reason="needs unprivileged mount namespaces")
def test_a_full_disk_neither_hangs_nor_loses_anything(tmp_path):
    root = tmp_path / "small"
    root.mkdir()
    done = subprocess.run(
        ["unshare", "-rm", "sh", "-c",
         'mount -t tmpfs -o size=8m none "$1" && exec "$2" -c "$3" "$1"',
         "sh", str(root), sys.executable, FULL_DISK],
        capture_output=True, text=True, timeout=60)
    assert "survived" in done.stdout, done.stderr[-2000:]
