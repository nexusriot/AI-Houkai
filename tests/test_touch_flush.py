"""Deferred access bumps (``touch_flush_interval``): no disk sync per read.

Every vector-store write pays a durable sync (~50 ms on ext4, whatever its
size), and a recall's access bump was one such write: 67 ms for a recall whose
read took 2.4 ms. With ``touch_flush_interval`` the bumps are kept as absolute
values, shown to every reader, and written in one call per flush.
"""
from __future__ import annotations

import asyncio
import inspect
import time

import pytest

from ai_houkai.memory_system.async_store import AsyncMemoryStore
from ai_houkai.memory_system.store import MemoryStore
from ai_houkai.testing import FakeEmbedder


def _store(tmp_path, name="deferred", interval=3600.0):
    return MemoryStore(path=str(tmp_path / name), collection=name,
                       embedding_function=FakeEmbedder(), touch_flush_interval=interval)


def _count_updates(store, monkeypatch):
    calls = []
    real = store.collection.update

    def update(**kw):
        calls.append(kw)
        return real(**kw)
    monkeypatch.setattr(store.collection, "update", update)
    return calls


def _stored(store, mid):
    m = store.collection.get(ids=[mid], include=["metadatas"])["metadatas"][0]
    return m["last_accessed"], m["access_count"]


def test_default_is_immediate(tmp_path, monkeypatch):
    s = _store(tmp_path, interval=0)
    mid = s.remember("immediate access tracking").id
    calls = _count_updates(s, monkeypatch)
    s.recall("immediate access tracking", k=1)
    assert len(calls) == 1 and _stored(s, mid)[1] == 1 and s.pending_touches == 0


def test_deferred_recalls_write_nothing_until_flushed(tmp_path, monkeypatch):
    s = _store(tmp_path)
    ids = [s.remember(f"deferred fact {i}").id for i in range(5)]
    calls = _count_updates(s, monkeypatch)
    for _ in range(4):
        s.recall("deferred fact", k=5)
    assert calls == [] and s.pending_touches == 5
    assert all(_stored(s, i)[1] == 0 for i in ids)  # not on disk yet ...
    assert {s.get(i).access_count for i in ids} == {4}  # ... but every reader sees it
    assert {m.access_count for m in s.list_recent(10)} == {4}
    assert s.flush_touches() == 5 and len(calls) == 1  # one write for 20 bumps
    assert {_stored(s, i)[1] for i in ids} == {4} and s.pending_touches == 0
    assert s.flush_touches() == 0 and len(calls) == 1


def test_a_touch_after_the_interval_flushes(tmp_path, monkeypatch):
    s = _store(tmp_path, interval=0.05)
    mid = s.remember("interval flush").id
    calls = _count_updates(s, monkeypatch)
    s.flush_touches()  # restarts the interval: setting the store up outlasts 50 ms
    s.recall("interval flush", k=1)
    assert calls == []
    time.sleep(0.06)
    s.recall("interval flush", k=1)
    assert len(calls) == 1 and _stored(s, mid)[1] == 2 and s.pending_touches == 0


def test_flush_is_absolute_and_safe_after_other_writes(tmp_path):
    s = _store(tmp_path)
    mid = s.remember("original text").id
    gone = s.remember("to be forgotten").id
    s.recall("original text", k=2)
    s.recall("original text", k=2)
    s.edit(mid, text="edited text", importance=0.9)  # writes full metadata meanwhile
    s.forget(gone)
    s.flush_touches()  # a deleted id is skipped, the edit is kept
    m = s.get(mid)
    assert (m.text, m.importance, m.access_count) == ("edited text", 0.9, 2)
    assert s.get(gone) is None
    s.flush_touches()
    assert s.get(mid).access_count == 2  # idempotent


def test_failed_flush_keeps_the_bumps(tmp_path, monkeypatch):
    s = _store(tmp_path)
    mid = s.remember("keep me on failure").id
    s.recall("keep me on failure", k=1)

    def boom(**kw):
        raise RuntimeError("disk full")
    monkeypatch.setattr(s.collection, "update", boom)
    with pytest.raises(RuntimeError):
        s.flush_touches()
    assert s.pending_touches == 1 and s.get(mid).access_count == 1
    monkeypatch.undo()
    assert s.flush_touches() == 1 and _stored(s, mid)[1] == 1


def test_public_touch_bumps_only_what_it_is_given(tmp_path):
    s = _store(tmp_path, interval=0)
    a, b = s.remember("alpha memory"), s.remember("beta memory")
    hits = s.recall("alpha memory", k=2, touch=False)
    assert {m.access_count for m, _ in hits} == {0}
    s.touch([m for m, _ in hits if m.id == a.id])
    assert (s.get(a.id).access_count, s.get(b.id).access_count) == (1, 0)


def test_export_and_nuke_handle_pending_bumps(tmp_path):
    s = _store(tmp_path)
    mid = s.remember("exported with its bump").id
    s.recall("exported with its bump", k=1)
    s.export(str(tmp_path / "x.ahkai"))
    assert s.pending_touches == 0 and _stored(s, mid)[1] == 1
    s.recall("exported with its bump", k=1)
    s.nuke()
    assert s.pending_touches == 0


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "5"])
def test_interval_is_validated(tmp_path, bad):
    with pytest.raises(ValueError):
        _store(tmp_path, interval=bad)


def test_async_store_takes_the_sync_constructor_knobs():
    sync = set(inspect.signature(MemoryStore.__init__).parameters)
    assert sync - set(inspect.signature(AsyncMemoryStore.__init__).parameters) == set()


def test_async_close_flushes(tmp_path):

    async def run():
        a = AsyncMemoryStore(path=str(tmp_path / "as"), collection="asyncdeferred",
                             embedding_function=FakeEmbedder(), touch_flush_interval=3600)
        mid = (await a.remember("async deferred")).id
        await a.recall("async deferred", k=1)
        assert a.sync.pending_touches == 1
        sync = a.sync
        await a.aclose()
        return sync, mid
    loop = asyncio.new_event_loop()  # asyncio.run() would clear the loop other tests use
    try:
        sync, mid = loop.run_until_complete(run())
    finally:
        loop.close()
    reopened = MemoryStore(path=str(tmp_path / "as"), collection="asyncdeferred",
                           embedding_function=FakeEmbedder())
    assert reopened.get(mid).access_count == 1
