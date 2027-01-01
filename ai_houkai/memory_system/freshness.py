"""Seeing what other processes wrote.

Chroma loads its vector index once per process. Rows another process adds later
are listed and counted, being in the database, but no recall finds them; and
once this process saves its own copy of the index they may be left out of it
for good. An MCP server, the CLI and the client hooks share a store all the
time, so before the index is used this looks whether someone else has written
to the journal since, and has Chroma load the index again if so.

Looking costs one ``stat``; loading takes some 10 ms, more for a big store.

The files of the index are not made to be shared either: a process that loaded
them while another was saving failed, crashed, or saved an index without the
other's rows. So whoever uses the index, a search included, as that can save it
too, holds a lock for just that call, and learns from a counter in the lock's
file, and from the files' own times, whether another process has been there
since. Nothing is embedded under the lock.

What Chroma saves holds pieces of the process's memory in its unused room, so
that is cleared under the same lock (:mod:`.index_slack`).

The engine is also loaded again after a write it failed. Chroma does not end
the transaction of a write that ran out of disk space, and every later call
would wait for it for ever, long after there is room again.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator

from chromadb.errors import InternalError

from ai_houkai.sidecar import exclusive_lock, store_key, store_parent

from .index_slack import Saves, index_saves, scrub_index_slack
from .journal import Journal
from .models import _ScopedCollection

log = logging.getLogger(__name__)

# Entries of these never come with a new or changed vector.
_NO_VECTOR = frozenset({"link", "unlink", "supersede", "feedback", "export", "backup"})

State = tuple[int, int]  # inode and size of the journal
IndexState = tuple[int, frozenset[tuple[str, int]]]  # changes made, times of the files


def without_deleted(res: Any) -> Any:
    """A query result without the rows another process deleted while it ran:
    the vector index still names them, but their metadata is gone."""
    for q, metadatas in enumerate(res.get("metadatas") or ()):
        if None in metadatas:
            kept = [i for i, meta in enumerate(metadatas) if meta is not None]
            for name in ("ids", "documents", "metadatas", "distances", "embeddings"):
                if res.get(name) is not None:
                    res[name][q] = [res[name][q][i] for i in kept]
    return res


class IndexWatch:
    """How much of a store's journal the index loaded in this process covers.

    One for all stores this process has at a path, as they share one index.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.stale = False
        self.epoch = 0
        self._seen = self._state()

    def _state(self) -> State | None:
        try:
            stat = os.stat(self.path)
        except OSError:
            return None
        return stat.st_ino, stat.st_size

    def appended(self, before: State, after: State) -> None:
        """This process added to the journal, which was *before* until then."""
        with self.lock:
            seen = self._seen
            if seen is not None and seen[0] == after[0] and seen[1] >= after[1]:
                return  # another thread looked in between
            self._catch_up(before if before[1] else None)
            self._seen = after

    def moved_on(self) -> bool:
        """Whether the index has to be loaded again."""
        now = self._state()
        if now != self._seen:
            with self.lock:
                self._catch_up(now)
        return self.stale

    def _catch_up(self, now: State | None) -> None:
        seen, self._seen = self._seen, now
        if now == seen or self.stale:
            return
        if seen is None:
            seen = (now[0], 0)  # type: ignore[index]
        # After a rotation what came before it is no longer in this file.
        self.stale = now is None or now[0] != seen[0] or now[1] < seen[1] or any(
            map(_changes_vectors, Journal._lines(self.path, seen[1])))


def _changes_vectors(line: bytes) -> bool:
    try:
        entry = json.loads(line)
        op = entry["op"]
        if op == "edit":
            return bool(entry["before"]["text"] != entry["after"]["text"])
        return op not in _NO_VECTOR
    except (ValueError, KeyError, TypeError):
        return True


_watches: dict[tuple[str, str], IndexWatch] = {}
_watches_guard = threading.Lock()

# What the index of a store looked like when this process last used it.
_index_states: dict[str, "IndexState"] = {}

# The saves of an index whose unused room is known to be clear.
_cleared: dict[str, Saves] = {}

_holding = threading.local()  # .index: this thread holds the lock of an index

# Store directories whose engine failed a write and must not be used as it is.
_broken: set[str] = set()
_mending = threading.Lock()


def watch(store_path: str | Path, journal_path: Path) -> IndexWatch:
    key = os.path.realpath(store_path), os.path.realpath(journal_path)
    with _watches_guard:
        if key not in _watches:
            _watches[key] = IndexWatch(journal_path)
        return _watches[key]


def _same(stored: Any, written: Any) -> bool:
    """Chroma may give a float back with another last digit."""
    if isinstance(stored, float) and isinstance(written, (int, float)):
        return math.isclose(stored, written, rel_tol=1e-12)
    return bool(stored == written)


def _read_count(path: Path) -> int:
    try:
        return int(path.read_bytes() or 0)
    except (OSError, ValueError):
        return 0


def _write_count(path: Path, count: int) -> None:
    try:
        path.write_bytes(b"%d" % count)
    except OSError as exc:
        log.warning("could not note a change of the vector index: %s", exc)


class FreshnessMixin:
    """Keeps the vector index current, mixed into :class:`MemoryStore`."""

    _index_watch: IndexWatch | None = None
    _index_epoch = 0
    _warmed: Any = None     # the engine this store has used under the lock

    path: str
    client: Any
    read_only: bool

    @property
    def _whole(self) -> Any:
        """The Chroma collection, on an engine that works, whatever the scope:
        for the store's own bookkeeping, which is about every row."""
        if _broken:
            self._mend_engine()
        if self._warmed is not self._engine():
            self._warm_engine()
        return self._collection

    @property
    def collection(self) -> Any:
        """The Chroma collection, narrowed to the scope in force."""
        whole = self._whole
        return _ScopedCollection(whole, self._scope) if self._scope else whole

    @collection.setter
    def collection(self, value: Any) -> None:
        self._collection = value

    def _engine(self) -> Any:
        return getattr(getattr(self.client, "_server", None), "bindings", None)

    def _warm_engine(self) -> None:
        """The first call of any kind to a new engine brings the index up to
        date, and may save it. So it is made here, where the index is locked."""
        if getattr(_holding, "index", False):
            return  # what follows is that call
        self._warmed = self._engine()
        with self._index_in_use():
            try:
                self._collection.count()
            except Exception as exc:  # noqa: BLE001 — whoever asked will hear of it
                log.debug("the engine did not start well: %s", exc)

    @contextmanager
    def _index_in_use(self, *, changes: bool = False) -> Iterator[None]:
        """Around each single call that uses the vector index; *changes* for
        one that adds, replaces or removes vectors."""
        path = store_parent(self.path) / f"index.{store_key(self.path, '')}.lock"
        with exclusive_lock(path) if self._may_lock(path) else nullcontext():
            key = os.path.realpath(self.path)
            known, now = _index_states.get(key), self._index_state(path)
            if known is not None and known != now:
                self._load_index_again()
            _holding.index = True
            try:
                yield
            finally:
                _holding.index = False
                if changes:
                    _write_count(path, now[0] + 1)
                saves = index_saves(self.path)
                if saves != _cleared.get(key):
                    scrub_index_slack(Path(self.path))
                    _cleared[key] = saves
                _index_states[key] = self._index_state(path)

    def _may_lock(self, path: Path) -> bool:
        """A store on a disk nobody can write to is read without a lock."""
        return not self.read_only or os.access(
            path if path.exists() else path.parent, os.W_OK)

    def _index_state(self, path: Path) -> IndexState:
        times = set()
        try:
            for entry in os.scandir(self.path):
                if entry.is_dir():
                    times.add((entry.name, os.stat(
                        os.path.join(entry.path, "index_metadata.pickle")).st_mtime_ns))
        except OSError:
            pass  # nothing saved yet
        return _read_count(path), frozenset(times)

    @contextmanager
    def _stored(self, ids: Sequence[str], rows: Mapping[str, Any] | None = None) -> Iterator[None]:
        """Around one write of *rows* (documents and metadatas), or, without
        them, the deletion of *ids*.

        Chroma stores the rows and then brings its index up to date. That second
        step fails now and then when another process saves the index at the same
        moment. The write has happened by then: to report an error would leave
        rows the journal knows nothing of. The index catches up by itself."""
        try:
            yield
        except InternalError as exc:
            _broken.add(os.path.realpath(self.path))
            try:
                there = self._took_hold(ids, rows)  # on an engine loaded again
            except InternalError:
                raise exc from None  # still no room; the next use tries again
            if not there:
                raise
            log.warning("the write is stored, the vector index follows later: %s", exc)

    def _took_hold(self, ids: Sequence[str], rows: Mapping[str, Any] | None) -> bool:
        found = self.collection.get(ids=list(ids), include=["documents", "metadatas"])
        if rows is None:
            return not found["ids"]
        texts = dict(zip(found["ids"], found["documents"]))
        metadatas = dict(zip(found["ids"], found["metadatas"]))
        return (
            all(mid in texts for mid in ids)
            and all(texts[mid] == text for mid, text in zip(ids, rows.get("documents") or ()))
            and all(_same((metadatas[mid] or {}).get(key), value)
                    for mid, wanted in zip(ids, rows["metadatas"])
                    for key, value in wanted.items()))

    def _mend_engine(self) -> None:
        """Load the engine again if it failed a write; raises while it can't be."""
        key = os.path.realpath(self.path)
        if key not in _broken:
            return
        with _mending:
            if key in _broken:
                self.client._server.start()
                _broken.discard(key)

    def _watch_index(self) -> None:
        """Called before the collection is first read."""
        self._index_watch = self.journal.watch = watch(self.path, self.journal.path)
        self._index_epoch = self._index_watch.epoch

    def _refresh_index(self) -> None:
        """Load the index again if another process has written since."""
        current = self._index_watch
        if current is None:
            return
        if current.moved_on():
            with current.lock:
                if current.stale:
                    if not self._load_index_again():
                        return
                    current.stale = False
                    current.epoch += 1
        if self._index_epoch != current.epoch:
            self._index_epoch = current.epoch
            self._reopen_collection()

    def _load_index_again(self) -> bool:
        try:
            # Replaces the engine in one step, for every client of this path;
            # calls under way finish on the old one.
            self.client._server.start()
        except Exception as exc:  # noqa: BLE001 — the old one still answers
            log.warning("could not load the vector index again: %s", exc)
            return False
        return True

    def _reopen_collection(self) -> None:
        """A rebuild elsewhere replaces the collection, and with it its id."""
        try:
            found: Any = self.client.get_collection(
                self.collection_name, embedding_function=self._chroma_ef)
        except Exception as exc:  # noqa: BLE001 — deleted: say so when it is used
            log.warning("collection %r is gone: %s", self.collection_name, exc)
            return
        if found.id != self.collection.id:
            self.collection = found
            if self.read_only:
                self.enter_read_only()
