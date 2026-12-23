"""Seeing what other processes wrote.

Chroma loads its vector index once per process. Rows another process adds later
are listed and counted, being in the database, but no recall finds them; and
once this process saves its own copy of the index they may be left out of it
for good. An MCP server, the CLI and the client hooks share a store all the
time, so before the index is used this looks whether someone else has written
to the journal since, and has Chroma load the index again if so.

Looking costs one ``stat``; loading takes some 10 ms, more for a big store.
Without a journal nothing is noticed, and two processes writing at the very
same moment can still leave a row out: ``MemoryStore.unindexed`` finds those.

The engine is also loaded again after a write it failed. Chroma does not end
the transaction of a write that ran out of disk space, and every later call
would wait for it for ever, long after there is room again.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from chromadb.errors import InternalError

from .journal import Journal

log = logging.getLogger(__name__)

# Entries of these never come with a new or changed vector.
_NO_VECTOR = frozenset({"link", "unlink", "supersede", "feedback", "export", "backup"})

State = tuple[int, int]  # inode and size of the journal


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

# Store directories whose engine failed a write and must not be used as it is.
_broken: set[str] = set()
_mending = threading.Lock()


def watch(store_path: str | Path, journal_path: Path) -> IndexWatch:
    key = os.path.realpath(store_path), os.path.realpath(journal_path)
    with _watches_guard:
        if key not in _watches:
            _watches[key] = IndexWatch(journal_path)
        return _watches[key]


class FreshnessMixin:
    """Keeps the vector index current, mixed into :class:`MemoryStore`."""

    _index_watch: IndexWatch | None = None
    _index_epoch = 0

    path: str
    client: Any

    @property
    def collection(self) -> Any:
        """The Chroma collection, on an engine that works."""
        if _broken:
            self._mend_engine()
        return self._collection

    @collection.setter
    def collection(self, value: Any) -> None:
        self._collection = value

    @contextmanager
    def _engine_watched(self) -> Iterator[None]:
        try:
            yield
        except InternalError:
            _broken.add(os.path.realpath(self.path))
            try:
                self._mend_engine()
            except InternalError:
                pass  # still no room; the next use tries again
            raise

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
                    try:
                        # Replaces the engine in one step, for every client of
                        # this path; calls under way finish on the old one.
                        self.client._server.start()
                    except Exception as exc:  # noqa: BLE001 — the old one still answers
                        log.warning("could not load the vector index again: %s", exc)
                        return
                    current.stale = False
                    current.epoch += 1
        if self._index_epoch != current.epoch:
            self._index_epoch = current.epoch
            self._reopen_collection()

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
