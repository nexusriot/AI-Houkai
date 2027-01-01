"""The only code that changes a row of the collection.

Every ``collection.add``, ``update``, ``upsert`` and ``delete`` happens here, so
what must hold for all of them is said once: the in-flight marker is in place,
a write that embeds is checked against the recorded embedder, a backup in
progress is waited for, a cap on the collection is kept (quota.py), and links
that changed are recorded at both ends (link_index.py).

An operation made of several writes, or of a write and its journal entry, is
marked :func:`whole`: a backup sees all of it or nothing.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from ai_houkai.sidecar import store_key, store_parent, write_lock

from .link_index import Edge, _inbound_metadata
from .models import _BULK, InLink, Memory

_F = TypeVar("_F", bound=Callable[..., Any])

_state = threading.local()


def in_gateway() -> bool:
    """Whether this thread is inside a gateway write (for tests)."""
    return bool(getattr(_state, "active", 0))


def whole(method: _F) -> _F:
    """Hold the store's write lock for the whole of *method*.

    Locks are taken in one order everywhere, or two operations could wait for
    each other: this one first, then the trash's, then the journal's.
    """
    @functools.wraps(method)
    def locked(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._write_lock():
            return method(self, *args, **kwargs)
    return locked  # type: ignore[return-value]


def _edges(mem_id: str, links: Iterable[tuple[str, str]]) -> Iterator[Edge]:
    for to, rel in links:
        yield mem_id, to, rel


def _parts(rows: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for start in range(0, len(rows), _BULK):
        yield rows[start:start + _BULK]


class GatewayMixin:
    """Row writes, mixed into :class:`MemoryStore`."""

    @property
    def _write_lock_path(self) -> Path:
        return store_parent(self.path) / (
            f"write.{store_key(self.path, self.collection_name)}.lock")

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        """Keep a backup from starting until the block is done."""
        if self.read_only:
            yield
            return
        with write_lock(self._write_lock_path):
            yield

    @contextmanager
    def _gate(self) -> Iterator[None]:
        _state.active = getattr(_state, "active", 0) + 1
        try:
            with self._write_lock(), self._writing():
                self._refresh_index()
                yield
        finally:
            _state.active -= 1

    def _rows_add(self, mems: Sequence[Memory], *,
                  embeddings: Sequence[Sequence[float]] | None = None,
                  replace: bool = False,
                  inbound: Mapping[str, Sequence[InLink]] | None = None) -> None:
        """Write new rows, embedding their text unless *embeddings* are given.
        With *replace*, rows that exist are overwritten. *inbound* has the
        incoming links by id, for a caller that knows them already."""
        self._make_room(len(mems))
        self._links_start_empty()
        with self._gate():
            for start in range(0, len(mems), _BULK):
                part = mems[start:start + _BULK]
                rows: dict[str, Any] = {
                    "ids": [m.id for m in part],
                    "documents": [m.text for m in part],
                    "metadatas": [m.to_metadata() for m in part],
                }
                if embeddings is not None:
                    rows["embeddings"] = list(embeddings[start:start + _BULK])
                if inbound is not None:
                    for mem, metadata in zip(part, rows["metadatas"]):
                        if edges := inbound.get(mem.id):
                            metadata.update(_inbound_metadata(edges))
                with self._embeds():
                    if embeddings is None:
                        rows["embeddings"] = self._document_vectors(rows["documents"])
                    with self._stored(rows["ids"], rows), self._index_in_use(changes=True):
                        if replace:
                            self.collection.upsert(**rows)
                        else:
                            self.collection.add(**rows)
            for mem in mems:
                mem.stored_links = mem.link_pairs()
            # Only now are all of them there to be pointed at.
            self._edges_changed((e for m in mems for e in _edges(m.id, m.stored_links)), ())

    def _rows_update(self, mems: Sequence[Memory], *, reembed: bool = False) -> None:
        """Rewrite the metadata of existing rows; with *reembed* their text too."""
        for part in _parts(mems):
            # An update leaves alone what it does not name, so anchors that were
            # taken away have to be.
            ids = [m.id for m in part]
            metadatas = [{"anchors": "", **m.to_metadata()} for m in part]
            before = self._links_before(part)
            added: list[Edge] = []
            removed: list[Edge] = []
            for mem in part:
                was, now = before.get(mem.id), mem.link_pairs()
                if was is not None and was != now:
                    added += _edges(mem.id, now - was)
                    removed += _edges(mem.id, was - now)
            with self._gate():
                if reembed:
                    with self._embeds():
                        texts = [m.text for m in part]
                        rows = {"documents": texts, "metadatas": metadatas,
                                "embeddings": self._document_vectors(texts)}
                        with self._stored(ids, rows), self._index_in_use(changes=True):
                            self.collection.update(ids=ids, **rows)
                    self._edges_changed(added, removed)
                else:
                    # A link and its other end are written together.
                    with self._inbound_patches(added, removed) as patches:
                        for mid, metadata in zip(ids, metadatas):
                            metadata.update(patches.pop(mid, {}))
                        rest = list(patches)
                        room = _BULK - len(ids)
                        both = ids + rest[:room]
                        rows = {"metadatas": metadatas + [patches[i] for i in rest[:room]]}
                        with self._stored(both, rows), self._index_in_use():
                            self.collection.update(ids=both, **rows)
                        if rest[room:]:
                            self._rows_patch({i: patches[i] for i in rest[room:]})
                for mem in part:
                    mem.stored_links = mem.link_pairs()

    def _rows_patch(self, patches: Mapping[str, Mapping[str, Any]], *,
                    bookkeeping: bool = False) -> None:
        """Write only the given metadata keys of each row; the others stay.

        *bookkeeping* marks access counters: frequent, absolute and of no
        interest to a backup, so they wait for nothing.
        """
        for ids in _parts(list(patches)):
            metadatas = [dict(patches[i]) for i in ids]
            if bookkeeping:
                _state.active = getattr(_state, "active", 0) + 1
                try:
                    with self._index_in_use():
                        self.collection.update(ids=ids, metadatas=metadatas)
                finally:
                    _state.active -= 1
                continue
            with self._gate(), self._stored(ids, {"metadatas": metadatas}), \
                    self._index_in_use():
                self.collection.update(ids=ids, metadatas=metadatas)

    def _rows_delete(self, mems: Sequence[Memory]) -> None:
        for part in _parts(mems):
            with self._gate():
                ids = [m.id for m in part]
                with self._stored(ids), self._index_in_use(changes=True):
                    self.collection.delete(ids=ids)
                self._edges_changed((), (
                    e for m in part for e in _edges(m.id, m.stored_links or m.link_pairs())))

    def _rows_clear(self, ids: Sequence[str]) -> None:
        """Delete every row of the collection."""
        with self._gate():
            with self._stored(ids), self._index_in_use(changes=True):
                self.collection.delete(ids=list(ids))
            self._links_mark_built(0)

    def _rows_reload(self, ids: Sequence[str], documents: Sequence[str],
                     metadatas: Sequence[Mapping[str, Any]]) -> None:
        """Put rows back exactly as read, embedding them again. Runs without
        the embedder check: it is how a mismatch is repaired."""
        rows = {"documents": list(documents), "metadatas": [dict(m) for m in metadatas],
                "embeddings": self._chroma_ef(input=list(documents))}
        with self._gate(), self._stored(ids, rows), self._index_in_use(changes=True):
            self.collection.add(ids=list(ids), **rows)
