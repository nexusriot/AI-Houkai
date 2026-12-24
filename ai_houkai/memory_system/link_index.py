"""The other end of every link, kept on the row it points at.

A link is stored on its source, inside a JSON string the database cannot
search, so "who points here?" used to mean reading every row. Each destination
now also carries its incoming links (``links_in``). The links on the sources
remain the truth: this is an index over them and can always be built again.

A sidecar (``links.<key>.json``) says that the index covers the whole
collection. Without one, reads fall back to the scan. The gateway reports each
change of links to :meth:`LinkIndexMixin._inbound_patches`, so no caller has to
remember to.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ai_houkai import inflight
from ai_houkai.sidecar import (
    exclusive_lock, read_json, store_key, store_parent, write_json, write_lock,
)

from .models import _BULK, InLink, Memory, parse_inbound

log = logging.getLogger(__name__)

INDEX_VERSION = 1
# A row with more incoming links than this stops listing them, and is answered
# by a scan: its metadata would otherwise outgrow its text many times over.
INBOUND_CAP = 512
# Journal entries looked at on open before the record is moved forward.
_RECHECK_AFTER = 1000
# Ops that cannot have changed a link.
_LINKLESS = frozenset({"export", "rebuild_vectors", "backup", "feedback"})

Edge = tuple[str, str, str]  # src, dst, rel


def link_index_path(store_path: str | Path, collection: str) -> Path:
    return store_parent(store_path) / f"links.{store_key(store_path, collection)}.json"


@dataclass
class LinkIndexReport:
    """What :meth:`LinkIndexMixin.links_reindex` found."""

    edges: int = 0
    overflowed: int = 0
    # Rows whose stored list was not what the links say: repaired, or with
    # *check* only reported.
    differing: list[str] = field(default_factory=list)
    built: bool = False
    elapsed: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _inbound_metadata(edges: Sequence[InLink]) -> dict[str, Any]:
    over = len(edges) > INBOUND_CAP
    return {
        "links_in": "" if over or not edges else json.dumps(
            [{"from": e.src, "rel": e.rel} for e in edges], separators=(",", ":")),
        "links_in_count": len(edges),
        "links_in_overflow": over,
    }


class LinkIndexMixin:
    """Upkeep of the incoming-link index, mixed into :class:`MemoryStore`."""

    @property
    def _links_record_path(self) -> Path:
        return link_index_path(self.path, self.collection_name)

    def _links_indexed(self) -> bool:
        """Whether every row's incoming links are known to be recorded."""
        if self._links_distrusted:
            return False
        try:
            stat = self._links_record_path.stat()
        except OSError:
            return False
        seen = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self._links_record_seen is None or self._links_record_seen[0] != seen:
            record = read_json(self._links_record_path) or {}
            self._links_record_seen = (seen, record.get("version") == INDEX_VERSION)
        return self._links_record_seen[1]

    def _links_mark_built(self, edges: int) -> None:
        now, head = time.time(), self.journal.head()
        write_json(self._links_record_path, {
            "version": INDEX_VERSION, "built_at": now, "built_seq": head,
            "checked_at": now, "checked_seq": head, "edges": edges,
            # Without a journal there is no telling whether an older version
            # wrote here since.
            "unverifiable": not self._journal_enabled})

    def _links_mark_stale(self, reason: str) -> None:
        """Go back to scanning until the index is built again."""
        if self.read_only:
            self._links_distrusted = True
        else:
            self._links_record_path.unlink(missing_ok=True)
        log.warning("the link index of collection %r is out of date (%s); reads scan "
                    "the collection until `houkai links reindex` or the next "
                    "maintenance run rebuilds it", self.collection_name, reason)

    def _links_check_on_open(self) -> None:
        """Drop the index if something that does not maintain it wrote here.

        Versions before the index existed also write their journal entries
        without a number, which is what gives them away.
        """
        if not self._links_indexed():
            return
        if self.last_exit == "unclean" or inflight.abandoned(self.path, self.collection_name):
            self._links_mark_stale("a process died while writing")
            return
        if not self._journal_enabled:
            return
        record = read_json(self._links_record_path) or {}
        since = int(record.get("checked_seq") or 0)
        checked_at = float(record.get("checked_at") or 0.0)
        now, head = time.time(), self.journal.head()
        for entry in self.journal.unnumbered_after(since):
            if (entry.ts > checked_at and entry.op not in _LINKLESS
                    and not (entry.op == "remember" and not (entry.after or {}).get("links"))):
                self._links_mark_stale("written to by a version that does not maintain it")
                return
        if head - since > _RECHECK_AFTER and not self.read_only:
            write_json(self._links_record_path,
                       {**record, "checked_at": now, "checked_seq": head})

    def _links_start_empty(self) -> None:
        """An empty collection is indexed as it stands. Asked before a store's
        first write, so new stores never need a build."""
        if self._links_start_checked:
            return
        self._links_start_checked = True
        if not self._links_indexed() and not self._whole.count():
            self._links_mark_built(0)

    def _links_before(self, mems: Sequence[Memory]) -> dict[str, frozenset[tuple[str, str]]]:
        """The links stored now for rows about to be rewritten."""
        known = {m.id: m.stored_links for m in mems if m.stored_links is not None}
        unknown = [m.id for m in mems if m.stored_links is None]
        if unknown and self._links_indexed():
            known.update((i, m.stored_links) for i, m in self.get_many(unknown).items())
        return known

    def _edges_changed(self, added: Iterable[Edge], removed: Iterable[Edge]) -> None:
        """Bring the destinations' lists in line with links just written.

        One read and one write whatever the number of edges. The rows are
        already written, so a failure here costs the index and not the caller.
        """
        with self._inbound_patches(added, removed) as patches:
            if patches:
                try:
                    self._rows_patch(patches)
                except Exception as exc:  # noqa: BLE001 — the change itself is stored
                    self._links_mark_stale(f"{type(exc).__name__}: {exc}")

    @contextmanager
    def _inbound_patches(self, added: Iterable[Edge], removed: Iterable[Edge],
                         ) -> Iterator[dict[str, dict[str, Any]]]:
        """The destinations' new lists, for the block to write. Failing to work
        them out costs the index and not the caller."""
        delta: dict[str, tuple[list[InLink], set[InLink]]] = {}
        for src, dst, rel in added:
            delta.setdefault(dst, ([], set()))[0].append(InLink(src, rel))
        for src, dst, rel in removed:
            delta.setdefault(dst, ([], set()))[1].add(InLink(src, rel))
        patches: dict[str, dict[str, Any]] = {}
        with ExitStack() as held:
            if delta and self._links_indexed():
                try:
                    # Two processes adding to one destination must not lose either.
                    held.enter_context(
                        exclusive_lock(self._links_record_path.with_suffix(".lock")))
                    patches = self._apply_edges(delta)
                except Exception as exc:  # noqa: BLE001
                    self._links_mark_stale(f"{type(exc).__name__}: {exc}")
            yield patches

    def _apply_edges(self, delta: Mapping[str, tuple[list[InLink], set[InLink]]],
                     ) -> dict[str, dict[str, Any]]:
        patches: dict[str, dict[str, Any]] = {}
        dsts = list(delta)
        for start in range(0, len(dsts), _BULK):
            # A destination that is gone has nowhere to list its links.
            res = self._whole.get(ids=dsts[start:start + _BULK], include=["metadatas"])
            for mid, meta in zip(res["ids"], res["metadatas"]):
                if meta.get("links_in_overflow"):
                    continue
                now = parse_inbound(meta)
                plus, minus = delta[mid]
                then = list(dict.fromkeys([*(e for e in now if e not in minus), *plus]))
                if then != now:
                    patches[mid] = _inbound_metadata(then)
        return patches

    def _incoming_scan(self) -> dict[str, list[tuple[str, str]]]:
        """Who points at each memory, ``{dst: [(src, rel), …]}``, read from the
        links themselves: one pass over the rows that have any."""
        # A row without the key matches too, as it should.
        res = self._whole.get(where={"links": {"$ne": "[]"}}, include=["metadatas"])
        index: dict[str, list[tuple[str, str]]] = {}
        for mid, meta in zip(res["ids"], res["metadatas"]):
            for lnk in Memory.from_record(mid, "", meta).links:
                index.setdefault(lnk.to, []).append((mid, lnk.rel))
        return index

    def _incoming(self) -> "_Incoming":
        """Incoming links for one walk: from the rows, or from a single scan."""
        return _Incoming(self)

    def _links_restore(self, ids: Iterable[str]) -> None:
        """Rows were added under *ids* that others may point at already."""
        if not self._links_indexed():
            return
        incoming = self._incoming_scan()
        self._edges_changed(
            [(src, mid, rel) for mid in ids for src, rel in incoming.get(mid, ())], ())

    def links_reindex(self, *, check: bool = False) -> LinkIndexReport:
        """Build the incoming-link index, or with *check* only compare it.

        Until a collection has been indexed, asking what points at a memory
        reads every row. Safe to repeat; a build that is cut short leaves the
        collection unindexed, which is slower and not wrong.
        """
        self._whole_store_only("links_reindex")
        started = time.time()
        if check:
            report = self._links_compare(repair=False)
        else:
            self._refuse_if_read_only()
            # Alone, so that no link is written between the scan and the record.
            with write_lock(self._write_lock_path, shared=False):
                self._links_record_path.unlink(missing_ok=True)
                report = self._links_compare(repair=True)
                self._links_mark_built(report.edges)
        report.built = self._links_indexed()
        report.elapsed = time.time() - started
        return report

    def _links_compare(self, *, repair: bool) -> LinkIndexReport:
        report = LinkIndexReport()
        res = self._whole.get(include=["metadatas"])
        wanted: dict[str, list[InLink]] = {}
        for mid, meta in zip(res["ids"], res["metadatas"]):
            for lnk in Memory.from_record(mid, "", meta).links:
                wanted.setdefault(lnk.to, []).append(InLink(mid, lnk.rel))
        patches: dict[str, dict[str, Any]] = {}
        for mid, meta in zip(res["ids"], res["metadatas"]):
            edges = list(dict.fromkeys(wanted.get(mid, ())))
            report.edges += len(edges)
            over = bool(meta.get("links_in_overflow"))
            report.overflowed += len(edges) > INBOUND_CAP
            if over and not repair:
                continue  # complete by way of the scan
            if over != (len(edges) > INBOUND_CAP) or not over and (
                    set(parse_inbound(meta)) != set(edges)):
                patches[mid] = _inbound_metadata(edges)
        report.differing = list(patches)
        if repair and patches:
            self._rows_patch(patches)
        return report

    def links_status(self) -> dict[str, Any]:
        """Whether incoming links are indexed, how many there are, and how many
        rows have too many to list."""
        if not self._links_indexed():
            return {"indexed": False, "edges": 0, "overflowed": 0}
        try:
            stat = self.journal.path.stat()
            key = (stat.st_ino, stat.st_size) if self._journal_enabled else None
        except OSError:
            key = None
        if key is None or self._links_counted is None or self._links_counted[0] != key:
            rows = self._whole.get(where={"links_in_count": {"$gt": 0}},
                                       include=["metadatas"])["metadatas"]
            self._links_counted = (key, {
                "indexed": True,
                "edges": sum(int(m["links_in_count"]) for m in rows),
                "overflowed": sum(bool(m.get("links_in_overflow")) for m in rows)})
        return dict(self._links_counted[1])


class LinksOfImport:
    """Keeps the index right through an import, by the cheapest way there is.

    * Into an empty collection, the incoming links are worked out from the file
      and written with the rows.
    * A file that is small beside the collection goes through the gateway like
      any other write.
    * Otherwise the index is dropped with the first row written, so that an
      import cut short leaves none, and built again at the end.
    """

    def __init__(self, store: Any, rows: Sequence[Mapping[str, Any]], *,
                 replacing: bool) -> None:
        self._store = store
        there, indexed = store._whole.count(), store._links_indexed()
        self._followed = indexed and not replacing and len(rows) * 4 <= there
        self._rebuilt = not self._followed and (indexed or not there)
        self.inbound = None if there else _inbound_of(rows)
        self._rows = len(rows)
        self._head = store.journal.head() if store._journal_enabled else None

    def before_write(self) -> None:
        if self._rebuilt:
            self._store._links_start_checked = True
            self._store._links_record_path.unlink(missing_ok=True)

    def finish(self, written: Sequence[str], added: int) -> None:
        """*written* are the ids stored, *added* how many of them came in
        under their own id."""
        store = self._store
        if not written:
            return
        if self._followed:
            store._links_restore(written)
        elif self._rebuilt:
            if self.inbound is not None and added == self._rows and self._head is not None:
                # The file is all there is, unless somebody else wrote meanwhile.
                with write_lock(store._write_lock_path, shared=False):
                    if store.journal.head() == self._head + len(written):
                        store._links_mark_built(sum(
                            len(self.inbound.get(mid, ())) for mid in written))
                        return
            store.links_reindex()


def _inbound_of(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[InLink]] | None:
    """The incoming links by id among the *rows* of an archive, or None if
    they cannot be read."""
    inbound: dict[str, list[InLink]] = {}
    try:
        for row in rows:
            meta = row.get("meta") or {}
            if meta.get("links"):
                mem = Memory.from_dict({"id": row.get("id") or meta["id"], "text": "",
                                        "links": meta["links"]})
                for to, rel in mem.link_pairs():
                    inbound.setdefault(to, []).append(InLink(mem.id, rel))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return inbound


class _Incoming:
    """Who points at a memory, over the length of one walk."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self._scan: dict[str, list[tuple[str, str]]] | None = (
            None if store._links_indexed() else store._incoming_scan())

    @property
    def scanned(self) -> bool:
        return self._scan is not None

    def of(self, mem_id: str, mem: Memory | None) -> Sequence[tuple[str, str]]:
        """``(src, rel)`` for the memory with this id, given its row if known."""
        if self._scan is None:
            if mem is None:
                return ()
            if not mem.inbound_overflow:
                return [(e.src, e.rel) for e in mem.inbound]
            self._scan = self._store._incoming_scan()
        return self._scan.get(mem_id, ())
