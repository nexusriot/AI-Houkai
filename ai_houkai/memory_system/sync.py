"""Keeping a collection the same on several machines, through a shared folder.

Any folder that reaches all of them will do: Syncthing, a cloud drive, a
network share, a USB stick. Each store writes one file in it, its own, and only
reads the others', so two machines never write the same file and nothing has to
be running on both at once. How two copies are merged is in
:mod:`~ai_houkai.memory_system.replica`.

What this store knew after its last round is kept beside it, in
``sync.<key>.json``: no text, only ids, versions and digests. Comparing the rows
with it shows what was changed or deleted here since.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import secrets
import socket
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ai_houkai.crypto import EncryptionError
from ai_houkai.sidecar import (
    DAMAGED, exclusive_lock, read_json, store_key, store_parent, write_text,
)

from .models import Memory
from .portable import (
    _IN_MEMORY, IMPORT_MAX_LINE_CHARS, _archive_text, _import_row_problem, _written_whole,
)
from .replica import (
    COUNTED, PARTS, REPLICA_ID, Replica, changed_parts, check_dots, check_ts, pack_versions,
    row_digest, unpack_versions,
)

log = logging.getLogger(__name__)

SYNC_FORMAT = "ai-houkai/sync"
SYNC_VERSION = 1
SYNC_SUFFIX = ".ahksync"
# More deletions at once than this, and than half of the collection, are
# asked about: an emptied store is more often an accident than a wish.
DELETE_GUARD = 20
_WARNINGS = 20


class SyncError(RuntimeError):
    """A sync that was not done, and why."""


@dataclass
class SyncReport:
    """What one round of :meth:`SyncMixin.sync_with` did, or would do."""
    folder: str
    replica: str
    dry_run: bool = False
    # Every other store in the folder: id, host, when it wrote, its state.
    peers: list[dict[str, Any]] = field(default_factory=list)
    sent: int = 0               # memories changed or deleted here since the last round
    added: int = 0
    updated: int = 0
    deleted: int = 0            # moved to the trash: deleted elsewhere
    # Copies kept of texts edited on two machines at once: tagged
    # ``sync-conflict`` and superseded by the version that won.
    conflicts: list[str] = field(default_factory=list)
    published: bool = False     # whether this store's file was written
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    def warn(self, message: str) -> None:
        log.warning("sync: %s", message)
        if len(self.warnings) < _WARNINGS:
            self.warnings.append(message)


@dataclass
class _Peer:
    """Another store's file, read and checked."""
    header: dict[str, Any]
    replica: Replica
    problems: int = 0


@dataclass
class _Plan:
    now: dict[str, Memory]                      # the rows as they are
    copy: Replica                               # the rows as they will be
    was: dict[str, str]                         # the digests of both
    digests: dict[str, str]
    conflicts: list[str]
    sent: int

    def added(self) -> list[str]:
        return [mid for mid in self.copy.rows if mid not in self.now]

    def deleted(self) -> list[str]:
        return [mid for mid in self.now if mid not in self.copy.rows]


def _fingerprint(store_path: str) -> str:
    """This store on this machine. A copy of it elsewhere has another one."""
    machine = ""
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        with suppress(OSError):
            machine = Path(path).read_text("ascii").strip()
            break
    said = f"{machine or socket.gethostname()}\n{os.path.realpath(store_path)}"
    return hashlib.sha256(said.encode("utf-8", "surrogateescape")).hexdigest()[:16]


class SyncMixin:
    """Sync through a shared folder, mixed into :class:`MemoryStore`."""

    @property
    def _sync_state_path(self) -> Path:
        key = store_key(self.path, self.collection_name)
        return store_parent(self.path) / f"sync.{key}.json"

    def sync_with(self, folder: str | Path, *, dry_run: bool = False,
                  allow_deletes: bool = False, rejoin: bool = False) -> SyncReport:
        """Exchange changes with the other stores that use *folder*.

        Takes in what they changed and deleted since the last round, then
        writes what this one has. Run it on each machine now and then; one
        round on each is enough for the last of them, and a second one for all.

        Of two edits of one text made without knowledge of each other, the
        later holds and the other is kept as a superseded copy tagged
        ``sync-conflict``. Tags and links from both sides are united; of
        anything else the later holds. A deletion moves the memory to the trash
        here, unless its text was edited meanwhile. *allow_deletes* is needed
        when more than half of the collection was deleted here. *rejoin*
        forgets what earlier rounds knew and joins as a new store would, which
        brings back what was lost here.
        """
        self._whole_store_only("sync")
        if not dry_run:
            self._refuse_if_read_only()
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise SyncError(f"the sync folder {folder} does not exist; create it, or see "
                            f"that it is mounted")
        lock = self._sync_state_path.with_suffix(".lock")
        if self.read_only:      # a dry run, and nothing may be left behind
            return self._sync_round(folder, dry_run, allow_deletes, rejoin)
        with exclusive_lock(lock):
            return self._sync_round(folder, dry_run, allow_deletes, rejoin)

    def _sync_round(self, folder: Path, dry_run: bool, allow_deletes: bool,
                    rejoin: bool) -> SyncReport:
        place = folder / self.collection_name
        state = self._sync_state(place, rejoin)
        report = SyncReport(str(folder), state["replica"], dry_run=dry_run)
        peers, read = self._sync_peers(place, state, report)
        if dry_run:
            self._sync_report(report, self._sync_plan(state, peers, allow_deletes))
            return report
        self.flush_touches()
        vectors: dict[str, list[float]] = {}
        if peers:
            # Embedding takes long; done before anybody has to wait for it.
            plan = self._sync_plan(state, peers, allow_deletes)
            texts = list({plan.copy.rows[mid]["text"] for mid in plan.added()})
            self._make_room(len(plan.added()) - len(plan.deleted()), evict=False)
            for start in range(0, len(texts), 256):
                part = texts[start:start + 256]
                vectors.update(zip(part, self._document_vectors(part)))
        with self._write_lock():
            plan = self._sync_plan(state, peers, allow_deletes)
            self._sync_report(report, plan)
            head = self.journal.head()
            self._sync_apply(plan, vectors)
            # What this store went through while it was being changed here is
            # not a change made here.
            self._sync_remember(state, plan, read, head)
        report.published = self._sync_publish(place, state, plan.copy)
        return report

    # What this store knew

    def _sync_state(self, place: Path, rejoin: bool) -> dict[str, Any]:
        mine = _fingerprint(self.path)
        state = None if rejoin else read_json(self._sync_state_path)
        if state is not None:
            try:
                state = {
                    "replica": str(state["replica"]), "store": str(state["store"]),
                    "round": int(state["round"]), "journal": int(state["journal"]),
                    "seen": check_dots(state["seen"]), "rows": dict(state["rows"]),
                    "gone": dict(state["gone"]), "read": dict(state["read"])}
            except (KeyError, TypeError, ValueError) as exc:
                raise SyncError(f"{self._sync_state_path} cannot be read ({exc}); sync again "
                                f"with rejoin to start over") from exc
            own = self._sync_header(place / f"{state['replica']}{SYNC_SUFFIX}")
            # A copy of a store knows what the original knew, but what it does
            # from here on are changes of its own.
            if state["store"] != mine or own and own["round"] > state["round"]:
                state.update(replica=secrets.token_hex(8), store=mine, round=0, read={})
            return state
        return {"replica": secrets.token_hex(8), "store": mine, "round": 0, "journal": 0,
                "seen": {}, "rows": {}, "gone": {}, "read": {}}

    def _sync_remember(self, state: dict[str, Any], plan: _Plan, read: dict[str, str],
                       head: int) -> None:
        state.update(
            round=plan.copy.seen.get(plan.copy.id, state["round"]), journal=head,
            seen=plan.copy.seen, gone=plan.copy.gone, read=read,
            rows={mid: [digest, pack_versions(plan.copy.versions[mid])]
                  for mid, digest in plan.digests.items()})
        # Before the file in the folder, so that one numbered higher than this
        # was certainly not written by this store.
        write_text(self._sync_state_path, json.dumps(state, separators=(",", ":")) + "\n")

    # Reading the others

    def _sync_lines(self, path: Path) -> Iterator[dict[str, Any]]:
        with _archive_text(path, self._cipher) as f:
            while line := f.readline(IMPORT_MAX_LINE_CHARS):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("a line is not an object")
                yield row

    def _sync_header(self, path: Path) -> dict[str, Any] | None:
        """The first line of a file in the folder, ``None`` if it cannot be read."""
        try:
            lines = self._sync_lines(path)
            try:
                return self._check_header(next(lines), path)
            finally:
                lines.close()
        except (*DAMAGED, EncryptionError, ImportError, StopIteration, ValueError):
            return None

    @staticmethod
    def _check_header(header: dict[str, Any], path: Path) -> dict[str, Any]:
        if header.get("format") != SYNC_FORMAT:
            raise ValueError("not a sync file")
        version, number = header.get("version"), header.get("round")
        if not isinstance(version, int) or version > SYNC_VERSION:
            raise ValueError("written by a newer version of ai-houkai; update this one")
        if header.get("replica") != path.name.removesuffix(SYNC_SUFFIX):
            raise ValueError("it is a copy of another store's file")
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise ValueError("it has no round number")
        return {**header, "seen": check_dots(header.get("seen")),
                "written_at": check_ts(header.get("written_at"))}

    def _sync_peers(self, place: Path, state: Mapping[str, Any], report: SyncReport,
                    ) -> tuple[list[_Peer], dict[str, str]]:
        """The other stores whose files changed since they were last taken in,
        and the digest of every file now known."""
        peers, read = [], {}
        for path in sorted(place.glob(f"*{SYNC_SUFFIX}")) if place.is_dir() else ():
            name = path.name.removesuffix(SYNC_SUFFIX)
            # Anything else is what a sync program leaves of two versions of a file.
            if not REPLICA_ID.fullmatch(name) or name == state["replica"]:
                continue
            about = {"replica": name, "host": "", "written_at": 0.0, "state": "unreadable"}
            report.peers.append(about)
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if state["read"].get(name) == digest:
                    header = self._sync_header(path) or {}
                    about["state"] = "unchanged"
                else:
                    peer = self._sync_peer(path)
                    header = peer.header
                    about["state"] = "read"
                    peers.append(peer)
                    if peer.problems:
                        report.warn(f"{peer.problems} memories of {header['host'] or name} "
                                    f"cannot be taken in; see the log")
                if about["state"] == "unchanged" or not peer.problems:
                    read[name] = digest
                about.update(host=header.get("host", ""),
                             written_at=header.get("written_at", 0.0))
            except (*DAMAGED, EncryptionError, ImportError, StopIteration, RuntimeError,
                    ValueError) as exc:
                # Perhaps it is still being copied here; the next round will tell.
                report.warn(f"{path.name} is left out: {exc or type(exc).__name__}")
        return peers, read

    def _sync_peer(self, path: Path) -> _Peer:
        lines = self._sync_lines(path)
        header = self._check_header(next(lines), path)
        header["host"] = str(header.get("host") or "")[:100]
        peer = _Peer(header, Replica(header["replica"], seen=header["seen"]))
        ended = False
        for line in lines:
            if "end" in line:
                ended = True
            elif "gone" in line:
                peer.replica.gone[str(line["gone"])] = {
                    "ts": check_ts(line.get("ts")), "seen": check_dots(line.get("seen"))}
            else:
                self._sync_take(peer, line)
        if not ended:
            raise ValueError("it is not complete")
        return peer

    def _sync_take(self, peer: _Peer, line: dict[str, Any]) -> None:
        """One memory of a peer, as it would be stored here, if it can be."""
        meta = line.get("row")
        try:
            if not isinstance(meta, dict):
                raise ValueError("it is not a memory")
            if problem := _import_row_problem({"id": meta.get("id")}, meta):
                raise ValueError(problem)
            versions = unpack_versions(line.get("v"))
            row = {"text": meta["text"], "meta": meta}
            self._private_row(row)
            kept = Memory.from_dict(meta).to_dict()
            check_ts(kept["created_at"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            log.warning("sync: a memory of %s is left out: %s", peer.replica.id, exc)
            peer.problems += 1
            return
        peer.replica.rows[kept["id"]] = kept
        peer.replica.versions[kept["id"]] = versions

    # Deciding

    def _sync_plan(self, state: Mapping[str, Any], peers: Sequence[_Peer],
                   allow_deletes: bool) -> _Plan:
        """The collection as it will be: as it is, with what was changed here
        since the last round numbered, and every peer merged into it."""
        now = {mem.id: mem for mem in self._get_all_memories()}
        known, number = state["rows"], state["round"] + 1
        vanished = [mid for mid in known if mid not in now]
        if len(vanished) > max(DELETE_GUARD, len(known) // 2) and not allow_deletes:
            raise SyncError(
                f"{len(vanished)} of {len(known)} memories were deleted here since the last "
                f"sync, and would be on the other machines. If that is meant, sync with "
                f"allow_deletes (--allow-deletes); to get them back, with rejoin (--rejoin)")
        mine = Replica(state["replica"], seen=dict(state["seen"]),
                       gone={mid: dict(grave) for mid, grave in state["gone"].items()})
        written: dict[str, float] | None = None
        fresh, sent = [], len(vanished)
        rows, digests = {}, {}
        clock = time.time()
        for mid, mem in now.items():
            row = rows[mid] = mem.to_dict()
            digest = digests[mid] = row_digest(row)
            was = known.get(mid)
            if was:
                mine.rows[mid], mine.versions[mid] = row, unpack_versions(was[1])
                parts = changed_parts(was[0], digest)
            else:
                parts = list(PARTS)
            if not parts:
                continue
            if written is None:
                written = self._sync_written(state["journal"])
            if not was and mid not in mine.gone:
                fresh.append(mid)
            # Without a record of it, a row nobody compared is as old as it
            # says, and a change to one that was is from just now.
            mine.write(mid, row, parts,
                       written.get(mid, clock if was else mem.created_at), number)
            sent += 1
        for mid in vanished:
            mine.delete(mid, clock)
        conflicts: list[str] = []
        for peer in peers:
            conflicts += mine.merge(peer.replica, fresh)
        mine.settle(number, clock)
        # Merging makes a new object of a row, so the others need no second look.
        after = {mid: digests[mid] if row is rows.get(mid) else row_digest(row)
                 for mid, row in mine.rows.items()}
        return _Plan(now, mine, digests, after, [c for c in conflicts if c in mine.rows], sent)

    def _sync_written(self, since: int) -> dict[str, float]:
        """When each memory was last written, by the journal after *since*."""
        return {entry.id: entry.ts for entry in self.journal.read_from(since)
                if entry.id and entry.op != "feedback"}

    @staticmethod
    def _sync_report(report: SyncReport, plan: _Plan) -> None:
        report.sent = plan.sent
        report.conflicts = plan.conflicts
        report.added, report.deleted = len(plan.added()), len(plan.deleted())
        report.updated = sum(
            1 for mid, digest in plan.was.items() if plan.digests.get(mid, digest) != digest)

    # Doing

    def _sync_apply(self, plan: _Plan, vectors: Mapping[str, list[float]]) -> None:
        added = [Memory.from_dict(plan.copy.rows[mid]) for mid in plan.added()]
        deleted = [plan.now[mid] for mid in plan.deleted()]
        self._make_room(len(added) - len(deleted), evict=False)
        edits: tuple[list[tuple[dict[str, Any], Memory]], ...] = ([], [])
        counted: dict[str, dict[str, Any]] = {}
        for mid, mem in plan.now.items():
            if (row := plan.copy.rows.get(mid)) is None:
                continue
            if plan.digests[mid] != plan.was[mid]:
                new = Memory.from_dict(row)
                new.stored_links = mem.stored_links
                edits[row["text"] != mem.text].append((mem.to_dict(), new))
            elif any(row[name] > getattr(mem, name) * (1 + 1e-12) for name in COUNTED):
                counted[mid] = {name: row[name] for name in COUNTED}
        with self.as_actor("sync"), self._quota_waived():
            if added:
                missing = list({m.text for m in added} - set(vectors))
                known = {**vectors, **dict(zip(
                    missing, self._document_vectors(missing) if missing else ()))}
                self._rows_add(added, embeddings=[known[m.text] for m in added])
                self._journal_many(("import", m.id, {"after": m.to_dict(),
                                                     "meta": {"from": "sync"}}) for m in added)
            for reembed, changes in enumerate(edits):
                if changes:
                    self._rows_update([new for _, new in changes], reembed=bool(reembed))
                    self._journal_many(("edit", new.id, {
                        "before": before, "after": new.to_dict(),
                        "meta": {"from": "sync"}}) for before, new in changes)
            if counted:
                self._rows_patch(counted, bookkeeping=True)
            # After the edits, which let go of what these superseded.
            self._trash_rows(deleted, actor="sync")
            if added:
                self._links_restore([m.id for m in added])

    def _sync_publish(self, place: Path, state: Mapping[str, Any], copy: Replica) -> bool:
        """Write this store's file, unless the one that is there says the same."""
        def lines() -> Iterator[str]:
            for mid in sorted(copy.rows):
                yield json.dumps({"row": copy.rows[mid], "v": pack_versions(copy.versions[mid])},
                                 separators=(",", ":"), sort_keys=True)
            for mid in sorted(copy.gone):
                yield json.dumps({"gone": mid, **copy.gone[mid]}, separators=(",", ":"),
                                 sort_keys=True)

        digest = hashlib.sha256(json.dumps(copy.seen, sort_keys=True).encode())
        for line in lines():
            digest.update(line.encode("utf-8") + b"\n")
        path = place / f"{copy.id}{SYNC_SUFFIX}"
        there = self._sync_header(path)
        if there and there.get("digest") == digest.hexdigest() and there["round"] == state["round"]:
            return False
        header = {"format": SYNC_FORMAT, "version": SYNC_VERSION, "replica": copy.id,
                  "host": socket.gethostname(), "round": state["round"], "seen": copy.seen,
                  "written_at": time.time(), "digest": digest.hexdigest()}
        place.mkdir(mode=0o700, exist_ok=True)
        with _written_whole(path) as temporary, \
                tempfile.SpooledTemporaryFile(max_size=_IN_MEMORY) as plain:
            # To be sealed, it must not be in the folder as it is for a moment.
            with open(temporary, "wb") as target:
                with gzip.open(plain if self._cipher else target, "wt", encoding="utf-8",
                               compresslevel=6) as f:
                    f.write(json.dumps(header) + "\n")
                    f.writelines(line + "\n" for line in lines())
                    f.write('{"end":true}\n')
                if self._cipher:
                    plain.seek(0)
                    self._cipher.encrypt_file(plain, target)
            with suppress(OSError):     # a file system without permissions
                temporary.chmod(0o600)
        return True

    def sync_status(self, folder: str | Path) -> dict[str, Any]:
        """Which stores use *folder*, and when this one last took part. Changes
        nothing."""
        self._whole_store_only("sync")
        folder = Path(folder).expanduser()
        place = folder / self.collection_name
        state = read_json(self._sync_state_path) or {}
        stores = []
        for path in sorted(place.glob(f"*{SYNC_SUFFIX}")) if place.is_dir() else ():
            name = path.name.removesuffix(SYNC_SUFFIX)
            if REPLICA_ID.fullmatch(name):
                header = self._sync_header(path)
                stores.append({
                    "replica": name, "this": name == state.get("replica"),
                    "host": str(header.get("host") or "") if header else "",
                    "written_at": header["written_at"] if header else None,
                    "readable": header is not None})
        return {"folder": str(folder), "exists": folder.is_dir(),
                "replica": state.get("replica"), "round": state.get("round", 0),
                "stores": stores}
