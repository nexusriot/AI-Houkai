"""Backing up a whole store: every collection, and the files kept beside it.

A backup is a directory (or a tar of one)::

    <name>.ahkbak/
      manifest.json                  written last; without it the rest is worthless
      collections/<collection>.ahkai
      sidecars/<file beside the store>

Collections are written by the exporter rather than copied as Chroma's files:
those are consistent only with each other at an instant nobody outside Chroma
can name. Writers wait while it runs, so all of it shows one moment.

Reading one back is in ``ai_houkai/backup.py``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

import chromadb

from ai_houkai.sidecar import (
    SidecarFile, exclusive_lock, inventory, read_json, store_key, store_parent, write_json,
    write_lock,
)

from .journal import journal_scope

BACKUP_FORMAT = "ai-houkai/backup"
BACKUP_VERSION = 1
BACKUP_SUFFIX = ".ahkbak"
MANIFEST = "manifest.json"
DEFAULT_DIR = "~/.ai_houkai/backups"

__all__ = ["BackupBusyError", "BackupError", "BackupMixin", "BackupSummary"]


class BackupError(RuntimeError):
    """A backup that cannot be made, trusted or restored."""


class BackupBusyError(BackupError):
    """Somebody kept writing (or serving) the store."""


@dataclass
class BackupSummary:
    path: Path
    id: str
    collections: list[dict[str, Any]]
    sidecars: int
    bytes: int
    elapsed: float
    journal_head_seq: int
    quiesced: bool = True      # False: writers were not kept out
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "path": str(self.path),
                "collections": [{"name": c["name"], "count": c["count"], "vectors": c["vectors"]}
                                for c in self.collections]}


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return ""


def store_id(store_path: str | Path) -> str:
    """Tells the backups of one store from another's in the same directory."""
    return store_key(store_path, "")


def archive_path(dest: str | Path, *, tar: bool = False) -> Path:
    """The archive to write for *dest*: itself when it is named like one,
    otherwise a new one, named after the time, in that directory."""
    path = Path(dest).expanduser()
    suffix = BACKUP_SUFFIX + (".tar" if tar else "")
    if path.name.endswith((BACKUP_SUFFIX, BACKUP_SUFFIX + ".tar")):
        if path.name.endswith(".tar") != tar:
            raise BackupError(f"{path.name}: a backup is named *{suffix} here")
        if path.exists():
            raise BackupError(f"{path} already exists")
        return path
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    path = path / f"{stamp}{suffix}"
    n = 0
    while path.exists():
        n += 1
        path = path.with_name(f"{stamp}_{n:03d}{suffix}")
    return path


def digest(path: Path) -> tuple[str, int]:
    """SHA-256 and size of a file."""
    sha, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while block := f.read(1024 * 1024):
            sha.update(block)
            size += len(block)
    return sha.hexdigest(), size


class BackupMixin:
    """Whole-store backups, mixed into :class:`MemoryStore`."""

    def backup(
        self,
        dest: str | Path,
        *,
        collections: Iterable[str] | None = None,
        include_superseded: bool = True,
        lock_timeout: float = 30.0,
        lock: bool = True,
        tar: bool = False,
        label: str = "",
        auto: bool = False,
    ) -> BackupSummary:
        """Write this store, all of its collections by default, to an archive.

        *dest* is a directory to put it in, or a path ending in ``.ahkbak``
        (``.ahkbak.tar`` with *tar*). Changes by other threads and processes
        wait until it is done; if they cannot be held up within *lock_timeout*
        seconds, :class:`BackupBusyError` is raised. ``lock=False`` does not
        try, and says so in the manifest. Restore it with
        :func:`ai_houkai.backup.restore`.
        """
        self._whole_store_only("backup")
        started = time.time()
        target = archive_path(dest, tar=tar)
        present = sorted(c.name for c in self.client.list_collections())
        names = present if collections is None else sorted(set(collections))
        if missing := [n for n in names if n not in present]:
            raise BackupError(f"no such collection: {', '.join(missing)}")
        self.flush_touches()
        target.parent.mkdir(parents=True, exist_ok=True)
        work = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial")
        work.mkdir(mode=0o700)
        try:
            manifest, warnings = self._backup_into(
                work, names, include_superseded=include_superseded,
                lock_timeout=lock_timeout if lock else None)
            manifest = {
                "format": BACKUP_FORMAT, "version": BACKUP_VERSION,
                "id": "bk_" + uuid.uuid4().hex, "created_at": started,
                "label": label.strip(), "auto": auto,
                "library": _version("ai-houkai"), "chromadb": chromadb.__version__,
                "store_name": Path(self.path).resolve().name, "store_id": store_id(self.path),
                **manifest, "complete": True,
            }
            write_json(work / MANIFEST, manifest)
            size = sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
            if tar:
                packed = work.with_name(work.name + ".tar")
                try:
                    with tarfile.open(packed, "x", format=tarfile.PAX_FORMAT) as out:
                        out.add(work, arcname=".", filter=_anonymous)
                    os.chmod(packed, 0o600)
                    os.rename(packed, target)
                finally:
                    packed.unlink(missing_ok=True)
                size = target.stat().st_size
            else:
                os.rename(work, target)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        self._journal("backup", "", meta={
            "name": target.name, "collections": len(names),
            "count": sum(c["count"] for c in manifest["collections"]), "bytes": size})
        return BackupSummary(
            path=target, id=manifest["id"], collections=manifest["collections"],
            sidecars=len(manifest["sidecars"]), bytes=size, elapsed=time.time() - started,
            journal_head_seq=manifest["journal_head_seq"], quiesced=manifest["quiesced"],
            warnings=warnings)

    def _backup_into(self, work: Path, names: list[str], *, include_superseded: bool,
                     lock_timeout: float | None) -> tuple[dict[str, Any], list[str]]:
        """Copy everything while nobody writes; returns the manifest's facts."""
        deadline = time.monotonic() + (lock_timeout or 0.0)
        warnings: list[str] = []
        entries = []
        with ExitStack() as held:
            if lock_timeout is not None:
                # In name order, as any other backup would.
                for name in names:
                    path = store_parent(self.path) / f"write.{store_key(self.path, name)}.lock"
                    if not held.enter_context(write_lock(
                            path, shared=False, timeout=max(0.0, deadline - time.monotonic()))):
                        raise BackupBusyError(
                            f"collection {name!r} was being written for {lock_timeout:g} s; "
                            f"try again, or go ahead without waiting (--no-lock)")
            head = self.journal.head()
            for name in names:
                entries.append(self._backup_collection(work, name, include_superseded))
                if not entries[-1]["vectors"]:
                    warnings.append(f"collection {name!r}: its vectors could not be read; "
                                    f"restoring it will embed its text again")
            with self._trash_lock():
                sidecars = self._backup_sidecars(work, names)
        return {"quiesced": lock_timeout is not None, "collections": entries,
                "sidecars": sidecars, "journal_head_seq": head}, warnings

    def _backup_collection(self, work: Path, name: str, include_superseded: bool) -> dict[str, Any]:
        store: Any = self
        if name != self.collection_name:
            store = type(self)(
                self.path, name, self.embedding_model, embedding_function=self._embed_fn,
                journal_enabled=False, read_only=True, allow_embedder_mismatch=True)
        try:
            record = store._recorded_embedder()
            file = f"collections/{name}.ahkai"
            summary = store._write_archive(work / file, include_vectors=True,
                                           include_superseded=include_superseded)
            count = store.collection.count()
            embedder = {
                "name": record.identity if record else store._embedding_identity(),
                "dim": record.dimension if record else store._stored_vector_dim() or 0,
                "named": record.named if record else self._identity_named}
        finally:
            if store is not self:
                store.client.close()
        sha, size = digest(work / file)
        os.chmod(work / file, 0o600)
        return {"name": name, "count": count, "rows_exported": summary.count,
                "vectors": summary.vectors_included, "embedder": embedder,
                "journal_scope": journal_scope(self.path, name),
                "store_key": store_key(self.path, name),
                "file": file, "sha256": sha, "bytes": size}

    def _backup_sidecars(self, work: Path, names: list[str]) -> list[dict[str, Any]]:
        files = [f for f in inventory(self.path, names)
                 if f.spec.backup and f.spec.name != "journal"]
        entries = [self._backup_file(work, f.path, f"sidecars/{f.name}", f) for f in files]
        with exclusive_lock(self.journal.path.with_suffix(".lock")):
            for path in self._journal_files():
                # Under the usual name, whatever this store calls its journal.
                name = "journal" + path.name[len(self.journal.path.stem):]
                try:
                    entries.append(self._backup_file(work, path, f"sidecars/{name}"))
                except FileNotFoundError:
                    # Rotated a moment ago, and just now compressed.
                    path = path.with_name(path.name + ".gz")
                    entries.append(self._backup_file(work, path, f"sidecars/{name}.gz"))
        return entries

    def _journal_files(self) -> list[Path]:
        files = [*self.journal._files(), self.journal.path.with_suffix(".seq")]
        return [p for p in files if p.exists()]

    @staticmethod
    def _backup_file(work: Path, source: Path, file: str,
                     sidecar: SidecarFile | None = None) -> dict[str, Any]:
        target = work / file
        target.parent.mkdir(parents=True, exist_ok=True)
        record = read_json(source) if sidecar and sidecar.spec.name == "embedder" else None
        if record is not None:
            # It names the store's directory, which is nobody else's business.
            write_json(target, {**record, "store": ""})
        else:
            shutil.copyfile(source, target)
            os.chmod(target, 0o600)
        sha, size = digest(target)
        return {"file": file, "sha256": sha, "bytes": size,
                "spec": sidecar.spec.name if sidecar else "journal"}


def _anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info
