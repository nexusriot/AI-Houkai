"""Files kept beside a store: naming, atomic writes, quarantine.

The journal, the trash, maintenance state, the embedder record, the source
ledger and the spool all live next to the Chroma directory rather than inside
it. This module is the one place that decides how such a file is named and how
it is replaced safely.

Standard library only, and it imports nothing from the package: the client
hooks load it in a process that has to start in milliseconds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover — Windows
    fcntl = None  # type: ignore[assignment]

__all__ = ["DAMAGED", "SIDECARS", "SidecarFile", "SidecarSpec", "exclusive_lock", "inventory", "quarantine",
           "read_json", "sidecar_spec", "store_key", "store_parent", "write_json", "write_lock",
           "write_text"]

log = logging.getLogger(__name__)

# What reading a damaged gzip text file can raise: cut short, not gzip at all,
# or with bytes changed in the middle.
DAMAGED = (EOFError, OSError, UnicodeDecodeError, zlib.error)

# flock is per open file, so two threads of one process need their own mutex.
_mutexes: dict[str, threading.Lock] = {}
_mutexes_guard = threading.Lock()


def store_key(store_path: str | Path, collection: str) -> str:
    """The 12-hex-digit key naming one collection in one store.

    Derived from the resolved store path, so two spellings of the same
    directory share their sidecars while two collections never do.
    """
    ident = f"{os.path.realpath(os.path.expanduser(str(store_path)))}\n{collection}"
    return hashlib.sha256(ident.encode("utf-8")).hexdigest()[:12]


def store_parent(store_path: str | Path) -> Path:
    """The directory a store's sidecars live in."""
    return Path(os.path.realpath(os.path.expanduser(str(store_path)))).parent


@dataclass(frozen=True)
class SidecarSpec:
    """One kind of file kept beside a store."""

    name: str
    patterns: tuple[str, ...]    # ``*`` within one name, ``{key}`` for the store key
    backup: bool = False
    rewrite: str = ""            # what a restore has to change in it

    @property
    def scope(self) -> str:
        """``collection`` or ``store`` (one file for all its collections)."""
        return "collection" if "{key}" in self.patterns[0] else "store"

    def match(self, name: str) -> re.Match[str] | None:
        for pattern in self.patterns:
            regex = re.escape(pattern).replace(r"\*", "[^/]*").replace(
                r"\{key\}", "(?P<key>[0-9a-f]{12})")
            if found := re.fullmatch(regex, name):
                return found
        return None


# Everything the package may leave beside a store. A backup, a restore and the
# deletion of a collection go by this list, so a new sidecar belongs here.
SIDECARS = (
    SidecarSpec("journal", ("journal.log", "journal-*.log", "journal-*.log.gz", "journal.seq"),
                backup=True, rewrite="scope"),
    SidecarSpec("trash", ("trash.jsonl.gz",), backup=True),
    # Says the journal is encrypted, and lets a key be checked against it.
    SidecarSpec("keycheck", ("keycheck.json",), backup=True),
    # What an erasure removed, without saying what it was.
    SidecarSpec("receipt", ("erasure-*.json",), backup=True),
    SidecarSpec("embedder", ("embedder.{key}.json",), backup=True, rewrite="store"),
    SidecarSpec("sources", ("sources.{key}/*.json",), backup=True, rewrite="collection"),
    SidecarSpec("entities", ("entities.{key}.json",), backup=True),
    SidecarSpec("autolinks", ("autolinks.{key}.json",), backup=True),
    SidecarSpec("corecall", ("corecall.{key}.json",), backup=True),
    SidecarSpec("maintenance", ("maintenance.state.{key}.json",), backup=True),
    # The last few minutes of what was shown, for learning from use.
    SidecarSpec("recalls", ("recalls.{key}.json",)),
    # Made again from the collection.
    SidecarSpec("links", ("links.{key}.json",)),
    # What a store knew of the others it syncs with. Not in a backup: a store
    # that was put back is not where it was, and has to join again.
    SidecarSpec("sync", ("sync.{key}.json",)),
    SidecarSpec("wakeup", ("wakeup.{key}.md", "wakeup.{key}.projects.json")),
    # About running processes, or left over from them.
    SidecarSpec("in-flight", (".write-in-flight.{key}.*",)),
    SidecarSpec("lock", ("*.lock", "sources.*/*.lock")),
    SidecarSpec("process", ("maintenance.pid", "maintenance.log")),
    SidecarSpec("temporary", ("*.tmp", "sources.*/*.tmp", "journal.compact")),
    # Kept for a person to look at.
    SidecarSpec("unreadable", ("*.corrupt-*", "sources.*/*.corrupt-*")),
    SidecarSpec("rebuild", ("*.rebuild.ahkai",)),
)


@dataclass(frozen=True)
class SidecarFile:
    spec: SidecarSpec
    path: Path
    name: str                # relative to the store's directory, ``/`` separated
    collection: str = ""     # "" for a file of the whole store


def sidecar_spec(name: str) -> tuple[SidecarSpec, str] | None:
    """What kind of file *name* is, and the store key in it (or ``""``)."""
    for spec in SIDECARS:
        if found := spec.match(name):
            return spec, found.groupdict().get("key") or ""
    return None


def inventory(store_path: str | Path, collections: Iterable[str]) -> list[SidecarFile]:
    """The files beside a store that belong to it or to these collections.

    Files of the whole store may be shared with other stores in the directory.
    """
    parent = store_parent(store_path)
    keys = {store_key(store_path, name): name for name in collections}
    found = []
    try:
        entries = sorted(parent.iterdir())
    except FileNotFoundError:
        return []
    for entry in entries:
        inside = entry.is_dir()
        if inside and not entry.name.startswith("sources."):
            continue
        for path in sorted(entry.iterdir()) if inside else [entry]:
            name = path.relative_to(parent).as_posix()
            known = sidecar_spec(name)
            if known is None or known[1] and known[1] not in keys or not path.is_file():
                continue
            found.append(SidecarFile(known[0], path, name, keys.get(known[1], "")))
    return found


def write_text(path: Path, text: str, *, mode: int = 0o600) -> None:
    """Replace *path* with *text* so a crash leaves the old file or the new one.

    The temporary name is unique per call: two writers racing on one target
    must not rename each other's half-written file into place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json(path: Path, obj: Any, *, mode: int = 0o600) -> None:
    """Atomically write *obj* as indented JSON (see :func:`write_text`)."""
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n", mode=mode)


def quarantine(path: Path) -> Path | None:
    """Move an unreadable file aside, keeping its content for a human.

    Never deletes and never overwrites: a file we cannot parse may still hold
    the only copy of something.
    """
    target = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
    if target.exists():
        target = target.with_name(f"{target.name}-{uuid.uuid4().hex[:6]}")
    try:
        os.replace(path, target)
    except OSError as exc:
        log.warning("could not move unreadable %s aside: %s", path, exc)
        return None
    log.warning("%s could not be parsed; moved to %s", path, target.name)
    return target


def read_json(path: Path) -> dict[str, Any] | None:
    """The JSON object at *path*, or ``None`` when absent.

    A file that does not hold a JSON object is quarantined and reported as
    absent. A file that cannot be *read* is left alone: that is a permission
    or I/O problem, not corruption.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        quarantine(path)
        return None
    except OSError as exc:
        log.warning("cannot read %s: %s", path, exc)
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        quarantine(path)
        return None
    return obj


@contextmanager
def exclusive_lock(path: Path, *, blocking: bool = True) -> Iterator[bool]:
    """Hold an exclusive advisory lock on *path*; yields whether it was got.

    The kernel drops the lock when the process ends, however it ends, so there
    is no stale lock to clean up. Without ``fcntl`` (Windows) only threads of
    this process are excluded.
    """
    with _mutexes_guard:
        mutex = _mutexes.setdefault(str(path), threading.Lock())
    if not mutex.acquire(blocking=blocking):
        yield False
        return
    try:
        if fcntl is None:
            yield True
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
            yield True
        finally:
            os.close(fd)
    finally:
        mutex.release()


# How long a writer kept waiting for the lock sleeps between two attempts.
_LOCK_POLL = 0.01
_held = threading.local()


def _flock(path: Path, *, shared: bool, deadline: float | None) -> int | None:
    """An open descriptor holding the lock on *path*, or ``None`` on timeout."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    try:
        if deadline is None:
            fcntl.flock(fd, mode)
            return fd
        while True:
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    return None
                time.sleep(_LOCK_POLL)
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def write_lock(path: Path, *, shared: bool = True,
               timeout: float | None = None) -> Iterator[bool]:
    """Hold the lock that keeps writers out while a store is copied.

    Writers take it *shared* and do not exclude one another; a backup takes it
    exclusive. Yields whether it was got (always, without a *timeout*).
    Taking it again in the same thread does nothing, so an operation can hold
    it across the smaller writes it is made of.

    Everybody passes through a second lock first, held only for a moment by
    writers: without it a steady stream of them would never leave the gap an
    exclusive holder needs. Without ``fcntl`` (Windows) it is a plain mutex
    between the threads of this process.
    """
    depths: dict[str, int] = _held.__dict__.setdefault("depths", {})
    key = str(path)
    if depths.get(key):
        depths[key] += 1
        try:
            yield True
        finally:
            depths[key] -= 1
        return
    deadline = None if timeout is None else time.monotonic() + timeout
    mutex: threading.Lock | None = None
    fds: list[int] = []
    try:
        if fcntl is None:
            with _mutexes_guard:
                mutex = _mutexes.setdefault(key, threading.Lock())
            if not mutex.acquire(timeout=-1 if timeout is None else timeout):
                mutex = None
                yield False
                return
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            for lock in (path.with_name(f"{path.stem}.gate.lock"), path):
                fd = _flock(lock, shared=shared, deadline=deadline)
                if fd is None:
                    yield False
                    return
                fds.append(fd)
            if shared:
                os.close(fds.pop(0))
        depths[key] = 1
        try:
            yield True
        finally:
            del depths[key]
    finally:
        for fd in fds:
            os.close(fd)
        if mutex is not None:
            mutex.release()
