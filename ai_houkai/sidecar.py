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
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover — Windows
    fcntl = None  # type: ignore[assignment]

__all__ = ["exclusive_lock", "quarantine", "read_json", "store_key", "store_parent",
           "write_json", "write_text"]

log = logging.getLogger(__name__)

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
