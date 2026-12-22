"""A marker file that exists only while a store is being written.

Each process has its own, so a second one opening the store mid-write is not
alarmed, and one writer finishing does not erase another's. A marker whose
process is gone means that process died during a write.
"""

from __future__ import annotations

import os
import re
import threading
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ai_houkai.sidecar import store_key, store_parent

# Writers of one store within this process share its marker.
_depth: Counter[Path] = Counter()
_lock = threading.Lock()


def _prefix(store_path: str | Path, collection: str) -> str:
    return f".write-in-flight.{store_key(store_path, collection)}."


@contextmanager
def writing(store_path: str | Path, collection: str) -> Iterator[None]:
    """Keep this process's marker in place for the duration."""
    marker = store_parent(store_path) / f"{_prefix(store_path, collection)}{os.getpid()}"
    with _lock:
        _depth[marker] += 1
        if _depth[marker] == 1:
            # A marker that cannot be written only costs the diagnosis.
            try:
                os.close(os.open(marker, os.O_CREAT | os.O_WRONLY, 0o600))
            except OSError:
                pass
    try:
        yield
    finally:
        with _lock:
            _depth[marker] -= 1
            if not _depth[marker]:
                del _depth[marker]
                try:
                    marker.unlink(missing_ok=True)
                except OSError:
                    pass


def _alive(pid: int) -> bool:
    if os.name == "nt":
        # os.kill would end the process there. Not knowing, assume it runs.
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        return True
    return True


def abandoned(store_path: str | Path, collection: str) -> list[Path]:
    """Markers left by processes that no longer exist."""
    prefix = _prefix(store_path, collection)
    found = []
    try:
        names = os.listdir(store_parent(store_path))
    except OSError:
        return []
    for name in names:
        pid = name[len(prefix):] if name.startswith(prefix) else ""
        if re.fullmatch(r"[0-9]+", pid) and int(pid) != os.getpid() and not _alive(int(pid)):
            found.append(store_parent(store_path) / name)
    return found
