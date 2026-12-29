"""Start background work that outlives the hook."""

from __future__ import annotations

import subprocess
import sys


def _spawn(store_path: str, collection: str, *command: str) -> None:
    subprocess.Popen(
        [sys.executable, "-m", "ai_houkai.cli", "--store", store_path,
         "--collection", collection, *command],
        start_new_session=True, close_fds=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def spawn_drain(store_path: str, collection: str, *, wait: float = 10.0) -> None:
    """File what is queued."""
    _spawn(store_path, collection, "spool", "drain", "--wait", f"{wait:g}")


def spawn_distill(store_path: str, collection: str) -> None:
    """Have the model read the sessions that wait."""
    _spawn(store_path, collection, "spool", "distill")
