"""Start a background drain that outlives the hook."""

from __future__ import annotations

import subprocess
import sys


def spawn_drain(store_path: str, collection: str, *, wait: float = 10.0) -> None:
    subprocess.Popen(
        [sys.executable, "-m", "ai_houkai.cli", "--store", store_path,
         "--collection", collection, "spool", "drain", "--wait", f"{wait:g}"],
        start_new_session=True, close_fds=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
