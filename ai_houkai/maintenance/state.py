"""Persistence for maintenance run history.

Saved as JSON at ~/.ai_houkai/maintenance.state.json (configurable).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ai_houkai.sidecar import store_key


def state_path_for(state_path: str | Path, store: Any) -> str:
    """Per-store state file derived from the configured *state_path*.

    Run history is a property of one collection in one store: a single
    shared file let whichever ticker ran first (the daemon on `ai_houkai`,
    say) stamp `last_decay_at`/`last_purge_at` for every other collection
    (each installer gives its client its own), which then never got decay,
    TTL purge or trash retention. The key is the resolved store path plus
    the collection name; the lock file follows the state file, so tickers
    of the same store still serialise.
    """
    if not str(state_path):
        return str(state_path)
    p = Path(state_path).expanduser()
    store_path = getattr(store, "path", None)
    collection = getattr(store, "collection_name", None)
    if not store_path or not collection:
        return str(p)
    key = store_key(store_path, collection)
    return str(p.with_name(f"{p.stem}.{key}{p.suffix or '.json'}"))


@dataclass
class MaintenanceState:
    last_decay_at: float | None = None      # Unix timestamp of last decay run
    last_reflect_at: float | None = None    # Unix timestamp of last reflect run
    last_purge_at: float | None = None      # Unix timestamp of last TTL purge
    last_backup_at: float | None = None     # Unix timestamp of last scheduled backup
    total_decayed: int = 0                  # cumulative memories pruned
    total_reflected: int = 0               # cumulative summaries created
    total_purged: int = 0                   # cumulative expired memories purged
    total_trash_purged: int = 0              # cumulative trashed memories past retention

    def save(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file in the same dir, then atomically rename, so a
        # crash mid-write can never leave a truncated/corrupt state file.
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(asdict(self), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: str | Path) -> "MaintenanceState":
        p = Path(path).expanduser()
        if not p.exists():
            return cls()
        # A corrupt/unreadable state file must not hard-stop the daemon: every
        # tick begins by loading state, so fall back to a fresh state instead.
        try:
            with open(p) as f:
                data: dict[str, Any] = json.load(f)
        except (json.JSONDecodeError, OSError, ValueError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        known = {k for k in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def next_run_at(self, last_at: float | None, interval: int, now: float | None = None) -> float:
        """Return the Unix timestamp when a job should next run.

        Pass the same ``now`` value used by the caller so there is no clock
        skew between the overdue check and the current time.
        """
        if last_at is None:
            t = now if now is not None else time.time()
            return t - 1                # never ran → immediately overdue
        return last_at + interval
