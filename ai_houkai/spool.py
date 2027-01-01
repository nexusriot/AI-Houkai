"""A write-behind queue of small job files.

A client hook runs on every assistant turn, in a process that must start in
milliseconds and must not open a store that a server has open. So it only drops
a job file here; whichever process owns the store files it later
(:mod:`ai_houkai.memory_system.spool_drain`).

Two ``flock`` targets sit beside the jobs, both released by the kernel when
their holder dies, so nothing is ever left locked:

* ``drain.lock``: exclusive, held for one drain pass.
* ``presence.lock``: shared, held by every long-lived server for its lifetime.

Sessions waiting for a language model (``distill`` jobs) have a directory of
their own, which no drain looks at: reading one takes minutes
(:mod:`ai_houkai.memory_system.session_distill`).

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_houkai.sidecar import (quarantine, store_key, store_parent, write_json,
                               write_text)

try:
    import fcntl
except ImportError:  # pragma: no cover — Windows
    fcntl = None  # type: ignore[assignment]

SPOOL_ENV = "AI_HOUKAI_SPOOL"
KINDS = ("checkpoint", "transcript", "wakeup_refresh", "distill", "facts")
MAX_ATTEMPTS = 3
FAILED_TTL_DAYS = 30.0      # and of what waits for a model or a review
_NO_KEY = "0" * 16
_WAKEUP_HEAD = re.compile(r"<!-- ai-houkai wake-up, generated_at=(\d+) -->\n")

# Draining needs a lock that outlives no process, so only POSIX does it
# unattended.
AUTO_DRAIN = fcntl is not None


@dataclass
class SpoolJob:
    path: Path
    kind: str
    payload: dict[str, Any]
    created_at: float = 0.0
    attempts: int = 0
    dedupe_key: str | None = None
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def spool_root() -> Path:
    return Path(os.path.expanduser(os.environ.get(SPOOL_ENV) or "~/.ai_houkai/spool"))


def spool_dir(store_path: str | Path, collection: str) -> Path:
    return spool_root() / store_key(store_path, collection)


def _digest(dedupe_key: str | None) -> str:
    return hashlib.sha256(dedupe_key.encode()).hexdigest()[:16] if dedupe_key else _NO_KEY


def _job_files(directory: Path) -> list[str]:
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return []
    return sorted(n for n in names if n.endswith(".json") and not n.startswith("."))


def _lane(kind: str) -> str:
    return "distill" if kind == "distill" else "pending"


def has_pending(store_path: str | Path, collection: str) -> bool:
    return bool(_job_files(spool_dir(store_path, collection) / "pending"))


def enqueue(store_path: str | Path, collection: str, kind: str, payload: dict[str, Any],
            *, dedupe_key: str | None = None) -> Path | None:
    """Queue a job. Returns ``None`` when one with *dedupe_key* already waits,
    which is read off the file names without opening any job."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(KINDS)} — got {kind!r}")
    directory = spool_dir(store_path, collection) / _lane(kind)
    digest = _digest(dedupe_key)
    if dedupe_key and any(n.endswith(f"-{digest}.json") for n in _job_files(directory)):
        return None
    path = directory / f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}-{digest}.json"
    write_json(path, {"v": 1, "kind": kind, "created_at": time.time(), "attempts": 0,
                      "dedupe_key": dedupe_key, "payload": payload})
    return path


def load_job(path: Path) -> SpoolJob | None:
    """The job at *path*; ``None`` if it is gone, or unusable (then it is set
    aside where it is)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return SpoolJob(path=path, kind=str(raw["kind"]), payload=dict(raw["payload"]),
                        created_at=float(raw.get("created_at") or 0.0),
                        attempts=int(raw.get("attempts") or 0),
                        dedupe_key=raw.get("dedupe_key"), error=raw.get("error"), raw=raw)
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):
        quarantine(path)
        return None


def _jobs(store_path: str | Path, collection: str, state: str) -> list[SpoolJob]:
    directory = spool_dir(store_path, collection) / state
    jobs = [load_job(directory / name) for name in _job_files(directory)]
    return [j for j in jobs if j is not None]


def pending(store_path: str | Path, collection: str) -> list[SpoolJob]:
    """Waiting jobs, oldest first."""
    return _jobs(store_path, collection, "pending")


def waiting_sessions(store_path: str | Path, collection: str) -> list[SpoolJob]:
    """Finished sessions no model has read yet, oldest first."""
    return _jobs(store_path, collection, "distill")


def plans_dir(store_path: str | Path, collection: str) -> Path:
    """Where plans made from finished sessions wait for a review."""
    return spool_dir(store_path, collection) / "plans"


def plan_files(store_path: str | Path, collection: str) -> list[Path]:
    directory = plans_dir(store_path, collection)
    return [directory / name for name in _job_files(directory)]


def failed(store_path: str | Path, collection: str) -> list[SpoolJob]:
    """Jobs given up on, oldest first."""
    return _jobs(store_path, collection, "failed")


def record_failure(job: SpoolJob, error: str) -> bool:
    """Count a failed attempt; True when the job was given up on."""
    job.attempts += 1
    raw = {**job.raw, "attempts": job.attempts, "error": error}
    if job.attempts < MAX_ATTEMPTS:
        write_json(job.path, raw)
        return False
    write_json(job.path.parent.parent / "failed" / job.path.name, raw)
    job.path.unlink(missing_ok=True)
    return True


def retry_failed(store_path: str | Path, collection: str) -> int:
    """Queue every failed job again with a fresh count of attempts."""
    jobs = failed(store_path, collection)
    for job in jobs:
        write_json(job.path.parent.parent / _lane(job.kind) / job.path.name,
                   {**job.raw, "attempts": 0})
        job.path.unlink(missing_ok=True)
    return len(jobs)


def prune_failed(store_path: str | Path, collection: str, *,
                 now: float | None = None) -> int:
    """Drop failed jobs past their retention, and as old plans nobody reviewed
    and sessions no model came to read."""
    cutoff = (time.time() if now is None else now) - FAILED_TTL_DAYS * 86400
    dropped = 0
    for state in ("failed", "plans", "distill"):
        directory = spool_dir(store_path, collection) / state
        for name in _job_files(directory):
            try:
                if (directory / name).stat().st_mtime < cutoff:
                    (directory / name).unlink()
                    dropped += 1
            except FileNotFoundError:
                continue
    return dropped


class PresenceHandle:
    """A server's claim to be alive; closing it, or dying, gives it up."""

    def __init__(self, fd: int | None) -> None:
        self._fd = fd

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "PresenceHandle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def hold_presence(store_path: str | Path, collection: str) -> PresenceHandle:
    """Announce a server for this store until the handle is closed."""
    if fcntl is None:
        return PresenceHandle(None)
    path = spool_dir(store_path, collection) / "presence.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_SH)
    return PresenceHandle(fd)


def server_present(store_path: str | Path, collection: str) -> bool:
    """Whether some long-lived process has this store open."""
    path = spool_dir(store_path, collection) / "presence.lock"
    if fcntl is None or not path.exists():
        return False
    # A second look, because another process asking the same question holds the
    # lock for an instant.
    for wait in (0.05, 0.0):
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            time.sleep(wait)
        finally:
            os.close(fd)
    return True


def status(store_path: str | Path, collection: str) -> dict[str, Any]:
    """Queue length, failures, and who is around to drain it."""
    base = spool_dir(store_path, collection)
    waiting = _job_files(base / "pending")
    oldest = None
    if waiting:
        oldest = max(0.0, time.time() - int(waiting[0].split("-", 1)[0]) / 1e9)
    try:
        drained: float | None = (base / "drain.lock").stat().st_mtime
    except FileNotFoundError:
        drained = None
    return {"pending": len(waiting), "failed": len(_job_files(base / "failed")),
            "sessions_to_distill": len(_job_files(base / "distill")),
            "plans_to_review": len(_job_files(base / "plans")),
            "server_present": server_present(store_path, collection),
            "last_drain_at": drained, "oldest_age_seconds": oldest}


def wakeup_path(store_path: str | Path, collection: str) -> Path:
    """Where the start-of-session snapshot of a collection is kept."""
    return store_parent(store_path) / f"wakeup.{store_key(store_path, collection)}.md"


def project_wakeups_path(store_path: str | Path, collection: str) -> Path:
    """Where the same is kept for each project."""
    return store_parent(store_path) / f"wakeup.{store_key(store_path, collection)}.projects.json"


def write_snapshot(store_path: str | Path, collection: str, text: str, *,
                   projects: dict[str, str] | None = None, other: str = "") -> None:
    """Replace the snapshot; an empty *text* removes it.

    *projects* are the blocks of single projects and *other* is the one for a
    project not among them. Left out, nothing is kept per project.
    """
    path, each = wakeup_path(store_path, collection), project_wakeups_path(store_path, collection)
    now = int(time.time())
    if text and projects is not None:
        write_text(each, json.dumps({"generated_at": now, "projects": projects, "other": other},
                                    ensure_ascii=False))
    else:
        each.unlink(missing_ok=True)
    if text:
        write_text(path, f"<!-- ai-houkai wake-up, generated_at={now} -->\n{text}")
    else:
        path.unlink(missing_ok=True)


def remove_snapshot(store_path: str | Path, collection: str) -> None:
    """Forget the snapshots, which quote memories, until they are made again."""
    write_snapshot(store_path, collection, "")


def read_snapshot(store_path: str | Path, collection: str, *,
                  max_age: float, project: str | None = None) -> str:
    """The snapshot text, or ``""`` when absent, unmarked or too old.

    With *project*, the one made for it. Only when there are none per project,
    as after an upgrade, is it the one of everything.
    """
    if project is not None:
        try:
            kept = json.loads(project_wakeups_path(store_path, collection)
                              .read_text(encoding="utf-8"))
            if time.time() - kept["generated_at"] > max_age:
                return ""
            return str(kept["projects"].get(project.casefold(), kept["other"]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    try:
        raw = wakeup_path(store_path, collection).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    head = _WAKEUP_HEAD.match(raw)
    if head is None or time.time() - int(head.group(1)) > max_age:
        return ""
    return raw[head.end():]
