"""File the jobs that client hooks queued (see :mod:`ai_houkai.spool`)."""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, ContextManager

from ai_houkai import spool
from ai_houkai.sidecar import exclusive_lock
from ai_houkai.transcripts import normalize_transcript

from .identity import EmbedderMismatchError
from .session_distill import file_facts
from .wakeup import refresh_snapshot

if TYPE_CHECKING:
    from .store import MemoryStore

log = logging.getLogger(__name__)

# What one background pass may do, so a tool call never waits long behind it.
PASS_JOBS = 20
PASS_CHUNKS = 32
SHUTDOWN_SECONDS = 5.0
HOOK_IMPORTANCE = 0.4


@dataclass
class DrainResult:
    processed: int = 0        # jobs finished
    remaining: int = 0        # jobs still waiting
    failed: int = 0           # jobs given up on in this pass
    chunks_ingested: int = 0
    errors: list[str] = field(default_factory=list)
    skipped: bool = False     # another process is draining, or this one may not

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _run_job(store: "MemoryStore", job: spool.SpoolJob, max_chunks: int | None,
             result: DrainResult) -> bool:
    """Do one job; False when it needs another pass."""
    payload = job.payload
    if job.kind == "checkpoint":
        with store.as_actor("hook"):
            store.diary_write(
                payload["agent"], payload["entry"], topic=payload.get("topic"),
                project=payload.get("project"), importance=HOOK_IMPORTANCE,
                trust="reported", idempotency_key=payload.get("idempotency_key"))
    elif job.kind == "transcript":
        transcript = normalize_transcript(Path(payload["path"]).read_bytes(),
                                          hint=payload.get("format_hint"))
        res = store.ingest_transcript(transcript, max_chunks=max_chunks)
        result.chunks_ingested += res.added
        return res.complete
    elif job.kind == "facts":
        file_facts(store, payload)
    elif job.kind != "wakeup_refresh":
        raise ValueError(f"unknown job kind {job.kind!r}")
    return True


def drain(store: "MemoryStore", *, max_jobs: int | None = None,
          max_chunks: int | None = None, deadline: float | None = None,
          kinds: Collection[str] | None = None,
          store_lock: ContextManager | None = None,
          token_budget: int = 400) -> DrainResult:
    """One pass over the queue, oldest job first.

    Never waits: when another process is draining, it returns ``skipped``.
    *max_chunks* bounds the transcript chunks embedded in this pass and
    *deadline* its length in seconds; what is left stays queued. *store_lock*
    is taken around each job, not the whole pass.
    """
    result = DrainResult()
    base = spool.spool_dir(store.path, store.collection_name)
    if store.read_only or not base.exists():
        result.skipped = store.read_only
        return result
    stop_at = None if deadline is None else time.monotonic() + deadline
    guard = store_lock or nullcontext()
    with exclusive_lock(base / "drain.lock", blocking=False) as held:
        if not held:
            result.skipped = True
            return result
        jobs = [j for j in spool.pending(store.path, store.collection_name)
                if kinds is None or j.kind in kinds]
        chunks_left = max_chunks
        for job in jobs:
            if (max_jobs is not None and result.processed >= max_jobs) or \
                    (stop_at is not None and time.monotonic() >= stop_at):
                break
            if job.kind == "transcript" and chunks_left is not None and chunks_left <= 0:
                continue
            before = result.chunks_ingested
            try:
                with guard:
                    finished = _run_job(store, job, chunks_left, result)
            except EmbedderMismatchError as exc:
                # The store's problem, not the job's: keep the queue intact.
                result.errors.append(str(exc))
                break
            except Exception as exc:  # noqa: BLE001 — one bad job must not block the rest
                log.warning("spool job %s failed: %s", job.path.name, exc)
                result.errors.append(f"{job.kind}: {exc}")
                result.failed += spool.record_failure(job, f"{type(exc).__name__}: {exc}")
                continue
            if chunks_left is not None:
                chunks_left -= result.chunks_ingested - before
            if finished:
                job.path.unlink(missing_ok=True)
                result.processed += 1
        os.utime(base / "drain.lock")
        if result.processed:
            with guard:
                refresh_snapshot(store, token_budget=token_budget)
    result.remaining = spool.status(store.path, store.collection_name)["pending"]
    return result


class SpoolService:
    """Presence and background draining for a long-lived server.

    *store_lock* is the lock the server holds around its own use of the store.
    """

    def __init__(self, store: "MemoryStore", store_lock: ContextManager, *,
                 interval: float = 30.0, token_budget: int = 400) -> None:
        self.store = store
        self._lock = store_lock
        self._interval = interval
        self._budget = token_budget
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._presence: spool.PresenceHandle | None = None

    def start(self) -> "SpoolService":
        self._presence = spool.hold_presence(self.store.path, self.store.collection_name)
        if spool.AUTO_DRAIN and not self.store.read_only:
            self._thread = threading.Thread(target=self._loop, name="spool-drain",
                                            daemon=True)
            self._thread.start()
        return self

    def _loop(self) -> None:
        # Checked at once, then on the interval: a job may have been waiting
        # since before this server started.
        while True:
            self.run_once()
            if self._stop.wait(self._interval):
                return

    def run_once(self) -> DrainResult | None:
        try:
            if not spool.has_pending(self.store.path, self.store.collection_name):
                return None
            return drain(self.store, max_jobs=PASS_JOBS, max_chunks=PASS_CHUNKS,
                         store_lock=self._lock, token_budget=self._budget)
        except Exception:  # noqa: BLE001 — never take the server down
            log.exception("spool drain failed")
            return None

    def close(self) -> None:
        """Stop, file waiting checkpoints within a few seconds, and leave."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(SHUTDOWN_SECONDS)
            if not self._thread.is_alive():
                try:
                    drain(self.store, kinds=("checkpoint",), deadline=SHUTDOWN_SECONDS,
                          store_lock=self._lock, token_budget=self._budget)
                except Exception:  # noqa: BLE001 — the jobs stay queued
                    log.exception("spool drain at shutdown failed")
            self._thread = None
        if self._presence is not None:
            self._presence.close()
            self._presence = None
