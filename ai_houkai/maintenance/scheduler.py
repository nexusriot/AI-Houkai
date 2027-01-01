"""MaintenanceScheduler — orchestrates decay and reflection on a schedule.

Usage (programmatic)
    from ai_houkai.maintenance import MaintenanceScheduler
    import threading

    stop = threading.Event()
    sched = MaintenanceScheduler(store, decay_every=86_400, reflect_every=604_800)

    # One-shot tick (great for cron):
    result = sched.tick()
    print(result.summary())

    # Blocking loop (runs until stop is set):
    sched.run_forever(stop)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # non-POSIX platform — ticks run unlocked
    fcntl = None  # type: ignore[assignment]

from ai_houkai.memory_system import DecayEngine, ReflectionEngine
from ai_houkai.backup import list_backups, prune_backups
from ai_houkai.maintenance.state import MaintenanceState
from ai_houkai.memory_system.backup import DEFAULT_DIR, store_id
from ai_houkai.memory_system.spool_drain import drain
from ai_houkai.memory_system.wakeup import refresh_snapshot
from ai_houkai.spool import prune_failed

logger = logging.getLogger(__name__)


@contextmanager
def _state_lock(state_path: str) -> Iterator[None]:
    """Exclusive cross-process lock guarding the load→run→save tick cycle.

    The daemon loop, a cron `houkai maintenance tick`, and the MCP
    maintenance_tick tool may all target the same state file; without the
    lock two concurrent tickers could both observe a job as due (double
    decay run) and the later save would clobber the earlier one's
    timestamps. A blocked ticker waits, re-loads the fresh state, and sees
    the job as no longer due."""
    if fcntl is None:
        yield
        return
    lock_path = Path(os.path.expanduser(state_path)).with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@dataclass
class TickResult:
    ran_decay: bool = False
    ran_reflect: bool = False
    ran_purge: bool = False
    decayed: int = 0
    reflected: int = 0
    purged: int = 0
    trash_purged: int = 0
    decay_error: str | None = None
    reflect_error: str | None = None
    purge_error: str | None = None
    # False when reflection ran in dry-run mode: `reflected` is then the
    # number of summaries that WOULD be created, not that were created.
    reflect_applied: bool = True
    # The hook queue is emptied on every tick, so it has no ran_ flag.
    spool_processed: int = 0
    spool_remaining: int = 0
    spool_error: str | None = None
    autolinked: int = 0
    autolink_error: str | None = None
    # Links found when the index of incoming links was built; None = not built.
    links_indexed: int | None = None
    links_error: str | None = None
    evicted: int = 0            # to get back under a cap
    quota_error: str | None = None
    ran_backup: bool = False
    backup_path: str | None = None   # None when a recent enough one was found
    backup_error: str | None = None
    ran_sync: bool = False
    synced: int = 0             # memories taken in, changed or deleted by it
    sync_error: str | None = None

    def summary(self) -> str:
        parts: list[str] = []
        if self.ran_decay:
            if self.decay_error:
                parts.append(f"decay FAILED: {self.decay_error}")
            else:
                parts.append(f"decay pruned {self.decayed}")
        if self.ran_reflect:
            if self.reflect_error:
                parts.append(f"reflect FAILED: {self.reflect_error}")
            elif not self.reflected:
                parts.append("reflect nothing to reflect")
            elif self.reflect_applied:
                parts.append(f"reflect created {self.reflected}")
            else:
                parts.append(f"reflect would create {self.reflected} (dry-run)")
        if self.ran_purge:
            if self.purge_error:
                parts.append(f"purge FAILED: {self.purge_error}")
            else:
                summary = f"purge removed {self.purged}"
                if self.trash_purged:
                    summary += f" (+{self.trash_purged} past trash retention)"
                parts.append(summary)
        if self.autolink_error:
            parts.append(f"auto-link FAILED: {self.autolink_error}")
        elif self.autolinked:
            parts.append(f"auto-link linked {self.autolinked}")
        if self.links_error:
            parts.append(f"link index FAILED: {self.links_error}")
        elif self.links_indexed is not None:
            parts.append(f"link index built ({self.links_indexed})")
        if self.quota_error:
            parts.append(f"quota FAILED: {self.quota_error}")
        elif self.evicted:
            parts.append(f"quota evicted {self.evicted}")
        if self.backup_error:
            parts.append(f"backup FAILED: {self.backup_error}")
        elif self.backup_path:
            parts.append(f"backup written to {self.backup_path}")
        if self.sync_error:
            parts.append(f"sync FAILED: {self.sync_error}")
        elif self.synced:
            parts.append(f"sync took in {self.synced}")
        if self.spool_error:
            parts.append(f"spool FAILED: {self.spool_error}")
        elif self.spool_processed:
            parts.append(f"spool filed {self.spool_processed}")
        return " | ".join(parts) if parts else "nothing to do"


class MaintenanceScheduler:
    """Runs DecayEngine and ReflectionEngine on configurable intervals.

    Parameters
    ----------
    store
        A MemoryStore instance to operate on.
    decay_every
        Seconds between decay runs.  None disables decay.
    reflect_every
        Seconds between reflection runs.  None disables reflection.
    tick_interval
        Seconds the run_forever loop sleeps between ticks.
    state_path
        Path to the JSON state file (tracks last-run timestamps and totals).
    decay_rate, min_score, protect_types, frequency_weight, utility_weight
        Forwarded to DecayEngine. ``frequency_weight`` > 0 makes
        frequently-recalled memories resist decay (0 = off).
    min_cluster_size
        Forwarded to ReflectionEngine.
    reflect_apply
        If False (default), reflection runs in dry-run mode (no writes).
        If True, reflection summaries are written to the store.
    reflect_consolidate
        Forwarded to ``ReflectionEngine.reflect(consolidate=…)`` when applying:
        ``False`` leaves source episodics untouched, ``True`` (default)
        soft-deletes them under the new summary, ``"hard"`` deletes them.
        Without consolidation a scheduled apply-mode reflection would create
        duplicate summaries for the same clusters on every run.
    summarizer
        Optional ``Callable[[list[Memory]], str]`` forwarded to
        ReflectionEngine (e.g. from ``build_summarizer("ollama:llama3.1")``).
        None → the built-in extractive summarizer.
    wakeup_token_budget
        Size of the start-of-session snapshot rewritten at the end of a tick.
    autolink_apply
        Link memories that share names whenever reflection runs. Off by default:
        the links are otherwise only proposed, for someone to review.
    links_reindex
        Index incoming links when a tick finds the collection unindexed.
    backup_every
        Seconds between backups of the whole store.  None (default) disables them.
    backup_keep, backup_dir
        How many scheduled backups of this store to keep, and where.
    sync_dir
        Folder to sync this store through on every tick.  None (default): none.
    """

    def __init__(
        self,
        store,
        decay_every: int | None = 86_400,
        reflect_every: int | None = 604_800,
        purge_every: int | None = 86_400,
        trash_ttl_days: float = 30.0,
        tick_interval: int = 300,
        state_path: str = "~/.ai_houkai/maintenance.state.json",
        decay_rate: float = 0.1,
        min_score: float = 0.05,
        protect_types: tuple[str, ...] = ("procedural",),
        frequency_weight: float = 0.0,
        min_cluster_size: int = 3,
        reflect_apply: bool = False,
        reflect_consolidate: bool | str = True,
        summarizer=None,
        wakeup_token_budget: int = 400,
        autolink_apply: bool = False,
        links_reindex: bool = True,
        backup_every: int | None = None,
        backup_keep: int = 7,
        backup_dir: str = DEFAULT_DIR,
        utility_weight: float = 0.0,
        sync_dir: str | None = None,
    ) -> None:
        self.store = store
        self.wakeup_token_budget = wakeup_token_budget
        self.autolink_apply = autolink_apply
        self.links_reindex = links_reindex
        self.backup_every = backup_every
        self.backup_keep = backup_keep
        self.backup_dir = backup_dir
        self.sync_dir = sync_dir
        self.decay_every = decay_every
        self.reflect_every = reflect_every
        self.purge_every = purge_every
        self.trash_ttl_days = trash_ttl_days
        self.tick_interval = tick_interval
        self.state_path = state_path
        self.decay_rate = decay_rate
        self.min_score = min_score
        self.protect_types = protect_types
        self.frequency_weight = frequency_weight
        self.utility_weight = utility_weight
        self.min_cluster_size = min_cluster_size
        self.reflect_apply = reflect_apply
        self.reflect_consolidate = reflect_consolidate
        self.summarizer = summarizer

    def tick(self, now: float | None = None) -> TickResult:
        """Run any overdue jobs and persist the updated state.

        Accepts an optional ``now`` timestamp so tests can step time without
        sleeping.  Each job is wrapped in try/except so one failure never
        prevents the other from running.  The whole load→run→save cycle
        holds a cross-process file lock, so concurrent tickers (daemon,
        cron, MCP tool) serialise instead of double-running jobs.
        """
        t = now if now is not None else time.time()
        with _state_lock(self.state_path):
            return self._tick_locked(t)

    def _tick_locked(self, t: float) -> TickResult:
        state = MaintenanceState.load(self.state_path)
        result = TickResult()
        # First, so a decay or reflection run sees what the hooks saved.
        self._drain_spool(result)
        self._index_links(result)
        # Before anything below deletes what a backup should still hold.
        self._backup(state, result, t)
        # And this before a decay, which goes by when a memory was last used
        # on any of the machines.
        self._sync(result)

        if self.decay_every is not None:
            next_at = state.next_run_at(state.last_decay_at, self.decay_every, now=t)
            if t >= next_at:
                result.ran_decay = True
                try:
                    engine = DecayEngine(
                        self.store,
                        decay_rate=self.decay_rate,
                        min_score=self.min_score,
                        protect_types=self.protect_types,
                        frequency_weight=self.frequency_weight,
                        utility_weight=self.utility_weight,
                    )
                    pruned = engine.prune(now=t)
                    result.decayed = len(pruned)
                    state.last_decay_at = t
                    state.total_decayed += result.decayed
                    logger.info("Decay: pruned %d memories", result.decayed)
                except Exception as exc:
                    result.decay_error = str(exc)
                    logger.exception("Decay run failed: %s", exc)

        if self.reflect_every is not None:
            next_at = state.next_run_at(state.last_reflect_at, self.reflect_every, now=t)
            if t >= next_at:
                result.ran_reflect = True
                result.reflect_applied = self.reflect_apply
                try:
                    engine = ReflectionEngine(
                        self.store,
                        min_cluster_size=self.min_cluster_size,
                        summarizer=self.summarizer,
                    )
                    created = engine.reflect(
                        dry_run=not self.reflect_apply,
                        consolidate=self.reflect_consolidate,
                    )
                    result.reflected = len(created)
                    # The schedule gates the WORK, not the writes: clustering
                    # is O(n²) and the summarizer may call an LLM, and both
                    # happen on a dry-run too. Stamp last_reflect_at whenever
                    # the job ran, or a dry-run-configured caller (daemon,
                    # MCP maintenance_tick) re-pays that cost on every tick.
                    # Totals still count persisted summaries only.
                    state.last_reflect_at = t
                    if self.reflect_apply:
                        state.total_reflected += result.reflected
                    logger.info(
                        "Reflect (%s): %d summaries",
                        "apply" if self.reflect_apply else "dry-run",
                        result.reflected,
                    )
                except Exception as exc:
                    result.reflect_error = str(exc)
                    logger.exception("Reflect run failed: %s", exc)
                if self.autolink_apply:
                    self._autolink(result)

        if self.purge_every is not None:
            next_at = state.next_run_at(state.last_purge_at, self.purge_every, now=t)
            if t >= next_at:
                result.ran_purge = True
                try:
                    purged = self.store.purge_expired(now=t)
                    result.purged = len(purged)
                    state.last_purge_at = t
                    state.total_purged += result.purged
                    logger.info("Purge: removed %d expired memories", result.purged)
                    # Trash retention rides the same tick. Without it a
                    # "recoverable delete" is really a permanent archive and the
                    # trash file grows forever. 0 days disables it, and is not
                    # read as "purge everything".
                    if self.trash_ttl_days > 0:
                        dropped = self.store.trash_purge_expired(
                            self.trash_ttl_days, now=t)
                        result.trash_purged = dropped
                        state.total_trash_purged += dropped
                        if dropped:
                            logger.info(
                                "Purge: dropped %d trashed memories past the "
                                "%s-day retention", dropped, self.trash_ttl_days)
                except Exception as exc:
                    result.purge_error = str(exc)
                    logger.exception("Purge run failed: %s", exc)

        self._keep_quota(result)
        state.save(self.state_path)
        try:
            refresh_snapshot(self.store, token_budget=self.wakeup_token_budget)
        except Exception as exc:
            logger.exception("Wake-up snapshot failed: %s", exc)
        return result

    def _autolink(self, result: TickResult) -> None:
        try:
            plan = self.store.plan_autolinks()
            result.autolinked = self.store.apply_autolinks(plan)["applied"]
        except Exception as exc:
            result.autolink_error = str(exc)
            logger.exception("Auto-linking failed: %s", exc)

    def _index_links(self, result: TickResult) -> None:
        if not self.links_reindex:
            return
        try:
            if not self.store.read_only and not self.store.links_status()["indexed"]:
                result.links_indexed = self.store.links_reindex().edges
        except Exception as exc:
            result.links_error = str(exc)
            logger.exception("Indexing links failed: %s", exc)

    def _backup(self, state: MaintenanceState, result: TickResult, t: float) -> None:
        if self.backup_every is None or t < state.next_run_at(
                state.last_backup_at, self.backup_every, now=t):
            return
        result.ran_backup = True
        try:
            # Each collection has a schedule of its own, and a backup holds all
            # of them: the first to be due makes it.
            mine = store_id(self.store.path)
            recent = [b for b in list_backups(self.backup_dir)
                      if b.state == "ok" and b.auto and b.store_id == mine
                      and 0 <= t - b.created_at < self.backup_every]
            if recent:
                state.last_backup_at = recent[0].created_at
                return
            result.backup_path = str(self.store.backup(self.backup_dir, auto=True).path)
            state.last_backup_at = t
            prune_backups(self.backup_dir, self.store.path, self.backup_keep, auto_only=True)
        except Exception as exc:
            result.backup_error = str(exc)
            logger.exception("Backup failed: %s", exc)

    def _sync(self, result: TickResult) -> None:
        if not self.sync_dir:
            return
        result.ran_sync = True
        try:
            report = self.store.sync_with(self.sync_dir)
            result.synced = report.added + report.updated + report.deleted
        except Exception as exc:
            result.sync_error = str(exc)
            logger.exception("Sync failed: %s", exc)

    def _keep_quota(self, result: TickResult) -> None:
        """Writes keep to the cap; this is for one that was lowered since."""
        try:
            quota = self.store.quota_status()
            if quota and quota["policy"] != "reject" and quota["used"] > quota["max"]:
                result.evicted = len(self.store.evict())
        except Exception as exc:
            result.quota_error = str(exc)
            logger.exception("Eviction failed: %s", exc)

    def _drain_spool(self, result: TickResult) -> None:
        try:
            done = drain(self.store, token_budget=self.wakeup_token_budget)
            result.spool_processed = done.processed
            result.spool_remaining = done.remaining
            result.spool_error = "; ".join(done.errors) or None
            prune_failed(self.store.path, self.store.collection_name)
        except Exception as exc:
            result.spool_error = str(exc)
            logger.exception("Spool drain failed: %s", exc)

    def run_forever(self, stop: threading.Event) -> None:
        """Block and tick every tick_interval seconds until stop is set.

        Install a SIGTERM handler before calling this in a daemon process.
        """
        logger.info(
            "Maintenance scheduler started (decay_every=%s, reflect_every=%s, tick=%ss)",
            f"{self.decay_every}s" if self.decay_every else "off",
            f"{self.reflect_every}s" if self.reflect_every else "off",
            self.tick_interval,
        )
        while not stop.is_set():
            try:
                result = self.tick()
                if (result.ran_decay or result.ran_reflect or result.ran_purge
                        or result.links_indexed is not None or result.links_error
                        or result.spool_processed or result.spool_error):
                    logger.info("Tick: %s", result.summary())
            except Exception as exc:
                logger.exception("Unexpected error in tick: %s", exc)
            stop.wait(timeout=self.tick_interval)
        logger.info("Maintenance scheduler stopped.")
