"""A cap on how many memories one collection holds.

Off by default. With one, a write that does not fit is refused, or makes room
by moving the least valuable memories to the trash. Room is made down to a mark
below the cap, so choosing what goes, which reads every row, is paid for once
per many writes.

The count and the write are not one step for other processes: two writers may
each find room for their batch and pass the cap by as much. The next write
corrects that.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Mapping

from .cards import CARD_TAG
from .decay import DecayEngine
from .models import Memory
from .validate import validate_choice

QUOTA_POLICIES = ("reject", "decay", "lru")
QUOTA_ACTOR = "quota"

__all__ = ["Eviction", "QUOTA_POLICIES", "QuotaExceededError", "QuotaMixin"]

_EVICT_TRIES = 5


class QuotaExceededError(RuntimeError):
    """The collection is full. Not a ``ValueError``: nothing is wrong with
    the request."""

    code = "quota_exceeded"

    def __init__(self, message: str, *, used: int, max: int, needed: int) -> None:
        super().__init__(message)
        self.used, self.max, self.needed = used, max, needed

    def to_dict(self) -> dict[str, Any]:
        return {"error": str(self), "code": self.code, "used": self.used, "max": self.max}


@dataclass(frozen=True)
class Eviction:
    """One memory that would go, and why."""

    id: str
    reason: str          # "expired" | "superseded" | the policy
    type: str
    value: float         # what it was ranked by; the lowest go first


def _setting(given: Any, env: str, default: Any) -> Any:
    return given if given is not None else os.environ.get(env) or default


class QuotaMixin:
    """The cap and what enforces it, mixed into :class:`MemoryStore`."""

    def _quota_setup(self, max_memories: int | None, policy: str | None, headroom: float,
                     protect_types: Collection[str], decay: Mapping[str, float] | None) -> None:
        limit = _setting(max_memories, "AI_HOUKAI_MAX_MEMORIES", 0)
        try:
            self._quota_max = int(limit)
        except (TypeError, ValueError):
            raise ValueError(f"max_memories must be a whole number, not {limit!r}") from None
        if self._quota_max < 0 or isinstance(limit, float) and limit != self._quota_max:
            raise ValueError(f"max_memories must be a whole number >= 0, not {limit!r}")
        self._quota_policy = _setting(policy, "AI_HOUKAI_QUOTA_POLICY", "reject")
        validate_choice(self._quota_policy, QUOTA_POLICIES, "quota_policy")
        if not 0 < headroom <= 1:
            raise ValueError("quota_headroom must be more than 0 and at most 1")
        self._quota_headroom = float(headroom)
        self._quota_protect = frozenset(protect_types)
        self._quota_engine = DecayEngine(self, **(decay or {}))  # type: ignore[arg-type]
        self._quota_waivers = threading.local()

    @contextmanager
    def _quota_waived(self) -> Iterator[None]:
        """Writes in the block are not counted: there is room for them already,
        or they put back what was here."""
        depth = getattr(self._quota_waivers, "depth", 0)
        self._quota_waivers.depth = depth + 1
        try:
            yield
        finally:
            self._quota_waivers.depth = depth

    @contextmanager
    def _room_for(self, n: int) -> Iterator[None]:
        """Make room for a batch before its first row: all of it is written, or
        none, and it does not evict itself."""
        self._make_room(n)
        with self._quota_waived():
            yield

    def _make_room(self, n: int, *, keep: Collection[str] = (), evict: bool | None = None) -> None:
        """See that *n* more rows fit, or raise :class:`QuotaExceededError`.

        *keep* names rows the operation still needs. *evict* overrides whether
        the policy may remove anything.
        """
        if not self._quota_max or not n or getattr(self._quota_waivers, "depth", 0):
            return
        used = self.collection.count()
        if used + n <= self._quota_max:
            return
        if evict is None:
            evict = self._quota_policy != "reject"
        if evict and n <= self._quota_max:
            # Another process may take the room before this one gets to it.
            for _ in range(_EVICT_TRIES):
                gone = self._evict_to(max(0, self._quota_mark() - n), keep)
                used = self.collection.count()
                if used + n <= self._quota_max or not gone:
                    break
        if used + n > self._quota_max:
            self._metric_calls["quota_rejected"] = self._metric_calls.get("quota_rejected", 0) + 1
            raise QuotaExceededError(
                f"collection {self.collection_name!r} holds {used} memories of at most "
                f"{self._quota_max}; there is no room for {n} more",
                used=used, max=self._quota_max, needed=n)

    def _quota_mark(self) -> int:
        """How many rows an eviction leaves."""
        return int(self._quota_max * self._quota_headroom)

    def eviction_plan(self, until: int | None = None, *,
                      keep: Collection[str] = ()) -> list[Eviction]:
        """What would go, first to last, to leave *until* memories (default:
        the mark below the cap), without removing anything.

        Expired memories go first, then superseded ones, then by the policy
        (``decay`` under ``reject``, which has no order of its own). Pinned
        memories, protected types, facts and source cards never go, so the plan
        may be too short.
        """
        self.flush_touches()
        target = self._quota_mark() if until is None else until
        if target < 0:
            raise ValueError("until must be >= 0")
        res = self.collection.get(include=["metadatas"])
        excess = len(res["ids"]) - target
        if excess <= 0:
            return []
        now = time.time()
        kept = frozenset(keep)
        ranked: list[tuple[tuple[int, float, float, str], Eviction]] = []
        for mid, meta in zip(res["ids"], res["metadatas"]):
            mem = self._record(mid, "", meta)
            if mid not in kept and not self._quota_protected(mem):
                stage, reason, value = self._quota_rank(mem, now)
                ranked.append(((stage, value, mem.importance, mid),
                               Eviction(mid, reason, mem.type, value)))
        ranked.sort(key=lambda r: r[0])
        return [eviction for _, eviction in ranked[:excess]]

    def _quota_protected(self, mem: Memory) -> bool:
        return bool(mem.pinned or mem.type in self._quota_protect or mem.fact_predicate
                    or CARD_TAG in mem.tags)

    def _quota_rank(self, mem: Memory, now: float) -> tuple[int, str, float]:
        if mem.expires_at and mem.expires_at <= now:
            return 0, "expired", mem.expires_at
        if mem.superseded_by:
            return 1, "superseded", mem.superseded_at
        if self._quota_policy == "lru":
            return 2, "lru", mem.last_accessed
        return 2, "decay", self._quota_engine.score(mem, now)

    def evict(self, until: int | None = None) -> list[Eviction]:
        """Carry out :meth:`eviction_plan`; returns what went.

        Expired memories are deleted, as :meth:`purge_expired` would; the rest
        go to the trash and can be restored from there.
        """
        if until is None and not self._quota_max:
            raise ValueError("no quota is set: say how many memories to leave")
        return self._evict_to(until, ())

    def _evict_to(self, until: int | None, keep: Collection[str]) -> list[Eviction]:
        self._refuse_if_read_only()
        plan = self.eviction_plan(until, keep=keep)
        with self._write_lock():
            rows = self.get_many(e.id for e in plan)
            plan = [e for e in plan if e.id in rows]
            expired = [rows[e.id] for e in plan if e.reason == "expired"]
            rest = [rows[e.id] for e in plan if e.reason != "expired"]
            with self.as_actor(QUOTA_ACTOR):
                self._forget_rows(expired)
                # A chunk of a source comes back, if it does, as a memory of
                # its own; the source's ledger finds its row gone and does not
                # file it again.
                self._trash_rows(rest, detach=True, actor=QUOTA_ACTOR)
        self._metric_calls["quota_evicted"] = self.quota_evicted + len(plan)
        return plan

    @property
    def quota_evicted(self) -> int:
        """How many memories this store object has evicted."""
        return self._metric_calls.get("quota_evicted", 0)

    def quota_status(self) -> dict[str, Any] | None:
        """The cap and how much of it is used; ``None`` without one."""
        if not self._quota_max:
            return None
        used = self.collection.count()
        return {"max": self._quota_max, "used": used,
                "pct": round(100 * used / self._quota_max, 1), "policy": self._quota_policy,
                "evicted_total": self.quota_evicted,
                "rejected_total": self._metric_calls.get("quota_rejected", 0),
                # Within a scope the cap is counted over that scope's rows.
                **({"scope": self._scope.as_dict()} if self._scope else {})}
