"""The block a new session starts with.

Built from metadata filters alone: nothing here embeds or searches, so it can
be rebuilt after every drain and read back by a hook in milliseconds.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ai_houkai.spool import write_snapshot

from .cards import CARD_TAG
from .decay import DecayEngine
from .diary import DIARY_SCHEME
from .trust import TRUST_LEVELS, TrustLevel, trust_rank
from .validate import validate_choice

if TYPE_CHECKING:
    from .store import Memory, MemoryStore, PackResult

IDENTITY_CHARS = 1200
KNOWLEDGE_LIMIT = 20
SCAN_LIMIT = 2000
HEADER = "## What you remember"


def _identity() -> str:
    try:
        text = (Path.home() / ".ai_houkai" / "identity.md").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text.strip()[:IDENTITY_CHARS]


def _in_project(tags: Iterable[str], project: str | None) -> bool:
    named = [t for t in tags if t.startswith("project:")]
    return project is None or not named or f"project:{project}" in named


def _clip_entry(text: str, budget: int, count_fn: Callable[[str], int]) -> str:
    """The head of a diary entry and as many of its last lines as fit."""
    if count_fn(text) <= budget:
        return text
    head, *lines = text.split("\n")
    kept: list[str] = []
    for line in reversed(lines):
        if count_fn("\n".join([head, "…", line, *kept])) > budget:
            break
        kept.insert(0, line)
    clipped = "\n".join([head, "…", *kept])
    return clipped if count_fn(clipped) <= budget else ""


class WakeupMixin:
    """Start-of-session context, mixed into :class:`MemoryStore`."""

    def wakeup_pack(self, *, token_budget: int = 400,
                    min_trust: TrustLevel = "reported",
                    project: str | None = None) -> "PackResult":
        """Who the user is, their standing instructions, and what still matters.

        In order: ``~/.ai_houkai/identity.md``, pinned trusted memories, other
        pinned memories, the strongest non-episodic memories, and the latest
        diary entry. The first two are the user's own words and are not charged
        to *token_budget*; the rest is fenced as recalled data. Nothing below
        *min_trust* is included. *project* leaves out memories tagged for a
        different one.
        """
        if token_budget < 0:
            raise ValueError("token_budget must be >= 0")
        validate_choice(min_trust, TRUST_LEVELS, "min_trust")
        floor = trust_rank(min_trust)
        pinned = [m for m in self._pinned_memories() if trust_rank(m.trust) <= floor]
        standing = [m for m in pinned if trust_rank(m.trust) == 0]
        noted = [m for m in pinned if trust_rank(m.trust) > 0 and _in_project(m.tags, project)]
        known, latest = self._wakeup_candidates(floor, project)
        return self._assemble_wakeup(token_budget, standing, noted, known, latest)

    def _wakeup_candidates(
        self, floor: int, project: str | None,
    ) -> "tuple[list[tuple[Memory, float]], Memory | None]":
        now = time.time()
        res = self.collection.get(include=["metadatas"])
        knowledge: list[tuple[str, dict[str, Any]]] = []
        latest: tuple[float, str] | None = None
        for mid, meta in zip(res["ids"], res["metadatas"]):
            until = float(meta.get("valid_until", 0.0))
            expires = float(meta.get("expires_at", 0.0))
            if (meta.get("superseded_by") or trust_rank(str(meta.get("trust", ""))) > floor
                    or 0 < expires <= now or 0 < until <= now
                    or float(meta.get("valid_from", 0.0)) > now):
                continue
            tags = str(meta.get("tags", "")).split(",")
            created = float(meta.get("created_at", 0.0))
            if str(meta.get("source", "")).startswith(DIARY_SCHEME):
                if _in_project(tags, project) and (latest is None or created > latest[0]):
                    latest = (created, mid)
            elif meta.get("type") != "episodic" and not meta.get("pinned") \
                    and CARD_TAG not in tags \
                    and _in_project(tags, project):
                knowledge.append((mid, meta))
        knowledge.sort(key=lambda p: float(p[1].get("created_at", 0.0)), reverse=True)
        decay = DecayEngine(self)
        ranked = sorted(((mid, decay.score(self._record(mid, "", meta), now))
                         for mid, meta in knowledge[:SCAN_LIMIT]),
                        key=lambda p: (-p[1], p[0]))[:KNOWLEDGE_LIMIT]
        wanted = [mid for mid, _ in ranked] + ([latest[1]] if latest else [])
        if not wanted:
            return [], None
        rows = self.collection.get(ids=wanted, include=["documents", "metadatas"])
        mems = {i: self._record(i, d, m) for i, d, m in
                zip(rows["ids"], rows["documents"], rows["metadatas"])}
        return ([(mems[mid], score) for mid, score in ranked if mid in mems],
                mems.get(latest[1]) if latest else None)


def refresh_snapshot(store: "MemoryStore", *, token_budget: int = 400) -> None:
    """Rewrite the snapshot the session-start hook reads."""
    write_snapshot(store.path, store.collection_name,
                   store.wakeup_pack(token_budget=token_budget).text)
