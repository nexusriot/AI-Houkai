"""The block a new session starts with.

Built from metadata filters alone: nothing here embeds or searches, so it can
be rebuilt after every drain and read back by a hook in milliseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ai_houkai.spool import write_snapshot

from .cards import CARD_TAG
from .decay import DecayEngine
from .diary import DIARY_SCHEME
from .projects import in_project, project_key, projects_of
from .trust import TRUST_LEVELS, TrustLevel, trust_rank
from .validate import validate_choice

if TYPE_CHECKING:
    from .store import Memory, MemoryStore, PackResult

IDENTITY_CHARS = 1200
KNOWLEDGE_LIMIT = 20
SCAN_LIMIT = 2000
PROJECT_LIMIT = 100          # projects with a snapshot of their own
_NO_PROJECT = "\n"           # a name no tag can hold
HEADER = "## What you remember"


def _identity() -> str:
    try:
        text = (Path.home() / ".ai_houkai" / "identity.md").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text.strip()[:IDENTITY_CHARS]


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


@dataclass
class _Rows:
    """What may appear in a wake-up block, read once for all projects."""

    pinned: "list[Memory]"
    knowledge: "list[tuple[str, dict[str, Any], frozenset[str]]]" = field(default_factory=list)
    diary: "list[tuple[str, dict[str, Any], frozenset[str]]]" = field(default_factory=list)

    def projects(self) -> list[str]:
        """The projects named, the ones last written to first."""
        last: dict[str, float] = {}
        seen = [(projects_of(m.tags), m.created_at) for m in self.pinned]
        seen += [(named, float(meta.get("created_at", 0.0)))
                 for _, meta, named in (*self.knowledge, *self.diary)]
        for named, created in seen:
            for name in named:
                last[name] = max(created, last.get(name, 0.0))
        return sorted(last, key=lambda name: (-last[name], name))[:PROJECT_LIMIT]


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
        *min_trust* is included. *project* leaves out memories tagged
        ``project:<name>`` for different ones only, pinned or not.
        """
        if token_budget < 0:
            raise ValueError("token_budget must be >= 0")
        validate_choice(min_trust, TRUST_LEVELS, "min_trust")
        return self._wakeup_for(self._wakeup_rows(trust_rank(min_trust)),
                                project or None, token_budget)

    def _wakeup_for(self, rows: "_Rows", project: str | None,
                    token_budget: int) -> "PackResult":
        pinned = [m for m in rows.pinned if in_project(m.tags, project)]
        standing = [m for m in pinned if trust_rank(m.trust) == 0]
        noted = [m for m in pinned if trust_rank(m.trust) > 0]
        known, latest = self._wakeup_candidates(rows, project)
        return self._assemble_wakeup(token_budget, standing, noted, known, latest)

    def _wakeup_rows(self, floor: int) -> "_Rows":
        """Everything a wake-up block may be made of, for whatever project."""
        now = time.time()
        res = self.collection.get(include=["metadatas"])
        rows = _Rows([m for m in self._pinned_memories() if trust_rank(m.trust) <= floor])
        for mid, meta in zip(res["ids"], res["metadatas"]):
            until = float(meta.get("valid_until", 0.0))
            expires = float(meta.get("expires_at", 0.0))
            if (meta.get("superseded_by") or trust_rank(str(meta.get("trust", ""))) > floor
                    or 0 < expires <= now or 0 < until <= now
                    or float(meta.get("valid_from", 0.0)) > now):
                continue
            tags = str(meta.get("tags", "")).split(",")
            row = (mid, meta, projects_of(tags))
            if str(meta.get("source", "")).startswith(DIARY_SCHEME):
                rows.diary.append(row)
            elif meta.get("type") != "episodic" and not meta.get("pinned") \
                    and CARD_TAG not in tags:
                rows.knowledge.append(row)
        return rows

    def _wakeup_candidates(
        self, rows: "_Rows", project: str | None,
    ) -> "tuple[list[tuple[Memory, float]], Memory | None]":
        now = time.time()
        key = None if project is None else project_key(project)

        def fits(named: frozenset[str]) -> bool:
            return key is None or not named or key in named

        knowledge = [(mid, meta) for mid, meta, named in rows.knowledge if fits(named)]
        latest = max(((float(meta.get("created_at", 0.0)), mid)
                      for mid, meta, named in rows.diary if fits(named)),
                     key=lambda p: p[0], default=None)
        knowledge.sort(key=lambda p: float(p[1].get("created_at", 0.0)), reverse=True)
        decay = DecayEngine(self)
        ranked = sorted(((mid, decay.score(self._record(mid, "", meta), now))
                         for mid, meta in knowledge[:SCAN_LIMIT]),
                        key=lambda p: (-p[1], p[0]))[:KNOWLEDGE_LIMIT]
        wanted = [mid for mid, _ in ranked] + ([latest[1]] if latest else [])
        if not wanted:
            return [], None
        found = self.collection.get(ids=wanted, include=["documents", "metadatas"])
        mems = {i: self._record(i, d, m) for i, d, m in
                zip(found["ids"], found["documents"], found["metadatas"])}
        return ([(mems[mid], score) for mid, score in ranked if mid in mems],
                mems.get(latest[1]) if latest else None)


def refresh_snapshot(store: "MemoryStore", *, token_budget: int = 400) -> None:
    """Rewrite the snapshots the session-start hook reads: one of everything,
    one for each project, and one for a project nothing is known about yet."""
    rows = store._wakeup_rows(trust_rank("reported"))

    def text(project: str | None) -> str:
        return store._wakeup_for(rows, project, token_budget).text

    write_snapshot(store.path, store.collection_name, text(None),
                   projects={name: text(name) for name in rows.projects()},
                   other=text(_NO_PROJECT))
