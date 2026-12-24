"""An agent's diary, and one call that files a session's worth of memories.

A diary entry is an ordinary episodic memory with ``source="diary:<agent>"``,
so it is searchable, it decays, and reflection condenses a run of them.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from .textmath import _similar_to
from .trust import TrustLevel

if TYPE_CHECKING:
    from .store import Memory, RememberItem

__all__ = ["CheckpointResult", "DiaryMixin"]

DIARY_SCHEME = "diary:"
_DIARY_FIELDS = {"agent", "entry", "topic", "project", "importance", "idempotency_key"}


@dataclass
class CheckpointResult:
    added: int = 0
    duplicates: int = 0
    ids: list[str] = field(default_factory=list)    # one per item stored or matched
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    diary_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _agent_name(agent: str) -> str:
    name = re.sub(r"[^a-z0-9._-]+", "-", str(agent).strip().lower()).strip("-")
    if not name:
        raise ValueError("agent must contain at least one letter or digit")
    return name


def _idem_key(agent: str, key: str) -> str:
    return hashlib.sha256(f"{agent}\n{key}".encode()).hexdigest()[:32]


class DiaryMixin:
    """Diary and checkpoint methods, mixed into :class:`MemoryStore`."""

    def diary_write(
        self, agent: str, entry: str, *,
        topic: str | None = None,
        project: str | None = None,
        importance: float | None = None,
        trust: TrustLevel = "trusted",
        idempotency_key: str | None = None,
    ) -> tuple["Memory", bool]:
        """Append an entry; returns it and whether it was newly written.

        A repeated *idempotency_key* for the same agent returns the entry it
        wrote the first time. Without a key every call writes, even when the
        text is one the store has seen.
        """
        mem, new = self._build_diary(agent, entry, topic, project, importance, trust,
                                     idempotency_key)
        if new:
            self._add_built([mem])
        return mem, new

    def _build_diary(
        self, agent: str, entry: str, topic: str | None = None, project: str | None = None,
        importance: float | None = None, trust: TrustLevel = "trusted",
        idempotency_key: str | None = None,
    ) -> tuple["Memory", bool]:
        """The memory for an entry still to be written, or the one written for
        its *idempotency_key* before."""
        name = _agent_name(agent)
        idem = _idem_key(name, idempotency_key) if idempotency_key else ""
        if idem:
            res = self.collection.get(where={"idem_key": idem},
                                      include=["documents", "metadatas"])
            if res["ids"]:
                return self._record(res["ids"][0], res["documents"][0],
                                    res["metadatas"][0]), False
        tags = ["diary", f"agent:{name}"]
        if project:
            tags.append(f"project:{project}")
        if topic:
            tags.append(f"topic:{topic}")
        mem = self._build_memory(entry, "episodic", tags, importance,
                                 DIARY_SCHEME + name, trust=trust)
        mem.idem_key = idem
        return mem, True

    def diary_read(self, agent: str, *, last_n: int = 10,
                   project: str | None = None,
                   since: float | None = None) -> list["Memory"]:
        """An agent's latest entries, newest first."""
        if last_n < 0:
            raise ValueError("last_n must be >= 0")
        now = time.time()
        res = self.collection.get(where={"source": DIARY_SCHEME + _agent_name(agent)},
                                  include=["documents", "metadatas"])
        mems = [self._record(i, d, m) for i, d, m in
                zip(res["ids"], res["documents"], res["metadatas"])]
        mems = [m for m in mems if not m.superseded_by
                and not (m.expires_at and m.expires_at <= now)
                and (project is None or f"project:{project}" in m.tags)
                and (since is None or m.created_at >= since)]
        mems.sort(key=lambda m: m.created_at, reverse=True)
        return mems[:last_n]

    def checkpoint(
        self, items: "Iterable[str | RememberItem | Mapping[str, Any]]", *,
        diary: Mapping[str, Any] | None = None,
        dedup_threshold: float = 0.90,
    ) -> CheckpointResult:
        """Store several memories and one diary entry in a single call.

        An item the store already has, exactly or at least *dedup_threshold*
        similar, only counts as a recall of the existing memory. One that seems
        to contradict a memory is stored and reported, never resolved. A bad
        item is reported in ``errors`` and does not stop the others.

        *diary* is ``{agent, entry, topic?, project?, importance?,
        idempotency_key?}``.
        """
        if not 0.0 <= dedup_threshold <= 1.0:
            raise ValueError("dedup_threshold must be between 0 and 1")
        out = CheckpointResult()
        note, refused = None, []
        if diary is not None:
            try:
                unknown = set(diary) - _DIARY_FIELDS
                if unknown:
                    raise ValueError(f"unknown diary field(s): {sorted(unknown)}")
                fields = dict(diary)
                mem, new = self._build_diary(fields.pop("agent", ""),
                                             fields.pop("entry", ""), **fields)
                out.diary_id = mem.id
                note = mem if new else None
            except (ValueError, TypeError) as exc:
                refused = [{"index": None, "error": f"diary: {exc}"}]
        self._checkpoint_items(items, dedup_threshold, out, note)
        # Items are judged in bulk, so what each step found is out of order.
        out.errors.sort(key=lambda e: e["index"])
        out.errors += refused
        return out

    def _checkpoint_items(self, items: Iterable[Any], threshold: float,
                          out: CheckpointResult, note: "Memory | None") -> None:
        """Store what is new among *items*, and *note* with it."""
        built: list[tuple[int, Any]] = []
        for index, item in enumerate(items):
            try:
                built.append((index, self._build_memory(**self._coerce_item(item))))
            except (ValueError, TypeError) as exc:
                out.errors.append({"index": index, "error": str(exc)})
        same = self._find_by_content_hashes([m.content_hash for _, m in built])
        texts: dict[str, Any] = {m.content_hash: m for _, m in reversed(built)
                                 if m.content_hash not in same}
        scan = list(texts.values())
        # By text rather than by id: a repeated item shares them.
        embedded = {m.content_hash: m.text for m in [*scan, *([note] if note else [])]}
        vectors = dict(zip(embedded, self._document_vectors(list(embedded.values()))
                           if embedded else ()))
        row_of = {digest: row for row, digest in enumerate(vectors)}
        similar_to = _similar_to(list(vectors.values()))
        near = {m.content_hash: rows for m, rows in self._nearest_rows(
            scan, {m.id: vectors[m.content_hash] for m in scan})}

        added: list[Any] = []
        touched: dict[str, Any] = {}
        for index, mem in built:
            twin, found = same.get(mem.content_hash), []
            if twin is None:
                # Items of this call are not in the store yet, so they are
                # compared here, as if each had been written before the next.
                rows = near[mem.content_hash]
                if added:
                    found_in = similar_to(row_of[mem.content_hash])
                    rows = rows + [(m, sim) for m in added
                                   if (sim := found_in[row_of[m.content_hash]]) >= threshold]
                rows.sort(key=lambda r: -r[1])
                try:
                    found = self._conflicts_among(mem, rows, threshold, self._contradiction_fn)
                except (ValueError, TypeError) as exc:
                    out.errors.append({"index": index, "error": str(exc)})
                    continue
                twin = next((c.b for c in found if c.kind == "duplicate"), None)
            if twin is not None:
                touched.setdefault(twin.id, twin)
                out.duplicates += 1
                out.ids.append(twin.id)
                continue
            added.append(mem)
            same[mem.content_hash] = mem
            out.added += 1
            out.ids.append(mem.id)
            out.conflicts += [{"id": mem.id, "other_id": c.b.id, "other_text": c.b.text[:200],
                               "similarity": round(c.similarity, 4), "reason": c.reason}
                              for c in found]
        if note is not None:
            added.append(note)
        if added:
            self._add_built(added, [vectors[m.content_hash] for m in added])
        self._touch_many(list(touched.values()))
