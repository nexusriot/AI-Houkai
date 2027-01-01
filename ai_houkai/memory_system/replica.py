"""What two copies of a collection agree on: versions, and how they merge.

Nothing here touches a store. A :class:`Replica` is the whole state of one
copy: its rows, the version of each part of each row, and what was deleted. Any
two can be merged, in any order and any number of times, and copies that have
seen the same changes end up the same.

A version is ``[ts, by, dots]``: when it was written and by which replica, and
the change or changes it is made of, as ``{replica: number}``. What a replica
has *seen* is the highest number it knows of each. So when one copy has seen all
the changes in the other's version and holds another one, its own is the newer;
when neither has, the two were made without knowledge of each other, and
:func:`_merge_part` decides.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

CONFLICT_TAG = "sync-conflict"

# The parts of a row that are versioned on their own, so that a tag added on
# one machine and a text corrected on another both survive. Trust goes with the
# text: a label must never end up on a text it was not given to.
PARTS: dict[str, tuple[str, ...]] = {
    "body": ("text", "type", "source", "trust", "polarity", "entities", "anchors",
             "created_at", "content_hash", "chunk_index", "idem_key", "fact_subject",
             "fact_predicate", "fact_object", "owner_id", "agent_id", "session_id"),
    "tags": ("tags",),
    "links": ("links",),
    "standing": ("importance", "pinned", "expires_at"),
    "valid": ("valid_from", "valid_until"),
    "superseded": ("superseded_by", "superseded_at"),
    "feedback": ("fb_pos", "fb_neg", "fb_at"),
}
# Counted on each machine; the higher number holds.
COUNTED = ("last_accessed", "access_count")
_DIGEST = 12
_DERIVED = ("content_hash",)
REPLICA_ID = re.compile(r"[0-9a-f]{16}")
_COPIES = uuid.UUID("5f0c2b0e-6f0b-5b5e-9a53-0d1b6f6a7c11")

Dots = dict[str, int]
Version = list  # [ts, by, Dots]


def covered(dots: Mapping[str, int], seen: Mapping[str, int]) -> bool:
    """Whether a replica that has *seen* this much knows all of *dots*."""
    return all(seen.get(replica, 0) >= n for replica, n in dots.items())


def _join(a: Mapping[str, int], b: Mapping[str, int]) -> Dots:
    return {r: max(a.get(r, 0), b.get(r, 0)) for r in sorted({*a, *b})}


def _plain(value: Any) -> Any:
    """*value* as it is compared: a database may change the last digit of a
    number, and the order of a list of tags says nothing."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.12g}"
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return sorted({json.dumps(_plain(v), sort_keys=True) for v in value})
    return value


def part_digest(row: Mapping[str, Any], part: str) -> str:
    said = {name: _plain(row[name]) for name in PARTS[part]
            if name not in _DERIVED and row.get(name) not in (None, "", [])}
    raw = json.dumps(said, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:_DIGEST]


def row_digest(row: Mapping[str, Any]) -> str:
    """The digests of a row's parts, one after the other."""
    return "".join(part_digest(row, part) for part in PARTS)


def changed_parts(was: str, now: str) -> list[str]:
    return [part for i, part in enumerate(PARTS)
            if was[i * _DIGEST:(i + 1) * _DIGEST] != now[i * _DIGEST:(i + 1) * _DIGEST]]


@dataclass
class Replica:
    """One copy of a collection."""
    id: str
    seen: Dots = field(default_factory=dict)
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)
    versions: dict[str, dict[str, Version]] = field(default_factory=dict)
    # Deleted ids: when, and what the replica deleting it had seen. A text
    # written without its knowledge outlives the deletion.
    gone: dict[str, dict[str, Any]] = field(default_factory=dict)

    def write(self, mid: str, row: dict[str, Any], parts: Iterable[str], ts: float,
              number: int) -> None:
        """Record that *parts* of *row* were changed here, as change *number*."""
        versions = self.versions.setdefault(mid, {})
        for part in parts:
            before = versions.get(part)
            # Later than what it replaces, whatever the clocks say.
            at = max(ts, before[0] + 0.001) if before else ts
            versions[part] = [at, self.id, {self.id: number}]
        self.rows[mid] = row
        self.gone.pop(mid, None)
        self.seen[self.id] = max(self.seen.get(self.id, 0), number)

    def delete(self, mid: str, ts: float) -> None:
        self.rows.pop(mid, None)
        self.versions.pop(mid, None)
        self.gone[mid] = {"ts": ts, "seen": dict(self.seen)}

    def merge(self, other: "Replica", fresh: Iterable[str] = ()) -> list[str]:
        """Take in everything *other* has; returns the ids of the copies kept
        of texts that lost to another.

        *fresh* names rows this replica never compared with anybody's. Those
        cannot be told from rows that *other* deleted long ago, except by when
        they were written.
        """
        copies: dict[str, tuple[dict[str, Any], Version]] = {}
        for mid, theirs in other.rows.items():
            if mid in self.rows:
                self._merge_row(mid, theirs, other, copies)
            elif not self._deleted(mid, other.versions[mid]["body"][2]):
                self._take(mid, theirs, other.versions[mid])
        fresh = set(fresh)
        for mid, grave in other.gone.items():
            if mid in self.rows:
                ts, _, dots = self.versions[mid]["body"]
                if not (covered(dots, grave["seen"]) or mid in fresh and ts <= grave["ts"]):
                    continue
                del self.rows[mid], self.versions[mid]
            mine = self.gone.get(mid)
            self.gone[mid] = {"ts": max(grave["ts"], mine["ts"]) if mine else grave["ts"],
                              "seen": _join(grave["seen"], mine["seen"] if mine else {})}
        self.seen = _join(self.seen, other.seen)
        kept = []
        for mid, (row, version) in copies.items():
            if mid not in self.rows and not self._deleted(mid, version[2]):
                self._take(mid, row, dict.fromkeys(PARTS, version))
                kept.append(mid)
        return kept

    def _deleted(self, mid: str, dots: Dots) -> bool:
        return mid in self.gone and covered(dots, self.gone[mid]["seen"])

    def _take(self, mid: str, row: dict[str, Any], versions: Mapping[str, Version]) -> None:
        self.rows[mid] = copy.deepcopy(row)
        self.versions[mid] = {part: copy.deepcopy(versions[part]) for part in PARTS}
        self.gone.pop(mid, None)

    def _merge_row(self, mid: str, theirs: dict[str, Any], other: "Replica",
                   copies: dict[str, tuple[dict[str, Any], Version]]) -> None:
        mine, versions = self.rows[mid], self.versions[mid]
        merged = dict(mine)
        for part in PARTS:
            a, b = versions[part], other.versions[mid][part]
            values, versions[part], lost = _merge_part(
                part, mine, theirs, a, b,
                old=covered(b[2], self.seen), stale=covered(a[2], other.seen))
            for name in PARTS[part]:
                merged.pop(name, None)
            merged.update(values)
            if part == "body" and lost is not None and lost["text"] != merged["text"]:
                duplicate = _copy_of(mid, lost)
                copies[duplicate["id"]] = (duplicate, b if lost is theirs else a)
        for name in COUNTED:
            merged[name] = max(mine.get(name) or 0, theirs.get(name) or 0)
        self.rows[mid] = merged

    def settle(self, number: int, ts: float) -> list[str]:
        """Put right what only shows once all is merged, and the same way on
        every replica: a memory superseded by one that was deleted elsewhere,
        and two that supersede each other. Either would hide them for good."""
        by = {mid: row["superseded_by"] for mid, row in self.rows.items()
              if row.get("superseded_by")}
        free = {mid for mid, to in by.items() if to not in self.rows and to in self.gone}
        done: set[str] = set()
        for start in by:
            path: list[str] = []
            at: str | None = start
            while at in by and at not in done and at not in path:
                path.append(at)
                at = by[at]
            if at in path:
                free.add(min(path[path.index(at):]))
            done.update(path)
        for mid in sorted(free):
            row = {**self.rows[mid], "superseded_by": "", "superseded_at": 0.0}
            self.write(mid, row, ["superseded"], ts, number)
        return sorted(free)


def _merge_part(part: str, mine: dict[str, Any], theirs: dict[str, Any],
                a: Version, b: Version, *, old: bool, stale: bool,
                ) -> tuple[dict[str, Any], Version, dict[str, Any] | None]:
    """The values and the version of one part, and the row whose text lost
    without its writer having known of the other, if any.

    *old*: we know of their version already; *stale*: they know of ours.
    """
    def of(row: dict[str, Any]) -> dict[str, Any]:
        return {name: row[name] for name in PARTS[part] if name in row}

    da, db = part_digest(mine, part), part_digest(theirs, part)
    if da != db and old != stale:
        return (of(mine), a, None) if old else (of(theirs), b, None)
    first = (a[0], a[1], da) >= (b[0], b[1], db)
    top = a if first else b
    version = [top[0], top[1], _join(a[2], b[2])]
    if da == db:
        return of(mine), version, None
    if part in ("tags", "links"):
        both = [*mine.get(part, ()), *theirs.get(part, ())]
        # In one order, or the two sides would go on differing.
        unique = {json.dumps(v, sort_keys=True): v for v in both}
        return {part: [unique[k] for k in sorted(unique)]}, version, None
    lost = None if old and stale else theirs if first else mine
    return of(mine if first else theirs), version, lost


def _copy_of(mid: str, lost: Mapping[str, Any]) -> dict[str, Any]:
    """A row of its own for a text that lost. Made only from what every replica
    has of it, so each that makes one makes the same."""
    kept = {name: lost[name] for name in ("text", "type", "source", "trust", "polarity",
                                          "entities", "anchors", "created_at", "content_hash",
                                          "owner_id", "agent_id", "session_id") if name in lost}
    return {**kept, "id": str(uuid.uuid5(_COPIES, f"{mid}\n{lost['text']}")),
            "tags": [CONFLICT_TAG], "links": [], "importance": 0.5,
            "superseded_by": mid, "superseded_at": lost["created_at"],
            "last_accessed": lost["created_at"], "access_count": 0}


# How versions are written down. Most rows are only ever written once, so a
# version all parts share is said once.

def pack_versions(versions: Mapping[str, Version]) -> dict[str, Version]:
    every = iter(versions.values())
    first = next(every)
    if all(v == first for v in every):
        return {"*": first}
    counts: dict[str, int] = {}
    for version in versions.values():
        key = json.dumps(version, sort_keys=True)
        counts[key] = counts.get(key, 0) + 1
    common = max(sorted(counts), key=counts.__getitem__)
    return {"*": json.loads(common), **{
        part: v for part, v in versions.items() if json.dumps(v, sort_keys=True) != common}}


def unpack_versions(raw: Any) -> dict[str, Version]:
    """The reverse; ValueError when *raw* is not what :func:`pack_versions` gives."""
    if not isinstance(raw, Mapping) or "*" not in raw:
        raise ValueError("a row has no versions")
    return {part: _check_version(raw.get(part, raw["*"])) for part in PARTS}


def _check_version(raw: Any) -> Version:
    if not isinstance(raw, list) or len(raw) != 3 or not isinstance(raw[1], str):
        raise ValueError("a version is not [ts, by, changes]")
    return [check_ts(raw[0]), raw[1], check_dots(raw[2])]


def check_ts(ts: Any) -> float:
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) \
            or not 0 <= ts <= 1e12:
        raise ValueError("a time is not a number of seconds")
    return float(ts)


def check_dots(raw: Any) -> Dots:
    if not isinstance(raw, Mapping) or not all(
            isinstance(r, str) and REPLICA_ID.fullmatch(r)
            and isinstance(n, int) and not isinstance(n, bool) and n >= 0
            for r, n in raw.items()):
        raise ValueError("changes are not numbers by replica")
    return dict(raw)
