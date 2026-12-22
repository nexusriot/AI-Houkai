"""The chunks around a hit, for memories that came from one source.

A chunk often starts mid-thought. Its neighbours are found by position, so
nothing is embedded or ranked, and reading them is not counted as a recall.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

if TYPE_CHECKING:
    from .store import Memory

WINDOWS_PER_READ = 20     # each is three conditions of one query
CONTEXT_MAX_CHARS = 4000        # per hit
CONTEXT_LIMIT = 10              # chunks on each side
CONTEXT_KEYS = ("context_before", "context_after", "chunk_index")


def check_context(context: int) -> None:
    if isinstance(context, bool) or not isinstance(context, int) \
            or not 0 <= context <= CONTEXT_LIMIT:
        raise ValueError(f"context must be an integer between 0 and {CONTEXT_LIMIT}")


def _spans(indexes: Iterable[int], context: int) -> list[tuple[int, int]]:
    """The windows around *indexes*, overlapping and touching ones joined."""
    spans: list[tuple[int, int]] = []
    for i in sorted(indexes):
        lo, hi = max(0, i - context), i + context
        if spans and lo <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], hi)
        else:
            spans.append((lo, hi))
    return spans


class ContextMixin:
    """Neighbour lookup, mixed into :class:`MemoryStore`."""

    def _neighbour_context(
        self, hits: "Sequence[Memory]", context: int,
        admissible: "Callable[[Memory], bool]",
    ) -> dict[str, dict[str, Any]]:
        """Per hit id, its ``context_before`` and ``context_after``."""
        positions: dict[str, set[int]] = defaultdict(set)
        for mem in hits:
            if mem.source and mem.chunk_index >= 0:
                positions[mem.source].add(mem.chunk_index)
        around: dict[tuple[str, int], "Memory"] = {}
        windows = [{"$and": [{"source": source}, {"chunk_index": {"$gte": lo}},
                             {"chunk_index": {"$lte": hi}}]}
                   for source, indexes in positions.items()
                   for lo, hi in _spans(indexes, context)]
        for start in range(0, len(windows), WINDOWS_PER_READ):
            part = windows[start:start + WINDOWS_PER_READ]
            res = self.collection.get(where=part[0] if len(part) == 1 else {"$or": part},
                                      include=["documents", "metadatas"])
            rows = map(self._record, res["ids"], res["documents"], res["metadatas"])
            # The live row wins where a replaced one shares its position.
            for mem in sorted(rows, key=lambda m: (not m.superseded_by, m.id)):
                if admissible(mem):
                    around[mem.source, mem.chunk_index] = mem

        own = {m.id for m in hits}
        out: dict[str, dict[str, Any]] = {}
        for mem in hits:
            before: list[dict[str, Any]] = []
            after: list[dict[str, Any]] = []
            room = CONTEXT_MAX_CHARS
            if mem.source and mem.chunk_index >= 0:
                for step in range(1, context + 1):
                    for side, index in ((before, mem.chunk_index - step),
                                        (after, mem.chunk_index + step)):
                        near = around.get((mem.source, index))
                        if near is None or near.id in own or len(near.text) > room:
                            continue
                        room -= len(near.text)
                        side.append({"id": near.id, "text": near.text, "chunk_index": index,
                                     "trust": near.trust})
            out[mem.id] = {"context_before": before[::-1], "context_after": after,
                           "chunk_index": mem.chunk_index}
        return out


def group_runs(ranked: "Sequence[tuple[Memory, float]]", extras: dict[str, dict[str, Any]],
               ) -> "list[list[tuple[Memory, float]]]":
    """Join hits whose windows meet, in the order of each group's best hit."""
    windows: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for at, (mem, _) in enumerate(ranked):
        extra = extras.get(mem.id)
        if extra is None or mem.chunk_index < 0:
            continue
        seen = [c["chunk_index"] for c in extra["context_before"] + extra["context_after"]]
        seen.append(mem.chunk_index)
        windows[mem.source or ""].append((min(seen), max(seen), at))
    group_of = {at: at for at in range(len(ranked))}
    for spans in windows.values():
        spans.sort()
        reach, members = spans[0][1], [spans[0][2]]
        groups = [members]
        for lo, hi, at in spans[1:]:
            if lo <= reach + 1:
                members.append(at)
                reach = max(reach, hi)
            else:
                members, reach = [at], hi
                groups.append(members)
        for members in groups:
            for at in members:
                group_of[at] = min(members)
    runs: dict[int, list] = defaultdict(list)
    for at, pair in enumerate(ranked):
        runs[group_of[at]].append(pair)
    return [runs[k] for k in sorted(runs)]


def run_lines(run: "Sequence[tuple[Memory, float]]",
              extras: dict[str, dict[str, Any]]) -> list[tuple[bool, str]]:
    """The texts of a run in source order, each with whether it was a hit."""
    parts: dict[int, tuple[bool, str]] = {}
    for mem, _ in run:
        for near in [*extras[mem.id]["context_before"], *extras[mem.id]["context_after"]]:
            parts.setdefault(near["chunk_index"], (False, near["text"]))
    for mem, _ in run:
        parts[mem.chunk_index] = (True, mem.text)
    return [parts[i] for i in sorted(parts)]
