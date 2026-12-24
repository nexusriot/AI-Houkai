"""What an adapter needs from a memory backend, the same for a store in this
process and for a client of a server."""

from __future__ import annotations

from typing import Any, NamedTuple

from ai_houkai.client import HoukaiClient

# What a framework's document carries beside the text.
METADATA = ("type", "tags", "importance", "source", "created_at", "trust", "pinned")
DIARY_MAX = 1000


class Hit(NamedTuple):
    id: str
    text: str
    score: float | None
    metadata: dict[str, Any]


def check(backend: Any) -> Any:
    """*backend*, if it is something an adapter can use."""
    if isinstance(backend, HoukaiClient) or all(
            callable(getattr(backend, name, None))
            for name in ("recall", "remember", "recall_pack", "diary_read", "diary_write")):
        return backend
    raise TypeError("backend must be a MemoryStore or a HoukaiClient, "
                    f"not {type(backend).__name__}")


def _hit(row: dict[str, Any], score: float | None) -> Hit:
    metadata = {k: row[k] for k in METADATA if row.get(k) not in (None, "", [])}
    return Hit(str(row["id"]), str(row.get("text", "")), score, {"id": row["id"], **metadata})


def recall(backend: Any, query: str, **knobs: Any) -> list[Hit]:
    """Memories about *query*, best first."""
    if isinstance(backend, HoukaiClient):
        return [_hit(row, row.get("score")) for row in backend.recall(query, **knobs)["results"]]
    return [_hit(mem.to_dict(), float(score)) for mem, score in backend.recall(query, **knobs)]


def remember(backend: Any, text: str, **fields: Any) -> str:
    """Store *text*; returns the memory's id."""
    stored = backend.remember(text, **fields)
    return str(stored["id"] if isinstance(stored, dict) else stored.id)


def pack(backend: Any, query: str, **knobs: Any) -> str:
    """A block of context about *query*; empty when nothing fits."""
    packed = backend.recall_pack(query, **knobs)
    return str(packed["text"] if isinstance(packed, dict) else packed.text)


def diary_write(backend: Any, agent: str, entry: str, **fields: Any) -> str:
    written = backend.diary_write(agent, entry, **fields)
    if isinstance(written, dict):
        return str(written["id"])
    return str(written[0].id)


def diary_read(backend: Any, agent: str, last_n: int) -> list[Hit]:
    """An agent's last entries, oldest first."""
    if isinstance(backend, HoukaiClient):
        rows = backend.diary_read(agent, last_n=last_n)["entries"]
    else:
        rows = [mem.to_dict() for mem in backend.diary_read(agent, last_n=last_n)]
    hits = [_hit(row, None) for row in rows]
    return sorted(hits, key=lambda hit: hit.metadata.get("created_at", 0.0))


def forget(backend: Any, memory_id: str) -> None:
    backend.forget(memory_id)
