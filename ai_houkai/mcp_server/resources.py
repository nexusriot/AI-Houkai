"""What a client can attach to a conversation without a tool call.

Which profile offers what is declared in ``ai_houkai/data/mcp_surface.json``.
Reading a resource changes nothing: no access is counted, nothing is journaled.
Stored text reaches the client fenced as recorded data, and cut to a budget,
because a resource goes into the context whole.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import unquote

from ai_houkai.hooks.config import load_hooks
from ai_houkai.memory_system.fence import FENCE_NOTICE, fence_block
from ai_houkai.memory_system.models import Memory
from ai_houkai.memory_system.store import MemoryStore
from ai_houkai.memory_system.textmath import _estimate_tokens
from ai_houkai.memory_system.wakeup import HEADER

from .gated import GatedMCP, ResourceNotFound

MARKDOWN = "text/markdown"
JSON = "application/json"
TOKEN_BUDGET = 800
RECENT = 20
DIARY_ENTRIES = 10
MAX_FACTS = 100
MAX_NAME = 200

_MEMORY_ID = re.compile(r"[^\s/\\]{1,128}")


def _block(header: str, mems: Sequence[Memory], render: Callable[[Memory], str]) -> str:
    """As many of *mems* as fit the budget, fenced; says how many did not."""
    lines: list[str] = []
    left = TOKEN_BUDGET
    for mem in mems:
        line = render(mem)
        if not lines and _estimate_tokens(line) > left:
            line = line[:left * 4 - 1] + "…"
        left -= _estimate_tokens(line + "\n")
        if left < 0:
            break
        lines.append(line)
    if len(lines) < len(mems):
        lines.append(f"… {len(mems) - len(lines)} more")
    return fence_block(header, "\n".join(lines))


def _one_line(mem: Memory) -> str:
    text = " ".join(mem.text.split())
    if len(text) > MAX_NAME:
        text = text[:MAX_NAME - 1] + "…"
    mark = "" if mem.trust == "trusted" else f" [{mem.trust}]"
    return f"- ({mem.type}){mark} {text}"


def _name(value: str, what: str) -> str:
    value = unquote(value).strip()
    if not value or len(value) > MAX_NAME:
        raise ValueError(f"{what} must have 1 to {MAX_NAME} characters")
    return value


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def register(mcp: GatedMCP, get_store: Callable[[], MemoryStore], *,
             stats: Callable[[], dict[str, Any]],
             fact_dict: Callable[[Memory], dict[str, Any]]) -> None:
    """Offer the resources of *get_store*'s store on *mcp*."""

    @mcp.resource("houkai://wakeup", name="wakeup", mime_type=MARKDOWN,
                  description="Context to start a session with")
    def wakeup() -> str:
        pack = get_store().wakeup_pack(token_budget=load_hooks().wakeup_token_budget)
        return pack.text or fence_block(HEADER, "")

    @mcp.resource("houkai://pinned", name="pinned", mime_type=MARKDOWN,
                  description="The memories pinned as standing instructions")
    def pinned() -> str:
        store = get_store()
        return _block("## Pinned memories", store._pinned_memories(), store._pack_line)

    @mcp.resource("houkai://recent", name="recent", mime_type=MARKDOWN,
                  description=f"The {RECENT} newest memories, one line each")
    def recent() -> str:
        return _block("## Recent memories", get_store().list_recent(limit=RECENT), _one_line)

    @mcp.resource("houkai://stats", name="stats", mime_type=JSON,
                  description="The size and state of the store")
    def statistics() -> str:
        return _dump(stats())

    @mcp.resource("houkai://memory/{id}", name="memory", mime_type=JSON,
                  description="One memory, by its id")
    def memory(id: str) -> str:
        mid = unquote(id)
        if not _MEMORY_ID.fullmatch(mid):
            raise ValueError("not a memory id")
        mem = get_store().get(mid)
        if mem is None:
            raise ResourceNotFound(f"no memory {mid}")
        return _dump({"notice": FENCE_NOTICE, **mem.to_dict()})

    @mcp.resource("houkai://diary/{agent}", name="diary", mime_type=MARKDOWN,
                  description=f"An agent's last {DIARY_ENTRIES} diary entries")
    def diary(agent: str) -> str:
        store, name = get_store(), _name(agent, "agent")
        entries = store.diary_read(name, last_n=DIARY_ENTRIES)
        if not entries:
            raise ResourceNotFound(f"no diary of {name}")
        return _block("## Diary", entries, store._pack_line)

    @mcp.resource("houkai://facts/{subject}", name="facts", mime_type=JSON,
                  description="What holds now about a subject")
    def facts(subject: str) -> str:
        name = _name(subject, "subject")
        found = get_store().fact_query(name)
        if not found.active and not found.candidates:
            raise ResourceNotFound(f"no facts about {name}")
        more = len(found.active) - MAX_FACTS
        found.active = found.active[:MAX_FACTS]
        return _dump({"notice": FENCE_NOTICE, **found.to_dict(fact_dict),
                      **({"left_out": more} if more > 0 else {})})
