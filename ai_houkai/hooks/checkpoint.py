"""Build a checkpoint from what the user asked: no model, no tokens spent."""

from __future__ import annotations

import time
from typing import Any

from ai_houkai.redact import redact_secrets
from ai_houkai.transcripts import human_message

FOLD_RECIPE = "human-messages/1"
RECENT = 10
LINE_CHARS = 160


def fold_messages(state: dict[str, Any], line: bytes) -> None:
    """Count user messages and keep the latest ones, shortened."""
    if b'"user"' not in line:
        return
    text = human_message(line)
    if text is not None:
        _count(state, text)


def add_prompt(state: dict[str, Any], prompt: str) -> None:
    """The same for a host that hands over the prompt itself."""
    _count(state, redact_secrets(prompt)[0])


def _count(state: dict[str, Any], text: str) -> None:
    flat = " ".join(text.split())
    if len(flat) > LINE_CHARS:
        flat = flat[:LINE_CHARS - 1].rstrip() + "…"
    state["count"] = state.get("count", 0) + 1
    state["recent"] = [*state.get("recent", []), flat][-RECENT:]


def checkpoint_entry(*, project: str, session_id: str, count: int, recent: list[str],
                     now: float | None = None) -> str:
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    head = " | ".join([f"CHECKPOINT {day}", f"project {project}",
                       f"session {session_id[:8]}",
                       f"{count} message{'' if count == 1 else 's'}"])
    return "\n".join([head, "Recent requests:", *(f"- {m}" for m in recent)])
