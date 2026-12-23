"""What each host calls the fields of a hook payload."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

HARNESSES: dict[str, dict[str, str]] = {
    "claude-code": {
        "session_id": "session_id",
        "transcript": "transcript_path",
        "cwd": "cwd",
        "reentered": "stop_hook_active",
    },
}


@dataclass(frozen=True)
class HookInput:
    harness: str
    session_id: str
    transcript: str
    cwd: str
    reentered: bool


def parse_input(harness: str, payload: Mapping[str, Any]) -> HookInput:
    table = HARNESSES[harness]

    def text(name: str) -> str:
        value = payload.get(table[name])
        return value if isinstance(value, str) else ""

    return HookInput(harness, text("session_id"), text("transcript"), text("cwd"),
                     payload.get(table["reentered"]) is True)
