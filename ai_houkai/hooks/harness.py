"""What each host calls the fields of a hook payload, and how it is answered.

Two kinds of host. Claude Code names a transcript file, and the user's messages
are counted by reading it. Cursor and OpenCode say when a prompt is sent
(``messages="event"``), and the runner keeps the count itself.

``tests/fixtures/hooks/`` holds a payload per host event, with where it came
from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping

from ai_houkai.hooks.checkpoint import FOLD_RECIPE, fold_messages
from ai_houkai.transcript_cursor import Fold

# Cursor drops a longer additional_context instead of shortening it.
CURSOR_CONTEXT_CHARS = 10_000

Answer = dict[str, Any]


@dataclass(frozen=True)
class Harness:
    name: str
    fields: Mapping[str, str]             # our name → the host's
    events: Mapping[str, str]             # host event → runner event
    render: Callable[[str, Answer], Answer]
    messages: Literal["transcript", "event"] = "event"
    fold: Fold = fold_messages
    fold_recipe: str = FOLD_RECIPE


@dataclass(frozen=True)
class HookInput:
    harness: str
    session_id: str
    transcript: str
    cwd: str
    reentered: bool
    prompt: str = ""


def _render_claude_code(event: str, answer: Answer) -> Answer:
    out: Answer = {}
    if "context" in answer:
        out["hookSpecificOutput"] = {"hookEventName": "SessionStart",
                                     "additionalContext": answer["context"]}
    if "toast" in answer:
        out["systemMessage"] = answer["toast"]
    return out


def _render_cursor(event: str, answer: Answer) -> Answer:
    if event == "prompt":
        return {"continue": True}
    if event == "session-start" and "context" in answer:
        return {"additional_context": answer["context"][:CURSOR_CONTEXT_CHARS]}
    # A toast has nowhere to go: what `stop` can return starts another turn.
    return {}


def _render_opencode(event: str, answer: Answer) -> Answer:
    # Read by data/opencode_plugin.js, not by OpenCode itself.
    return {"context": answer["context"]} if "context" in answer else {}


HARNESSES: dict[str, Harness] = {h.name: h for h in (
    Harness(
        name="claude-code",
        messages="transcript",
        fields={"session_id": "session_id", "transcript": "transcript_path",
                "cwd": "cwd", "reentered": "stop_hook_active"},
        events={"Stop": "stop", "SessionEnd": "session-end",
                "PreCompact": "pre-compact", "SessionStart": "session-start"},
        render=_render_claude_code,
    ),
    Harness(
        name="cursor",
        fields={"session_id": "conversation_id", "cwd": "workspace_roots",
                "prompt": "prompt"},
        events={"beforeSubmitPrompt": "prompt", "stop": "stop",
                "sessionEnd": "session-end", "preCompact": "pre-compact",
                "sessionStart": "session-start"},
        render=_render_cursor,
    ),
    Harness(
        name="opencode",
        fields={"session_id": "session_id", "cwd": "cwd", "prompt": "prompt"},
        events={"prompt": "prompt", "session.execution.succeeded": "stop",
                "session.execution.failed": "stop",
                "session.execution.interrupted": "stop",
                "session.deleted": "session-end", "compaction": "pre-compact",
                "context": "session-start"},
        render=_render_opencode,
    ),
)}


def parse_input(harness: str, payload: Mapping[str, Any]) -> HookInput:
    table = HARNESSES[harness].fields

    def text(name: str) -> str:
        value = payload.get(table.get(name, ""))
        if isinstance(value, list) and value:
            value = value[0]
        return value if isinstance(value, str) else ""

    return HookInput(harness, text("session_id"), text("transcript"), text("cwd"),
                     payload.get(table.get("reentered", "")) is True, text("prompt"))
