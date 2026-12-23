"""Turn agent transcripts and chat exports into one normal form.

``normalize_transcript(data)`` recognises a format by its content and returns
the conversation as rendered turns: tool calls become one line each, results
are truncated, harness noise is removed and credentials are redacted. Every
lossy step that fired is named in ``transforms``, so a stored transcript is
"verbatim except for these named steps".

Standard library only, so a client hook can parse a transcript without
loading the store. Adding a format means one parser registered in
``_PARSERS`` plus fixtures under ``tests/fixtures/transcripts``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable, Literal

from ai_houkai.data import load
from ai_houkai.redact import redact_secrets

__all__ = ["FORMATS", "NormalizedTranscript", "Turn", "UnknownTranscriptFormat",
           "human_message", "normalize_transcript", "normalize_transcripts",
           "project_from_cwd"]

CALL_CHARS = 200          # a tool call's command or input
SHELL_LINES = 20          # kept at each end of a shell result
MATCH_LINES = 20          # kept of a search result
RESULT_BYTES = 2048       # kept of any other result
MIN_QUOTED_LINES = 3      # for text to count as a plain transcript

Role = Literal["user", "assistant"]


class UnknownTranscriptFormat(ValueError):
    """The input is not a transcript this version can read."""


@dataclass(frozen=True)
class Turn:
    role: Role
    text: str                 # rendered, noise-stripped
    ts: float | None = None   # authored time, when the format carries one


@dataclass(frozen=True)
class NormalizedTranscript:
    format: str
    session_id: str | None
    cwd: str | None
    turns: tuple[Turn, ...]
    transforms: tuple[str, ...] = ()
    digest: str = ""          # identifies a transcript that has no session id

    @property
    def ident(self) -> str:
        """The session id, or a hash of how the transcript begins (which an
        append does not change)."""
        return self.session_id or self.digest

    @property
    def source(self) -> str:
        return f"transcript:{self.format}:{self.ident}"

    @property
    def project(self) -> str | None:
        return project_from_cwd(self.cwd or "")


_WORKTREE_LEAF = re.compile(r"-*(?:claude-)?-*worktrees-")


def project_from_cwd(cwd: str) -> str | None:
    """A short project name for a working directory, or ``None``.

    The directory's own name, except that a worktree belongs to the repository
    it was made from and the home directory is called ``workstation``.
    """
    if not cwd:
        return None
    path = (PureWindowsPath if "\\" in cwd else PurePosixPath)(cwd)
    if str(path) == str(Path.home()):
        return "workstation"
    parts = path.parts
    for i in range(len(parts) - 2, 1, -1):
        if parts[i] == "worktrees" and parts[i - 1] == ".claude":
            path = type(path)(*parts[:i - 1])
            break
    leaf = path.name
    if "--" in leaf and "worktrees-" in leaf:
        leaf = _WORKTREE_LEAF.split(leaf, maxsplit=1)[0] or leaf
    return re.sub(r"[^a-z0-9._-]+", "-", leaf.lower()).strip("-") or None


class _Ledger:
    """Names of the lossy steps that changed something, in first-use order."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def add(self, name: str) -> None:
        if name not in self.names:
            self.names.append(name)


@functools.lru_cache(maxsize=1)
def _noise() -> tuple[list[re.Pattern[str]], tuple[str, ...]]:
    table = load("transcript_noise")
    # Every pattern is anchored to a line start and a tag's body may not cross
    # a blank line, so prose that mentions one is left alone and a stray open
    # tag cannot swallow the messages after it.
    patterns = [re.compile(
        rf"(?m)^(?:> )?<{re.escape(tag)}(?:\s[^>]*)?>(?:(?!\n\s*\n)[\s\S])*?"
        rf"</{re.escape(tag)}>[ \t]*\n?") for tag in table["tags"]]
    patterns += [re.compile(rf"(?m)^(?:> )?{p}\n?") for p in table["line_patterns"]]
    patterns += [re.compile(p) for p in table["inline_patterns"]]
    return patterns, tuple(table["synthetic_user_prefixes"])


def _clean(text: str, ledger: _Ledger) -> str:
    text = text.replace("\r\n", "\n")
    out = text
    for pattern in _noise()[0]:
        out = pattern.sub("", out)
    if out != text:
        ledger.add("noise_stripped")
    collapsed = re.sub(r"\n{4,}", "\n\n", out)
    if collapsed != out:
        ledger.add("newline_collapse")
    return _redact(collapsed, ledger).strip()


def _redact(text: str, ledger: _Ledger) -> str:
    text, redacted = redact_secrets(text)
    if redacted:
        ledger.add("secrets_redacted")
    return text


def _timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value) / 1000 if value > 1e11 else float(value)
    if isinstance(value, str) and value:
        try:
            when = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
    return None


def _short(text: str, limit: int = CALL_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


_SHELL_TOOLS = {"bash", "shell", "exec_command", "local_shell", "shell_command"}


def _render_call(name: str, args: Any, ledger: _Ledger) -> str:
    ledger.add("tool_call_compact")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"input": args}
    if not isinstance(args, dict):
        args = {}
    if name.lower() in _SHELL_TOOLS:
        command = args.get("command") or args.get("cmd") or args.get("input") or ""
        if isinstance(command, list):
            command = " ".join(str(c) for c in command)
        # Redacted before it is cut: half a key no longer looks like one.
        return f"[Bash] {_short(_redact(str(command), ledger))}"
    path = args.get("file_path") or args.get("path") or args.get("notebook_path") or ""
    if name == "Read":
        offset, limit = args.get("offset"), args.get("limit")
        if isinstance(offset, int) and isinstance(limit, int):
            return f"[Read {path}:{offset}-{offset + limit - 1}]"
        return f"[Read {path}:{offset}]" if isinstance(offset, int) else f"[Read {path}]"
    if name in ("Grep", "Glob"):
        where = f" in {path}" if path else ""
        return f"[{name}] {_short(str(args.get('pattern', '')))}{where}"
    if name in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        return f"[{'Write' if name == 'Write' else 'Edit'} {path}]"
    body = json.dumps(args, ensure_ascii=False, sort_keys=True)
    return f"[{name}] {_short(_redact(body, ledger))}"


def _render_result(name: str, text: str, ledger: _Ledger) -> str:
    if name in ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit"):
        ledger.add("tool_result_omitted")
        return ""
    text = _redact(text, ledger)
    lines = text.rstrip().splitlines()
    if name.lower() in _SHELL_TOOLS:
        dropped = len(lines) - 2 * SHELL_LINES
        if dropped > 0:
            ledger.add("tool_result_head_tail")
            lines = [*lines[:SHELL_LINES], f"... [{dropped} lines omitted] ...",
                     *lines[-SHELL_LINES:]]
        return "\n".join(lines)
    if name in ("Grep", "Glob"):
        if len(lines) > MATCH_LINES:
            ledger.add("tool_result_head")
            lines = lines[:MATCH_LINES]
        return "\n".join(lines)
    raw = text.encode("utf-8")
    if len(raw) > RESULT_BYTES:
        ledger.add("tool_result_truncated")
        return raw[:RESULT_BYTES].decode("utf-8", "ignore").rstrip() + "…"
    return text.rstrip()


class _Conversation:
    """Collects turns, attaching tool output to the assistant's side."""

    def __init__(self, ledger: _Ledger) -> None:
        self.ledger = ledger
        self.turns: list[Turn] = []

    def add(self, role: Role, text: str, ts: float | None) -> None:
        text = _clean(text, self.ledger)
        if text:
            self.turns.append(Turn(role, text, ts))


def _blocks(content: Any, tools: dict[str, str], ledger: _Ledger) -> tuple[str, str]:
    """Render message content into (spoken text, tool results)."""
    if isinstance(content, str):
        return content, ""
    spoken: list[str] = []
    results: list[str] = []
    for block in content if isinstance(content, list) else ():
        if isinstance(block, str):
            spoken.append(block)
            continue
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if isinstance(block.get("text"), str) and kind in (
                None, "text", "input_text", "output_text"):
            spoken.append(block["text"])
        elif kind == "tool_use":
            name = str(block.get("name") or "tool")
            tools[str(block.get("id"))] = name
            spoken.append(_render_call(name, block.get("input"), ledger))
        elif kind == "tool_result":
            text, _ = _blocks(block.get("content"), tools, ledger)
            name = tools.get(str(block.get("tool_use_id")), "")
            rendered = _render_result(name, text, ledger)
            if rendered:
                results.append(rendered)
        elif kind in ("thinking", "redacted_thinking"):
            ledger.add("thinking_omitted")
        elif kind in ("image", "input_image", "document", "file"):
            ledger.add("attachment_placeholder")
            spoken.append("[image]")
    return "\n\n".join(spoken), "\n\n".join(results)


def _jsonl(text: str) -> list[dict[str, Any]]:
    """Parsed object lines. A line that does not parse is skipped: a live
    transcript routinely ends in a half-written one."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def human_message(line: bytes) -> str | None:
    """What the user typed in one Claude Code transcript line, or ``None``.

    ``None`` for everything else that is recorded as a user message: tool
    results, commands, injected reminders, client-written summaries.
    """
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if not isinstance(row, dict) or row.get("type") != "user" or not _typed(row):
        return None
    message = row.get("message")
    if not isinstance(message, dict):
        return None
    ledger = _Ledger()
    spoken, _ = _blocks(message.get("content"), {}, ledger)
    text = _clean(spoken, ledger)
    return text if text.replace("[image]", "").strip() else None


def _typed(row: dict[str, Any]) -> bool:
    """False for a record a client wrote in the name of either party."""
    return not (row.get("isSidechain") or row.get("isMeta") or row.get("isCompactSummary"))


def _parse_claude_code(text: str, ledger: _Ledger) -> list[dict[str, Any]] | None:
    rows = _jsonl(text)
    if not any(r.get("type") in ("user", "assistant") and "sessionId" in r
               for r in rows):
        return None
    conv = _Conversation(ledger)
    tools: dict[str, str] = {}
    session = cwd = None
    for row in rows:
        if row.get("type") not in ("user", "assistant") or row.get("isSidechain"):
            continue
        message = row.get("message")
        if not isinstance(message, dict):
            continue
        session = session or row.get("sessionId")
        cwd = cwd or row.get("cwd")
        if not _typed(row):
            continue
        ts = _timestamp(row.get("timestamp"))
        spoken, results = _blocks(message.get("content"), tools, ledger)
        if row["type"] == "assistant":
            conv.add("assistant", spoken, ts)
        else:
            # A tool result arrives as a user message; it is not the user's.
            conv.add("assistant", results, ts)
            conv.add("user", spoken, ts)
    return [{"session_id": session, "cwd": cwd, "turns": conv.turns}]


def _parse_codex(text: str, ledger: _Ledger) -> list[dict[str, Any]] | None:
    rows = _jsonl(text)
    if not any(r.get("type") in ("response_item", "session_meta") for r in rows):
        return None
    conv = _Conversation(ledger)
    tools: dict[str, str] = {}
    session = cwd = None
    synthetic = _noise()[1]
    for row in rows:
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        if row.get("type") == "session_meta":
            session = session or payload.get("id")
            cwd = cwd or payload.get("cwd")
            continue
        if row.get("type") != "response_item":
            continue
        ts, kind = _timestamp(row.get("timestamp")), payload.get("type")
        if kind == "message" and payload.get("role") in ("user", "assistant"):
            spoken, _ = _blocks(payload.get("content"), tools, ledger)
            if payload["role"] == "user" and spoken.lstrip().startswith(synthetic):
                continue  # context the client injected under the user's name
            conv.add(payload["role"], spoken, ts)
        elif kind in ("function_call", "custom_tool_call", "local_shell_call"):
            name = str(payload.get("name") or (
                "shell" if kind == "local_shell_call" else "tool"))
            tools[str(payload.get("call_id"))] = name
            args = payload.get("arguments", payload.get("input", payload.get("action")))
            conv.add("assistant", _render_call(name, args, ledger), ts)
        elif kind in ("function_call_output", "custom_tool_call_output"):
            output = payload.get("output")
            if isinstance(output, str) and output.startswith("{"):
                try:
                    output = json.loads(output)
                except ValueError:
                    pass
            if isinstance(output, dict):
                output = output.get("output", output.get("content", ""))
            body, _ = _blocks(output, tools, ledger)
            name = tools.get(str(payload.get("call_id")), "")
            conv.add("assistant", _render_result(name, body, ledger), ts)
        elif kind == "reasoning":
            ledger.add("thinking_omitted")
    return [{"session_id": session, "cwd": cwd, "turns": conv.turns}]


def _load_json(text: str) -> Any:
    if text.lstrip()[:1] not in ("[", "{"):
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _parse_chatgpt(text: str, ledger: _Ledger) -> list[dict[str, Any]] | None:
    data = _load_json(text)
    items = data if isinstance(data, list) else [data]
    items = [c for c in items if isinstance(c, dict) and isinstance(c.get("mapping"), dict)]
    if not items:
        return None
    out = []
    for item in items:
        mapping, node, path = item["mapping"], item.get("current_node"), []
        if node not in mapping:
            # No active leaf recorded: take the newest branch.
            node = next((k for k in reversed(list(mapping))
                         if not (mapping[k] or {}).get("children")), None)
        seen: set[str] = set()
        while node in mapping and node not in seen:
            seen.add(node)
            path.append(mapping[node] or {})
            node = path[-1].get("parent")
        conv = _Conversation(ledger)
        for entry in reversed(path):
            message = entry.get("message") or {}
            role = (message.get("author") or {}).get("role")
            if role not in ("user", "assistant"):
                continue
            if (message.get("metadata") or {}).get("is_visually_hidden_from_conversation"):
                continue
            parts = []
            for part in (message.get("content") or {}).get("parts") or ():
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    ledger.add("attachment_placeholder")
                    parts.append("[image]")
            conv.add(role, "\n\n".join(parts), _timestamp(message.get("create_time")))
        out.append({"session_id": item.get("conversation_id") or item.get("id"),
                    "cwd": None, "turns": conv.turns})
    return out


def _parse_claude_ai(text: str, ledger: _Ledger) -> list[dict[str, Any]] | None:
    data = _load_json(text)
    items = data if isinstance(data, list) else [data]
    items = [c for c in items if isinstance(c, dict)
             and isinstance(c.get("chat_messages"), list)]
    if not items:
        return None
    out = []
    for item in items:
        conv = _Conversation(ledger)
        tools: dict[str, str] = {}
        for message in item["chat_messages"]:
            if not isinstance(message, dict):
                continue
            role: Role = "user" if message.get("sender") == "human" else "assistant"
            spoken, results = _blocks(message.get("content"), tools, ledger)
            body = "\n\n".join(p for p in (spoken, results) if p) or message.get("text") or ""
            conv.add(role, str(body), _timestamp(message.get("created_at")))
        out.append({"session_id": item.get("uuid"), "cwd": None, "turns": conv.turns})
    return out


def _parse_plain(text: str, ledger: _Ledger) -> list[dict[str, Any]] | None:
    lines = text.replace("\r\n", "\n").split("\n")
    if sum(ln.startswith("> ") for ln in lines) < MIN_QUOTED_LINES:
        return None
    return [{"session_id": None, "cwd": None, "turns": quoted_turns(text, ledger)}]


def quoted_turns(text: str, ledger: _Ledger | None = None) -> list[Turn]:
    """Read ``> ``-quoted lines as the user and everything else as the reply.
    With no ledger the text is taken as is."""
    turns: list[Turn] = []
    buf: list[str] = []
    role: Role = "assistant"

    def flush() -> None:
        body = "\n".join(buf).strip()
        if ledger is not None:
            body = _clean(body, ledger)
        if body:
            turns.append(Turn(role, body))
        buf.clear()

    for line in text.replace("\r\n", "\n").split("\n"):
        quoted = line.startswith("> ") or line == ">"
        now: Role = "user" if quoted else "assistant"
        if now != role:
            flush()
            role = now
        buf.append(line[2:] if quoted else line)
    flush()
    return turns


Parser = Callable[[str, _Ledger], "list[dict[str, Any]] | None"]

# Tried in order; a parser answers None when the input is not its format.
_PARSERS: dict[str, Parser] = {
    "claude-code": _parse_claude_code,
    "codex": _parse_codex,
    "chatgpt": _parse_chatgpt,
    "claude-ai": _parse_claude_ai,
    "plain": _parse_plain,
}

FORMATS = tuple(_PARSERS)


def normalize_transcripts(data: bytes, *, hint: str | None = None,
                          formats: Iterable[str] = FORMATS,
                          ) -> list[NormalizedTranscript]:
    """Every conversation in *data*. A chat export holds many; an agent
    transcript holds one. *hint* names the format instead of detecting it."""
    if hint is not None:
        if hint not in _PARSERS:
            raise ValueError(f"unknown transcript format {hint!r} — one of "
                             f"{', '.join(FORMATS)}")
        formats = (hint,)
    text = data.decode("utf-8", "replace")
    digest = hashlib.sha256(data[:4096]).hexdigest()[:16]
    for name in formats:
        ledger = _Ledger()
        found = _PARSERS[name](text, ledger)
        if found is None:
            continue
        many = len(found) > 1
        return [NormalizedTranscript(
            format=name, session_id=str(c["session_id"]) if c["session_id"] else None,
            cwd=c["cwd"] or None, turns=tuple(c["turns"]),
            transforms=tuple(ledger.names),
            digest=f"{digest}-{i}" if many else digest,
        ) for i, c in enumerate(found)]
    raise UnknownTranscriptFormat(
        f"not a recognised transcript (looked for: {', '.join(formats)})")


def normalize_transcript(data: bytes, *, hint: str | None = None) -> NormalizedTranscript:
    """The one conversation in *data* (see :func:`normalize_transcripts`)."""
    found = normalize_transcripts(data, hint=hint)
    if len(found) != 1:
        raise ValueError(f"the input holds {len(found)} conversations; use "
                         f"normalize_transcripts()")
    return found[0]
