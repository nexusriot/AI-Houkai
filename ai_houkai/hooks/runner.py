"""``ai-houkai-hook``: the command a client runs on its lifecycle events.

Reads one JSON object on stdin, prints one on stdout and always exits 0: a
memory hook must never break the user's session. What went wrong is in
``~/.ai_houkai/hooks.log``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, NamedTuple

from ai_houkai.hooks.checkpoint import FOLD_RECIPE, checkpoint_entry, fold_messages
from ai_houkai.hooks.config import HooksConfig, home_dir, load_all
from ai_houkai.hooks.harness import HARNESSES, HookInput, parse_input
from ai_houkai.hooks.spawn import spawn_drain
from ai_houkai.spool import enqueue, read_snapshot
from ai_houkai.transcript_cursor import Cursor, advance, load_cursor, save_cursor
from ai_houkai.transcripts import project_from_cwd

LOG_BYTES = 1024 * 1024
STDIN_BYTES = 4 * 1024 * 1024


class Context(NamedTuple):
    cfg: HooksConfig
    store_path: str
    collection: str
    hook: HookInput

    @property
    def session(self) -> str:
        """The host's session id, or a stand-in derived from the file."""
        return self.hook.session_id or hashlib.sha256(
            self.hook.transcript.encode()).hexdigest()[:16]

    @property
    def cursor_path(self) -> Path:
        name = hashlib.sha256(self.hook.transcript.encode()).hexdigest()[:24]
        return home_dir() / "hook_state" / f"{name}.cursor.json"


def log(message: str) -> None:
    """Append to the hook log, keeping at most two files of LOG_BYTES."""
    path = home_dir() / "hooks.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > LOG_BYTES:
        os.replace(path, path.with_name("hooks.log.1"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message.rstrip()}\n")


def _read_transcript(ctx: Context) -> Cursor | None:
    if not os.path.isfile(ctx.hook.transcript):
        return None
    before = load_cursor(ctx.cursor_path)
    cursor, outcome = advance(ctx.hook.transcript, before, fold_messages,
                              recipe=FOLD_RECIPE)
    if outcome != "ok" and before is not None:
        # The count starts over with the file; what was saved stays saved.
        cursor.state["last_save"] = min(before.state.get("last_save", 0),
                                        cursor.state.get("count", 0))
    return cursor


def _save(ctx: Context, cursor: Cursor) -> int:
    """Queue what this event should store; returns the message count."""
    count = cursor.state["count"]
    project = project_from_cwd(ctx.hook.cwd) or "workstation"
    if ctx.cfg.checkpoint:
        key = f"{ctx.session}:{count}"
        enqueue(ctx.store_path, ctx.collection, "checkpoint", {
            "agent": ctx.cfg.agent or ctx.hook.harness,
            "session_id": ctx.session,
            "project": project,
            "entry": checkpoint_entry(project=project, session_id=ctx.session, count=count,
                                      recent=cursor.state["recent"]),
            "topic": None,
            "idempotency_key": key,
        }, dedupe_key=f"checkpoint:{key}")
    if ctx.cfg.ingest_transcript:
        enqueue(ctx.store_path, ctx.collection, "transcript", {
            "path": os.path.abspath(ctx.hook.transcript),
            "format_hint": ctx.hook.harness,
            "session_id": ctx.session,
            "project": project,
        }, dedupe_key=f"transcript:{ctx.session}")
    cursor.state["last_save"] = count
    return count


def _on_stop(ctx: Context) -> dict[str, Any]:
    if ctx.hook.reentered:
        return {}
    cursor = _read_transcript(ctx)
    if cursor is None:
        return {}
    saved = 0
    if cursor.state.get("count", 0) - cursor.state.get("last_save", 0) >= ctx.cfg.save_interval:
        saved = _save(ctx, cursor)
    # Last: a job queued twice is dropped by its key, one never queued is lost.
    save_cursor(ctx.cursor_path, cursor)
    if saved and ctx.cfg.toast:
        return {"systemMessage": f"memory checkpoint saved ({saved} messages)"}
    return {}


def _on_session_end(ctx: Context) -> dict[str, Any]:
    cursor = _read_transcript(ctx)
    if cursor is not None and cursor.state.get("count", 0) > cursor.state.get("last_save", 0):
        _save(ctx, cursor)
    ctx.cursor_path.unlink(missing_ok=True)
    spawn_drain(ctx.store_path, ctx.collection)
    return {}


def _on_pre_compact(ctx: Context) -> dict[str, Any]:
    cursor = _read_transcript(ctx)
    if cursor is not None and cursor.state.get("count", 0):
        _save(ctx, cursor)
        save_cursor(ctx.cursor_path, cursor)
    spawn_drain(ctx.store_path, ctx.collection)
    return {}


def _on_session_start(ctx: Context) -> dict[str, Any]:
    if not ctx.cfg.wakeup:
        return {}
    text = read_snapshot(ctx.store_path, ctx.collection,
                         max_age=ctx.cfg.wakeup_max_age_days * 86400)
    if not text:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "SessionStart",
                                   "additionalContext": text}}


EVENTS: dict[str, Callable[[Context], dict[str, Any]]] = {
    "stop": _on_stop,
    "session-end": _on_session_end,
    "pre-compact": _on_pre_compact,
    "session-start": _on_session_start,
}


def handle(event: str, harness: str, payload: dict[str, Any]) -> dict[str, Any]:
    cfg, store_path, collection = load_all()
    if not cfg.enabled:
        return {}
    return EVENTS[event](Context(cfg, store_path, collection,
                                 parse_input(harness, payload)))


def main(argv: list[str] | None = None) -> int:
    answer: dict[str, Any] = {}
    try:
        parser = argparse.ArgumentParser(prog="ai-houkai-hook", exit_on_error=False)
        parser.add_argument("--event", choices=EVENTS, required=True)
        parser.add_argument("--harness", choices=HARNESSES, default="claude-code")
        args = parser.parse_args(argv)
        payload = json.loads(sys.stdin.buffer.read(STDIN_BYTES) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("the hook payload is not a JSON object")
        answer = handle(args.event, args.harness, payload)
    except (Exception, SystemExit):  # noqa: BLE001 — see the module docstring
        try:
            log(traceback.format_exc())
        except OSError:
            pass
    print(json.dumps(answer, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
