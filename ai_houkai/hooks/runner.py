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

from ai_houkai.hooks.checkpoint import add_prompt, checkpoint_entry
from ai_houkai.hooks.config import HooksConfig, home_dir, load_all, load_privacy_mode
from ai_houkai.hooks.harness import HARNESSES, Harness, HookInput, parse_input
from ai_houkai.hooks.spawn import spawn_distill, spawn_drain
from ai_houkai.privacy import redact_pii
from ai_houkai.spool import enqueue, has_pending, plan_files, prune_failed, read_snapshot
from ai_houkai.transcript_cursor import Cursor, advance, load_cursor, save_cursor
from ai_houkai.transcripts import project_from_cwd

LOG_BYTES = 1024 * 1024
STDIN_BYTES = 4 * 1024 * 1024
STATE_DAYS = 30        # how long an idle session keeps its message count


class Context(NamedTuple):
    cfg: HooksConfig
    store_path: str
    collection: str
    hook: HookInput
    privacy: str = "off"   # the store's privacy tier

    @property
    def harness(self) -> Harness:
        return HARNESSES[self.hook.harness]

    @property
    def session(self) -> str:
        """The host's session id, or a stand-in derived from the file."""
        return self.hook.session_id or hashlib.sha256(
            self.hook.transcript.encode()).hexdigest()[:16]

    @property
    def cursor_path(self) -> Path:
        key = self.hook.transcript if self.harness.messages == "transcript" \
            else f"{self.hook.harness}:{self.hook.session_id}"
        name = hashlib.sha256(key.encode()).hexdigest()[:24]
        return home_dir() / "hook_state" / f"{name}.cursor.json"


def log(message: str) -> None:
    """Append to the hook log, keeping at most two files of LOG_BYTES."""
    path = home_dir() / "hooks.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > LOG_BYTES:
        os.replace(path, path.with_name("hooks.log.1"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message.rstrip()}\n")


def _private(ctx: Context, cursor: Cursor | None) -> Cursor | None:
    """*cursor* with the prompts it quotes as the store would keep them, so
    that neither the state file nor a queued job holds what the store would
    not."""
    if cursor is not None and ctx.privacy == "redact":
        cursor.state["recent"] = [redact_pii(line)[0]
                                  for line in cursor.state.get("recent", [])]
    return cursor


def _load_state(ctx: Context) -> Cursor | None:
    """The session's message count and latest prompts; None when unknown."""
    if ctx.harness.messages == "transcript":
        return _private(ctx, _read_transcript(ctx))
    if not ctx.hook.session_id:
        return None
    cursor = load_cursor(ctx.cursor_path)
    return cursor if cursor and cursor.recipe == ctx.harness.fold_recipe else None


def _read_transcript(ctx: Context) -> Cursor | None:
    if not os.path.isfile(ctx.hook.transcript):
        return None
    before = load_cursor(ctx.cursor_path)
    cursor, outcome = advance(ctx.hook.transcript, before, ctx.harness.fold,
                              recipe=ctx.harness.fold_recipe)
    if outcome != "ok" and before is not None:
        # The count starts over with the file; what was saved stays saved.
        cursor.state["last_save"] = min(before.state.get("last_save", 0),
                                        cursor.state.get("count", 0))
    return cursor


def _hands_over_transcript(ctx: Context, cursor: Cursor, setting: str, noted: str) -> bool:
    """Whether the host names a transcript file; the first time it does not,
    the log says that *setting* is ignored."""
    if ctx.harness.messages == "transcript":
        return True
    if not cursor.state.get(noted):
        log(f"{setting} is not supported for {ctx.hook.harness}; skipped")
        cursor.state[noted] = True
    return False


def _transcript_job(ctx: Context) -> dict[str, Any]:
    return {"path": os.path.abspath(ctx.hook.transcript), "format_hint": ctx.hook.harness,
            "session_id": ctx.session,
            "project": project_from_cwd(ctx.hook.cwd) or "workstation"}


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
    if ctx.cfg.ingest_transcript and _hands_over_transcript(
            ctx, cursor, "ingest_transcript", "ingest_noted"):
        enqueue(ctx.store_path, ctx.collection, "transcript", _transcript_job(ctx),
                dedupe_key=f"transcript:{ctx.session}")
    cursor.state["last_save"] = count
    return count


def _on_prompt(ctx: Context) -> dict[str, Any]:
    # A host with a transcript has the prompt there already.
    if ctx.harness.messages == "event" and ctx.hook.session_id and ctx.hook.prompt.strip():
        cursor = _load_state(ctx) or Cursor(ctx.harness.fold_recipe)
        add_prompt(cursor.state, ctx.hook.prompt)
        save_cursor(ctx.cursor_path, _private(ctx, cursor))
    return {}


def _on_stop(ctx: Context) -> dict[str, Any]:
    if ctx.hook.reentered:
        return {}
    cursor = _load_state(ctx)
    if cursor is None:
        return {}
    saved = 0
    if cursor.state.get("count", 0) - cursor.state.get("last_save", 0) >= ctx.cfg.save_interval:
        saved = _save(ctx, cursor)
    # Last: a job queued twice is dropped by its key, one never queued is lost.
    save_cursor(ctx.cursor_path, cursor)
    if saved and ctx.cfg.toast:
        return {"toast": f"memory checkpoint saved ({saved} messages)"}
    return {}


def _forget_prompts(ctx: Context, cursor: Cursor) -> None:
    """End a session counted here. The count stays: a chat that is reopened
    would otherwise reach 15 again and be taken for the checkpoint it had."""
    cursor.state["recent"] = []
    save_cursor(ctx.cursor_path, cursor)
    oldest = time.time() - STATE_DAYS * 86400
    for path in ctx.cursor_path.parent.glob("*.cursor.json"):
        try:
            if path.stat().st_mtime < oldest:
                path.unlink()
        except FileNotFoundError:
            pass                       # another session's hook got there first


def _on_session_end(ctx: Context) -> dict[str, Any]:
    cursor = _load_state(ctx)
    if cursor is not None and cursor.state.get("count", 0) > cursor.state.get("last_save", 0):
        _save(ctx, cursor)
    distill = ctx.cfg.distill != "off" and cursor is not None \
        and cursor.state.get("count", 0) > 0 \
        and _hands_over_transcript(ctx, cursor, "distill", "distill_noted")
    if distill:
        enqueue(ctx.store_path, ctx.collection, "distill",
                {**_transcript_job(ctx), "apply": ctx.cfg.distill == "apply"},
                dedupe_key=f"distill:{ctx.session}")
    if ctx.harness.messages == "transcript":
        ctx.cursor_path.unlink(missing_ok=True)
    elif cursor is not None:
        _forget_prompts(ctx, cursor)
    _drain(ctx)
    if distill:
        spawn_distill(ctx.store_path, ctx.collection)
    return {}


def _drain(ctx: Context) -> None:
    """Have what is queued filed. That takes a process of its own, which loads
    the whole package, so there is none when nothing is queued."""
    if has_pending(ctx.store_path, ctx.collection):
        spawn_drain(ctx.store_path, ctx.collection)
    else:
        prune_failed(ctx.store_path, ctx.collection)


def _on_pre_compact(ctx: Context) -> dict[str, Any]:
    cursor = _load_state(ctx)
    if cursor is not None and cursor.state.get("count", 0):
        _save(ctx, cursor)
        save_cursor(ctx.cursor_path, cursor)
    _drain(ctx)
    return {}


def _on_session_start(ctx: Context) -> dict[str, Any]:
    answer = {}
    if ctx.cfg.wakeup:
        text = read_snapshot(ctx.store_path, ctx.collection,
                             max_age=ctx.cfg.wakeup_max_age_days * 86400,
                             project=project_from_cwd(ctx.hook.cwd))
        if text:
            answer["context"] = text
    waiting = len(plan_files(ctx.store_path, ctx.collection)) if ctx.cfg.toast else 0
    if waiting:
        answer["toast"] = (f"facts from {waiting} finished session{'' if waiting == 1 else 's'} "
                           "to review: houkai distill list")
    return answer


EVENTS: dict[str, Callable[[Context], dict[str, Any]]] = {
    "prompt": _on_prompt,
    "stop": _on_stop,
    "session-end": _on_session_end,
    "pre-compact": _on_pre_compact,
    "session-start": _on_session_start,
}


def handle(event: str, harness: str, payload: dict[str, Any], *,
           store: str | None = None, collection: str | None = None) -> dict[str, Any]:
    """What this event has to say, before it is put in the host's words."""
    cfg, store_path, name = load_all()
    if not cfg.enabled:
        return {}
    return EVENTS[event](Context(
        cfg, os.path.expanduser(store) if store else store_path,
        collection or name, parse_input(harness, payload), load_privacy_mode()))


def main(argv: list[str] | None = None) -> int:
    answer: dict[str, Any] = {}
    args = None
    try:
        parser = argparse.ArgumentParser(prog="ai-houkai-hook", exit_on_error=False)
        parser.add_argument("--event", choices=EVENTS, required=True)
        parser.add_argument("--harness", choices=HARNESSES, default="claude-code")
        parser.add_argument("--store", help="store directory (default: AI_HOUKAI_PATH, "
                                            "then config.toml)")
        parser.add_argument("--collection", help="collection (default: "
                                                 "AI_HOUKAI_COLLECTION, then config.toml)")
        args = parser.parse_args(argv)
        payload = json.loads(sys.stdin.buffer.read(STDIN_BYTES) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("the hook payload is not a JSON object")
        answer = handle(args.event, args.harness, payload,
                        store=args.store, collection=args.collection)
    except (Exception, SystemExit):  # noqa: BLE001 — see the module docstring
        try:
            log(traceback.format_exc())
        except OSError:
            pass
    if args is not None:
        # Outside the try: Cursor waits for "continue" whatever happened above.
        answer = HARNESSES[args.harness].render(args.event, answer)
    print(json.dumps(answer, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
