"""Distill commands — the facts worth keeping from a conversation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer

from ai_houkai import spool
from ai_houkai.cli import output as out
from ai_houkai.cli.models import configured_model
from ai_houkai.cli.plans import read_plan, write_plan
from ai_houkai.memory_system.distill import MAX_FACTS, render_turns
from ai_houkai.transcripts import UnknownTranscriptFormat, normalize_transcripts

distill_app = typer.Typer(
    name="distill",
    help="Extract facts from a conversation and file them against what is known.",
    no_args_is_help=True,
)

MAX_REPLY_TOKENS = 2048
_MARKS = {"add": "+", "update": "~", "merge": "&", "noop": "="}


def _turns(path: Path, fmt: Optional[str]) -> tuple[list[Any], str]:
    """The turns in *path* and a source name for what they yield. A file that
    is no transcript is read as a dialogue of ``role: text`` lines."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise typer.BadParameter(f"cannot read {path}: {exc.strerror}")
    try:
        found = normalize_transcripts(data, hint=fmt)
    except UnknownTranscriptFormat:
        turns: list[Any] = []
        for line in data.decode("utf-8", "replace").splitlines():
            role, sep, text = line.partition(":")
            named = bool(sep) and role.strip().replace(" ", "").isalpha()
            if line.strip():
                turns.append((role.strip(), text) if named else ("user", line))
        return turns, f"distill:{path.name}"
    except ValueError as exc:
        raise typer.BadParameter(str(exc))
    return [t for conv in found for t in conv.turns], f"distill:{found[0].source}"


def _count(plan: dict[str, Any]) -> dict[str, int]:
    """Counted afresh, since a plan may have been edited."""
    return {a: sum(f["action"] == a for f in plan["facts"]) for a in _MARKS}


def _print(plan: dict[str, Any]) -> None:
    for fact in plan["facts"]:
        typer.echo(f"{_MARKS[fact['action']]} {fact['action']:<6} {fact['text']}")
        if fact.get("target"):
            typer.echo(f"         {out.short_id(fact['target'])} {fact.get('target_preview', '')}"
                       f"  ({fact['reason']}, {fact['similarity']:.2f})")
    counts = _count(plan)
    typer.echo(", ".join(f"{counts[a]} {a}" for a in _MARKS) if plan["facts"]
               else "The model found nothing worth keeping.")


def _print_applied(res: dict[str, Any]) -> None:
    typer.echo(f"Added {res['added']}, updated {res['updated']}, merged {res['merged']}; "
               f"{res['unchanged']} already known, {res['stale']} out of date.")


@distill_app.command("propose")
def propose_cmd(
    ctx: typer.Context,
    conversation: Path = typer.Argument(
        ..., help="A transcript (any format `houkai ingest` reads) or `role: text` lines"),
    out_path: Path = typer.Option(Path("distill.plan.json"), "--out"),
    llm: Optional[str] = typer.Option(
        None, "--llm", help="provider:model (default: [llm] model in the config file)"),
    accept_external: bool = typer.Option(
        False, "--accept-external-llm", help="Agree to send the conversation off this machine"),
    judge: bool = typer.Option(
        False, "--judge", help="Let the model also decide add/update/merge/noop"),
    fmt: Optional[str] = typer.Option(None, "--format", help="Transcript format, if not detected"),
    type: str = typer.Option("semantic", "--type", "-t"),
    tag: list[str] = typer.Option([], "--tag", help="Tag for what is added (repeatable)"),
    trust: str = typer.Option("reported", "--trust", help="trusted | reported | untrusted"),
    source: Optional[str] = typer.Option(None, "--source", help="Default: from the file"),
    max_facts: int = typer.Option(MAX_FACTS, "--max-facts", min=1),
    apply: bool = typer.Option(False, "--apply", help="Write at once instead of a plan file"),
) -> None:
    """Ask a model what is worth keeping and show what would be done with it.

    + add (new)   ~ update (supersedes a memory)   & merge (appended to one)
    = noop (known already). Writes a plan file only, unless --apply.
    """
    turns, named = _turns(conversation, fmt)
    with out.friendly_errors():
        if not render_turns(turns):
            raise ValueError(f"{conversation} holds no conversation")
        model = configured_model(llm, accept_external, max_tokens=MAX_REPLY_TOKENS,
                                 otherwise="set model under [llm] in the config file")
        plan = ctx.obj["store"].distill_turns(
            turns, model, judge=judge, type=type, tags=tag, trust=trust,
            source=source or named, max_facts=max_facts, apply=apply)
    _print(plan)
    if apply:
        _print_applied(plan["applied"])
    elif plan["facts"]:
        write_plan(out_path, plan, "houkai distill apply")


def _waiting(ctx: typer.Context) -> list[Path]:
    """Plans made from finished sessions, newest first."""
    cfg = ctx.obj["config"]
    return sorted(spool.plan_files(cfg.store_path, cfg.collection),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def _find_waiting(ctx: typer.Context, plan_id: str) -> Path:
    found = [p for p in _waiting(ctx) if plan_id and p.stem.startswith(plan_id)]
    if len(found) != 1:
        problem = "names more than one plan" if found else "names no file and no waiting plan"
        raise typer.BadParameter(f"{plan_id!r} {problem}; see `houkai distill list`")
    return found[0]


@distill_app.command("list")
def list_cmd(
    ctx: typer.Context,
    fmt: str = typer.Option("auto", "--format", help="auto|text|json"),
) -> None:
    """Plans made from finished sessions that wait for you ([hooks] distill)."""
    rows = []
    for path in _waiting(ctx):
        plan = read_plan(path)
        rows.append({"id": path.stem, **plan.get("session", {}), "counts": _count(plan),
                     "source": plan["write"].get("source"), "path": str(path)})
    if fmt == "json":
        typer.echo(json.dumps(rows, indent=2))
        return
    for row in rows:
        counts = ", ".join(f"{row['counts'][a]} {a}" for a in _MARKS if row["counts"].get(a))
        age = out.fmt_age(row["ended_at"]) if row.get("ended_at") else ""
        typer.echo(f"{row['id']}  {age:<10} {row.get('project') or '-':<20} {counts}")
    typer.echo("Read one with `houkai distill show ID`, then `apply ID` or `discard ID`."
               if rows else "No plan is waiting.", err=True)


@distill_app.command("show")
def show_cmd(ctx: typer.Context, plan_id: str = typer.Argument(..., metavar="ID")) -> None:
    """What a waiting plan would do, and the file to edit first if you like."""
    path = _find_waiting(ctx, plan_id)
    _print(read_plan(path))
    typer.echo(f"File: {path}", err=True)


@distill_app.command("discard")
def discard_cmd(ctx: typer.Context, plan_id: str = typer.Argument(..., metavar="ID")) -> None:
    """Drop a waiting plan. The session is not distilled again."""
    path = _find_waiting(ctx, plan_id)
    path.unlink(missing_ok=True)
    typer.echo(f"Discarded {path.stem}.")


@distill_app.command("apply")
def apply_cmd(
    ctx: typer.Context,
    plan: Optional[str] = typer.Argument(
        None, help="A file written by 'distill propose', or an ID from 'distill list'"),
    every: bool = typer.Option(False, "--all", help="Every plan that 'distill list' shows"),
) -> None:
    """Do what PLAN says. Safe to repeat: what is known already is left."""
    if every == (plan is not None):
        raise typer.BadParameter("name a plan, or pass --all")
    if plan is not None and Path(plan).exists():
        waiting = {p.resolve() for p in _waiting(ctx)}
        paths = [Path(plan)]
    else:
        # Oldest first: a later session may correct an earlier one.
        paths = _waiting(ctx)[::-1] if plan is None else [_find_waiting(ctx, plan)]
        waiting = {p.resolve() for p in paths}
    if not paths:
        typer.echo("No plan is waiting.")
    for path in paths:
        data = read_plan(path)
        with out.friendly_errors():
            res = ctx.obj["store"].apply_distill(data)
        _print_applied(res)
        if path.resolve() in waiting:
            path.unlink(missing_ok=True)
