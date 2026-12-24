"""Distill commands — the facts worth keeping from a conversation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import typer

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


def _print(plan: dict[str, Any]) -> None:
    for fact in plan["facts"]:
        typer.echo(f"{_MARKS[fact['action']]} {fact['action']:<6} {fact['text']}")
        if fact.get("target"):
            typer.echo(f"         {out.short_id(fact['target'])} {fact.get('target_preview', '')}"
                       f"  ({fact['reason']}, {fact['similarity']:.2f})")
    counts = plan["counts"]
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


@distill_app.command("apply")
def apply_cmd(
    ctx: typer.Context,
    plan: Path = typer.Argument(..., help="A file written by 'distill propose'"),
) -> None:
    """Do what PLAN says. Safe to repeat: what is known already is left."""
    data = read_plan(plan)
    with out.friendly_errors():
        res = ctx.obj["store"].apply_distill(data)
    _print_applied(res)
