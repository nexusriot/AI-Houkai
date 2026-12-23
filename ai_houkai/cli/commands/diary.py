"""Diary and wake-up commands."""

from __future__ import annotations

import json
import time
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.timeparse import parse_timestamp

diary_app = typer.Typer(
    name="diary",
    help="Read and write an agent's diary.",
    no_args_is_help=True,
)


@diary_app.command("write")
def write_cmd(
    ctx: typer.Context,
    agent: str = typer.Argument(..., help="Whose diary, e.g. claude-code"),
    entry: str = typer.Argument(..., help="What to record"),
    topic: Optional[str] = typer.Option(None, "--topic"),
    project: Optional[str] = typer.Option(None, "--project"),
    importance: Optional[float] = typer.Option(None, "-i", "--importance", min=0.0, max=1.0),
) -> None:
    """Append an entry to AGENT's diary."""
    with out.friendly_errors():
        mem, _ = ctx.obj["store"].diary_write(
            agent, entry, topic=topic, project=project, importance=importance)
    typer.echo(f"Wrote {out.short_id(mem.id)} to {mem.source}")


@diary_app.command("read")
def read_cmd(
    ctx: typer.Context,
    agent: str = typer.Argument("claude-code", help="Whose diary"),
    last_n: int = typer.Option(10, "-n", "--last", min=1, help="How many entries"),
    project: Optional[str] = typer.Option(None, "--project"),
    since: Optional[str] = typer.Option(None, "--since", help="Date, or a span like 7d"),
    fmt: str = typer.Option("auto", "--format", help="auto|text|json"),
) -> None:
    """AGENT's latest entries, newest first."""
    with out.friendly_errors():
        mems = ctx.obj["store"].diary_read(
            agent, last_n=last_n, project=project, since=parse_timestamp(since))
    if fmt == "json":
        typer.echo(json.dumps([m.to_dict() for m in mems], indent=2, ensure_ascii=False))
        return
    if not mems:
        typer.echo("No entries.")
        return
    for mem in mems:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(mem.created_at))
        typer.echo(f"[{when}] {mem.text}\n")


def wakeup(
    ctx: typer.Context,
    token_budget: int = typer.Option(400, "--budget", min=0, help="Tokens for recalled data"),
    project: Optional[str] = typer.Option(None, "--project", help="Leave out other projects"),
    min_trust: str = typer.Option("reported", "--min-trust",
                                  help="trusted | reported | untrusted"),
) -> None:
    """Print the context a new session starts with."""
    with out.friendly_errors():
        pack = ctx.obj["store"].wakeup_pack(
            token_budget=token_budget, project=project, min_trust=min_trust)
    typer.echo(pack.text or "Nothing to show yet.")
