"""Known gaps: what the store is known not to hold."""

from __future__ import annotations

import json
from typing import List, Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.memory_system.gaps import gap_report


def open_(
    ctx: typer.Context,
    question: str = typer.Argument(..., help="What is not known, as you would ask it"),
    tag: Optional[List[str]] = typer.Option(None, "--tag", "-t", help="Tag; repeat"),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|json"),
) -> None:
    """Record that the store has no answer to a question."""
    with out.friendly_errors():
        gap, new = ctx.obj["store"].gap_open(question, tags=tag or ())
    if out.is_machine_format(fmt):
        typer.echo(json.dumps({"new": new, **gap_report(gap)}, indent=2))
        return
    typer.echo(f"{out.short_id(gap.id)}  {'opened' if new else 'open already, asked again'}")


def list_(
    ctx: typer.Context,
    status: str = typer.Option("open", "--status", "-s", help="open | resolved | all"),
    limit: int = typer.Option(50, "--limit", "-n", min=0, help="How many to list"),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|json"),
) -> None:
    """List the gaps, newest first."""
    store = ctx.obj["store"]
    with out.friendly_errors():
        gaps = store.gap_list(status, limit=limit)
    state = store.gap_status()
    if out.is_machine_format(fmt):
        typer.echo(json.dumps({"gaps": [gap_report(g) for g in gaps], **state}, indent=2))
        return
    for gap in gaps:
        answer = f"  -> {out.short_id(gap.superseded_by)}" if gap.superseded_by else ""
        typer.echo(f"{out.short_id(gap.id)}  asked {gap.access_count + 1}x  {gap.text}{answer}")
    closing = (f"closed by itself at similarity {state['threshold']:g}"
               if state["auto_resolve"] else "closed by hand only")
    auto = state["auto_opened"]
    opened = (f" {auto['open'] + auto['resolved']} opened by the store, "
              f"{auto['resolved']} of them answered." if state["auto_open"] or any(auto.values())
              else "")
    typer.echo(f"{state['open']} open, {state['resolved']} resolved; {closing}.{opened}", err=True)


def resolve(
    ctx: typer.Context,
    gap_id: str = typer.Argument(..., help="The gap: id or 8-char prefix"),
    answer_id: str = typer.Argument(..., help="The memory that answers it"),
) -> None:
    """Close a gap with the memory that answers it. `houkai restore` reopens it."""
    store = ctx.obj["store"]
    with out.friendly_errors():
        gap, answer = out.resolve_id_prefixes(store, [gap_id, answer_id])
        store.gap_resolve(gap, answer)
    typer.echo(f"{out.short_id(gap)} answered by {out.short_id(answer)}")


def check(
    ctx: typer.Context,
    text: str = typer.Argument(..., help="A text that might be an answer"),
    threshold: Optional[float] = typer.Option(
        None, "--threshold", help="Similarity it takes (default: the store's, or 0.65)"),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|json"),
) -> None:
    """Show which open gaps a text would close. Changes nothing."""
    with out.friendly_errors():
        found = ctx.obj["store"].gap_matches(text, threshold=threshold)
    if out.is_machine_format(fmt):
        typer.echo(json.dumps([{"similarity": s, **gap_report(g)} for g, s in found], indent=2))
        return
    for gap, score in found:
        typer.echo(f"{score:.2f}  {out.short_id(gap.id)}  {gap.text}")
    if not found:
        typer.echo("No open gap is that close.", err=True)


gap_app = typer.Typer(help="Known gaps: what the store is known not to hold.",
                      no_args_is_help=True)
gap_app.command("open")(open_)
gap_app.command("list")(list_)
gap_app.command("resolve")(resolve)
gap_app.command("check")(check)
