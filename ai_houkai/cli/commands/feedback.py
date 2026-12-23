"""Feedback on recalled memories."""

from __future__ import annotations

import json
from typing import List, Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.memory_system.feedback import feedback_report


def feedback(
    ctx: typer.Context,
    ids: List[str] = typer.Argument(..., help="Memory ids or 8-char prefixes"),
    helpful: bool = typer.Option(False, "--helpful", help="They helped"),
    unhelpful: bool = typer.Option(False, "--unhelpful", help="They were of no use"),
    wrong: bool = typer.Option(False, "--wrong", help="What they say is not so"),
    weight: float = typer.Option(1.0, "--weight", min=0.0, max=1.0, help="How much this counts"),
    query: Optional[str] = typer.Option(
        None, "--query", help="What was asked; kept only with feedback_log_queries"),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|json"),
) -> None:
    """Say whether recalled memories helped."""
    given = [name for name, on in (("helpful", helpful), ("unhelpful", unhelpful),
                                   ("wrong", wrong)) if on]
    if len(given) != 1:
        raise typer.BadParameter("give exactly one of --helpful, --unhelpful, --wrong")
    store = ctx.obj["store"]
    with out.friendly_errors():
        full = out.resolve_id_prefixes(store, ids)
        rated = store.feedback(full, given[0], weight=weight, query=query)
    report = feedback_report(full, rated, given[0])
    if out.is_machine_format(fmt):
        typer.echo(json.dumps(report, indent=2))
        return
    for mem in rated:
        typer.echo(f"{out.short_id(mem.id)}  utility {mem.utility:.2f}")
    if "hint" in report:
        typer.echo(report["hint"], err=True)
