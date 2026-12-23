"""Sources commands — what tracked ingest has filed."""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ai_houkai.cli import output as out

sources_app = typer.Typer(
    name="sources",
    help="List and remove ingested documents and transcripts.",
    no_args_is_help=True,
)


@sources_app.command("list")
def list_cmd(
    ctx: typer.Context,
    prefix: Optional[str] = typer.Option(
        None, "--prefix", help="Only sources starting with this, e.g. file: or transcript:"),
    fmt: str = typer.Option("auto", "--format", help="auto|table|json"),
) -> None:
    """Every tracked source, most recently ingested first."""
    found = ctx.obj["store"].list_sources(prefix=prefix)
    if fmt == "json":
        typer.echo(json.dumps([s.to_dict() for s in found], indent=2, ensure_ascii=False))
        return
    if not found:
        typer.echo("No tracked sources.")
        return
    table = Table("source", "state", "chunks", "live", "retired", "ingested")
    for s in found:
        table.add_row(s.source, s.state, str(s.chunk_total), str(s.live),
                      str(s.retired), out.fmt_age(s.updated_at))
    Console().print(table)


@sources_app.command("forget")
def forget_cmd(
    ctx: typer.Context,
    source: str = typer.Argument(..., help="Source id, as shown by 'sources list'"),
    apply: bool = typer.Option(False, "--apply", help="Really remove (default: dry run)"),
    hard: bool = typer.Option(False, "--hard", help="Delete for good instead of trashing"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Remove every chunk filed from SOURCE."""
    store = ctx.obj["store"]
    with out.friendly_errors():
        count = store.forget_source(source, dry_run=True)
        if not apply:
            typer.echo(f"Would remove {count} memories. Pass --apply to do it.")
            return
        how = "Permanently delete" if hard else "Trash"
        if not out.confirm(f"{how} {count} memories from {source!r}?", yes=yes):
            typer.echo("Aborted.")
            return
        removed = store.forget_source(source, dry_run=False, hard=hard)
    typer.echo(f"{'Deleted' if hard else 'Trashed'} {removed} memories.")
