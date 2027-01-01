"""Keep this store the same as the ones on other machines."""

from __future__ import annotations

import json
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.cli.config import load_sync


def sync(
    ctx: typer.Context,
    folder: Optional[str] = typer.Argument(
        None, help="Folder that reaches every machine (default: [sync] dir in config.toml)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only say what would happen"),
    status: bool = typer.Option(False, "--status", help="List the stores that use the folder"),
    allow_deletes: bool = typer.Option(
        False, "--allow-deletes",
        help="Pass on that more than half of this collection was deleted here"),
    rejoin: bool = typer.Option(
        False, "--rejoin",
        help="Forget earlier rounds and join anew; brings back what was lost here"),
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """Exchange changes with your other machines through a shared folder.

    Run it on each of them now and then, or set [sync] dir and let
    `houkai maintenance` do it.
    """
    folder = folder or load_sync()
    if not folder:
        raise typer.BadParameter("name a folder, or set [sync] dir in config.toml")
    store = ctx.obj["store"]
    if status:
        found = store.sync_status(folder)
        if fmt == "json":
            typer.echo(json.dumps(found, indent=2))
            return
        typer.echo(f"{found['folder']}{'' if found['exists'] else ' (not there)'}")
        for peer in found["stores"]:
            when = out.fmt_ts(peer["written_at"]) if peer["readable"] else "cannot be read"
            typer.echo(f"  {peer['replica'][:8]}  {peer['host'] or '?':<20} {when}"
                       f"{'  (this store)' if peer['this'] else ''}")
        if not found["stores"]:
            typer.echo("  no store has synced here yet")
        return
    with out.friendly_errors():
        report = store.sync_with(folder, dry_run=dry_run, allow_deletes=allow_deletes,
                                 rejoin=rejoin)
    if fmt == "json":
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    for message in report.warnings:
        typer.echo(f"Warning: {message}", err=True)
    typer.echo(f"{'Would take in' if dry_run else 'Took in'}: {report.added} added, "
               f"{report.updated} updated, {report.deleted} deleted; "
               f"{report.sent} changed here  ({len(report.peers)} other stores)")
    if report.conflicts:
        typer.echo(f"{len(report.conflicts)} edited on two machines at once; the texts that "
                   f"lost are kept, superseded and tagged sync-conflict:")
        for mid in report.conflicts:
            typer.echo(f"  {out.short_id(mid)}")
