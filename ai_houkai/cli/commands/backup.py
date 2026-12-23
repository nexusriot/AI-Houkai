"""Backing up and restoring a whole store.

Commands
    houkai backup [DEST]              Back up every collection and what belongs to it.
    houkai backup list [DIR]          The backups there are.
    houkai backup verify ARCHIVE      Check a backup's files against its manifest.
    houkai backup restore ARCHIVE     Put a store back as it was.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table
from typer.core import TyperGroup

from ai_houkai import backup as backups
from ai_houkai.cli import output as out
from ai_houkai.memory_system.backup import DEFAULT_DIR


class _CreateByDefault(TyperGroup):
    """``houkai backup [DEST]`` was there before the other commands were."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if not args or args[0] not in {*self.commands, "--help"}:
            args = ["create", *args]
        return super().parse_args(ctx, args)


backup_app = typer.Typer(
    name="backup", cls=_CreateByDefault,
    help="Back up the whole store, and restore it. Without a command: create.")


def _size(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MB" if n >= 1024 * 1024 else f"{n / 1024:.1f} KB"


@backup_app.command("create")
def create_cmd(
    ctx: typer.Context,
    dest: str = typer.Argument(DEFAULT_DIR, help="A directory, or a name ending in .ahkbak"),
    tar: bool = typer.Option(False, "--tar", help="One .ahkbak.tar file instead of a directory"),
    keep: Optional[int] = typer.Option(
        None, "--keep", min=1, help="Then delete all but the newest N backups of this store there"),
    no_lock: bool = typer.Option(False, "--no-lock", help="Do not wait for writers"),
    timeout: float = typer.Option(30.0, "--timeout", min=0.0,
                                  help="How long to wait for writers (s)"),
    label: str = typer.Option("", "--label", help="A note kept in the backup"),
) -> None:
    """Back up every collection, the journal, the trash and the rest."""
    if not Path(ctx.obj["config"].store_path).exists():
        typer.echo(f"Error: store path {ctx.obj['config'].store_path} does not exist.", err=True)
        raise typer.Exit(1)
    store = ctx.obj["store"]
    try:
        summary = store.backup(dest, tar=tar, lock=not no_lock, lock_timeout=timeout, label=label)
    except (backups.BackupError, OSError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    for warning in summary.warnings:
        typer.echo(f"Warning: {warning}", err=True)
    total = sum(c["count"] for c in summary.collections)
    typer.echo(f"Backup written to {summary.path} ({len(summary.collections)} collection(s), "
               f"{total} memories, {_size(summary.bytes)})")
    if keep is not None:
        for old in backups.prune_backups(summary.path.parent, store.path, keep):
            typer.echo(f"Deleted {old}")


@backup_app.command("list")
def list_cmd(
    directory: str = typer.Argument(DEFAULT_DIR, help="Where to look"),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|json"),
) -> None:
    """List backups, newest first."""
    found = backups.list_backups(directory)
    if fmt == "json":
        typer.echo(json.dumps([b.to_dict() for b in found], indent=2))
        return
    if not found:
        typer.echo(f"No backups in {directory}.")
        return
    table = Table("name", "made", "size", "memories", "collections")
    for b in found:
        what = {"legacy": "legacy (unverified)", "incomplete": "INCOMPLETE"}.get(
            b.state, ", ".join(c["name"] for c in b.collections))
        table.add_row(b.path.name, out.fmt_ts(b.created_at), _size(b.bytes),
                      str(sum(c["count"] for c in b.collections)) if b.state == "ok" else "", what)
    Console().print(table)


@backup_app.command("verify")
def verify_cmd(archive: str = typer.Argument(..., help="The backup to check")) -> None:
    """Check every file of a backup against its manifest."""
    try:
        info = backups.verify(archive)
    except backups.BackupError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{info.path} is whole: {len(info.collections)} collection(s), "
               f"{sum(c['rows_exported'] for c in info.collections)} memories, "
               f"made {out.fmt_ts(info.created_at)}")


@backup_app.command("restore")
def restore_cmd(
    ctx: typer.Context,
    archive: str = typer.Argument(..., help="The backup to restore"),
    to: Optional[str] = typer.Option(None, "--to", help="Where (default: the configured store)"),
    collection: list[str] = typer.Option([], "--collection", "-c",
                                         help="Only this collection (repeatable)"),
    force: bool = typer.Option(False, "--force",
                               help="Replace an existing store; it is moved aside, not deleted"),
    regenerate: bool = typer.Option(False, "--regenerate-vectors",
                                    help="Embed the text again with the configured embedder"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Check the backup and stop"),
) -> None:
    """Put a store back as it was when the backup was made.

    Stop every server using it first. The whole store is replaced, also when
    only some collections are restored.
    """
    source = Path(archive).expanduser()
    if (source / "chroma.sqlite3").exists():
        typer.echo(f"{source} is a plain copy of a Chroma directory, made by an older version, "
                   f"and cannot be checked.\nTo use it: stop every ai-houkai process, move the "
                   f"present store away, and copy this directory to its place:\n"
                   f"    cp -r {source} {to or ctx.obj['config'].store_path}", err=True)
        raise typer.Exit(2)
    try:
        summary = backups.restore(
            source, to or ctx.obj["config"].store_path, collections=collection or None,
            force=force, regenerate_vectors=regenerate, dry_run=dry_run, actor="cli")
    except (backups.BackupError, ImportError, OSError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    for warning in summary.warnings:
        typer.echo(f"Warning: {warning}", err=True)
    typer.echo(f"{'Would restore' if dry_run else 'Restored'} {summary.path} as of "
               f"{out.fmt_ts(summary.created_at)}:")
    for name, count in summary.collections.items():
        typer.echo(f"  {name}: {count} memories")
    if summary.replaced:
        typer.echo(f"The previous store is in {summary.replaced}")
