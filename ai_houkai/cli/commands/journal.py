"""Audit-journal CLI commands."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ai_houkai.cli import output as out
from ai_houkai.cli.commands.timetravel import journal_undo_last
from ai_houkai.timeparse import parse_timestamp


def tail(
    ctx: typer.Context,
    n: int = typer.Option(20, "-n", "--number", help="Number of entries"),
    op: Optional[str] = typer.Option(None, "--op", help="Filter by operation"),
    actor: Optional[str] = typer.Option(None, "--actor", help="Filter by actor"),
    memory_id: Optional[str] = typer.Option(None, "--id", help="Filter by memory id"),
    include_archives: bool = typer.Option(False, "--all", help="Include rotated archives"),
) -> None:
    """Show the most recent journal entries (newest first)."""
    out.non_negative(n, "--number")
    store = ctx.obj["store"]
    entries = list(store.journal.read(
        op=op, actor=actor, memory_id=memory_id,
        include_archives=include_archives,
    ))
    # `entries[-0:]` is the whole list, so ask for none explicitly.
    entries = entries[-n:][::-1] if n else []
    if not entries:
        typer.echo("(no journal entries)")
        return

    table = Table(title=f"Audit journal — {len(entries)} entries")
    table.add_column("seq", style="dim")
    table.add_column("ts", style="dim")
    table.add_column("time", style="dim")
    table.add_column("op")
    table.add_column("actor", style="cyan")
    table.add_column("summary")
    for e in entries:
        when = datetime.fromtimestamp(e.ts).strftime("%Y-%m-%d %H:%M:%S")
        # Raw epoch ts is what `journal show`/`undo` take as their argument.
        table.add_row(str(e.seq or ""), f"{e.ts:.3f}", when, e.op, e.actor, e.summary())
    Console().print(table)


def show(
    ctx: typer.Context,
    ts: float = typer.Argument(..., help="Entry timestamp (from `journal tail`)"),
) -> None:
    """Pretty-print one journal entry by timestamp."""
    store = ctx.obj["store"]
    entry = store.journal.find_by_ts(ts)
    if entry is None:
        typer.echo(f"No entry at ts={ts}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps({
        "seq": entry.seq, "ts": entry.ts, "op": entry.op, "actor": entry.actor, "id": entry.id,
        "before": entry.before, "after": entry.after, "meta": entry.meta,
    }, indent=2))


def undo(
    ctx: typer.Context,
    ts: Optional[float] = typer.Argument(None, help="Entry timestamp to reverse"),
    seq: Optional[int] = typer.Option(None, "--seq", help="Entry number to reverse"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Reverse a single journal entry, given by timestamp or by number."""
    if (ts is None) == (seq is None):
        raise typer.BadParameter("give either a timestamp or --seq")
    store = ctx.obj["store"]
    entry = (store.journal.find_by_seq(seq) if seq is not None
             else store.journal.find_by_ts(ts))
    if entry is None:
        typer.echo(f"No entry at {f'ts={ts}' if seq is None else f'seq={seq}'}", err=True)
        raise typer.Exit(1)
    if not out.confirm(f"Undo {entry.op} {entry.id[:8]}?", yes=yes):
        typer.echo("Aborted.")
        return
    ok = store.undo(entry)
    typer.echo("Undone." if ok else "Could not undo this entry.")
    if not ok:
        raise typer.Exit(1)


def verify(
    ctx: typer.Context,
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """Check the journal files: numbering, checksums, torn lines."""
    report = ctx.obj["store"].journal.verify()
    if fmt == "json":
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        for f in report.files:
            typer.echo(f"{f.name}: {f.entries} entries"
                       + (f", {f.unnumbered} without a number" if f.unnumbered else ""))
            if f.unreadable:
                typer.echo(f"  {f.unreadable} unreadable line(s)")
            if f.bad_crc:
                typer.echo(f"  altered since written: seq {_some(f.bad_crc)}")
            if f.duplicates:
                typer.echo(f"  number used twice: seq {_some(f.duplicates)}")
        for first, last in report.gaps:
            typer.echo(f"missing: seq {first}–{last}")
        typer.echo(f"seq {report.oldest}–{report.head}: {'ok' if report.ok else 'damaged'}")
    if not report.ok:
        raise typer.Exit(1)


def compact(
    ctx: typer.Context,
    keep_days: float = typer.Option(30.0, "--keep-days",
                                    help="Keep this many days of history as it is"),
    before: Optional[str] = typer.Option(
        None, "--before", help="Fold what was written before this moment instead "
                               "(a date, a timestamp, or e.g. 7d)"),
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """Fold the older part of the journal into one entry per memory.

    History from that moment on is kept as it is; before it, only the state
    each memory had then. Entries that are folded can no longer be undone.
    """
    cut = parse_timestamp(before) if before else None
    summary = ctx.obj["store"].compact_journal(keep_days=keep_days, before=cut)
    if fmt == "json":
        typer.echo(json.dumps(summary.to_dict(), indent=2))
    elif not summary.folded:
        typer.echo("Nothing to fold.")
    else:
        typer.echo(f"Folded {summary.folded} entries into {summary.snapshots} "
                   f"({summary.bytes_before:,} → {summary.bytes_after:,} bytes). "
                   f"History is whole from "
                   f"{datetime.fromtimestamp(summary.kept_from).isoformat(timespec='seconds')}.")


def encrypt(ctx: typer.Context) -> None:
    """Seal the journal lines written before the key was set."""
    typer.echo(f"Sealed {ctx.obj['store'].encrypt_journal()} line(s).")


def decrypt(ctx: typer.Context) -> None:
    """Write the journal plain again and stop asking for the key."""
    changed = ctx.obj["store"].encrypt_journal(decrypt=True)
    typer.echo(f"Opened {changed} line(s). The journal is no longer encrypted: "
               f"unset AI_HOUKAI_KEY, or new lines will be sealed again.")


def _some(seqs: list[int]) -> str:
    more = len(seqs) - 10
    return ", ".join(map(str, seqs[:10])) + (f" and {more} more" if more > 0 else "")


FOLLOW_SECONDS = 1.0


def changes(
    ctx: typer.Context,
    since: Optional[int] = typer.Option(
        None, "--since", help="Journal number to start after (default: the last 20 changes; "
                              "with --follow, only new ones)"),
    limit: int = typer.Option(500, "--limit", "-n", min=1, help="Most changes to print"),
    include: str = typer.Option("ids", "--include", help="ids | after | full"),
    follow: bool = typer.Option(False, "--follow", "-F", help="Keep printing new changes"),
) -> None:
    """Print what changed in the store, one JSON object per line."""
    store = ctx.obj["store"]
    with out.friendly_errors():
        if since is None:
            since = store.changes(0, limit=1).head
            if not follow:
                newest = store.journal.tail(20)
                since = max((newest[0].seq if newest else since + 1) - 1, 0)
        page = store.changes(since, limit=limit, include=include)
    try:
        while True:
            if page.reset and not page.changes:
                typer.echo(json.dumps({"kind": "reset", "seq": page.next}))
            for change in page.changes:
                typer.echo(json.dumps(change.to_dict()))
            if not follow:
                return
            if page.next == page.head:
                time.sleep(FOLLOW_SECONDS)
            page = store.changes(page.next, limit=limit, include=include)
    except KeyboardInterrupt:
        return


journal_app = typer.Typer(help="Inspect the audit journal.", no_args_is_help=True)
journal_app.command("tail")(tail)
journal_app.command("show")(show)
journal_app.command("undo")(undo)
journal_app.command("undo-last")(journal_undo_last)
journal_app.command("verify")(verify)
journal_app.command("compact")(compact)
journal_app.command("encrypt")(encrypt)
journal_app.command("decrypt")(decrypt)
