"""Check memories against the code they are about."""

from __future__ import annotations

import json
from typing import List, Optional

import typer

from ai_houkai.cli import output as out


def verify(
    ctx: typer.Context,
    ids: Optional[List[str]] = typer.Argument(
        None, help="Memory ids or prefixes (default: all that have anchors)"),
    accept: bool = typer.Option(
        False, "--accept",
        help="These memories are still true: take the code as it is now. Needs ids."),
    update: bool = typer.Option(
        False, "--update", help="Follow lines that only moved within their file."),
    root: Optional[str] = typer.Option(
        None, "--root", help="Checkout to compare with (default: where you are)"),
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """List the memories whose code has changed. Exits with 1 if there are any.

    Tie a memory to code with `remember --anchor PATH[:LINES|#TEXT]`.
    """
    store = ctx.obj["store"]
    if accept and not ids:
        raise typer.BadParameter("--accept needs the ids of the memories you checked")
    if update and ids:
        raise typer.BadParameter("--update looks at every memory; use --accept with ids")
    with out.friendly_errors():
        full = out.resolve_id_prefixes(store, ids) if ids else None
        report = (store.reanchor(full, root=root) if accept or update
                  else store.verify_code(full, root=root))
    if fmt == "json":
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        for row in report.memories:
            typer.echo(f"{row['status']:<9} {out.short_id(row['id'])}  "
                       f"{' '.join(row['text'].split())[:80]}")
            for a in row["anchors"]:
                if a["status"] != "ok":
                    now = f" → {a['now']}" if "now" in a else ""
                    typer.echo(f"            {a['at']}{now}  ({a['status']})")
        counts = ", ".join(f"{n} {name}" for name, n in report.counts.items() if n)
        typer.echo(f"{report.checked} memories tied to code: {counts or 'none'}"
                   + (f"; {len(report.updated)} updated" if report.updated else "")
                   + f"  [{report.repo}]")
    if report.stale:
        raise typer.Exit(1)
