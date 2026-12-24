"""Privacy CLI commands: what the store would redact, what it holds, erasing a
scope, and making an encryption key."""

from __future__ import annotations

import json
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.crypto import generate_key
from ai_houkai.privacy import all_kinds, check_kinds, redact_pii


def _kinds(kinds: Optional[list[str]]) -> Optional[list[str]]:
    return list(check_kinds(kinds)) if kinds else None


def check(
    text: str = typer.Argument(..., help="Text to look at"),
    kind: Optional[list[str]] = typer.Option(
        None, "--kind", help=f"Look only for this kind; repeat ({', '.join(all_kinds())})"),
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """Show how a text would be stored under privacy = "redact". Touches no store."""
    redacted, found = redact_pii(text, _kinds(kind))
    if fmt == "json":
        typer.echo(json.dumps({"text": redacted, "kinds": found}))
        return
    typer.echo(redacted)
    typer.echo(f"found: {', '.join(found) if found else 'nothing'}", err=True)


def scan(
    ctx: typer.Context,
    kind: Optional[list[str]] = typer.Option(
        None, "--kind", help="Look only for this kind; repeat"),
    limit: int = typer.Option(50, "--limit", help="How many memories to list"),
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """List the memories that hold personal data. Reads only; no value is shown."""
    report = ctx.obj["store"].pii_scan(limit=limit, kinds=_kinds(kind))
    if fmt == "json":
        typer.echo(json.dumps(report, indent=2))
        return
    typer.echo(f"{report['with_pii']} of {report['scanned']} memories hold personal data "
               f"(privacy = {report['mode']})")
    for name, count in report["by_kind"].items():
        typer.echo(f"  {name}: {count}")
    for row in report["memories"]:
        typer.echo(f"{row['id'][:8]}  {', '.join(row['kinds'])}")
    if report["truncated"]:
        typer.echo("… and more; raise --limit to list them")


def erase(
    ctx: typer.Context,
    owner: str = typer.Option("", "--owner", help="Erase this owner's memories"),
    agent: str = typer.Option("", "--agent", help="… of this agent"),
    session: str = typer.Option("", "--session", help="… of this session"),
    apply: bool = typer.Option(False, "--apply", help="Erase; without it, only count"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
    no_verify: bool = typer.Option(False, "--no-verify",
                                   help="Do not search the store directory afterwards"),
    fmt: str = typer.Option("text", "--format", "-f", help="text | json"),
) -> None:
    """Remove everything written for an owner, agent or session, from every
    file the store keeps. Cannot be undone. Best-effort: read the receipt."""
    store = ctx.obj["store"]
    scope = {"owner_id": owner, "agent_id": agent, "session_id": session}
    plan = store.erase_scope(scope)
    if not apply:
        if fmt == "json":
            typer.echo(json.dumps(plan, indent=2))
        else:
            typer.echo(f"Would erase {plan['memories']} memories, {plan['trash']} in the "
                       f"trash and {plan['journal_entries']} journal entries. "
                       f"Run again with --apply.")
        return
    if not out.confirm(f"Erase {plan['memories']} memories and their history for good?",
                       yes=yes):
        typer.echo("Aborted.")
        return
    receipt = store.erase_scope(scope, apply=True, verify=not no_verify)
    if fmt == "json":
        typer.echo(json.dumps(receipt, indent=2))
    else:
        typer.echo(f"Erased {receipt['memories']} memories, {receipt['trash']} in the trash "
                   f"and {receipt['journal_entries']} journal entries.")
        typer.echo(f"Receipt: {receipt['receipt']}")
        for left in receipt["residue"]:
            typer.echo(f"  still found in {left['file']} ({left['hits']} place(s))", err=True)
        if receipt["vector_store"]["error"]:
            typer.echo(f"  the vector store was not cleaned: "
                       f"{receipt['vector_store']['error']}", err=True)
    if not receipt["complete"]:
        raise typer.Exit(1)


def keygen() -> None:
    """Print a new encryption key. Keep it: nothing can recover it. Touches no store."""
    typer.echo(generate_key())


privacy_app = typer.Typer(help="Personal data: find it, erase a scope, make a key.",
                          no_args_is_help=True)
privacy_app.command("check")(check)
privacy_app.command("scan")(scan)
privacy_app.command("erase")(erase)
privacy_app.command("keygen")(keygen)
