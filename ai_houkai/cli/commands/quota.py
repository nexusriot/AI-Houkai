"""The cap on a collection's size.

Commands
    houkai quota status       The cap and how much of it is used.
    houkai quota plan         What would be evicted next.
    houkai quota evict        Evict now, to the mark below the cap.
"""

from __future__ import annotations

import json
from typing import Optional

import typer

from ai_houkai.cli import output as out

quota_app = typer.Typer(name="quota", help="The cap on how many memories are kept.",
                        no_args_is_help=True)

_NO_QUOTA = "No quota is set (AI_HOUKAI_MAX_MEMORIES, or [quota] max_memories in config.toml)."


@quota_app.command("status")
def status_cmd(
    ctx: typer.Context,
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|json"),
) -> None:
    """Show the cap and how much of it is used."""
    status = ctx.obj["store"].quota_status()
    if out.is_machine_format(fmt):
        typer.echo(json.dumps(status, indent=2))
    elif status is None:
        typer.echo(_NO_QUOTA)
    else:
        typer.echo(f"{status['used']} of {status['max']} memories ({status['pct']}%), "
                   f"policy: {status['policy']}")


def _lines(store, evictions) -> None:
    texts = store.get_many(e.id for e in evictions[:200])
    for e in evictions[:200]:
        text = texts[e.id].text.replace("\n", " ")[:60] if e.id in texts else ""
        typer.echo(f"  {out.short_id(e.id)}  {e.reason:<10}  {e.type:<10}  {text}")
    if len(evictions) > 200:
        typer.echo(f"  … and {len(evictions) - 200} more")


@quota_app.command("plan")
def plan_cmd(
    ctx: typer.Context,
    to: Optional[int] = typer.Option(None, "--to", min=0, help="How many memories to leave"),
) -> None:
    """Show what an eviction would remove. Removes nothing."""
    store = ctx.obj["store"]
    if to is None and store.quota_status() is None:
        typer.echo(_NO_QUOTA, err=True)
        raise typer.Exit(1)
    plan = store.eviction_plan(to)
    typer.echo(f"{len(plan)} memories would go:" if plan else "Nothing would go.")
    _lines(store, plan)


@quota_app.command("evict")
def evict_cmd(
    ctx: typer.Context,
    to: Optional[int] = typer.Option(None, "--to", min=0, help="How many memories to leave"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Move the least valuable memories to the trash. Expired ones are deleted."""
    store = ctx.obj["store"]
    if to is None and store.quota_status() is None:
        typer.echo(_NO_QUOTA, err=True)
        raise typer.Exit(1)
    plan = store.eviction_plan(to)
    if not plan:
        typer.echo("Nothing to evict.")
        return
    _lines(store, plan)
    if not out.confirm(f"Evict {len(plan)} memories?", yes=yes):
        typer.echo("Aborted.")
        return
    typer.echo(f"Evicted {len(store.evict(to))} memories.")
