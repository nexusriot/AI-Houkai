"""Links commands — proposals from shared names."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.cli.plans import read_plan, write_plan
from ai_houkai.memory_system.autolinks import MAX_LINKS, MAX_PER_MEMORY

links_app = typer.Typer(
    name="links",
    help="Suggest and apply links between memories that share names.",
    no_args_is_help=True,
)


@links_app.command("suggest")
def suggest_cmd(
    ctx: typer.Context,
    out_path: Optional[Path] = typer.Option(None, "--out", help="Write the plan here"),
    max_links: int = typer.Option(MAX_LINKS, "--max-links", min=0),
    max_per_memory: int = typer.Option(MAX_PER_MEMORY, "--max-per-memory", min=0),
) -> None:
    """Show which memories would be linked, strongest first."""
    with out.friendly_errors():
        plan = ctx.obj["store"].plan_autolinks(max_links=max_links,
                                               max_per_memory=max_per_memory)
    for entry in plan["links"]:
        typer.echo(f"{entry['weight']:.2f}  {', '.join(entry['shared_entities'])}\n"
                   f"      {out.short_id(entry['src'])} {entry['preview_src']}\n"
                   f"      {out.short_id(entry['dst'])} {entry['preview_dst']}")
    if not plan["links"]:
        typer.echo("Nothing to suggest. Memories need entities first: "
                   "houkai entities backfill --apply")
    elif out_path is not None:
        write_plan(out_path, plan, "houkai links apply")


@links_app.command("apply")
def apply_cmd(
    ctx: typer.Context,
    plan: Path = typer.Argument(..., help="A file written by 'links suggest --out'"),
    force: bool = typer.Option(False, "--force", help="Apply although the store changed"),
) -> None:
    """Create the links in PLAN."""
    data = read_plan(plan)
    with out.friendly_errors():
        res = ctx.obj["store"].apply_autolinks(data, force=force)
    typer.echo(f"Linked {res['applied']} pair(s), skipped {res['skipped']}.")


@links_app.command("reindex")
def reindex_cmd(
    ctx: typer.Context,
    check: bool = typer.Option(False, "--check",
                               help="Only compare the index with the links; exit 1 if it differs"),
) -> None:
    """Index incoming links, so that asking what points at a memory is quick."""
    store = ctx.obj["store"]
    with out.friendly_errors():
        report = store.links_reindex(check=check)
    if not check:
        typer.echo(f"Indexed {report.edges} link(s); {len(report.differing)} memories updated.")
        return
    if not report.built:
        typer.echo("Not indexed yet: run `houkai links reindex`.")
        raise typer.Exit(1)
    if report.differing:
        typer.echo(f"{len(report.differing)} memories list the wrong incoming links: "
                   + ", ".join(map(out.short_id, report.differing[:10])))
        raise typer.Exit(1)
    typer.echo(f"{report.edges} link(s), index is right.")


@links_app.command("prune-auto")
def prune_cmd(
    ctx: typer.Context,
    apply: bool = typer.Option(False, "--apply", help="Really unlink (default: dry run)"),
) -> None:
    """Remove applied links whose shared names are gone. Your own links stay."""
    with out.friendly_errors():
        res = ctx.obj["store"].prune_autolinks(apply=apply)
    for edge in res["stale"]:
        typer.echo(f"{out.short_id(edge['src'])} → {out.short_id(edge['dst'])}  "
                   f"({', '.join(edge.get('shared', []))})")
    typer.echo(f"Unlinked {res['removed']} pair(s)." if apply
               else f"Would unlink {len(res['stale'])} pair(s).")
