"""Links commands — proposals from shared names."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.cli.plans import read_plan, write_plan
from ai_houkai.memory_system.autolinks import MAX_LINKS, MAX_PER_MEMORY
from ai_houkai.memory_system.corecall import MIN_COUNT

links_app = typer.Typer(
    name="links",
    help="Suggest and apply links between memories that share names, "
         "or that are recalled together.",
    no_args_is_help=True,
)


@links_app.command("suggest")
def suggest_cmd(
    ctx: typer.Context,
    out_path: Optional[Path] = typer.Option(None, "--out", help="Write the plan here"),
    max_links: int = typer.Option(MAX_LINKS, "--max-links", min=0),
    max_per_memory: int = typer.Option(MAX_PER_MEMORY, "--max-per-memory", min=0),
    corecall: bool = typer.Option(
        False, "--corecall",
        help="Propose from use: memories that recalls returned together"),
    min_count: int = typer.Option(
        MIN_COUNT, "--min-count", min=1, help="With --corecall: times seen together"),
) -> None:
    """Show which memories would be linked, strongest first."""
    store = ctx.obj["store"]
    if corecall:
        with out.friendly_errors():
            plan = store.plan_corecall_links(min_count=min_count, max_links=max_links,
                                             max_per_memory=max_per_memory)
        for entry in plan["links"]:
            typer.echo(f"{entry['count']:4d}x  {out.short_id(entry['src'])} {entry['preview_src']}\n"
                       f"       {out.short_id(entry['dst'])} {entry['preview_dst']}")
        if not plan["links"]:
            typer.echo(f"Nothing to suggest from {plan['recalls']} counted recall(s). Counting "
                       "is off unless corecall = true in the config file "
                       "(or AI_HOUKAI_CORECALL=1).")
        elif out_path is not None:
            write_plan(out_path, plan, "houkai links apply")
        return
    with out.friendly_errors():
        plan = store.plan_autolinks(max_links=max_links,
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
        store = ctx.obj["store"]
        res = (store.apply_corecall_links(data)
               if isinstance(data, dict) and data.get("kind") == "corecall"
               else store.apply_autolinks(data, force=force))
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
    corecall: bool = typer.Option(
        False, "--corecall", help="Remove the links made from co-recall instead, all of them"),
) -> None:
    """Remove applied links whose shared names are gone. Your own links stay."""
    with out.friendly_errors():
        res = ctx.obj["store"].prune_autolinks(apply=apply, corecall=corecall)
    for edge in res["stale"]:
        why = (f"recalled together {edge.get('count', 0)}x" if corecall
               else ", ".join(edge.get("shared", [])))
        typer.echo(f"{out.short_id(edge['src'])} → {out.short_id(edge['dst'])}  ({why})")
    typer.echo(f"Unlinked {res['removed']} pair(s)." if apply
               else f"Would unlink {len(res['stale'])} pair(s).")
