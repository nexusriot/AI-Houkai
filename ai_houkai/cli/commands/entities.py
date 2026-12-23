"""Entities commands — the names memories mention."""

from __future__ import annotations

import json

import typer

from ai_houkai.cli import output as out
from ai_houkai.memory_system.entities import EntityRegistry, check_entities, entity_key

entities_app = typer.Typer(
    name="entities",
    help="Manage the names used to filter, rank and link memories.",
    no_args_is_help=True,
)


def _open(ctx: typer.Context) -> tuple[EntityRegistry, object]:
    cfg = ctx.obj["config"]
    path = EntityRegistry.path_for(cfg.store_path, cfg.collection)
    return EntityRegistry.load(path), path


@entities_app.command("show")
def show_cmd(ctx: typer.Context) -> None:
    """Print the registry."""
    with out.friendly_errors():
        registry, _ = _open(ctx)
    typer.echo(json.dumps(
        {"people": registry.people, "projects": registry.projects,
         "aliases": registry.aliases, "blocked": registry.blocked},
        indent=2, ensure_ascii=False))


@entities_app.command("add")
def add_cmd(
    ctx: typer.Context,
    name: str = typer.Argument(...),
    person: bool = typer.Option(False, "--person", help="A person rather than a project"),
) -> None:
    """Always recognise NAME, whatever its case."""
    with out.friendly_errors():
        [name] = check_entities([name])
        registry, path = _open(ctx)
        if person:
            registry.people.setdefault(name, {})
        elif name not in registry.projects:
            registry.projects.append(name)
        registry.save(path)
    typer.echo(f"Added {name!r}. Run 'houkai entities backfill' for memories already stored.")


@entities_app.command("alias")
def alias_cmd(
    ctx: typer.Context,
    alias: str = typer.Argument(..., help="A spelling, e.g. k8s"),
    name: str = typer.Argument(..., help="What it stands for, e.g. Kubernetes"),
) -> None:
    """Record ALIAS as another spelling of NAME."""
    with out.friendly_errors():
        [alias], [name] = check_entities([alias]), check_entities([name])
        registry, path = _open(ctx)
        registry.aliases[alias] = name
        registry.save(path)
    typer.echo(f"{alias!r} now means {name!r}.")


@entities_app.command("block")
def block_cmd(ctx: typer.Context, name: str = typer.Argument(...)) -> None:
    """Never treat NAME as an entity."""
    with out.friendly_errors():
        registry, path = _open(ctx)
        if not registry.is_blocked(name):
            registry.blocked.append(name)
            registry.save(path)
    typer.echo(f"Blocked {entity_key(name)!r}.")


@entities_app.command("backfill")
def backfill_cmd(
    ctx: typer.Context,
    apply: bool = typer.Option(False, "--apply", help="Really write (default: dry run)"),
) -> None:
    """Find the names in memories that have none recorded."""
    with out.friendly_errors():
        res = ctx.obj["store"].backfill_entities(apply=apply)
    typer.echo(f"{'Annotated' if apply else 'Would annotate'} {res['memories']} memories.")
    for name, count in res["top"]:
        typer.echo(f"  {count:4d}  {name}")
    if res["memories"] and not apply:
        typer.echo("Pass --apply to write.")
