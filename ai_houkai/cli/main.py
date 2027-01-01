"""houkai — AI-Houkai CLI entrypoint."""

from __future__ import annotations

import os
import sys
from typing import Optional

import typer
from chromadb.errors import ChromaError

from importlib.metadata import version, PackageNotFoundError

from ai_houkai.cli.config import (load as load_config, load_answer, load_code, load_corecall, load_experimental,
                                   load_feedback, load_privacy,
                                  load_quota)
from ai_houkai.memory_system import MemoryStore, Scope, ScopeError
from ai_houkai.memory_system.entities import auto_entities
from ai_houkai.memory_system.implicit import keep_recalls_on_disk
from ai_houkai.cli.commands.remember import remember
from ai_houkai.cli.commands.recall import recall
from ai_houkai.cli.commands.pack import pack, auto_context
from ai_houkai.cli.commands.list_cmd import list_memories
from ai_houkai.cli.commands.show import show
from ai_houkai.cli.commands.forget import forget
from ai_houkai.cli.commands.nuke import nuke
from ai_houkai.cli.commands.edit import edit, tag, bump
from ai_houkai.cli.commands.link import link, unlink, neighbors, graph
from ai_houkai.cli.commands.conflicts import conflicts, supersede, restore
from ai_houkai.cli.commands.curation import (
    merge,
    path,
    tags_app,
    trash_app,
    versions,
)
from ai_houkai.cli.commands.decay import prune, purge
from ai_houkai.cli.commands.reflect import reflect
from ai_houkai.cli.commands.io import export_cmd, import_cmd, info_cmd, rebuild_vectors_cmd
from ai_houkai.cli.commands.backup import backup_app
from ai_houkai.cli.commands.quota import quota_app
from ai_houkai.cli.commands.stats import stats
from ai_houkai.cli.commands.doctor import doctor
from ai_houkai.cli.commands.eval_cmd import eval_app
from ai_houkai.cli.commands.feedback import feedback
from ai_houkai.cli.commands.ingest import ingest
from ai_houkai.cli.commands.serve import serve
from ai_houkai.cli.commands.collections import collections_app
from ai_houkai.cli.commands.sources import sources_app
from ai_houkai.cli.commands.spool import spool_app
from ai_houkai.cli.commands.diary import diary_app, wakeup
from ai_houkai.cli.commands.entities import entities_app
from ai_houkai.cli.commands.facts import fact_app
from ai_houkai.cli.commands.links import links_app
from ai_houkai.cli.commands.distill import distill_app
from ai_houkai.cli.commands.privacy import privacy_app
from ai_houkai.cli.commands.gap import gap_app
from ai_houkai.cli.commands.topics import topics_app
from ai_houkai.cli.commands.tui_cmd import tui
from ai_houkai.cli.commands.maintenance import maintenance_app
from ai_houkai.cli.commands.journal import changes, journal_app
from ai_houkai.cli.commands.sync import sync
from ai_houkai.cli.commands.verify import verify
from ai_houkai.cli.commands.timetravel import (
    get_at,
    history,
    metrics,
    state_at,
)


app = typer.Typer(
    name="houkai",
    help="Manage AI-Houkai memories from the terminal.",
    no_args_is_help=True,
    add_completion=True,
    # A traceback with local variables could show an API key.
    pretty_exceptions_show_locals=False,
)

# What a setting, a path or a service that is wrong or away can raise.
_EXPECTED = (ValueError, OSError, ImportError, RuntimeError, ChromaError)


class _CliContext(dict):
    """The Typer context object, with ``store`` built on first use.

    Every subcommand reads ``ctx.obj["store"]``, and the root callback used to
    construct one before dispatch — for all of them, including the ones that
    never touch a store. ``houkai info archive.ahkai`` reads a gzip header and
    is documented as not touching the store, yet it took twelve seconds to
    load sentence-transformers and left a fresh chroma.sqlite3 behind; worse,
    it failed outright when the *default* store was unopenable, on a command
    that had nothing to do with it.

    A dict rather than a wrapper object so all 50-odd ``ctx.obj["store"]``
    call sites keep working untouched, and so an explicitly assigned store (in
    tests, or a caller embedding the app) still wins.
    """

    def __init__(self, config) -> None:
        super().__init__(config=config)

    def __missing__(self, key: str):
        if key != "store":
            raise KeyError(key)
        cfg = self["config"]
        store = MemoryStore(
            path=cfg.store_path, collection=cfg.collection, actor="cli",
            entity_fn=auto_entities(cfg.auto_entities),
            # So that `doctor` and `rebuild-vectors` work on a damaged store.
            unclean_exit="report",
            scope=self.get("scope"),
            **load_quota(), **load_feedback(), **load_corecall(), **load_privacy(),
            **load_experimental(), **load_answer(),
            code_root=load_code()["code_root"] or os.getcwd(),
        )
        # A process per command: what one showed, the next may use.
        keep_recalls_on_disk(store)
        self["store"] = store
        return store


def _version_callback(value: bool) -> None:
    if not value:
        return
    try:
        v = version("ai-houkai")
    except PackageNotFoundError:
        v = "unknown (not installed as a distribution)"
    typer.echo(f"houkai {v}")
    raise typer.Exit()


@app.callback()
def _callback(
    ctx: typer.Context,
    store_path: Optional[str] = typer.Option(
        None, "--store", "-S", envvar="AI_HOUKAI_PATH",
        help="Override Chroma store path",
    ),
    collection: Optional[str] = typer.Option(
        None, "--collection", "-C", envvar="AI_HOUKAI_COLLECTION",
        help="Override collection name",
    ),
    owner: Optional[str] = typer.Option(
        None, "--owner", envvar="AI_HOUKAI_OWNER_ID",
        help="See and write only this owner's memories",
    ),
    agent: Optional[str] = typer.Option(
        None, "--agent", envvar="AI_HOUKAI_AGENT_ID",
        help="See and write only this agent's memories",
    ),
    session: Optional[str] = typer.Option(
        None, "--session", envvar="AI_HOUKAI_SESSION_ID",
        help="See and write only this session's memories",
    ),
    _version: Optional[bool] = typer.Option(
        None, "--version", "-V",
        callback=_version_callback, is_eager=True, expose_value=False,
        help="Show the installed ai-houkai version and exit.",
    ),
) -> None:
    cfg = load_config()
    if store_path:
        # A quoted/env-provided `~/…` reaches us unexpanded — expand it here
        # or Chroma creates a literal ./~ directory.
        cfg.store_path = os.path.expanduser(store_path)
    if collection:
        cfg.collection = collection

    ctx.obj = _CliContext(cfg)
    try:
        ctx.obj["scope"] = Scope(owner or "", agent or "", session or "")
    except ScopeError as exc:
        raise typer.BadParameter(str(exc))


def _register() -> None:
    app.command("remember")(remember)
    app.command("recall")(recall)
    app.command("pack")(pack)
    app.command("auto-context")(auto_context)
    app.command("list")(list_memories)
    app.command("show")(show)
    app.command("forget")(forget)
    app.command("nuke")(nuke)
    app.command("edit")(edit)
    app.command("tag")(tag)
    # ignore_unknown_options so a negative delta like `-0.1` is taken as the
    # positional argument value instead of being parsed as an option flag.
    app.command("bump", context_settings={"ignore_unknown_options": True})(bump)
    app.command("link")(link)
    app.command("unlink")(unlink)
    app.command("neighbors")(neighbors)
    app.command("graph")(graph)
    app.command("conflicts")(conflicts)
    app.command("supersede")(supersede)
    app.command("merge")(merge)
    app.command("versions")(versions)
    app.command("path")(path)
    app.command("restore")(restore)
    app.command("prune")(prune)
    app.command("purge")(purge)
    app.command("reflect")(reflect)
    app.command("export")(export_cmd)
    app.command("import")(import_cmd)
    app.command("rebuild-vectors")(rebuild_vectors_cmd)
    app.command("info")(info_cmd)
    app.command("stats")(stats)
    app.command("metrics")(metrics)
    app.command("history")(history)
    app.command("state-at")(state_at)
    app.command("get-at")(get_at)
    app.command("changes")(changes)
    app.command("doctor")(doctor)
    app.command("feedback")(feedback)
    app.command("ingest")(ingest)
    app.command("serve")(serve)
    app.command("tui")(tui)
    app.command("wakeup")(wakeup)
    app.command("verify")(verify)
    app.command("sync")(sync)
    app.add_typer(eval_app, name="eval")
    app.add_typer(backup_app, name="backup")
    app.add_typer(quota_app, name="quota")
    app.add_typer(maintenance_app, name="maintenance")
    app.add_typer(journal_app, name="journal")
    app.add_typer(collections_app, name="collections")
    app.add_typer(sources_app, name="sources")
    app.add_typer(spool_app, name="spool")
    app.add_typer(diary_app, name="diary")
    app.add_typer(entities_app, name="entities")
    app.add_typer(links_app, name="links")
    app.add_typer(fact_app, name="fact")
    app.add_typer(topics_app, name="topics")
    app.add_typer(distill_app, name="distill")
    app.add_typer(privacy_app, name="privacy")
    app.add_typer(gap_app, name="gap")
    app.add_typer(tags_app, name="tags")
    app.add_typer(trash_app, name="trash")


_register()


def _main() -> None:
    try:
        app()
    except _EXPECTED as exc:
        if os.environ.get("AI_HOUKAI_DEBUG"):
            raise
        typer.echo(f"Error: {exc or type(exc).__name__}\n"
                   f"(AI_HOUKAI_DEBUG=1 shows where it was raised)", err=True)
        sys.exit(1)


if __name__ == "__main__":
    _main()
