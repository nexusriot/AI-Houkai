"""Spool commands — the queue client hooks write to."""

from __future__ import annotations

import json
import time

import typer

from ai_houkai import spool
from ai_houkai.cli import output as out
from ai_houkai.cli.commands.distill import MAX_REPLY_TOKENS
from ai_houkai.cli.config import load_privacy
from ai_houkai.cli.models import configured_model
from ai_houkai.hooks.config import load_hooks
from ai_houkai.hooks.runner import log as hook_log
from ai_houkai.hooks.spawn import spawn_drain
from ai_houkai.memory_system.session_distill import extract_waiting
from ai_houkai.memory_system.spool_drain import drain

spool_app = typer.Typer(
    name="spool",
    help="Inspect and drain the queue written by client hooks.",
    no_args_is_help=True,
)


@spool_app.command("status")
def status_cmd(
    ctx: typer.Context,
    fmt: str = typer.Option("auto", "--format", help="auto|text|json"),
) -> None:
    """What is waiting, what failed, and whether a server will handle it."""
    cfg = ctx.obj["config"]
    info = spool.status(cfg.store_path, cfg.collection)
    jobs = spool.failed(cfg.store_path, cfg.collection)
    if fmt == "json":
        typer.echo(json.dumps({**info, "failures": [
            {"kind": j.kind, "error": j.error} for j in jobs]}, indent=2))
        return
    drained = info["last_drain_at"]
    typer.echo(f"Pending:    {info['pending']}")
    typer.echo(f"Failed:     {info['failed']}")
    if info["sessions_to_distill"]:
        typer.echo(f"To distill: {info['sessions_to_distill']}  (houkai spool distill)")
    if info["plans_to_review"]:
        typer.echo(f"To review:  {info['plans_to_review']}  (houkai distill list)")
    typer.echo(f"Server:     {'running' if info['server_present'] else 'none'}")
    typer.echo(f"Last drain: {out.fmt_age(drained) if drained else 'never'}")
    for job in jobs:
        typer.echo(f"  {job.kind}: {job.error}")


@spool_app.command("drain")
def drain_cmd(
    ctx: typer.Context,
    wait: float = typer.Option(
        0.0, "--wait", min=0.0, help="Seconds to wait for a running server to exit"),
    force: bool = typer.Option(
        False, "--force", help="Drain even though a server has the store open"),
) -> None:
    """File everything that is waiting, unless a running server will."""
    cfg = ctx.obj["config"]
    if not spool.has_pending(cfg.store_path, cfg.collection):
        # Run by hand or by a scheduler, this may well find nothing.
        spool.prune_failed(cfg.store_path, cfg.collection)
        typer.echo("Nothing to drain.")
        return
    if not force:
        if not spool.AUTO_DRAIN:
            typer.echo("This platform cannot tell whether a server is running. "
                       "Stop any server, then pass --force.", err=True)
            raise typer.Exit(1)
        stop_at = time.monotonic() + wait
        while spool.server_present(cfg.store_path, cfg.collection):
            if time.monotonic() >= stop_at:
                typer.echo("spool is drained by a running server")
                return
            time.sleep(0.2)
    with out.friendly_errors():
        budget = load_hooks().wakeup_token_budget
        res = drain(ctx.obj["store"], token_budget=budget)
    if res.skipped:
        typer.echo("Another process is draining the spool.")
        return
    typer.echo(f"Filed {res.processed} job(s), {res.remaining} waiting, "
               f"{res.failed} given up on.")
    for error in res.errors:
        typer.echo(f"  {error}", err=True)


@spool_app.command("distill")
def distill_cmd(ctx: typer.Context) -> None:
    """Have the model read the finished sessions that wait for it.

    The session-end hook runs this in the background when [hooks] distill is
    on. It uses the model under [llm] in the config file and opens no store;
    what it finds is queued and then drained like the rest.
    """
    cfg = ctx.obj["config"]
    try:
        privacy = load_privacy()
        res = extract_waiting(
            cfg.store_path, cfg.collection,
            lambda: configured_model(None, False, max_tokens=MAX_REPLY_TOKENS,
                                     otherwise="set model under [llm] in the config file"),
            privacy=privacy["privacy"], pii_kinds=privacy["pii_kinds"])
    except (ValueError, OSError) as exc:
        # Nobody sees the output of a background run.
        hook_log(f"distill: {exc}")
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)
    if res.skipped:
        typer.echo("Another process is reading the finished sessions.")
        return
    for error in res.errors:
        hook_log(f"distill: {error}")
        typer.echo(f"  {error}", err=True)
    typer.echo(f"Read {res.sessions} session(s), found {res.facts} fact(s).")
    if res.queued:
        spawn_drain(cfg.store_path, cfg.collection)


@spool_app.command("retry-failed")
def retry_cmd(ctx: typer.Context) -> None:
    """Queue the failed jobs again."""
    cfg = ctx.obj["config"]
    typer.echo(f"Requeued {spool.retry_failed(cfg.store_path, cfg.collection)} job(s).")
