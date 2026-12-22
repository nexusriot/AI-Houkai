"""Fact commands — values that replace one another, and what held when."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.cli.models import configured_model
from ai_houkai.cli.plans import read_plan, write_plan
from ai_houkai.memory_system.facts import REPLY_TOKENS, TIMELINE_LIMIT
from ai_houkai.memory_system.store import Memory
from ai_houkai.timeparse import parse_timestamp

fact_app = typer.Typer(
    name="fact",
    help="Structured facts: subject, predicate, object.",
    no_args_is_help=True,
)
normalize_app = typer.Typer(
    name="normalize",
    help="Move facts to a small, shared set of predicates.",
    no_args_is_help=True,
)
fact_app.add_typer(normalize_app, name="normalize")


def _day(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "…"


def _show(mems: List[Memory]) -> None:
    for mem in mems:
        typer.echo(f"  {_day(mem.valid_from)} – {_day(mem.valid_until)}  {mem.text}")


@fact_app.command("assert")
def assert_cmd(
    ctx: typer.Context,
    subject: str = typer.Argument(...),
    predicate: str = typer.Argument(..., help="e.g. owns, status, works_on"),
    obj: str = typer.Argument(..., metavar="OBJECT"),
    valid_from: Optional[str] = typer.Option(
        None, "--from", help="When it became true: a date, or a span like 7d"),
    single: Optional[bool] = typer.Option(
        None, "--single/--many", help="Replace the current value, or add beside it "
                                      "(default: what the predicate implies)"),
    importance: Optional[float] = typer.Option(None, "-i", "--importance", min=0.0, max=1.0),
    source: Optional[str] = typer.Option(None, "-s", "--source"),
) -> None:
    """State a fact. For most predicates this ends the previous value."""
    with out.friendly_errors():
        res = ctx.obj["store"].fact_assert(
            subject, predicate, obj, valid_from=parse_timestamp(valid_from),
            single_valued=single, importance=importance, source=source)
    typer.echo(f"{res.action}: {res.memory.text}")
    if res.closed:
        typer.echo(f"Ended {len(res.closed)} earlier value(s).")
    if res.suggestions:
        typer.echo(f"{res.memory.fact_predicate!r} is not a shared predicate; close ones: "
                   f"{', '.join(res.suggestions)}")


@fact_app.command("retract")
def retract_cmd(
    ctx: typer.Context,
    subject: str = typer.Argument(...),
    predicate: str = typer.Argument(...),
    obj: Optional[str] = typer.Argument(None, metavar="[OBJECT]", help="Omit to end all values"),
    ended: Optional[str] = typer.Option(None, "--ended", help="When it stopped being true"),
) -> None:
    """End a fact without a new value. It still answers for the time it held."""
    with out.friendly_errors():
        count = ctx.obj["store"].fact_retract(
            subject, predicate, obj, ended=parse_timestamp(ended))
    typer.echo(f"Ended {count} fact(s).")


@fact_app.command("query")
def query_cmd(
    ctx: typer.Context,
    subject: Optional[str] = typer.Argument(None),
    predicate: Optional[str] = typer.Argument(None),
    as_of: Optional[str] = typer.Option(None, "--as-of", help="A date, or a span like 30d"),
    history: bool = typer.Option(False, "--history", help="Also what ended or has not begun"),
    min_trust: Optional[str] = typer.Option(
        None, "--min-trust", help="trusted | reported | untrusted"),
    fmt: str = typer.Option("text", "--format", help="text | json"),
) -> None:
    """Facts that hold now, or held at a given time."""
    with out.friendly_errors():
        res = ctx.obj["store"].fact_query(
            subject, predicate, as_of=parse_timestamp(as_of), include_history=history,
            min_trust=min_trust)
    if fmt == "json":
        typer.echo(json.dumps(res.to_dict(Memory.to_dict), indent=2, ensure_ascii=False))
        return
    if res.candidates:
        typer.echo("Several subjects match: " + ", ".join(res.candidates))
        return
    if not (res.active or res.historical or res.future):
        typer.echo("No facts.")
        return
    for title, mems in (("Holds", res.active), ("Ended", res.historical),
                        ("Not yet", res.future)):
        if mems:
            typer.echo(f"{title}:")
            _show(mems)


@fact_app.command("timeline")
def timeline_cmd(
    ctx: typer.Context,
    subject: str = typer.Argument(...),
    limit: int = typer.Option(TIMELINE_LIMIT, "-n", "--limit", min=1),
) -> None:
    """Everything recorded about a subject, oldest first."""
    with out.friendly_errors():
        mems = ctx.obj["store"].fact_timeline(subject, limit=limit)
    if not mems:
        typer.echo("No facts.")
    _show(mems)


@normalize_app.command("plan")
def plan_cmd(
    ctx: typer.Context,
    out_path: Path = typer.Option(Path("facts.plan.json"), "--out"),
    use_llm: bool = typer.Option(
        False, "--use-llm", help="Also rewrite by meaning, with the model under [llm]"),
    llm: Optional[str] = typer.Option(None, "--llm", help="provider:model (implies --use-llm)"),
    accept_external: bool = typer.Option(
        False, "--accept-external-llm", help="Agree to send facts off this machine"),
) -> None:
    """Propose shared predicates for facts that use another. Writes a plan only."""
    with out.friendly_errors():
        model = (configured_model(llm, accept_external, max_tokens=REPLY_TOKENS,
                                  otherwise="leave out --use-llm")
                 if use_llm or llm else None)
        plan = ctx.obj["store"].plan_fact_normalize(model)
    for entry in plan["facts"]:
        typer.echo(f"  {entry['text']}\n    → {entry['new_predicate']}: {entry['new_object']}")
    typer.echo(f"{len(plan['facts'])} fact(s) to rewrite.")
    write_plan(out_path, plan, "houkai fact normalize apply")


@normalize_app.command("apply")
def apply_cmd(
    ctx: typer.Context,
    plan: Path = typer.Argument(..., help="A file written by 'fact normalize plan'"),
    force: bool = typer.Option(False, "--force", help="Apply although facts changed"),
) -> None:
    """Restate the planned facts and end their old form. Deletes nothing."""
    data = read_plan(plan)
    with out.friendly_errors():
        res = ctx.obj["store"].apply_fact_normalize(data, force=force)
    typer.echo(f"Rewrote {res['applied']} fact(s); {res['stale']} no longer open.")
