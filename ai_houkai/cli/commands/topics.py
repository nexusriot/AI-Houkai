"""Topics commands — one topic tag per memory, from a small closed set."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.cli.models import configured_model
from ai_houkai.cli.plans import read_plan, write_plan
from ai_houkai.memory_system.topics import (MAX_REPLY_TOKENS, SAMPLE, THRESHOLD, apply_topics,
                                            assign_topics, plan_topics)

topics_app = typer.Typer(
    name="topics",
    help="Organise memories into topics.",
    no_args_is_help=True,
)


def _print(result: dict[str, Any]) -> None:
    for name, topic in result["topics"].items():
        typer.echo(f"{topic['count']:5d}  {name}")
        for example in topic["examples"]:
            typer.echo(f"         {example['confidence']:.2f}  {example['text']}")
    typer.echo(f"{result['unplaced']:5d}  (no topic close enough)")


@topics_app.command("propose")
def propose_cmd(
    ctx: typer.Context,
    out_path: Path = typer.Option(Path("topics.plan.json"), "--out"),
    llm: Optional[str] = typer.Option(
        None, "--llm", help="provider:model (default: [llm] model in the config file)"),
    from_file: Optional[Path] = typer.Option(
        None, "--from-file", help="Your own topics: a JSON list of {name, description}"),
    sample: int = typer.Option(SAMPLE, "--sample", min=1, help="Memories shown to the model"),
    accept_external: bool = typer.Option(
        False, "--accept-external-llm", help="Agree to send sampled memories off this machine"),
    threshold: float = typer.Option(THRESHOLD, "--threshold", help="Least similarity to assign"),
) -> None:
    """Choose topics and preview who would get them. Writes a plan only."""
    with out.friendly_errors():
        topics, model = None, None
        if from_file is not None:
            topics = read_plan(from_file)
            topics = topics.get("topics") if isinstance(topics, dict) else topics
            if not isinstance(topics, list):
                raise ValueError(f"{from_file}: expected a JSON list of topics")
        else:
            model = configured_model(llm, accept_external, max_tokens=MAX_REPLY_TOKENS,
                                     otherwise="--from-file with your own topics")
        store = ctx.obj["store"]
        plan = plan_topics(store, model, topics=topics, sample=sample)
        _print(assign_topics(store, plan, threshold=threshold))
    write_plan(out_path, plan, "houkai topics apply")


@topics_app.command("apply")
def apply_cmd(
    ctx: typer.Context,
    plan: Path = typer.Argument(..., help="A file written by 'topics propose'"),
    threshold: float = typer.Option(THRESHOLD, "--threshold", help="Least similarity to assign"),
    force: bool = typer.Option(False, "--force", help="Apply although the store changed"),
) -> None:
    """Tag every memory without a topic. Existing topic tags are kept."""
    data = read_plan(plan)
    with out.friendly_errors():
        result = apply_topics(ctx.obj["store"], data, threshold=threshold, force=force)
    _print(result)
    typer.echo(f"Tagged {len(result['assignments'])} memories.")
