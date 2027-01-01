from __future__ import annotations

import json
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.memory_system import PackResult
from ai_houkai.memory_system.gaps import narrowed
from ai_houkai.timeparse import parse_timestamp


def _print_pack(result: PackResult, fmt: str) -> None:
    """Emit a packed block: the text to stdout, a one-line summary to stderr."""
    if fmt == "json":
        typer.echo(json.dumps(
            {
                "text": result.text,
                "used_tokens": result.used_tokens,
                "budget": result.budget,
                "truncated": result.truncated,
                "items": [
                    {
                        "id": p.memory.id,
                        "text": p.memory.text,
                        "type": p.memory.type,
                        "tags": p.memory.tags,
                        "importance": p.memory.importance,
                        "score": round(p.score, 4),
                        "tokens": p.tokens,
                    }
                    for p in result.items
                ],
                **({"fenced": True, "overhead_tokens": result.overhead_tokens}
                   if result.fenced else {}),
                **result.conflict_info(),
            },
            indent=2,
        ))
        return

    if not result.items:
        typer.echo("No memories found.", err=True)
        return

    typer.echo(result.text)
    summary = (
        f"[{len(result.items)} memories · {result.used_tokens}/{result.budget} tokens"
        f"{' · truncated' if result.truncated else ''}]"
    )
    typer.echo(summary, err=True)


def pack(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Semantic search query"),
    budget: int = typer.Option(800, "-b", "--budget", help="Token budget for the packed block"),
    type: Optional[str] = typer.Option(None, "-t", "--type"),
    tag: Optional[str] = typer.Option(None, "-g", "--tag"),
    min_importance: Optional[float] = typer.Option(None, "--min-importance"),
    source: Optional[str] = typer.Option(None, "--source", help="Filter by exact provenance string"),
    since: Optional[str] = typer.Option(None, "--since", help="Only memories created at/after (ISO date, epoch, or '7d')"),
    until: Optional[str] = typer.Option(None, "--until", help="Only memories created at/before (ISO date, epoch, or '7d')"),
    as_of: Optional[str] = typer.Option(
        None, "--as-of",
        help="Only memories that were true at this moment, by their validity window"),
    mode: Optional[str] = typer.Option(None, "--mode", help="semantic|hybrid (default: hybrid)"),
    preset: Optional[str] = typer.Option(
        None, "--preset",
        help="linked (also answers one link away) | confident (nothing rather than a guess); "
             "other options win over it"),
    max_items: int = typer.Option(50, "--max-items", help="Ranked candidates to consider"),
    include_superseded: bool = typer.Option(False, "--include-superseded"),
    header: str = typer.Option("## Relevant memory", "--header", help="Block header (empty string to omit)"),
    include_pinned: bool = typer.Option(
        False, "--include-pinned",
        help="Prepend pinned memories whether or not they match the query"),
    min_trust: Optional[str] = typer.Option(
        None, "--min-trust",
        help="trusted|reported|untrusted — keep only memories at least this trusted"),
    sanitize_query: bool = typer.Option(
        False, "--sanitize-query",
        help="Reduce a pasted prompt to the question it contains before searching"),
    min_confidence: Optional[float] = typer.Option(
        None, "--min-confidence",
        help="Pack nothing when the memories are less likely than this to answer (try 0.5)"),
    fence: bool = typer.Option(
        False, "--fence",
        help="Enclose the block in a content-derived tag marking it as recorded data"),
    entity: Optional[str] = typer.Option(
        None, "--entity", help="Only memories that mention this name"),
    project: Optional[str] = typer.Option(
        None, "--project", help="Leave out memories tagged for other projects only"),
    context: int = typer.Option(
        0, "--context", min=0, help="Neighbouring chunks to show around an ingested hit"),
    surface_conflicts: bool = typer.Option(
        False, "--surface-conflicts",
        help="Say so in the block when two packed memories contradict each other"),
    fmt: str = typer.Option("text", "--format", "-f", help="text|json"),
) -> None:
    """Assemble the most relevant memories into a token-budgeted context block.

    Ranks with hybrid scoring by default, then greedily packs results until the
    token budget is reached. The block is printed to stdout (pipe it into a
    prompt); a one-line summary goes to stderr.
    """
    store = ctx.obj["store"]
    try:
        since_ts = parse_timestamp(since)
        until_ts = parse_timestamp(until)
    except ValueError as exc:
        raise typer.BadParameter(str(exc))
    with out.friendly_errors():
        result = store.recall_pack(
            query=query,
            token_budget=budget,
            include_pinned=include_pinned,
            min_trust=min_trust,
            type=type,
            tag=tag,
            min_importance=min_importance,
            source=source,
            since=since_ts,
            until=until_ts,
            mode=mode,
            max_items=max_items,
            include_superseded=include_superseded,
            header=header,
            sanitize_query=sanitize_query,
            fence=fence,
            entity=entity,
            context=context,
            as_of=out.moment(as_of, "--as-of"),
            surface_conflicts=surface_conflicts,
            min_confidence=min_confidence,
            preset=preset,
            project=project,
        )
        store.note_recall(query, [item.memory.id for item in result.items], pack=True,
                          narrowed=narrowed(type, tag, min_importance, source, since, until,
                                            entity, as_of, include_superseded,
                                            project))

    _print_pack(result, fmt)


def auto_context(
    ctx: typer.Context,
    task: str = typer.Argument(..., help="Task description to build context for"),
    budget: int = typer.Option(800, "-b", "--budget", help="Token budget for the packed block"),
    max_phrases: int = typer.Option(3, "--max-phrases", help="Key phrases to fan out over (besides the task itself)"),
    mode: str = typer.Option("hybrid", "--mode", help="semantic|hybrid"),
    min_cosine: Optional[float] = typer.Option(
        None, "--min-cosine",
        help="Absolute relevance floor per fan-out query (off-topic tasks inject nothing)",
    ),
    header: str = typer.Option("## Relevant memory", "--header", help="Block header (empty string to omit)"),
    sanitize_query: bool = typer.Option(
        False, "--sanitize-query",
        help="Reduce a pasted prompt to the question it contains before searching"),
    fence: bool = typer.Option(
        False, "--fence",
        help="Enclose the block in a content-derived tag marking it as recorded data"),
    project: Optional[str] = typer.Option(
        None, "--project", help="Leave out memories tagged for other projects only"),
    fmt: str = typer.Option("text", "--format", "-f", help="text|json"),
) -> None:
    """Build a context block by fanning recall out over multiple task angles.

    Extracts key bigram/keyword phrases from the task description, recalls
    memories for each angle, deduplicates keeping the best score per memory,
    then packs greedily within the token budget. More thorough than `pack`
    for tasks with compound concepts. The block is printed to stdout (pipe it
    into a prompt); a one-line summary goes to stderr.
    """
    store = ctx.obj["store"]
    with out.friendly_errors():
        result = store.auto_context_pack(
            task,
            token_budget=budget,
            max_phrases=max_phrases,
            mode=mode,
            min_cosine=min_cosine,
            header=header,
            sanitize_query=sanitize_query,
            fence=fence,
            project=project,
        )
        # A task is not a question: what it lacks is no gap.
        store.note_recall(task, [item.memory.id for item in result.items], pack=True,
                          narrowed=True)

    _print_pack(result, fmt)
