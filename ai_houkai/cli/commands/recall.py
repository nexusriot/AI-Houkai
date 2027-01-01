from __future__ import annotations

from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.memory_system.gaps import narrowed
from ai_houkai.timeparse import parse_timestamp


def recall(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Semantic search query"),
    k: int = typer.Option(5, "-k", "--limit"),
    type: Optional[str] = typer.Option(None, "-t", "--type"),
    tag: Optional[str] = typer.Option(None, "-g", "--tag"),
    min_importance: Optional[float] = typer.Option(None, "--min-importance"),
    source: Optional[str] = typer.Option(None, "--source", help="Filter by exact provenance string"),
    since: Optional[str] = typer.Option(None, "--since", help="Only memories created at/after (ISO date, epoch, or '7d')"),
    until: Optional[str] = typer.Option(None, "--until", help="Only memories created at/before (ISO date, epoch, or '7d')"),
    as_of: Optional[str] = typer.Option(
        None, "--as-of",
        help="Only memories that were true at this moment, by their validity "
             "window (ISO date, epoch, or '7d' ago)"),
    mode: Optional[str] = typer.Option(None, "--mode", help="semantic|hybrid (default: semantic)"),
    preset: Optional[str] = typer.Option(
        None, "--preset",
        help="linked (also answers one link away) | confident (nothing rather than a guess); "
             "other options win over it"),
    min_trust: Optional[str] = typer.Option(
        None, "--min-trust",
        help="trusted|reported|untrusted — keep only memories at least this trusted"),
    include_superseded: bool = typer.Option(False, "--include-superseded"),
    include_expired: bool = typer.Option(False, "--include-expired",
                                         help="Also return memories whose TTL has passed"),
    sanitize_query: bool = typer.Option(
        False, "--sanitize-query",
        help="Reduce a pasted prompt to the question it contains before searching"),
    entity: Optional[str] = typer.Option(
        None, "--entity", help="Only memories that mention this name"),
    project: Optional[str] = typer.Option(
        None, "--project", help="Leave out memories tagged for other projects only"),
    confidence: bool = typer.Option(
        False, "--confidence",
        help="Also say on stderr how likely the results answer the query"),
    min_confidence: Optional[float] = typer.Option(
        None, "--min-confidence",
        help="Show nothing when the results are less likely than this to answer (try 0.5)"),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto|rich|tsv|json"),
) -> None:
    """Semantic search across memories."""
    store = ctx.obj["store"]
    try:
        since_ts = parse_timestamp(since)
        until_ts = parse_timestamp(until)
    except ValueError as exc:
        raise typer.BadParameter(str(exc))
    with out.friendly_errors():
        results = store.recall(
            query=query,
            k=k,
            type=type,
            tag=tag,
            min_importance=min_importance,
            source=source,
            since=since_ts,
            until=until_ts,
            mode=mode,
            min_trust=min_trust,
            include_superseded=include_superseded,
            include_expired=include_expired,
            sanitize_query=sanitize_query,
            entity=entity,
            as_of=out.moment(as_of, "--as-of"),
            min_confidence=min_confidence,
            preset=preset,
            project=project,
        )
        verdict = (store.answer_confidence(query, results, sanitize_query=sanitize_query)
                   if confidence else None)
        store.note_recall(query, [hit[0].id for hit in results], narrowed=narrowed(
            type, tag, min_importance, source, since, until, entity, as_of, include_superseded,
            include_expired, project))
    if verdict is not None:
        said = {True: "likely answered", False: "probably not answered here",
                None: "no threshold known for this embedder; see `houkai eval confidence`"}
        typer.echo(f"confidence {verdict.confidence:.2f}: {said[verdict.answerable]}", err=True)
    if not results:
        typer.echo("No memories found.", err=True)
        if not out.is_machine_format(fmt):
            return
    out.print_memories_table(results, show_score=True, fmt=fmt)
