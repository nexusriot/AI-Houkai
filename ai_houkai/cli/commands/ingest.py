"""Ingest command — file documents and agent transcripts as memories."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import List, Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.cli.models import configured_model
from ai_houkai.memory_system.cards import llm_topics
from ai_houkai.memory_system.importance import score_importance
from ai_houkai.memory_system.ingest import ChunkSpec, chunk_exchanges, chunk_text
from ai_houkai.memory_system.sources import TRANSCRIPT_MAX_IMPORTANCE, IngestResult
from ai_houkai.memory_system.store import MemoryStore, RememberItem
from ai_houkai.transcripts import (
    FORMATS,
    NormalizedTranscript,
    UnknownTranscriptFormat,
    normalize_transcripts,
)

_TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
# "> " quoting is ordinary markdown, so it takes --format transcript to read a
# file that way.
_SELF_EVIDENT = tuple(f for f in FORMATS if f != "plain")


def _expand(files: list[Path]) -> list[Path]:
    """Directories become the text files under them, hidden ones excluded."""
    found: list[Path] = []
    for f in files:
        if not f.exists():
            typer.echo(f"Error: {f} not found", err=True)
            raise typer.Exit(1)
        if f.is_dir():
            found += sorted(p for p in f.rglob("*") if p.is_file()
                            and p.suffix.lower() in _TEXT_SUFFIXES
                            and not any(part.startswith(".")
                                        for part in p.relative_to(f).parts))
        else:
            found.append(f)
    return found


def _transcripts(data: bytes, fmt: str) -> list[NormalizedTranscript] | None:
    """The conversations in *data*, or None when it is to be read as text."""
    if fmt == "markdown":
        return None
    try:
        return normalize_transcripts(
            data, formats=_SELF_EVIDENT if fmt == "auto" else FORMATS)
    except UnknownTranscriptFormat as exc:
        if fmt == "auto":
            return None
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _list_plan(plan: list[tuple[str, str, float]], inputs: int) -> None:
    for i, (label, chunk, imp) in enumerate(plan, 1):
        first_line = chunk.strip().splitlines()[0][:70]
        typer.echo(f"  [{i:3}] {imp:.2f}  {label}: {first_line}")
    typer.echo(f"\n{len(plan)} chunk(s) from {inputs} input(s).")


def _report(res: IngestResult) -> str:
    text = (f"{res.status}: {res.added} added, {res.kept} kept, "
            f"{res.retired} retired, {res.removed} removed")
    if not res.complete:
        text += " (incomplete: run again to continue)"
    if res.transforms:
        text += f" [{', '.join(res.transforms)}]"
    return f"{res.source}  {text}"


def _adopt_legacy(store: MemoryStore, label: str) -> int:
    """Trash the untracked rows an older ingest wrote under *label*."""
    rows = store.collection.get(where={"source": label}, include=["metadatas"])
    old = [mid for mid, meta in zip(rows["ids"], rows["metadatas"])
           if int(meta.get("chunk_index", -1)) < 0]
    return len(store.trash_many(old))


def ingest(
    ctx: typer.Context,
    files: Optional[List[Path]] = typer.Argument(
        None,
        help="Files or directories to ingest. Omit (or pass '-') to read stdin.",
    ),
    type: str = typer.Option("episodic", "-t", "--type", help="episodic|semantic|procedural|feedback"),
    tags: List[str] = typer.Option([], "-g", "--tag", help="Tag (repeatable)"),
    source: Optional[str] = typer.Option(
        None, "-s", "--source",
        help="Store untracked chunks under this label instead of tracking the file; "
             "a repeat run stores them again",
    ),
    importance: Optional[float] = typer.Option(None, "-i", "--importance", min=0.0, max=1.0),
    auto_importance: bool = typer.Option(
        False, "--auto-importance", help="Score each chunk heuristically"
    ),
    max_chars: int = typer.Option(500, "--max-chars", min=1, help="Max chunk size"),
    min_chars: int = typer.Option(30, "--min-chars", min=0, help="Drop chunks shorter than this"),
    fmt: str = typer.Option(
        "auto", "--format",
        help="auto | markdown | transcript. auto recognises agent transcripts and chat exports"),
    classify: bool = typer.Option(
        False, "--classify", help="Tag decisions, preferences, milestones and problems"),
    on_stale: str = typer.Option(
        "trash", "--on-stale",
        help="What to do with chunks no longer in the source: trash | supersede | keep"),
    restore_missing: bool = typer.Option(
        False, "--restore-missing",
        help="File again the chunks that decay or a merge has removed"),
    max_chunks: Optional[int] = typer.Option(
        None, "--max-chunks", min=1, help="Add at most this many chunks per input"),
    adopt_legacy: Optional[str] = typer.Option(
        None, "--adopt-legacy", metavar="LABEL",
        help="Then trash the untracked chunks an older ingest stored under LABEL "
             "(e.g. ingest:notes.md)"),
    cards: str = typer.Option(
        "off", "--cards", help="Keep one index memory per source: off | on | llm "
                               "(topics written by a model)"),
    llm: Optional[str] = typer.Option(
        None, "--llm", help="provider:model for --cards llm (default: [llm] model)"),
    accept_external: bool = typer.Option(
        False, "--accept-external-llm", help="Agree to send the text off this machine"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show chunks without writing"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """File documents and transcripts as memories, one per chunk.

    Each file is tracked: ingest it again after an edit and only the changed
    chunks are written. Documents are split on blank lines, with headings kept
    attached and long paragraphs re-packed on sentence boundaries. Transcripts
    are split by question and answer, with credentials redacted.
    """
    store = ctx.obj["store"]
    cfg = ctx.obj["config"]
    if fmt not in ("auto", "markdown", "transcript"):
        raise typer.BadParameter("must be one of: auto, markdown, transcript",
                                 param_hint="--format")
    if cards not in ("off", "on", "llm"):
        raise typer.BadParameter("must be one of: off, on, llm", param_hint="--cards")
    if source is not None and (adopt_legacy or cards != "off" or classify or restore_missing or max_chunks
                               or fmt == "transcript" or on_stale != "trash"):
        raise typer.BadParameter(
            "an untracked --source label cannot be combined with --format transcript, "
            "--classify, --on-stale, --restore-missing, --max-chunks, --cards or "
            "--adopt-legacy", param_hint="--source")
    topics_fn = None
    if cards == "llm" and not dry_run:
        with out.friendly_errors():
            topics_fn = llm_topics(configured_model(
                llm, accept_external, max_tokens=400, otherwise="--cards on"))

    # (label, source id, bytes) per input
    inputs: list[tuple[str, str, bytes]] = []
    from_stdin = not files or [str(f) for f in files] == ["-"]
    if from_stdin:
        body = sys.stdin.read().encode("utf-8", "replace")
        if not body.strip():
            typer.echo("Error: no input provided", err=True)
            raise typer.Exit(1)
        inputs.append(("stdin", f"stdin:{hashlib.sha256(body).hexdigest()[:12]}", body))
    else:
        inputs += [(f.name, f"file:{f.resolve()}", f.read_bytes()) for f in _expand(files)]
    if adopt_legacy and len(inputs) != 1:
        raise typer.BadParameter("give exactly one file", param_hint="--adopt-legacy")

    auto = auto_importance or (importance is None and cfg.default_importance == "auto")
    fixed = importance if importance is not None else (
        cfg.default_importance if isinstance(cfg.default_importance, float) else 0.5)

    def score(chunk: ChunkSpec, mtype: str, cap: float = 1.0) -> float:
        if auto and importance is None or cap < 1.0:
            return min(score_importance(chunk.text, mtype, list(tags)), cap)
        return fixed

    plan: list[tuple[str, str, float]] = []   # (label, chunk, importance)
    jobs: list = []                           # callables taking dry_run
    for label, source_id, data in inputs:
        found = None if source is not None else _transcripts(data, fmt)
        if found is not None:
            for t in found:
                chunks, _ = chunk_exchanges(t.turns)
                plan += [(label, c.text, score(c, "episodic", TRANSCRIPT_MAX_IMPORTANCE))
                         for c in chunks]
                jobs.append(lambda dry, t=t: store.ingest_transcript(
                    t, tags=tags, classify=classify, on_stale=on_stale,
                    restore_missing=restore_missing, max_chunks=max_chunks, dry_run=dry,
                    card=cards != "off", card_topics_fn=topics_fn))
            continue
        text = data.decode("utf-8", "replace")
        plan += [(label, c, score(ChunkSpec(c), type))
                 for c in chunk_text(text, max_chars=max_chars, min_chars=min_chars)]
        jobs.append(lambda dry, text=text, source_id=source_id: store.ingest(
            text, source=source_id, type=type, tags=tags,
            importance="auto" if auto and importance is None else fixed,
            max_chars=max_chars, min_chars=min_chars, classify=classify,
            on_stale=on_stale, restore_missing=restore_missing, max_chunks=max_chunks,
            dry_run=dry, card=cards != "off", card_topics_fn=topics_fn))

    if source is not None:
        _ingest_untracked(store, plan, source, type, tags, len(inputs), dry_run, yes, from_stdin)
        return

    with out.friendly_errors():
        planned = [job(True) for job in jobs]
    if not plan and not any(r.removed for r in planned):
        typer.echo("Nothing to ingest (all chunks below --min-chars?).")
        return
    _list_plan(plan, len(inputs))
    for res in planned:
        typer.echo(f"  {_report(res)}")
    if dry_run:
        typer.echo("Dry-run — nothing written.")
        return
    added = sum(r.added for r in planned)
    removed = sum(r.removed for r in planned)
    if (added or removed) and not out.confirm(
            f"Store {added} memories and retire {removed}?", yes=yes, use_tty=from_stdin):
        typer.echo("Aborted.")
        return
    with out.friendly_errors():
        done = [job(False) for job in jobs]
    typer.echo(f"Stored {sum(r.added for r in done)} memories.")
    if not all(r.complete for r in done):
        typer.echo("Not finished: run the same command again to continue.")
    elif adopt_legacy:
        with store.as_actor("ingest"):
            typer.echo(f"Trashed {_adopt_legacy(store, adopt_legacy)} untracked "
                       f"memories labelled {adopt_legacy!r}.")


def _ingest_untracked(store: MemoryStore, plan: list[tuple[str, str, float]], source: str,
                      type: str, tags: list[str], inputs: int, dry_run: bool, yes: bool,
                      from_stdin: bool) -> None:
    """Plain bulk write under a caller-chosen label: no ledger, no update."""
    if not plan:
        typer.echo("Nothing to ingest (all chunks below --min-chars?).")
        return
    _list_plan(plan, inputs)
    if dry_run:
        typer.echo("Dry-run — nothing written.")
        return
    if not out.confirm(f"Store {len(plan)} memories?", yes=yes, use_tty=from_stdin):
        typer.echo("Aborted.")
        return
    # on_conflict="ignore": near-duplicate chunks (shared headings, boilerplate)
    # are normal in source material and are not assertions to reconcile.
    with store.as_actor("ingest"), out.friendly_errors():
        store.remember_many(
            [RememberItem(text=chunk, type=type, tags=tuple(tags), importance=imp,
                          source=source) for _, chunk, imp in plan],
            on_conflict="ignore",
        )
    typer.echo(f"Stored {len(plan)} memories.")
