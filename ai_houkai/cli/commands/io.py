"""Export and import commands.

Uses the portable ``.ahkai`` format — gzipped JSONL with a header line
on line 1. See docs/DESIGN.md §19 for the schema.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Optional

import typer

from ai_houkai.cli import output as out
from ai_houkai.crypto import is_encrypted_archive, read_key_file
from ai_houkai.sidecar import DAMAGED
from ai_houkai.memory_system.store import (
    EXPORT_FORMAT,
    EXPORT_VERSION,
    ImportConflictError,
    VectorIndexError,
)


def rebuild_vectors_cmd(
    ctx: typer.Context,
    yes: bool = typer.Option(False, "-y", "--yes", help="Skip the confirmation"),
    missing: bool = typer.Option(False, "--missing",
                                 help="Embed only memories that have no vector"),
) -> None:
    """Rebuild the collection's vector index by re-embedding every memory.

    Repairs a collection whose vectors were lost while its text survived —
    Chroma keeps the two in separate segments, so losing the vector files
    leaves memories that still list and count but match nothing. Also the way
    to re-embed after changing embedding models. Ids, text, tags, links,
    importance and timestamps are preserved; only the embeddings change.
    """
    store = ctx.obj["store"]
    if missing:
        try:
            repaired = store.repair_vectors()
        except VectorIndexError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
        typer.echo(f"Embedded {repaired} memories that had no vector")
        return
    count = store.count()
    if not yes:
        typer.confirm(
            f"Re-embed {count} memories in {store.collection_name!r}? "
            f"The collection is replaced (its memories are archived first)",
            abort=True,
        )
    try:
        summary = store.rebuild_vectors()
    except VectorIndexError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(
        f"Rebuilt the vector index of {store.collection_name!r}: "
        f"{summary.count} memories re-embedded in {summary.elapsed:.2f}s"
    )


def export_cmd(
    ctx: typer.Context,
    path: str = typer.Argument(..., help="Output .ahkai file"),
    type: Optional[str] = typer.Option(None, "-t", "--type"),
    tag: Optional[str] = typer.Option(None, "-g", "--tag"),
    include_superseded: bool = typer.Option(False, "--include-superseded"),
    no_vectors: bool = typer.Option(False, "--no-vectors",
                                    help="Omit embeddings — smaller file"),
    plain: bool = typer.Option(False, "--plain",
                               help="Do not encrypt, even though the store has a key"),
) -> None:
    """Export memories to a portable .ahkai file (gzipped JSONL), sealed with
    the store's encryption key if it has one."""
    store = ctx.obj["store"]
    summary = store.export(
        path,
        include_vectors=not no_vectors,
        include_superseded=include_superseded,
        types=[type] if type else None,
        tags=[tag] if tag else None,
        encrypt=False if plain else None,
    )
    typer.echo(
        f"Exported {summary.count} memories → {summary.path} "
        f"({summary.bytes:,} bytes, {summary.elapsed:.2f}s"
        f"{', encrypted' if summary.encrypted else ''})"
    )


def import_cmd(
    ctx: typer.Context,
    path: str = typer.Argument(..., help=".ahkai file to import"),
    on_conflict: str = typer.Option(
        "skip", "--on-conflict",
        help="skip | overwrite | rename | error",
    ),
    regenerate_vectors: bool = typer.Option(
        False, "--regenerate-vectors",
        help="Re-embed text on import (required if model differs)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    evict: bool = typer.Option(
        False, "--evict", help="Make room under the store's cap instead of refusing"),
    key_file: Optional[str] = typer.Option(
        None, "--key-file", help="File holding the key the archive was encrypted with, "
                                 "when it is not the store's"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Import memories from an .ahkai file."""
    store = ctx.obj["store"]
    if not Path(path).is_file():
        typer.echo(f"Error: no such file: {path}", err=True)
        raise typer.Exit(1)
    if not dry_run and not out.confirm(f"Import from {path}?", yes=yes):
        typer.echo("Aborted.")
        return
    try:
        with out.friendly_errors():
            summary = store.import_(
                path,
                on_conflict=on_conflict,        # type: ignore[arg-type]
                regenerate_vectors=regenerate_vectors,
                dry_run=dry_run,
                evict=evict,
                key=read_key_file(key_file) if key_file else None,
            )
    except ImportConflictError as e:
        # Not an ImportError subclass — without this clause `--on-conflict
        # error` hitting a real collision died with a raw traceback.
        typer.echo(f"Error: {e}", err=True)
        for cid, reason in e.collisions[:10]:
            typer.echo(f"  ! {cid}: {reason}", err=True)
        raise typer.Exit(1)
    except (ImportError, FileNotFoundError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    prefix = "[dry-run] " if dry_run else ""
    typer.echo(
        f"{prefix}imported={summary.imported} skipped={summary.skipped} "
        f"overwritten={summary.overwritten} renamed={summary.renamed} "
        f"errors={len(summary.errors)}"
    )
    if summary.vectors_regenerated:
        typer.echo("(embeddings were re-generated for the local model)")
    for mid, msg in summary.errors[:5]:
        typer.echo(f"  ! {mid}: {msg}", err=True)


def info_cmd(
    path: str = typer.Argument(..., help=".ahkai file to inspect"),
) -> None:
    """Print the header of an .ahkai file without touching the store."""
    fp = Path(path)
    if not fp.exists():
        typer.echo(f"Error: no such file: {fp}", err=True)
        raise typer.Exit(1)
    if is_encrypted_archive(fp):
        typer.echo(f"{fp}: an encrypted ai-houkai archive ({fp.stat().st_size:,} bytes). "
                   f"Its header is sealed; import it into a store opened with its key.")
        return
    try:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            header_line = f.readline()
            first_data = f.readline()
            # consume remaining to get total — cheap on small/medium files
            count = 1 if first_data.strip() else 0
            for line in f:
                if line.strip():
                    count += 1
    except DAMAGED as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    try:
        header = json.loads(header_line)
    except json.JSONDecodeError:
        typer.echo("Error: not an ai-houkai export (bad header).", err=True)
        raise typer.Exit(1)
    # `info` exists to answer "can I import this?", so it has to apply the
    # same two header checks import_() does. Without them any gzipped JSON
    # object was reported as a valid archive with "memories on disk: N", and
    # an archive from a newer writer looked fine right up until the import
    # refused it.
    if header.get("format") != EXPORT_FORMAT:
        typer.echo(
            f"Error: not an ai-houkai export (format={header.get('format')!r}).",
            err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(header, indent=2))
    typer.echo(f"\nmemories on disk: {count}")
    try:
        version = int(header.get("version", 0))
    except (TypeError, ValueError):
        version = 0
    if version > EXPORT_VERSION:
        typer.echo(
            f"Warning: written by a newer ai-houkai (version {version} > "
            f"{EXPORT_VERSION}) — `houkai import` will refuse this file.",
            err=True)
