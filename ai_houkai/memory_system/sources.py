"""Tracked ingestion: file a source again and only what changed is written.

Each source has a small manifest beside the store recording which chunk became
which memory. Ingesting the same text twice reads that manifest and stops;
ingesting an edited text embeds the new chunks, keeps the unchanged rows (and
their ids, links and history) and retires the stale ones.

The manifest also remembers chunks the store itself has since removed (pruned,
merged, consolidated by reflection), so they are not filed again.

**Order makes it crash-safe without transactions.** New rows are written before
any old one is retired, and the manifest is marked complete last. Rows a crash
left out of the manifest are recognised by their text on the next run.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence

from ai_houkai.sidecar import (exclusive_lock, read_json, store_key, store_parent,
                               write_json)
from ai_houkai.transcripts import NormalizedTranscript

from .cards import CARD_TAG, TopicsFn, card_source
from .importance import score_importance
from .ingest import (CHUNKERS, DEFAULT_MAX_CHARS, ChunkSpec, chunk_exchanges,
                     chunk_hash, chunk_source, recipe_hash)
from .kinds import KIND_TAG, TYPE_FOR_KIND, classify_kind
from .validate import validate_choice

if TYPE_CHECKING:
    from .store import Memory

__all__ = ["INGEST_MAX_CHARS", "INGEST_REMOTE_MAX_CHUNKS", "IngestResult",
           "SOURCE_SCHEMES", "STALE_POLICIES", "SourceStatus", "SourcesMixin",
           "copy_ledger", "delete_ledger"]

STALE_POLICIES: tuple[str, ...] = ("trash", "supersede", "keep")
SOURCE_SCHEMES: tuple[str, ...] = ("file:", "text:", "transcript:", "stdin:")
INGEST_MAX_CHARS = 8 * 1024 * 1024
# Most new chunks one MCP call or HTTP request may embed.
INGEST_REMOTE_MAX_CHUNKS = 256
TRANSCRIPT_MAX_IMPORTANCE = 0.6
MAX_SOURCE_CHARS = 4096

StalePolicy = Literal["trash", "supersede", "keep"]


@dataclass
class IngestResult:
    source: str
    status: Literal["created", "unchanged", "updated", "resumed"]
    complete: bool      # False while a max_chunks-limited ingest is unfinished
    added: int          # chunks written as new memories
    kept: int           # chunks whose text was unchanged (row preserved)
    retired: int        # unchanged chunks the store had already removed; not re-added
    removed: int        # stale chunks trashed, superseded or detached
    chunk_total: int
    ids: list[str]      # ids of live chunks, in chunk order
    transforms: tuple[str, ...] = ()
    dry_run: bool = False
    card_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "transforms": list(self.transforms)}


@dataclass
class SourceStatus:
    source: str
    state: str          # "complete" | "in_progress"
    chunk_total: int
    live: int
    retired: int
    source_hash: str
    updated_at: float
    card_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class _Entry:
    """One manifest line: a chunk's text hash, its memory, whether it is live."""
    h: str
    id: str
    live: bool


def ledger_dir(store_path: str | Path, collection: str) -> Path:
    """Where the manifests of one collection live."""
    return store_parent(store_path) / f"sources.{store_key(store_path, collection)}"


def delete_ledger(store_path: str | Path, collection: str) -> None:
    """Forget every source of a collection whose memories are gone."""
    shutil.rmtree(ledger_dir(store_path, collection), ignore_errors=True)


def copy_ledger(store_path: str | Path, src: str, dst: str, collection_id: str) -> None:
    """Give *dst* (a copy of *src*, ids included) the manifests of *src*."""
    for path in sorted(ledger_dir(store_path, src).glob("*.json")):
        manifest = read_json(path)
        if manifest is not None:
            write_json(ledger_dir(store_path, dst) / path.name,
                       {**manifest, "collection": collection_id})


def _check_source(source: str) -> str:
    if not isinstance(source, str) or not source.startswith(SOURCE_SCHEMES) \
            or not source.split(":", 1)[1].strip():
        raise ValueError(f"source must be one of {', '.join(s + '<id>' for s in SOURCE_SCHEMES)}"
                         f" — got {source!r}")
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError(f"source must be at most {MAX_SOURCE_CHARS} characters")
    return source


class SourcesMixin:
    """Tracked ingestion, mixed into :class:`MemoryStore`."""

    def ingest(
        self, text: str, *, source: str,
        type: str = "episodic",
        tags: Iterable[str] = (),
        importance: float | Literal["auto"] | None = None,
        trust: str = "trusted",
        chunker: Literal["markdown", "exchange"] = "markdown",
        max_chars: int | None = None,
        min_chars: int = 30,
        classify: bool = False,
        on_stale: StalePolicy = "trash",
        restore_missing: bool = False,
        batch_size: int = 256,
        dry_run: bool = False,
        max_chunks: int | None = None,
        card: bool = False,
        card_topics_fn: TopicsFn | None = None,
    ) -> IngestResult:
        """Split *text* into chunks and file them under *source*.

        Call it again whenever the source changes: only new chunks are embedded,
        unchanged rows keep their id and history, and stale ones are handled by
        *on_stale* (``trash``, recoverable; ``supersede`` by the chunk now in
        their place; ``keep`` as an untracked memory). Unchanged text writes and
        reads nothing.

        *source* is ``text:<your id>`` or ``file:<path>``; it is only a name and
        is never opened. *max_chars* defaults to 500, or 800 for the
        ``exchange`` chunker, which reads ``> `` lines as the user's.
        ``importance="auto"`` scores each chunk. ``classify=True`` tags
        decisions, preferences, milestones and problems. Changing *tags* or
        *importance* affects chunks filed from then on.

        *max_chunks* stops after that many new chunks and returns
        ``complete=False``; repeat the call to continue. Chunks the store has
        removed on its own are not filed again unless *restore_missing*.

        ``card=True`` also keeps one short index memory for the source, linked
        to its chunks (see ``cards.py``); once made it is kept up to date by
        every later ingest. *card_topics_fn* turns the text into the card's
        topics instead of the built-in patterns.
        """
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if len(text) > INGEST_MAX_CHARS:
            raise ValueError(f"text is {len(text)} characters; the limit is "
                             f"{INGEST_MAX_CHARS} — split it into several sources")
        validate_choice(chunker, CHUNKERS, "chunker")
        if max_chars is None:
            max_chars = DEFAULT_MAX_CHARS[chunker]
        if max_chars < 1:
            raise ValueError("max_chars must be >= 1")
        if min_chars < 0:
            raise ValueError("min_chars must be >= 0")
        text = text.replace("\r\n", "\n")
        return self._ingest_chunks(
            _check_source(source),
            lambda: chunk_source(text, chunker, max_chars=max_chars, min_chars=min_chars),
            source_hash=chunk_hash(text),
            recipe=recipe_hash(chunker=chunker, max_chars=max_chars, min_chars=min_chars,
                               classify=classify, type=type, trust=trust),
            type=type, tags=tags, importance=importance, trust=trust, classify=classify,
            on_stale=on_stale, restore_missing=restore_missing, batch_size=batch_size,
            dry_run=dry_run, max_chunks=max_chunks, card=card,
            card_topics_fn=card_topics_fn)

    def ingest_transcript(
        self, transcript: NormalizedTranscript, *,
        tags: Iterable[str] = (),
        classify: bool = False,
        on_stale: StalePolicy = "trash",
        restore_missing: bool = False,
        batch_size: int = 256,
        dry_run: bool = False,
        max_chunks: int | None = None,
        card: bool = False,
        card_topics_fn: TopicsFn | None = None,
    ) -> IngestResult:
        """File a parsed agent transcript, one chunk per exchange.

        Chunks are ``episodic``, so decay and reflection apply to them, and
        ``reported``: an assistant's words and tool output are not assertions
        the user made. Each is dated when its question was asked. Filing a
        longer version of the same session adds only what is new.
        """
        max_chars = DEFAULT_MAX_CHARS["exchange"]
        chunks, continued = chunk_exchanges(transcript.turns, max_chars=max_chars)
        transforms = transcript.transforms + (
            ("exchange_continuation_prefix",) if continued else ())
        # A tag may not hold a comma (see _validate_tags).
        auto = ["transcript", f"session:{transcript.ident[:8]}"]
        if transcript.project:
            auto.append(f"project:{transcript.project.replace(',', '_').strip()}")
        body = json.dumps([[t.role, t.text, t.ts] for t in transcript.turns])
        return self._ingest_chunks(
            _check_source(transcript.source), lambda: chunks,
            source_hash=chunk_hash(body),
            recipe=recipe_hash(chunker="exchange", max_chars=max_chars, min_chars=30,
                               classify=classify, type="episodic", trust="reported"),
            type="episodic", tags=list(dict.fromkeys([*auto, *tags])), importance="auto",
            trust="reported", classify=classify, on_stale=on_stale,
            restore_missing=restore_missing, batch_size=batch_size, dry_run=dry_run,
            max_chunks=max_chunks, transforms=transforms, card=card,
            card_topics_fn=card_topics_fn,
            max_importance=TRANSCRIPT_MAX_IMPORTANCE)

    def source_status(self, source: str) -> SourceStatus | None:
        """What the ledger says about *source*, or ``None`` if never ingested."""
        manifest = read_json(self._manifest_path(source))
        return None if manifest is None else self._status_of(manifest)

    def list_sources(self, *, prefix: str | None = None) -> list[SourceStatus]:
        """Every tracked source, most recently ingested first. Reads the ledger
        only, so counts are as of each source's last ingest."""
        found = [read_json(p) for p in
                 sorted(self._ledger_dir().glob("*.json"))]
        out = [self._status_of(m) for m in found if m is not None]
        out = [s for s in out if s.source.startswith(prefix or "")]
        return sorted(out, key=lambda s: (-s.updated_at, s.source))

    def forget_source(self, source: str, *, dry_run: bool = True,
                      hard: bool = False) -> int:
        """Remove every chunk filed under *source*; returns how many.

        A dry run by default. The chunks go to the trash, or are deleted for
        good with ``hard=True``. Memories that merely carry the same source
        label (written by hand, or detached by ``on_stale="keep"``) stay. The
        source's card, if any, goes too and is not counted.
        """
        _check_source(source)
        with exclusive_lock(self._manifest_path(source).with_suffix(".lock")) \
                if not dry_run else nullcontext():
            rows = [m for m in self._rows_of(source) if m.chunk_index >= 0]
            if dry_run:
                return len(rows)
            self._refuse_if_read_only()
            with self.as_actor("ingest"):
                cards = [m for m in self._rows_of(card_source(source)) if CARD_TAG in m.tags]
                self._forget_rows([*rows, *cards]) if hard \
                    else self._trash_rows([*rows, *cards])
            self._manifest_path(source).unlink(missing_ok=True)
        return len(rows)

    @staticmethod
    def _status_of(manifest: Mapping[str, Any]) -> SourceStatus:
        states = [c.get("state") for c in manifest.get("chunks", ())]
        return SourceStatus(
            source=str(manifest.get("source", "")), state=str(manifest.get("state", "")),
            chunk_total=len(states), live=states.count("live"),
            retired=states.count("retired"),
            source_hash=str(manifest.get("source_hash", "")),
            updated_at=float(manifest.get("updated_at", 0.0)),
            card_id=manifest.get("card_id"))

    def _ledger_dir(self) -> Path:
        """This collection's manifests; a scope keeps its own beside them, so
        the same source can be filed once in each."""
        root = ledger_dir(self.path, self.collection_name)
        if not self._scope:
            return root
        key = json.dumps(self._scope.as_dict(), sort_keys=True).encode("utf-8")
        return root / f"scope.{hashlib.sha256(key).hexdigest()[:24]}"

    def _manifest_path(self, source: str) -> Path:
        name = hashlib.sha256(source.encode("utf-8", "replace")).hexdigest()[:24]
        return self._ledger_dir() / f"{name}.json"

    def _save_manifest(self, path: Path, manifest: dict[str, Any],
                       entries: Sequence[_Entry]) -> None:
        manifest["updated_at"] = time.time()
        manifest["chunks"] = [{"h": e.h, "id": e.id, "state": "live" if e.live else "retired"}
                              for e in entries]
        write_json(path, manifest)

    def _rows_of(self, source: str) -> list["Memory"]:
        res = self.collection.get(where={"source": source},
                                  include=["documents", "metadatas"])
        return [self._record(i, d, m) for i, d, m in
                zip(res["ids"], res["documents"], res["metadatas"])]

    def _ingest_chunks(self, source: str, make_chunks: Any, *, on_stale: str,
                       batch_size: int, max_chunks: int | None, dry_run: bool,
                       card: bool, card_topics_fn: TopicsFn | None,
                       **kw: Any) -> IngestResult:
        validate_choice(on_stale, STALE_POLICIES, "on_stale")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_chunks is not None and max_chunks < 1:
            raise ValueError("max_chunks must be >= 1")
        kw["tags"] = list(kw["tags"])
        # Validates type, trust, tags and importance before anything is read.
        self._build_memory("probe", kw["type"], kw["tags"], 0.5, source, trust=kw["trust"])
        path = self._manifest_path(source)
        if dry_run:
            return self._run_ingest(path, source, make_chunks, on_stale=on_stale,
                                    batch_size=batch_size, max_chunks=max_chunks,
                                    dry_run=True, **kw)
        # One writer per source, across processes: two would each add the chunks
        # the other is about to record.
        guard = nullcontext() if self.read_only else exclusive_lock(path.with_suffix(".lock"))
        with guard, self.as_actor("ingest"):
            result = self._run_ingest(path, source, make_chunks, on_stale=on_stale,
                                      batch_size=batch_size, max_chunks=max_chunks,
                                      dry_run=False, **kw)
            if result.complete:
                result.card_id = self._keep_card(path, source, result.ids, card,
                                                 card_topics_fn)
        return result

    def _keep_card(self, path: Path, source: str, ids: Sequence[str], wanted: bool,
                   topics_fn: TopicsFn | None) -> str | None:
        """Bring the card in line with a complete source, if it has or wants one."""
        manifest = read_json(path)
        if manifest is None:    # nothing was recorded: an untouched source
            return None
        card_id = manifest.get("card_id")
        if manifest.get("card_stale") if card_id else wanted:
            self._refuse_if_read_only()
            card_id = self._sync_card(source, ids, topics_fn)
            write_json(path, {**manifest, "card_id": card_id, "card_stale": False})
        return card_id

    def _run_ingest(
        self, path: Path, source: str, make_chunks: Any, *, source_hash: str, recipe: str,
        type: str, tags: list[str], importance: float | str | None, trust: str,
        classify: bool, on_stale: str, restore_missing: bool, batch_size: int,
        dry_run: bool, max_chunks: int | None, transforms: tuple[str, ...] = (),
        max_importance: float = 1.0,
    ) -> IngestResult:
        manifest = read_json(path) or {}
        collection_id = str(self.collection.id)
        same_collection = manifest.get("collection") == collection_id
        entries = [_Entry(c["h"], c["id"], c["state"] == "live")
                   for c in manifest.get("chunks", ())]
        if (manifest.get("state") == "complete" and same_collection
                and manifest.get("source_hash") == source_hash
                and manifest.get("recipe") == recipe and not
                (restore_missing and any(not e.live for e in entries))):
            live = [e.id for e in entries if e.live]
            return IngestResult(source, "unchanged", True, 0, len(live),
                                len(entries) - len(live), 0, len(entries), live,
                                tuple(manifest.get("transforms", ())), dry_run)

        # Bring the manifest in line with the rows that really exist.
        rows = {m.id: m for m in self._rows_of(source)
                if m.chunk_index >= 0 and not m.superseded_by}
        if manifest and not same_collection and not rows:
            # The collection was recreated empty: these are another life's chunks.
            manifest, entries = {}, []
        for entry in entries:
            entry.live = entry.id in rows
            if entry.live:
                entry.h = chunk_hash(rows[entry.id].text)
        known = {e.id for e in entries}
        entries += [_Entry(chunk_hash(m.text), m.id, True)
                    for m in sorted(rows.values(), key=lambda m: (m.chunk_index, m.id))
                    if m.id not in known]

        # Match chunks to entries by text, duplicates in order.
        chunks = [c for c in make_chunks() if c.text.strip()]
        pool: dict[tuple[str, bool], deque[_Entry]] = defaultdict(deque)
        for entry in entries:
            pool[entry.h, entry.live].append(entry)
        placed: list[_Entry | None] = []
        for chunk in chunks:
            h = chunk_hash(chunk.text.strip())
            live, gone = pool[h, True], pool[h, False]
            placed.append(live.popleft() if live else
                          gone.popleft() if gone and not restore_missing else None)
        todo = [i for i, e in enumerate(placed) if e is None]
        kept = [(i, e) for i, e in enumerate(placed) if e is not None and e.live]
        retired = sum(e is not None and not e.live for e in placed)
        stale = [e for (_, live), left in pool.items() if live for e in left]

        resumed = manifest.get("state") == "in_progress"
        status = "resumed" if resumed else "updated" if entries or manifest else "created"
        if dry_run:
            if status == "updated" and not todo and not stale:
                status = "unchanged"
            return IngestResult(source, status, True, len(todo), len(kept), retired,
                                len(stale), len(chunks), [], transforms, True)
        self._refuse_if_read_only()
        now_todo = todo if max_chunks is None else todo[:max_chunks]
        self._make_room(len(now_todo), keep=rows)

        filed_as = {"type": type, "trust": trust, "classify": classify}
        previous = manifest.get("filed_as")
        card_id = manifest.get("card_id")
        manifest = {"v": 1, "source": source, "state": "in_progress",
                    "source_hash": source_hash, "recipe": recipe,
                    "collection": collection_id, "updated_at": 0.0,
                    "transforms": list(transforms),
                    # What the existing rows were filed as; the last step
                    # brings it up to date.
                    "filed_as": previous or filed_as,
                    # Cleared once the card matches the chunks again, so an
                    # interrupted ingest still ends with a correct one.
                    "card_id": card_id, "card_stale": bool(card_id)}
        self._save_manifest(path, manifest, entries)

        def shape(chunk: ChunkSpec) -> tuple[str, list[str]]:
            kind = classify_kind(chunk.text, user_text=chunk.user_text) if classify else None
            if kind is None:
                return type, tags
            return TYPE_FOR_KIND.get(kind, type), list(dict.fromkeys(
                [*tags, KIND_TAG + kind]))

        for start in range(0, len(now_todo), batch_size):
            batch = now_todo[start:start + batch_size]
            mems = []
            for i in batch:
                mtype, mtags = shape(chunks[i])
                score = (min(score_importance(chunks[i].text, mtype, mtags), max_importance)
                         if importance == "auto" else importance)
                mem = self._build_memory(chunks[i].text, mtype, mtags, score, source,
                                         trust=trust)
                mem.chunk_index = i
                if chunks[i].created_at is not None:
                    # last_accessed stays "now": decay measures from it, and an
                    # old transcript must not be pruned the hour it is filed.
                    mem.created_at = chunks[i].created_at
                mems.append(mem)
            with self._quota_waived():
                self._add_built(mems)
            for i, mem in zip(batch, mems):
                placed[i] = _Entry(chunk_hash(mem.text), mem.id, True)
                entries.append(placed[i])
            self._save_manifest(path, manifest, entries)

        ids = [e.id for e in placed if e is not None and e.live]
        if len(now_todo) < len(todo):
            return IngestResult(source, status, False, len(now_todo), len(kept), retired, 0,
                                len(chunks), ids, transforms)

        if previous and previous != filed_as:
            self._refile(kept, chunks, rows, shape, trust)
        moved = [(i, e.id) for i, e in kept if rows[e.id].chunk_index != i]
        # Position is bookkeeping, like an access count: not journaled.
        self._rows_patch({mid: {"chunk_index": i} for i, mid in moved})
        at_index = {i: e.id for i, e in enumerate(placed) if e is not None and e.live}
        self._retire_stale([rows[e.id] for e in stale], on_stale, at_index)

        manifest.update(state="complete", filed_as=filed_as)
        self._save_manifest(path, manifest, [e for e in placed if e is not None])
        if status == "updated" and not (todo or stale or moved
                                        or (previous and previous != filed_as)):
            status = "unchanged"
        return IngestResult(source, status, True, len(todo), len(kept), retired, len(stale),
                            len(chunks), ids, transforms)

    def _refile(self, kept: Sequence[tuple[int, _Entry]], chunks: Sequence[ChunkSpec],
                rows: Mapping[str, "Memory"], shape: Any, trust: str) -> None:
        """Give unchanged chunks the type, trust and kind now asked for."""
        changes = []
        for i, entry in kept:
            mem = rows[entry.id]
            before = mem.to_dict()
            mtype, mtags = shape(chunks[i])
            kind = [t for t in mtags if t.startswith(KIND_TAG)]
            mem.type, mem.trust = mtype, trust
            mem.tags = [t for t in mem.tags if not t.startswith(KIND_TAG)] + kind
            if mem.to_dict() != before:
                changes.append((before, mem))
        self._save_edits(changes)
        self._metric_calls["edit"] += len(changes)

    def _retire_stale(self, mems: Sequence["Memory"], policy: str,
                      at_index: Mapping[int, str]) -> None:
        if policy == "keep":
            self._rows_patch({m.id: {"chunk_index": -1} for m in mems})
            return
        gone, replaced = [], []
        for mem in mems:
            if policy == "supersede" and mem.chunk_index in at_index:
                replaced.append((mem.id, at_index[mem.chunk_index]))
            else:
                gone.append(mem)
        self._supersede_pairs(replaced)
        # Parked as untracked memories, so restoring one is not undone by the
        # next ingest.
        self._trash_rows(gone, detach=True)
