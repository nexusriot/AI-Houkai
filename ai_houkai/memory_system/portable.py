"""Moving a collection: export, import, and rebuilding its vector index."""

from __future__ import annotations

import gzip
import json
import math
import os
import tempfile
import time
import uuid
import warnings
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Mapping, Sequence

from ai_houkai.crypto import Cipher, EncryptionError, EncryptionKeyError, is_encrypted_archive
from ai_houkai.embed import EmbeddingError, EmbeddingRefused
from ai_houkai.sidecar import DAMAGED

from .anchors import check_anchors
from .entities import check_entities
from .facts import fact_problem
from .gateway import whole
from .link_index import LinksOfImport
from .models import (
    _BULK,
    EXPORT_FORMAT, EXPORT_VERSION, ExportSummary, IMPORT_POLICIES, ImportConflictError,
    ImportSummary, InLink, Memory, MemoryType, ReadOnlyError, RebuildSummary, VectorIndexError,
)
from .validate import validate_choice as _validate_choice

# The longest JSONL row import_() will read (a memory's text, tags and vector
# serialised); anything longer is not an export row.
IMPORT_MAX_LINE_CHARS = 64 * 1024 * 1024
# An archive this size or smaller is sealed and opened in memory.
_IN_MEMORY = 64 * 1024 * 1024


@contextmanager
def _archive_text(path: Path, cipher: "Cipher | None") -> Iterator[Any]:
    """The text of an archive, opened with *cipher* first if it is sealed.

    A sealed one is opened whole before a line of it is handed on, so a wrong
    key or a damaged file is known before anything is read from it.
    """
    if not is_encrypted_archive(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield f
        return
    if cipher is None:
        raise ImportError(f"{path}: this archive is encrypted — open the store with its "
                          f"key (AI_HOUKAI_KEY or AI_HOUKAI_KEY_FILE), or pass key=")
    with tempfile.SpooledTemporaryFile(max_size=_IN_MEMORY) as plain:
        try:
            with open(path, "rb") as sealed:
                cipher.decrypt_file(sealed, plain, name=str(path))
        except EncryptionError as e:
            raise ImportError(str(e)) from e
        plain.seek(0)
        with gzip.open(plain, "rt", encoding="utf-8") as f:
            yield f


_IMPORT_FLOAT_FIELDS = ("importance", "created_at", "last_accessed",
                        "superseded_at", "expires_at", "valid_from", "valid_until",
                        "fb_pos", "fb_neg", "fb_at")


def _row_id(row: Mapping[str, Any]) -> str:
    meta = row.get("meta")
    return str(row.get("id") or (meta.get("id") if isinstance(meta, dict) else "") or "")


def _import_row_problem(row: dict[str, Any], meta: dict[str, Any]) -> str | None:
    """Why an archive row cannot be imported as-is, or ``None``.

    An archive is caller-supplied, and these used to be stored verbatim: a
    blank text, ``tags: "abc"`` (split into three one-letter tags), an id like
    ``../../x`` that no per-id route can address, or ``1e308``/``-inf``
    numbers that break ranking."""
    mid = row.get("id") or meta.get("id")
    if not isinstance(mid, str) or not mid.strip() or len(mid) > 128:
        return "id must be a non-empty string of at most 128 characters"
    if any(c in mid for c in "/\\") or any(c.isspace() for c in mid):
        return "id must not contain slashes or whitespace"
    text = row.get("text") or meta.get("text")
    if not isinstance(text, str) or not text.strip():
        return "text must be a non-empty string"
    tags = meta.get("tags")
    if tags is not None and (not isinstance(tags, list)
                             or not all(isinstance(t, str) for t in tags)):
        return "tags must be a list of strings"
    for name in _IMPORT_FLOAT_FIELDS:
        v = meta.get(name)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or v < 0 or v > 1e12:
            return f"{name} must be a finite, non-negative number"
    index = meta.get("chunk_index", -1)
    if isinstance(index, bool) or not isinstance(index, int) or not -1 <= index <= 1e12:
        return "chunk_index must be an integer of at least -1"
    if not isinstance(meta.get("idem_key") or "", str):
        return "idem_key must be a string"
    problem = fact_problem(meta)
    if problem:
        return problem
    try:
        check_entities(meta.get("entities") or [])
        check_anchors(meta.get("anchors") or [])
    except (TypeError, ValueError) as exc:
        return str(exc)
    return None


def _usable_vector(vector: Any, dim: int) -> bool:
    """A carried vector the store can take: numbers only, of the store's
    dimension (when known), all finite."""
    if not isinstance(vector, list) or not vector:
        return False
    if dim and len(vector) != dim:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(x) for x in vector)


def _is_outage(exc: Exception) -> bool:
    """Whether the embedder failed as a whole rather than on this one text."""
    return isinstance(exc, EmbeddingError) and not isinstance(exc, EmbeddingRefused)


@contextmanager
def _written_whole(path: Path) -> Iterator[Path]:
    """Where to write what ends up at *path* only once it is complete, so a full
    disk costs neither a half-written archive nor the one that was there."""
    path = path.resolve()
    if path.exists() and not path.is_file():
        yield path  # a pipe or a device
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class PortableMixin:
    """Export, import and rebuild, mixed into :class:`MemoryStore`."""

    def export(
        self,
        path: str | Path,
        *,
        include_vectors:    bool = True,
        include_superseded: bool = False,
        types: Iterable[MemoryType] | None = None,
        tags:  Iterable[str]        | None = None,
        since: float | None         = None,
        encrypt: bool | None        = None,
    ) -> "ExportSummary":
        """Stream the collection to a gzipped JSONL `.ahkai` file.

        See docs/DESIGN.md §19 for the format. Memories are written in
        ``created_at`` ascending order so two exports of the same store
        produce byte-identical files modulo the header timestamp.

        A store opened with an encryption key seals the file with it;
        ``encrypt=False`` writes it plain all the same, and ``encrypt=True``
        without a key is refused.
        """
        cipher = self._cipher if encrypt is not False else None
        if encrypt and cipher is None:
            raise EncryptionKeyError(
                "export(encrypt=True) needs a store opened with an encryption key")
        self.flush_touches()  # the file carries stored metadata, bumps included
        self._metric_calls["export"] += 1
        summary = self._write_archive(
            Path(path), include_vectors=include_vectors,
            include_superseded=include_superseded,
            types_set=set(types) if types else None, tags_set=set(tags) if tags else None,
            since=since, cipher=cipher)
        self._journal("export", "", meta={
            "path": str(summary.path), "count": summary.count, "bytes": summary.bytes,
            **({"encrypted": True} if summary.encrypted else {}),
        })
        return summary

    def _write_archive(
        self, out_path: Path, *, include_vectors: bool, include_superseded: bool,
        types_set: "set[str] | None" = None, tags_set: "set[str] | None" = None,
        since: float | None = None, cipher: "Cipher | None" = None,
    ) -> "ExportSummary":
        """What :meth:`export` does to the file, without a journal entry."""
        out_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        total = self.collection.count()
        include = ["documents", "metadatas"]
        if include_vectors:
            include = ["documents", "metadatas", "embeddings"]
        if not total:
            res = {"ids": [], "documents": [], "metadatas": [], "embeddings": None}
        else:
            self._refresh_index()
            try:
                with self._index_in_use():
                    res = self.collection.get(include=include)
            except Exception as exc:  # noqa: BLE001 — degrade, don't lose the backup
                # Asking for embeddings makes Chroma open its HNSW vector
                # segment, which fails outright when the segment files are
                # corrupt or missing on disk ("Error creating hnsw segment
                # reader: Nothing found on disk"). Documents and metadata live
                # in the separate sqlite segment and are the source of truth —
                # vectors are derived — so retry without vectors and write an
                # honest include_vectors=False archive that import_ re-embeds.
                if not include_vectors:
                    raise
                res, include_vectors = self._read_despite(exc)

        ids   = res.get("ids") or []
        docs  = res.get("documents") or []
        metas = res.get("metadatas") or []
        raw   = res.get("embeddings")
        embs  = [] if raw is None else [None if e is None else list(e) for e in raw]

        memories = [self._record(i, d, m) for i, d, m in zip(ids, docs, metas)]
        idx = sorted(range(len(memories)), key=lambda k: memories[k].created_at)

        # Filter
        kept: list[int] = []
        for k in idx:
            m = memories[k]
            if not include_superseded and m.superseded_by:
                continue
            if types_set is not None and m.type not in types_set:
                continue
            if tags_set is not None and not (set(m.tags) & tags_set):
                continue
            if since is not None and m.created_at < since:
                continue
            kept.append(k)

        header = {
            "format":      EXPORT_FORMAT,
            "version":     EXPORT_VERSION,
            "exported_at": t0,
            "source": {
                "collection":      self.collection_name,
                "embedding_model": self._embedding_identity(),
                "embedding_dim":   next((len(e) for e in embs if e is not None), 0),
                "count":           len(kept),
            },
            "options": {
                "include_vectors":    include_vectors,
                "include_superseded": include_superseded,
                "types": sorted(types_set) if types_set else None,
                "tags":  sorted(tags_set)  if tags_set  else None,
                "since": since,
            },
        }

        # To be sealed, the archive is first written where no disk sees it plain.
        with _written_whole(out_path) as target, \
                (open(target, "wb") if cipher is None
                 else tempfile.SpooledTemporaryFile(max_size=_IN_MEMORY)) as raw:
            with gzip.open(raw, "wt", encoding="utf-8") as f:
                f.write(json.dumps(header, separators=(",", ":")) + "\n")
                for k in kept:
                    m = memories[k]
                    row: dict[str, Any] = {
                        "id":   m.id,
                        "text": m.text,
                        "meta": m.to_dict(),
                    }
                    if include_vectors and k < len(embs) and embs[k] is not None:
                        row["vector"] = embs[k]
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if cipher is not None:
                raw.seek(0)
                with open(target, "wb") as sealed:
                    cipher.encrypt_file(raw, sealed)

        size = out_path.stat().st_size
        return ExportSummary(
            path=out_path, count=len(kept), bytes=size,
            elapsed=time.time() - t0, vectors_included=include_vectors,
            encrypted=cipher is not None,
        )

    def _read_despite(self, failure: Exception) -> tuple[dict[str, Any], bool]:
        """Every row, with the vectors that can still be read after reading all
        at once failed; and whether there were any."""
        missing = set(self.unindexed())
        res: dict[str, Any] = dict(self.collection.get(include=["documents", "metadatas"]))
        have = [i for i in res["ids"] if i not in missing]
        if not missing or not have:
            warnings.warn(
                f"export(): could not read vectors from collection "
                f"{self.collection_name!r} ({failure}); exporting without "
                f"vectors — import will re-embed", UserWarning, stacklevel=4)
            return res, False
        warnings.warn(
            f"export(): {len(missing)} memories of collection {self.collection_name!r} have "
            f"no vector, so import will embed those; repair_vectors() puts them back",
            UserWarning, stacklevel=4)
        vectors: dict[str, Any] = {}
        for start in range(0, len(have), _BULK):
            with self._index_in_use():
                part = self.collection.get(ids=have[start:start + _BULK], include=["embeddings"])
            vectors.update(zip(part["ids"], part["embeddings"]))
        res["embeddings"] = [vectors.get(i) for i in res["ids"]]
        return res, True

    @whole
    def repair_vectors(self) -> int:
        """Embed the memories that are missing from the vector index, and only
        those; returns how many. When nothing is left of the index, use
        :meth:`rebuild_vectors`."""
        self._whole_store_only("repair_vectors")
        self._refuse_if_read_only()
        missing = self.unindexed()
        if not missing:
            return 0
        if len(missing) == self.collection.count():
            raise VectorIndexError(
                f"collection {self.collection_name!r} has no vectors left; "
                f"call rebuild_vectors()")
        rows = list(self.get_many(missing).values())
        with self._quota_waived():
            self._rows_add(rows, replace=True)
        self._journal("rebuild_vectors", "", meta={"count": len(rows), "missing": True})
        return len(rows)

    @whole
    def rebuild_vectors(
        self,
        *,
        batch_size: int = 256,
        backup_path: str | Path | None = None,
    ) -> "RebuildSummary":
        """Re-embed every memory, rebuilding the collection's vector index.

        This repairs a :class:`VectorIndexError`. Documents and metadata come
        from Chroma's sqlite segment, which survives the loss of the vector
        segment, so ids, text, tags, links, importance, timestamps and
        supersession are all carried over unchanged — only the embeddings are
        regenerated, with whatever embedder this store is configured with. A
        rebuild is therefore also how you re-embed a collection after changing
        embedding models.

        Rebuilding replaces the Chroma collection, so the surviving rows are
        first written to a vectorless ``.ahkai`` archive (defaulting to beside
        the store) and that archive is deleted only once the rebuild
        succeeds. If the rebuild fails part-way the archive is kept and named
        on the returned summary, so the text is never left with nowhere to be
        recovered from.
        """
        self._whole_store_only("rebuild_vectors")
        if self.read_only:
            raise ReadOnlyError("a read-only store cannot be rebuilt")
        self.flush_touches()  # rows are re-added from stored metadata
        t0 = time.time()
        rows = self.collection.get(include=["documents", "metadatas"])
        ids   = list(rows.get("ids") or [])
        docs  = list(rows.get("documents") or [])
        metas = list(rows.get("metadatas") or [])

        bpath = Path(backup_path) if backup_path is not None else (
            Path(self.path).parent / f"{self.collection_name}.rebuild.ahkai")
        if bpath.exists():
            # A leftover archive is what a previous, FAILED rebuild kept as the
            # only copy of the text. Exporting over it would replace that copy
            # with the (now empty or partial) collection and then delete it on
            # "success" — silently losing every memory the first run dropped.
            raise VectorIndexError(
                f"a rebuild backup archive already exists at {bpath}; it may be "
                f"the only copy of memories a previous rebuild dropped. Restore "
                f"it with import_({str(bpath)!r}, on_conflict='overwrite') or "
                f"move it aside, then retry rebuild_vectors()"
            )
        # include_vectors=False both keeps the archive readable when the
        # vectors are exactly what is unreadable, and makes import_ re-embed
        # if this archive is ever the thing a recovery has to fall back on.
        self.export(bpath, include_vectors=False, include_superseded=True)

        name = self.collection_name
        try:
            self.client.delete_collection(name)
            self.collection = self.client.get_or_create_collection(
                name=name,
                embedding_function=self._chroma_ef,
                metadata={"hnsw:space": "cosine"},
            )
            step = max(batch_size, 1)
            for start in range(0, len(ids), step):
                self._rows_reload(ids[start:start + step], docs[start:start + step],
                                  metas[start:start + step])
            rebuilt = self.collection.count()
            if rebuilt != len(ids):
                raise RuntimeError(
                    f"rebuilt collection holds {rebuilt} rows, expected {len(ids)}")
        except Exception as exc:
            # The archive is now the only copy of anything the rebuild dropped.
            raise VectorIndexError(
                f"rebuilding the vector index of {name!r} failed part-way; "
                f"the memories were archived first and that archive was kept "
                f"at {bpath} — restore it with "
                f"import_({str(bpath)!r}, on_conflict='overwrite')"
            ) from exc

        with suppress(OSError):
            bpath.unlink()
        self._record_embedder_identity(rewrite=True)
        # Content is unchanged, so this is journaled as its own op rather than
        # as a wipe-and-rewrite: `nuke` would make state_at() clear its
        # reconstructed state, and per-row entries would fabricate a history
        # of writes that never happened. Replay ignores an op it does not
        # know, which is exactly right for one that preserves every row.
        self._journal("rebuild_vectors", "", meta={"count": len(ids)})
        return RebuildSummary(count=len(ids), elapsed=time.time() - t0,
                              backup=bpath)

    def import_(
        self,
        path: str | Path,
        *,
        on_conflict: Literal["skip", "overwrite", "rename", "error"] = "skip",
        regenerate_vectors: bool = False,
        dry_run: bool = False,
        evict: bool = False,
        key: str | None = None,
    ) -> "ImportSummary":
        """Load memories from an ``.ahkai`` file (gzipped JSONL).

        A sealed archive is opened with the store's key, or with *key* when it
        was sealed with another. Without the right one this raises
        ``ImportError`` before anything is read or written.

        On embedding-model mismatch, raises ``ImportError`` unless
        *regenerate_vectors=True* (re-embeds text on the way in).

        Memories that do not fit under the store's cap are refused as a whole,
        with :class:`QuotaExceededError`, whatever its policy: *evict* lets
        them replace others.
        """
        self._whole_store_only("import")
        _validate_choice(on_conflict, IMPORT_POLICIES, "on_conflict")
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(in_path)

        if not dry_run:
            self._refuse_if_read_only()
        self._metric_calls["import"] += 1
        summary = ImportSummary()
        collisions: list[tuple[str, str]] = []

        with _archive_text(in_path, Cipher(key) if key else self._cipher) as f:
            # An .ahkai file is caller-supplied data, so every way it can be
            # wrong has to read as one kind of error. Decompression failures
            # are OSError (BadGzipFile) / EOFError (truncated mid-stream) and
            # used to escape as themselves: pointing `houkai import` at a
            # plain .json printed a raw traceback where every other corruption
            # printed one clean line, and the HTTP route answered 500.
            try:
                header_line = f.readline()
            except DAMAGED as e:
                raise ImportError(
                    f"{in_path}: not a gzipped ai-houkai export ({e})") from e
            if not header_line:
                raise ImportError(f"{in_path}: empty file")
            try:
                header = json.loads(header_line)
            except json.JSONDecodeError as e:
                raise ImportError(f"{in_path}: not an ai-houkai export ({e})")
            if not isinstance(header, dict) or header.get("format") != EXPORT_FORMAT:
                raise ImportError(f"{in_path}: missing/bad format header")
            if int(header.get("version", 0)) > EXPORT_VERSION:
                raise ImportError(
                    f"{in_path}: written by ai-houkai with version "
                    f"{header['version']} > reader version {EXPORT_VERSION}"
                )
            src = header.get("source") or {}
            src_model = src.get("embedding_model")
            src_dim   = int(src.get("embedding_dim") or 0)
            opts = header.get("options") or {}
            # A vectorless export (include_vectors=False) re-embeds on import
            # regardless of which model wrote it, so a model mismatch only
            # matters when the file actually carries vectors.
            file_has_vectors = bool(opts.get("include_vectors", True)) and src_dim > 0

            store_model = self._embedding_identity()
            model_mismatch = bool(src_model and src_model != store_model)
            store_dim: int | None = None  # looked up at most once per import
            if file_has_vectors and not model_mismatch and not regenerate_vectors:
                # Same label is not proof of the same space (e.g. a renamed
                # model); a dimension clash would make every later recall fail.
                store_dim = self._store_embedding_dim()
                if store_dim and store_dim != src_dim:
                    model_mismatch = True
                    store_model = f"{store_model} (dim {store_dim} vs file dim {src_dim})"
            if model_mismatch and file_has_vectors and not regenerate_vectors:
                raise ImportError(
                    f"embedding model mismatch (file: {src_model!r}, "
                    f"store: {store_model!r}) — pass "
                    f"regenerate_vectors=True to re-embed on import"
                )
            use_vectors = (file_has_vectors and not model_mismatch
                           and not regenerate_vectors)

            # Parse every row up front so an on_conflict="error" run can
            # detect ALL collisions before the first write — an aborted
            # import must leave the store untouched.
            rows: list[dict[str, Any]] = []
            try:
                lineno = 1
                while True:
                    # Bounded reads: a file of a few MB can inflate to a single
                    # gigabyte-long "line" (gzip bomb), which `for line in f`
                    # would materialise whole.
                    line = f.readline(IMPORT_MAX_LINE_CHARS + 1)
                    if not line:
                        break
                    lineno += 1
                    if len(line) > IMPORT_MAX_LINE_CHARS:
                        raise ImportError(
                            f"{in_path}: line {lineno} is longer than "
                            f"{IMPORT_MAX_LINE_CHARS} characters — not an "
                            f"ai-houkai export row")
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as e:
                        summary.errors.append(
                            (f"line:{lineno}", f"bad json: {e}"))
                        continue
                    if not isinstance(row, dict):
                        summary.errors.append((f"line:{lineno}", "row is not an object"))
                        continue
                    self._private_row(row)
                    rows.append(row)
            except DAMAGED as e:
                # A stream that stops mid-member: the header read fine, so the
                # file IS an export — it is just truncated. Same error class as
                # every other unusable archive.
                raise ImportError(f"{in_path}: truncated archive ({e})") from e

        if on_conflict == "error":
            seen_ids: set[str] = set()
            row_ids = [_row_id(row) for row in rows]
            there = self.get_many(filter(None, row_ids))
            for rid in row_ids:
                existing = there.get(rid)
                if existing is not None:
                    collisions.append((rid, existing.text[:80]))
                elif rid in seen_ids:
                    collisions.append((rid, "(duplicate id within import file)"))
                seen_ids.add(rid)
            if collisions:
                head = collisions[:10]
                raise ImportConflictError(
                    f"{len(collisions)} id collision(s) on import; "
                    f"first: {head}", collisions=collisions,
                )

        renames: dict[str, str] = {}
        written_ids: list[str] = []
        # Every carried vector must match the store's space; one of the wrong
        # length poisoned the collection (every later query raised).
        if use_vectors:
            if store_dim is None:
                store_dim = self._store_embedding_dim()
            vector_dim = store_dim or src_dim
        else:
            vector_dim = 0
        # Before the per-row error handling, which would file a refused store
        # under every row instead of raising.
        if not dry_run:
            self._ensure_embedder_identity()
        self._import_quota(rows, on_conflict=on_conflict, evict=evict, dry_run=dry_run)
        links = LinksOfImport(self, () if dry_run else rows,
                              replacing=on_conflict == "overwrite")
        with self.as_actor("import"), self._quota_waived():
            self._import_rows(
                rows, on_conflict=on_conflict, use_vectors=use_vectors,
                vector_dim=vector_dim, dry_run=dry_run, summary=summary,
                collisions=collisions, renames=renames, written_ids=written_ids,
                links=links,
            )
            # A renamed row changes its id, but the rest of the file still
            # references the old one — which now resolves to the pre-existing
            # memory that caused the collision. Left alone, every such link
            # (and superseded_by) silently points at an unrelated row, so
            # re-point them at the rename target.
            if renames and not dry_run:
                self._remap_imported_refs(written_ids, renames)

        links.finish(written_ids, summary.imported)

        if on_conflict == "error" and collisions:  # pragma: no cover — pre-scan
            head = collisions[:10]                 # above should catch these
            raise ImportConflictError(
                f"{len(collisions)} id collision(s) on import; "
                f"first: {head}", collisions=collisions,
            )
        # Any row written without a vector was re-embedded by the collection —
        # either the models mismatched or the file carried no vectors at all.
        wrote = summary.imported + summary.overwritten + summary.renamed
        summary.vectors_regenerated = not use_vectors and wrote > 0
        return summary

    def _import_quota(self, rows: list[dict[str, Any]], *, on_conflict: str, evict: bool,
                      dry_run: bool) -> None:
        if not self._quota_max:
            return
        ids = list(dict.fromkeys(map(_row_id, rows)))
        present = self.get_many(ids).keys()
        new = len(rows) if on_conflict == "rename" else len(ids) - len(present)
        if not (dry_run and evict):
            self._make_room(new, keep=present, evict=evict)

    _IMPORT_BATCH = 256

    def _import_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        on_conflict: str,
        use_vectors: bool,
        vector_dim: int,
        dry_run: bool,
        summary: "ImportSummary",
        collisions: list[tuple[str, str]],
        renames: dict[str, str],
        written_ids: list[str],
        links: LinksOfImport,
    ) -> None:
        """Import *rows* in chunks: one existence read per chunk and one write
        per (add/upsert, with/without vectors) group, instead of a ``get`` and
        an ``add`` per row — a 180-row restore made 360 vector-store calls and
        took ~15 s. Outcomes match the old row-at-a-time import: rows are
        decided in file order, a later duplicate id sees the earlier
        row as existing, and a group whose batched write fails is retried row
        by row so each failure is recorded against its own row."""
        written_now: set[str] = set()  # ids this import has written so far
        for start in range(0, len(rows), self._IMPORT_BATCH):
            chunk = rows[start:start + self._IMPORT_BATCH]
            prepared: list[tuple[str, Memory, list[float] | None]] = []
            for row in chunk:
                try:
                    item = self._prepare_import_row(row, use_vectors, vector_dim, summary)
                except Exception as e:  # pragma: no cover — defensive
                    summary.errors.append((str(row.get("id", "?")), str(e)))
                    continue
                if item is not None:
                    prepared.append((str(row.get("id", "?")), *item))
            ids = list(dict.fromkeys(m.id for _, m, _ in prepared))
            existing: dict[str, str] = {}
            if ids:
                got = self.collection.get(ids=ids, include=["documents"])
                existing = dict(zip(got.get("ids") or [], got.get("documents") or []))

            pending: list[tuple[str, Memory, list[float] | None, str]] = []
            pending_ids: set[str] = set()

            def flush() -> None:
                if pending:
                    if not written_ids:
                        links.before_write()
                    written_ids.extend(self._write_imported(pending, summary, links.inbound))
                    pending.clear()
                    pending_ids.clear()

            for label, mem, vector in prepared:
                if mem.id not in existing and mem.id not in written_now:
                    action = "add"
                elif on_conflict == "skip":
                    summary.skipped += 1
                    continue
                elif on_conflict == "error":
                    collisions.append((mem.id, (existing.get(mem.id) or "")[:80]))
                    summary.skipped += 1
                    continue
                elif on_conflict == "rename":
                    old_id = mem.id
                    mem.id = str(uuid.uuid4())
                    renames[old_id] = mem.id
                    # A second copy of a tracked chunk is not part of the source.
                    mem.chunk_index = -1
                    action = "rename"
                else:
                    action = "overwrite"
                if dry_run:
                    if action == "add":
                        summary.imported += 1
                    elif action == "rename":
                        summary.renamed += 1
                    else:
                        summary.overwritten += 1
                    continue
                if mem.id in pending_ids:
                    flush()  # a single write call may not name an id twice
                pending.append((action, mem, vector, label))
                pending_ids.add(mem.id)
                written_now.add(mem.id)
            flush()

    def _prepare_import_row(
        self, row: dict[str, Any], use_vectors: bool, vector_dim: int,
        summary: "ImportSummary",
    ) -> tuple[Memory, list[float] | None] | None:
        """Validate one row into (memory, vector), or record in *summary* why
        it cannot be imported and return None."""
        meta = row.get("meta") or {}
        if not isinstance(meta, dict):
            summary.errors.append((str(row.get("id", "?")), "meta is not an object"))
            return None
        problem = _import_row_problem(row, meta)
        if problem:
            summary.errors.append((str(row.get("id") or meta.get("id") or "?"), problem))
            return None
        mem = Memory.from_dict({
            **meta,
            "id":   row.get("id") or meta.get("id"),
            "text": row.get("text") or meta.get("text", ""),
        })
        mem.importance = min(max(mem.importance, 0.0), 1.0)
        vector = row.get("vector") if use_vectors else None
        if vector is not None and not _usable_vector(vector, vector_dim):
            # Refused, not stored: in an empty collection the first vector
            # fixes the dimension, so one of the wrong length poisoned every
            # later write and query.
            summary.errors.append((mem.id, f"vector is not {vector_dim} finite numbers "
                                           f"(the store's dimension)"))
            return None
        return mem, vector

    @whole
    def _write_imported(
        self,
        pending: list[tuple[str, Memory, list[float] | None, str]],
        summary: "ImportSummary",
        inbound: Mapping[str, Sequence[InLink]] | None = None,
    ) -> list[str]:
        """Write decided rows: adds before upserts (an overwrite of an id added
        earlier must land second), one call per (kind, has-vector) group; a
        group whose call fails is retried row by row. Returns the ids written."""
        groups: dict[tuple[str, bool], list[tuple[str, Memory, list[float] | None, str]]] = {}
        for item in pending:
            kind = "upsert" if item[0] == "overwrite" else "add"
            groups.setdefault((kind, item[2] is not None), []).append(item)
        written: list[str] = []
        for kind in ("add", "upsert"):
            for has_vec in (True, False):
                items = groups.get((kind, has_vec))
                if not items:
                    continue

                def call(batch: list) -> None:
                    self._rows_add([m for _, m, _, _ in batch], replace=kind == "upsert", inbound=inbound,
                                   embeddings=[v for _, _, v, _ in batch] if has_vec else None)

                try:
                    call(items)
                    done = items
                except Exception as failure:  # noqa: BLE001 — find the row(s) that fail
                    if _is_outage(failure):
                        # Every row would fail the same way, one request each,
                        # and the import would end as a success without them.
                        raise
                    done = []
                    for item in items:
                        try:
                            call([item])
                            done.append(item)
                        except Exception as e:  # noqa: BLE001
                            if _is_outage(e):
                                raise
                            summary.errors.append((item[3], str(e)))
                self._journal_many(("import", mem.id, {
                    "after": mem.to_dict(),
                    "meta": {"vectors_preserved": vector is not None}})
                    for _, mem, vector, _ in done)
                for action, mem, _, _ in done:
                    if action == "add":
                        summary.imported += 1
                    elif action == "rename":
                        summary.renamed += 1
                    else:
                        summary.overwritten += 1
                    written.append(mem.id)
        return written

    @whole
    def _remap_imported_refs(
        self, written_ids: list[str], renames: dict[str, str],
    ) -> None:
        """Re-point this import's links/superseded_by across renamed rows.

        Journaled as edits so state reconstruction sees the corrected graph,
        not the pre-remap ids the ``import`` entries recorded.
        """
        for start in range(0, len(written_ids), self._IMPORT_BATCH):
            got = self.collection.get(ids=written_ids[start:start + self._IMPORT_BATCH],
                                      include=["documents", "metadatas"])
            rows = map(self._record, got["ids"], got["documents"], got["metadatas"])
            changes = [(before, mem) for mem in rows
                       if (before := self._remap_one(mem, renames)) is not None]
            self._save_edits(changes, {"import_remap": True})

    @staticmethod
    def _remap_one(mem: Memory, renames: dict[str, str]) -> dict[str, Any] | None:
        """Re-point *mem* in place; its former state, or None if unaffected."""
        before = mem.to_dict()
        changed = False
        new_links = []
        for lnk in mem.links:
            dst = renames.get(lnk.to, lnk.to)
            changed = changed or dst != lnk.to
            new_links.append(type(lnk)(to=dst, rel=lnk.rel))
        if mem.superseded_by in renames:
            mem.superseded_by = renames[mem.superseded_by]
            changed = True
        if not changed:
            return None
        mem.links = new_links
        return before
