"""Erasing one scope: everything written for an owner, an agent or a session.

``forget`` removes a row and keeps what it said in the journal, so it can be
undone. An erasure is the opposite promise: afterwards the content is in none
of the files the store keeps. That means the rows, the trash, the journal
entries about them, the records beside the store that name them, and what the
vector store itself leaves behind when a row is deleted (its write-ahead queue
and the freed pages of its database).

Best-effort, and it says what it could not do: the receipt lists any file that
still holds one of the erased texts. It does not reach backups and archives
made earlier, the spool, or the vectors of the erased rows that the index file
keeps until it is rebuilt.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sqlite3
import struct
import time
import uuid
from contextlib import closing, suppress
from pathlib import Path
from typing import Any, Mapping

from ai_houkai.sidecar import DAMAGED, read_json, store_parent, write_json
from ai_houkai.spool import wakeup_path

from .autolinks import autolinks_path
from .corecall import corecall_path
from .gateway import whole
from .journal import JournalEntry
from .models import ReadOnlyError, Scope
from .sources import ledger_dir

RECEIPT_PREFIX = "erasure-"
NEEDLES = 200          # texts looked for afterwards, at most
NEEDLE_CHARS = 48
_UUID = re.compile(rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_NOT_SEARCHED = (".lock", ".pid")
NOTES = (
    "backups and exported archives made before the erasure are not touched",
    "the spool of pending hook jobs is not examined",
    "the vector index may keep the vectors of erased memories, without their "
    "text, until rebuild_vectors",
    "a process that stays up after the erasure can write what its own memory "
    "still holds into the vector index's unused space: erase from the command "
    "line, or restart the server afterwards",
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _needles(texts: list[str]) -> list[bytes]:
    """What to look for on disk: the start of each text, as written plainly and
    as JSON writes it."""
    out: dict[bytes, None] = {}
    for text in texts[:NEEDLES]:
        piece = text[:NEEDLE_CHARS].split("\n", 1)[0]
        if len(piece) < 8:
            continue
        for form in (piece, json.dumps(piece)[1:-1], json.dumps(piece, ensure_ascii=False)[1:-1]):
            out[form.encode("utf-8")] = None
    return list(out)


def find_residue(directory: Path, needles: list[bytes]) -> list[dict[str, Any]]:
    """The files under *directory* that hold any of *needles*, read as they
    are and, if gzipped, unpacked."""
    found: list[dict[str, Any]] = []
    if not needles:
        return found
    pattern = re.compile(b"|".join(re.escape(n) for n in needles))
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        if path.suffix in _NOT_SEARCHED:
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        hits = len(pattern.findall(data))
        if path.suffix == ".gz":
            with suppress(*DAMAGED):
                hits += len(pattern.findall(gzip.decompress(data)))
        if hits:
            found.append({"file": str(path.relative_to(directory)), "hits": hits})
    return found


def scrub_vector_store(db: Path, ids: list[str]) -> dict[str, Any]:
    """Take what deleted rows left in Chroma's database: their entries in its
    write-ahead queue, the words in its full-text index, and the freed pages.

    The queue entries are blanked, not removed: the vector index replays the
    queue when the store is next opened, and it has to find an add for every
    delete.
    """
    result: dict[str, Any] = {"queue_rows": 0, "vacuumed": False, "error": None}
    try:
        with closing(sqlite3.connect(db, timeout=60)) as con:
            columns = {row[1] for row in con.execute("pragma table_info(embeddings_queue)")}
            if not {"id", "metadata", "vector"} <= columns:
                result["error"] = "the vector store's queue is not laid out as expected"
                return result
            con.execute("pragma secure_delete=on")
            with con:
                for start in range(0, len(ids), 500):
                    part = ids[start:start + 500]
                    marks = ",".join("?" * len(part))
                    con.execute(
                        "update embeddings_queue set vector = zeroblob(length(vector)) "
                        f"where vector is not null and id in ({marks})", part)
                    result["queue_rows"] += con.execute(
                        f"update embeddings_queue set metadata = null where id in ({marks})",
                        part).rowcount
                with suppress(sqlite3.Error):
                    con.execute("insert into embedding_fulltext_search"
                                "(embedding_fulltext_search) values('optimize')")
            con.execute("vacuum")
            result["vacuumed"] = True
    except sqlite3.Error as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def scrub_index_slack(directory: Path) -> int:
    """Zero the unused space of Chroma's vector index files; returns how many
    files were changed.

    The index is written with room for more vectors than it holds, and that
    room is whatever the process had in memory when it was allocated: pieces
    of database pages and of texts, the erased ones included. Only a file
    whose header and size agree with the layout known here is touched.
    """
    cleaned = 0
    for header in directory.rglob("header.bin"):
        try:
            head = header.read_bytes()
            if len(head) < 36:
                continue
            version, _, room, used, each = struct.unpack_from("<IQQQQ", head)
            if version != 1 or not each or used > room:
                continue
            # The vectors, and beside them one 4-byte count per slot, which is
            # allocated the same way and holds the same leftovers.
            for name, width in (("data_level0.bin", each), ("length.bin", 4)):
                data = header.with_name(name)
                if not data.is_file():
                    continue
                size = data.stat().st_size
                if room * width != size:
                    continue
                start = used * width
                with open(data, "r+b") as f:
                    f.seek(start)
                    if not f.read().strip(b"\0"):
                        continue
                    f.seek(start)
                    f.write(bytes(size - start))
                cleaned += 1
        except (OSError, struct.error):
            continue
    return cleaned


class ErasureMixin:
    """Erasure of a scope, mixed into :class:`MemoryStore`."""

    @whole
    def erase_scope(self, scope: "Scope | Mapping[str, Any]", *, apply: bool = False,
                    verify: bool = True) -> dict[str, Any]:
        """Remove everything written within *scope* from every file this store
        keeps, and write a receipt.

        Without *apply* nothing changes and the counts say what would go. With
        it, this cannot be undone: the journal entries that could bring a
        memory back are blanked too (they keep their number and time). The
        receipt names the scope by hash only, so it says nothing to someone who
        does not already know whom it was about. *verify* then searches the
        store directory for the erased texts and lists what still holds one.
        """
        self._whole_store_only("erase_scope")
        within = Scope.of(scope)
        if not within:
            raise ValueError("erase_scope needs a scope: an owner, an agent or a session "
                             "(nuke removes a whole collection)")
        if apply and self.read_only:
            raise ReadOnlyError("a read-only store cannot be erased from")
        self.flush_touches()
        with self.scoped(within):
            mems = self._get_all_memories()
        parked = [e for e in self._read_trash()
                  if e.collection in ("", self.collection_name) and within.matches(e.memory)]
        ids = {m.id for m in mems} | {e.memory_id for e in parked}
        own = ("", self.journal.scope)

        def about(entry: JournalEntry) -> bool:
            if entry.scope not in own:
                return False
            told = (entry.meta or {}).get("memory_scope")
            return (any(row is not None and within.matches(row)
                        for row in (entry.before, entry.after))
                    or (isinstance(told, Mapping) and within.matches(told)))

        # Rows forgotten long ago are known to the journal only.
        entries = 0
        for entry in self.journal.read(include_archives=True):
            if about(entry):
                entries += 1
                if entry.id and entry.id != "*":
                    ids.add(entry.id)
        counts = {"memories": len(mems), "trash": len(parked), "journal_entries": entries}
        levels = {name: _digest(value) for name, value in within.as_dict().items()}
        if not apply:
            return {"applied": False, "collection": self.collection_name,
                    "scope_sha256": levels, **counts}

        texts = [m.text for m in mems] + [str(e.memory.get("text") or "") for e in parked]
        for entry in self.journal.read(include_archives=True):
            if about(entry) or entry.id in ids:
                texts += [str(row.get("text") or "") for row in (entry.before, entry.after)
                          if row]
        texts = list(dict.fromkeys(filter(None, texts)))

        with self._touch_lock:
            for mid in ids:
                self._pending_touch.pop(mid, None)
        for start in range(0, len(mems), 500):
            self._rows_delete(mems[start:start + 500])
        # A row outside the scope that one of these had superseded would stay
        # hidden for good behind an id that no longer exists.
        self._release_superseded([m.id for m in mems])
        if parked:
            with self._trash_lock():
                self._write_trash([
                    e for e in self._read_trash()
                    if not (e.collection in ("", self.collection_name)
                            and within.matches(e.memory))])

        raw_ids = {mid.encode("ascii", "ignore") for mid in ids}

        def gone_from_journal(entry: JournalEntry | None, line: bytes) -> bool:
            if entry is None:
                return bool(raw_ids.intersection(_UUID.findall(line)))
            return entry.scope in own and (about(entry) or entry.id in ids)

        counts["journal_entries"] = self.journal.tombstones(gone_from_journal)
        counts.update(self._erase_records(ids))
        vector_store = scrub_vector_store(Path(self.path) / "chroma.sqlite3", sorted(ids))
        vector_store["index_files"] = scrub_index_slack(Path(self.path))

        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        name = f"{RECEIPT_PREFIX}{stamp}-{uuid.uuid4().hex[:8]}.json"
        self._journal("erase", "", meta={**counts, "scope_sha256": levels, "receipt": name})
        directory = store_parent(self.path)
        residue = find_residue(directory, _needles(texts)) if verify else None
        receipt = {
            "v": 1, "kind": "erasure", "at": time.time(), "collection": self.collection_name,
            "scope_sha256": levels, **counts,
            "ids_sha256": _digest("\n".join(sorted(ids))),
            "vector_store": vector_store,
            "verified": None if residue is None else not residue,
            "residue": residue or [],
            "complete": vector_store["error"] is None and not residue,
            "notes": list(NOTES),
        }
        write_json(directory / name, receipt)
        return {"applied": True, "receipt": str(directory / name), **receipt}

    def _erase_records(self, ids: set[str]) -> dict[str, int]:
        """Take *ids* out of the records kept beside the store."""
        done = {"sources": 0, "auto_links": 0, "corecall_pairs": 0}
        root = ledger_dir(self.path, self.collection_name)
        for path in sorted(root.rglob("*.json")) if root.is_dir() else ():
            manifest = read_json(path) or {}
            chunks = manifest.get("chunks") or []
            named = {c.get("id") for c in chunks if isinstance(c, dict)}
            named |= {manifest.get("card_id")}
            if named & ids:
                with suppress(OSError):
                    path.unlink()
                    done["sources"] += 1
        path = autolinks_path(self.path, self.collection_name)
        record = read_json(path) if path.exists() else None
        if record is not None:
            edges = [e for e in record.get("edges") or []
                     if isinstance(e, dict) and not {e.get("src"), e.get("dst")} & ids]
            done["auto_links"] = len(record.get("edges") or []) - len(edges)
            if done["auto_links"]:
                write_json(path, {**record, "edges": edges})
        for pair in [p for p in self._corecall_pending if set(p) & ids]:
            del self._corecall_pending[pair]
        for mid in ids:
            self._corecall_seen.pop(mid, None)
        self._implicit_drop(ids)
        path = corecall_path(self.path, self.collection_name)
        record = read_json(path) if path.exists() else None
        if record is not None:
            pairs = {k: v for k, v in (record.get("pairs") or {}).items()
                     if not set(str(k).split("|")) & ids}
            done["corecall_pairs"] = len(record.get("pairs") or {}) - len(pairs)
            if done["corecall_pairs"]:
                seen = {k: v for k, v in (record.get("seen") or {}).items() if k not in ids}
                write_json(path, {**record, "pairs": pairs, "seen": seen})
        # The start-of-session snapshot quotes pinned memories; a server writes
        # it again.
        with suppress(OSError):
            wakeup_path(self.path, self.collection_name).unlink()
        self.pinned_changed = True
        return done
