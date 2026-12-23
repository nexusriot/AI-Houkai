"""Append-only audit journal for the memory store.

One JSON object per line, gzipped on rotation. Writes are best-effort:
a failure to journal never breaks the underlying memory operation. Use
``Journal.read(...)`` to stream historical entries with filtering and
``MemoryStore.undo(entry)`` to reverse a single operation.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import time
import zlib
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, Sequence

from ai_houkai.sidecar import DAMAGED, exclusive_lock, read_json, write_json

log = logging.getLogger(__name__)


JournalOp = str  # "remember"|"forget"|"edit"|"supersede"|"restore"|"link"
                 # |"unlink"|"import"|"export"|"undo"|"nuke"|"rebuild_vectors"


# A numbered line starts with its number and ends with its checksum, so both
# can be read without parsing what lies between.
_SEQ = re.compile(rb'\{"seq":(\d+),')
_CRC_MARK = b',"crc":"'
_SCOPE = re.compile(rb'"scope": ?"([0-9a-f]{64})"')


@dataclass(frozen=True)
class JournalEntry:
    ts:     float
    op:     JournalOp
    actor:  str
    id:     str
    before: dict[str, Any] | None
    after:  dict[str, Any] | None
    meta:   dict[str, Any]
    scope:  str = ""
    # Where the entry sits, not what it says, so neither takes part in ==.
    # 0 = written before entries were numbered.
    seq:    int = field(default=0, compare=False)
    crc:    str = field(default="", compare=False)

    def to_line(self) -> str:
        rec: dict[str, Any] = {"seq": self.seq} if self.seq else {}
        rec |= {
            "ts": self.ts, "op": self.op, "actor": self.actor, "id": self.id,
            "before": self.before, "after": self.after, "meta": self.meta,
            "scope": self.scope,
        }
        line = json.dumps(rec, separators=(",", ":"))
        if self.seq:
            line = f'{line[:-1]},"crc":"{zlib.crc32(line.encode()):08x}"}}'
        return line + "\n"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "JournalEntry":
        return cls(
            ts=float(d["ts"]),
            op=str(d["op"]),
            actor=str(d.get("actor", "lib")),
            id=str(d.get("id", "")),
            before=d.get("before"),
            after=d.get("after"),
            meta=d.get("meta") or {},
            scope=str(d.get("scope") or ""),
            seq=int(d.get("seq") or 0),
            crc=str(d.get("crc") or ""),
        )

    def summary(self) -> str:
        """Short, human-readable one-line description."""
        if self.op == "remember" and self.after:
            txt = (self.after.get("text") or "")[:60]
            return f"remember {self.id[:8]} «{txt}»"
        if self.op == "forget" and self.before:
            txt = (self.before.get("text") or "")[:60]
            return f"forget {self.id[:8]} «{txt}»"
        if self.op == "edit" and self.after:
            txt = (self.after.get("text") or "")[:60]
            return f"edit {self.id[:8]} «{txt}»"
        if self.op == "supersede":
            new_id = self.meta.get("new_id", "")
            return f"supersede {self.id[:8]} → {new_id[:8]}"
        if self.op in ("link", "unlink"):
            dst = self.meta.get("dst_id", "")
            rel = self.meta.get("rel", "")
            return f"{self.op} {self.id[:8]} → {dst[:8]} ({rel})"
        return f"{self.op} {self.id[:8]}"


@dataclass
class JournalFileReport:
    """What :meth:`Journal.verify` found in one file."""

    name: str
    entries: int = 0
    unnumbered: int = 0   # written before numbering, or when the lock failed
    unreadable: int = 0   # torn or damaged lines
    bad_crc: list[int] = field(default_factory=list)      # seqs
    duplicates: list[int] = field(default_factory=list)   # seqs


@dataclass
class JournalReport:
    head: int = 0
    oldest: int = 0
    files: list[JournalFileReport] = field(default_factory=list)
    gaps: list[tuple[int, int]] = field(default_factory=list)  # first, last missing

    @property
    def ok(self) -> bool:
        return not self.gaps and not any(
            f.unreadable or f.bad_crc or f.duplicates for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "head": self.head, "oldest": self.oldest,
                "gaps": [list(g) for g in self.gaps],
                "files": [dict(f.__dict__) for f in self.files]}


def _seq_of(line: bytes) -> int:
    match = _SEQ.match(line)
    return int(match[1]) if match else 0


def _crc_ok(line: bytes) -> bool:
    """Whether a numbered line still is what was written."""
    body, mark, crc = line.rpartition(_CRC_MARK)
    return bool(mark) and crc == b'%08x"}' % zlib.crc32(body + b"}")


def journal_scope(store_path: str | Path, collection: str) -> str:
    """What marks an entry as written by this collection of this store."""
    ident = f"{Path(store_path).resolve()}\0{collection}"
    return hashlib.sha256(ident.encode("utf-8")).hexdigest()


def rescope(line: bytes, scopes: Mapping[str, str]) -> bytes:
    """One journal line with its scope replaced, for a store that moved.

    The checksum follows, unless it was wrong already: moving a damaged line
    does not repair it.
    """
    match = _SCOPE.search(line)
    if match is None or match[1].decode() not in scopes:
        return line
    good = _crc_ok(line)
    line = line[:match.start(1)] + scopes[match[1].decode()].encode() + line[match.end(1):]
    if good:
        body = line.rpartition(_CRC_MARK)[0]
        line = body + _CRC_MARK + b'%08x"}' % zlib.crc32(body + b"}")
    return line


def _parse(line: bytes) -> JournalEntry | None:
    try:
        # errors="replace": one damaged byte must not make the rest unreadable.
        return JournalEntry.from_dict(json.loads(line.decode("utf-8", "replace")))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


class Journal:
    """Append-only JSONL journal with size-based gzip rotation.

    Every entry gets the next number of one sequence, shared by all stores and
    processes writing this file; a lock beside it (``journal.lock``) keeps two
    of them from taking the same one. Reads tolerate a torn last line (a crash
    mid-write) by skipping what does not parse.
    """

    _ROTATE_CHECK_EVERY = 256   # how often to size-check on append

    def __init__(
        self,
        path: str | Path,
        *,
        rotate_mb: int = 64,
        keep_days: int = 90,
        scope: str = "",
    ) -> None:
        self.path = Path(path)
        self.rotate_mb = rotate_mb
        self.keep_days = keep_days
        # Unscoped readers are the explicit recovery path for legacy logs.
        # A bound reader must never guess which collection an old entry owns.
        self.scope = scope
        self._writes_since_check = 0
        self._lock_path = self.path.with_suffix(".lock")
        self._seq_path = self.path.with_suffix(".seq")
        # (inode, size, last seq) of the active file as this object last saw
        # it. While they match, nobody else has appended.
        self._cached: tuple[int, int, int] | None = None
        # Told of every append of this object (freshness.py).
        self.watch: Any = None
        # The first seq of a file never changes once it has one.
        self._first_seqs: dict[tuple[str, bytes], int] = {}

    def append(self, entry: JournalEntry) -> None:
        """Append one entry. Failures are logged, not raised."""
        self.append_many([entry])

    def append_many(self, entries: Sequence[JournalEntry]) -> None:
        """Append several entries under one lock and in one write, numbered in
        the order given. Failures are logged, not raised."""
        if not entries:
            return
        scope = {"scope": self.scope} if self.scope else {}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with ExitStack() as held:
                try:
                    held.enter_context(exclusive_lock(self._lock_path))
                    first = self._last_seq() + 1
                except OSError as e:
                    # The change it describes has already happened: an entry
                    # without a number is better than none.
                    log.warning("journal entry not numbered: %s", e)
                    first = 0
                self._write([replace(e, seq=first and first + i, **scope)
                             for i, e in enumerate(entries)])
        except OSError as e:
            log.warning("journal append failed: %s", e)
            return

        self._writes_since_check += len(entries)
        if self._writes_since_check >= self._ROTATE_CHECK_EVERY:
            self._writes_since_check = 0
            try:
                self._maybe_rotate()
            except OSError as e:
                log.warning("journal rotate failed: %s", e)

    def _write(self, entries: Sequence[JournalEntry]) -> None:
        data = "".join(e.to_line() for e in entries).encode("utf-8")
        with open(self.path, "a+b") as f:
            size = f.seek(0, os.SEEK_END)
            if size:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    # A crash tore the last line; do not write onto it.
                    data = b"\n" + data
            f.write(data)
            f.flush()
            stat = os.fstat(f.fileno())
        if self.watch is not None:
            self.watch.appended((stat.st_ino, size), (stat.st_ino, stat.st_size))
        last = entries[-1].seq
        self._cached = (stat.st_ino, stat.st_size, last) if last else None

    def _lines_backward(self, f: BinaryIO) -> Iterator[tuple[int, bytes]]:
        """``(offset, line)`` of an open journal file, last line first."""
        pos = f.seek(0, os.SEEK_END)
        carry = b""
        while pos > 0:
            step = min(self._TAIL_BLOCK, pos)
            pos -= step
            f.seek(pos)
            block = f.read(step) + carry
            end = len(block)
            while (cut := block.rfind(b"\n", 0, end)) >= 0:
                if line := block[cut + 1:end].strip():
                    yield pos + cut + 1, line
                end = cut
            # What is left began in the block before this one, or starts the file.
            carry = block[:end]
        if line := carry.strip():
            yield 0, line

    def _last_seq(self) -> int:
        """The highest number given out so far."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            stat = None
        known = self._cached
        if stat is not None and stat.st_size:
            if known is not None and known[:2] == (stat.st_ino, stat.st_size):
                return known[2]
            with open(self.path, "rb") as f:
                for _, line in self._lines_backward(f):
                    if seq := _seq_of(line):
                        self._cached = (stat.st_ino, stat.st_size, seq)
                        return seq
        # Nothing numbered here: rotated away, or from before numbering.
        record = read_json(self._seq_path) if self._seq_path.exists() else None
        if record is not None and isinstance(record.get("next"), int):
            return record["next"] - 1
        archives = self._archives()
        if not archives:
            return 0
        return max(map(_seq_of, self._lines(archives[-1])), default=0)

    def _maybe_rotate(self) -> None:
        if self.rotate_mb > 0 and self.path.exists():
            if self._oversize():
                self._rotate(only_if_oversize=True)
        if self.keep_days > 0:
            self._prune_archives()

    def _oversize(self) -> bool:
        return self.path.stat().st_size >= self.rotate_mb * 1024 * 1024

    def _rotate(self, *, only_if_oversize: bool = False) -> None:
        with exclusive_lock(self._lock_path):
            # Another process may have rotated while this one waited.
            if only_if_oversize and not (self.path.exists() and self._oversize()):
                return
            stamp = time.strftime("%Y%m%dT%H%M%S")
            base, n = f"{self.path.stem}-{stamp}", 0
            while any(self.path.with_name(base + end).exists() for end in (".log", ".log.gz")):
                n += 1
                base = f"{self.path.stem}-{stamp}_{n:03d}"
            rotated = self.path.with_name(f"{base}.log")
            archive = self.path.with_name(f"{base}.log.gz")
            write_json(self._seq_path, {"next": self._last_seq() + 1})
            os.rename(self.path, rotated)
            self._cached = None
        # Rename first (atomic), then compress the renamed file, with the lock
        # released: appends meanwhile go to a new active file, and none is
        # lost. A crash mid-compression leaves the plain rotated file behind;
        # read() still includes it. Compression goes through a temp name so a
        # crash can never leave a *truncated* file under the archive name —
        # read() would keep skipping it, but every scan would pay to discover
        # the truncation again.
        tmp = archive.with_name(archive.name + ".tmp")
        with open(rotated, "rb") as src, gzip.open(tmp, "wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
        os.replace(tmp, archive)
        rotated.unlink()

    def start_after(self, seq: int) -> None:
        """Number whatever comes next above *seq*.

        A journal that came out of a backup would otherwise hand out numbers
        its readers have already seen for other changes.
        """
        if self._last_seq() >= seq:
            return
        if self.path.exists() and self.path.stat().st_size:
            self._rotate()
        with exclusive_lock(self._lock_path):
            write_json(self._seq_path, {"next": seq + 1})

    def _prune_archives(self) -> None:
        cutoff = time.time() - self.keep_days * 86_400
        # `-*.log` covers plain rotated files orphaned by a crash
        # mid-compression, `-*.log.gz.tmp` half-written compressions.
        for pattern in (f"{self.path.stem}-*.log.gz",
                        f"{self.path.stem}-*.log",
                        f"{self.path.stem}-*.log.gz.tmp"):
            for p in self.path.parent.glob(pattern):
                try:
                    if p.stat().st_mtime < cutoff:
                        p.unlink()
                except OSError:
                    continue

    def _archives(self) -> list[Path]:
        """The rotated files, oldest first."""
        # Plain `-*.log` files are rotations orphaned by a crash before
        # compression finished — their entries are still valid history. When
        # both `x.log` and `x.log.gz` exist (older code could crash between
        # compressing and unlinking), the plain file wins: it is complete by
        # construction, while the archive may be truncated and would
        # double-count whatever did decompress.
        plain = list(self.path.parent.glob(f"{self.path.stem}-*.log"))
        plain_names = {p.name for p in plain}
        packed = [p for p in self.path.parent.glob(f"{self.path.stem}-*.log.gz")
                  if p.name[: -len(".gz")] not in plain_names]
        return sorted(packed + plain, key=lambda p: p.name.removesuffix(".gz")
                      .removesuffix(".log"))

    def _files(self) -> list[Path]:
        return [*self._archives(), *([self.path] if self.path.exists() else [])]

    @staticmethod
    def _lines(path: Path, offset: int = 0) -> Iterator[bytes]:
        """The non-empty lines of one journal file."""
        try:
            f = gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")
        except OSError:
            return
        with f:
            try:
                f.seek(offset)
                for line in f:
                    if line := line.strip():
                        yield line
            except DAMAGED:
                # A truncated archive (crash mid-compression) raises at the
                # gzip layer, not per line — it must not make the rest of
                # history unreadable.
                return

    def _first_seq(self, path: Path) -> int:
        """The first number in one file, 0 when it has none."""
        try:
            # The beginning tells one active file from the next, which may well
            # get the same inode.
            with open(path, "rb") as f:
                key = (path.name, f.read(128))
        except OSError:
            return 0
        if key not in self._first_seqs:
            first = next(filter(None, map(_seq_of, self._lines(path))), 0)
            if not first and path == self.path:
                return 0  # it may still get one
            self._first_seqs[key] = first
        return self._first_seqs[key]

    def head(self) -> int:
        """The highest number given out, by any store writing this journal."""
        return self._last_seq()

    def oldest(self) -> int:
        """The lowest number still on disk, 0 when nothing is numbered."""
        return next(filter(None, map(self._first_seq, self._files())), 0)

    def has_unnumbered_start(self) -> bool:
        """Whether history on disk begins before entries were numbered."""
        for path in self._files():
            for line in self._lines(path):
                return not _seq_of(line)
        return False

    def read_from(self, seq: int, *, limit: int | None = None,
                  include_archives: bool = True) -> Iterator[JournalEntry]:
        """The numbered entries after *seq*, oldest first.

        The active file is searched from its end, so catching up costs what is
        new and not what is stored; archives are opened only when *seq* is
        older than the active file.
        """
        files: list[tuple[Path, int]] = []
        if include_archives:
            archives = [(p, self._first_seq(p)) for p in self._archives()]
            starts = [first for _, first in archives[1:]] + [self._first_seq(self.path)]
            # An archive ends where the next numbered file starts.
            for i, (path, first) in enumerate(archives):
                following = next(filter(None, starts[i:]), 0)
                if first and (not following or seq + 1 < following):
                    files.append((path, 0))
        if self.path.exists():
            files.append((self.path, self._offset_after(seq)))
        found, last = 0, seq
        for path, offset in files:
            for line in self._lines(path, offset):
                if _seq_of(line) <= last:
                    continue
                entry = _parse(line)
                if entry is None:
                    continue
                last = entry.seq
                if self.scope and entry.scope != self.scope:
                    continue
                if limit is not None and found >= limit:
                    return
                found += 1
                yield entry

    def unnumbered_after(self, seq: int) -> Iterator[JournalEntry]:
        """Entries without a number that were written after number *seq*."""
        files: list[tuple[Path, int]] = []
        if seq + 1 < (self._first_seq(self.path) or seq + 1):
            files += [(p, 0) for p in self._archives()]
        files.append((self.path, self._offset_after(seq)))
        for path, offset in files:
            for line in self._lines(path, offset):
                if not _seq_of(line):
                    entry = _parse(line)
                    if entry is not None and (not self.scope or entry.scope == self.scope):
                        yield entry

    def _offset_after(self, seq: int) -> int:
        """Where in the active file the entries after *seq* begin."""
        offset = 0
        try:
            with open(self.path, "rb") as f:
                if seq > 0:
                    offset = f.seek(0, os.SEEK_END)
                    for at, line in self._lines_backward(f):
                        if 0 < _seq_of(line) <= seq:
                            return offset
                        offset = at
        except OSError:
            pass
        return offset

    def verify(self) -> JournalReport:
        """Check every line on disk: numbering, checksums, torn lines."""
        report = JournalReport()
        last = 0
        for path in self._files():
            found = JournalFileReport(path.name)
            report.files.append(found)
            for line in self._lines(path):
                entry, seq = _parse(line), _seq_of(line)
                if entry is None:
                    found.unreadable += 1
                    # A damaged line that still shows its number is not a gap.
                    last = max(last, seq)
                    continue
                found.entries += 1
                if not seq:
                    found.unnumbered += 1
                    continue
                if not _crc_ok(line):
                    found.bad_crc.append(seq)
                if seq <= last:
                    found.duplicates.append(seq)
                elif last and seq > last + 1 and entry.op != "restore_backup":
                    report.gaps.append((last + 1, seq - 1))
                report.oldest = report.oldest or seq
                last = max(last, seq)
        report.head = last
        return report

    def read(
        self,
        *,
        since:     float | None = None,
        until:     float | None = None,
        op:        str | None = None,
        actor:     str | None = None,
        memory_id: str | None = None,
        limit:     int | None = None,
        include_archives: bool = False,
    ) -> Iterator[JournalEntry]:
        """Stream entries matching the filters, oldest first.

        Truncated / corrupted lines are silently skipped — the journal's
        purpose is best-effort forensics, not strict consistency.
        """
        n_yielded = 0
        for path in self._files() if include_archives else [self.path]:
            for line in self._lines(path):
                entry = _parse(line)
                if entry is None or self.scope and entry.scope != self.scope:
                    continue
                if since is not None and entry.ts < since:
                    continue
                if until is not None and entry.ts > until:
                    continue
                if op is not None and entry.op != op:
                    continue
                if actor is not None and entry.actor != actor:
                    continue
                if memory_id is not None and entry.id != memory_id:
                    continue
                yield entry
                n_yielded += 1
                if limit is not None and n_yielded >= limit:
                    return

    _TAIL_BLOCK = 64 * 1024

    def tail(
        self,
        n: int,
        *,
        since:     float | None = None,
        op:        str | None = None,
        actor:     str | None = None,
        memory_id: str | None = None,
    ) -> list[JournalEntry]:
        """The newest *n* entries of the current file matching the filters,
        oldest first — what ``list(read(...))[-n:]`` returns, without parsing
        the whole file: it reads backwards from the end in blocks and stops
        as soon as it has *n*. (A journal rotates at ``rotate_mb``, 64 MB by
        default, so the full read could be tens of MB per call.)"""
        if n <= 0 or not self.path.exists():
            return []
        found: list[JournalEntry] = []
        try:
            f = open(self.path, "rb")
        except OSError:
            return []
        with f:
            for _, line in self._lines_backward(f):
                entry = _parse(line)
                if (entry is None
                        or (self.scope and entry.scope != self.scope)
                        or (since is not None and entry.ts < since)
                        or (op is not None and entry.op != op)
                        or (actor is not None and entry.actor != actor)
                        or (memory_id is not None and entry.id != memory_id)):
                    continue
                found.append(entry)
                if len(found) >= n:
                    break
        return found[::-1]

    def find_by_seq(self, seq: int) -> JournalEntry | None:
        """The entry with exactly this number, if it belongs to this scope."""
        if seq <= 0:
            return None
        entry = next(self.read_from(seq - 1, limit=1), None)
        return entry if entry is not None and entry.seq == seq else None

    def find_by_ts(self, ts: float, *, tol: float = 1e-3) -> JournalEntry | None:
        """Locate the entry whose timestamp is closest to *ts* (within *tol* s).

        Batch operations (``remember_many``, supersede, merge) write several
        entries microseconds apart, so "first entry inside the window" would
        pick a sibling and an undo-by-ts would reverse the wrong operation.
        An exact match wins; otherwise the nearest entry does, the earliest on
        a tie.
        """
        best: JournalEntry | None = None
        best_d = float("inf")
        for entry in self.read(since=ts - tol, until=ts + tol, include_archives=True):
            d = abs(entry.ts - ts)
            if d <= tol and d < best_d:
                best, best_d = entry, d
                if d == 0:
                    break
        return best
