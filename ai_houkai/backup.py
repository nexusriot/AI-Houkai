"""Finding, checking and restoring backups made by :meth:`MemoryStore.backup`.

A restore builds the new store in a directory of its own, tries it, and only
then moves it into place; a store that was there is moved aside, never deleted.
It works on a path rather than on an open store, and needs the servers of that
store to be stopped, which is why only the library and the CLI offer it.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tarfile
import time
import zlib
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable, Iterable, Sequence

from chromadb.api.shared_system_client import SharedSystemClient

from ai_houkai import spool
from ai_houkai.memory_system.backup import (
    BACKUP_FORMAT, BACKUP_SUFFIX, BACKUP_VERSION, DEFAULT_DIR, MANIFEST, BackupBusyError, BackupError,
    BackupSummary, digest, store_id,
)
from ai_houkai.memory_system.identity import load_record, save_record
from ai_houkai.memory_system.journal import Journal, JournalEntry, journal_scope, rescope
from ai_houkai.memory_system.store import MemoryStore
from ai_houkai.sidecar import (
    inventory, read_json, sidecar_spec, store_key, store_parent, write_json, write_lock,
)

__all__ = ["BackupBusyError", "BackupError", "BackupInfo", "BackupSummary", "RestoreSummary",
           "list_backups", "prune_backups", "restore", "verify"]

log = logging.getLogger(__name__)

# Manifests are read whole; this is far more than any real one.
_MAX_MANIFEST = 64 * 1024 * 1024
_CHROMA_FILE = "chroma.sqlite3"


@dataclass
class BackupInfo:
    """One backup as found on disk."""

    path: Path
    created_at: float
    bytes: int
    # "ok", "incomplete" (cut off, or its manifest is unreadable) or "legacy"
    # (a copy of Chroma's directory, as made before 0.45).
    state: str = "ok"
    id: str = ""
    label: str = ""
    auto: bool = False
    store_name: str = ""
    store_id: str = ""
    collections: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "path": str(self.path), "collections": [
            {"name": c["name"], "count": c["count"]} for c in self.collections]}


@dataclass
class RestoreSummary:
    path: Path
    collections: dict[str, int]          # name → memories restored
    created_at: float                    # when the backup was made
    dry_run: bool = False
    replaced: Path | None = None         # where the previous store went
    vectors_regenerated: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "path": str(self.path),
                "replaced": str(self.replaced) if self.replaced else None}


class _WrongEmbedder(BackupError):
    pass


class _Archive:
    """A backup opened for reading, directory or tar."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._tar: tarfile.TarFile | None = None
        self._members: dict[str, tarfile.TarInfo] = {}
        if self.path.is_dir():
            if (self.path / _CHROMA_FILE).exists():
                raise BackupError(
                    f"{self.path} is a copy of a Chroma directory, made by an older version. "
                    f"There is nothing to check it by; to use it, stop every ai-houkai "
                    f"process and copy it to where the store should be")
        elif self.path.is_file():
            try:
                self._tar = tarfile.open(self.path, "r:")
                self._members = {str(PurePosixPath(m.name)): m
                                 for m in self._tar.getmembers() if m.isfile()}
            except tarfile.TarError as exc:
                self.close()
                raise BackupError(f"{self.path} is not a backup ({exc})") from exc
        else:
            raise BackupError(f"no backup at {self.path}")

    def __enter__(self) -> "_Archive":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()

    def open(self, name: str) -> BinaryIO:
        if self._tar is None:
            path = self.path / name
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(name)
            return open(path, "rb")
        member = self._members.get(name)
        stream = self._tar.extractfile(member) if member is not None else None
        if stream is None:
            raise FileNotFoundError(name)
        return stream  # type: ignore[return-value]

    def size(self) -> int:
        if self._tar is not None:
            return self.path.stat().st_size
        return sum(p.stat().st_size for p in self.path.rglob("*") if p.is_file())

    def manifest(self) -> dict[str, Any]:
        try:
            with self.open(MANIFEST) as f:
                raw = json.loads(f.read(_MAX_MANIFEST))
        except FileNotFoundError:
            raise BackupError(f"{self.path} has no {MANIFEST}: the backup was cut off, "
                              f"or this is something else") from None
        except (OSError, ValueError) as exc:
            raise BackupError(f"{self.path}: cannot read its manifest ({exc})") from exc
        if not isinstance(raw, dict) or raw.get("format") != BACKUP_FORMAT:
            raise BackupError(f"{self.path} is not an ai-houkai backup")
        if not isinstance(raw.get("version"), int) or raw["version"] > BACKUP_VERSION:
            raise BackupError(f"{self.path} was made by a newer ai-houkai "
                              f"(format {raw.get('version')}, this one reads {BACKUP_VERSION})")
        if raw.get("complete") is not True:
            raise BackupError(f"{self.path} is incomplete")
        problem = _manifest_problem(raw)
        if problem:
            raise BackupError(f"{self.path}: bad manifest ({problem})")
        return raw

    def check(self, entry: dict[str, Any]) -> str | None:
        """What is wrong with one file, or ``None``."""
        sha = hashlib.sha256()
        try:
            with self.open(entry["file"]) as f:
                while block := f.read(1024 * 1024):
                    sha.update(block)
        except FileNotFoundError:
            return f"{entry['file']} is missing"
        except (OSError, tarfile.TarError) as exc:
            return f"{entry['file']} cannot be read ({exc})"
        return None if sha.hexdigest() == entry["sha256"] else f"{entry['file']} is damaged"

    def extract(self, entry: dict[str, Any], target: Path) -> None:
        """Copy one file out, checking it again: it may have changed since."""
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.open(entry["file"]) as source, open(target, "xb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
        os.chmod(target, 0o600)
        if digest(target)[0] != entry["sha256"]:
            raise BackupError(f"{entry['file']} is damaged")


def _manifest_problem(raw: dict[str, Any]) -> str | None:
    """Why a manifest must not be acted on. It decides which files get written
    beside a store, so it may name only what a backup would have named."""
    collections, sidecars = raw.get("collections"), raw.get("sidecars")
    if not isinstance(collections, list) or not isinstance(sidecars, list):
        return "no list of files"
    for entry in [*collections, *sidecars]:
        if not isinstance(entry, dict) or not all(
                isinstance(entry.get(k), str) for k in ("file", "sha256")):
            return "a file without a name or checksum"
        parts = entry["file"].split("/")
        if "\\" in entry["file"] or any(p in ("", ".", "..") for p in parts):
            return f"file {entry['file']!r}"
    for entry in collections:
        embedder = entry.get("embedder")
        if not isinstance(entry.get("name"), str) or not entry["name"] \
                or not isinstance(entry.get("rows_exported"), int) \
                or not isinstance(entry.get("count"), int) \
                or not isinstance(embedder, dict) or not isinstance(embedder.get("name"), str) \
                or not isinstance(embedder.get("dim"), int) \
                or not all(isinstance(entry.get(k), str) for k in ("journal_scope", "store_key")):
            return "a collection that is not fully described"
        if entry["file"] != f"collections/{entry['name']}.ahkai":
            return f"file {entry['file']!r}"
    for entry in sidecars:
        folder, _, name = entry["file"].partition("/")
        known = sidecar_spec(name) if folder == "sidecars" else None
        if known is None or not known[0].backup:
            return f"file {entry['file']!r}"
    return None


def verify(archive: str | Path) -> BackupInfo:
    """Check that a backup is whole: its manifest, and every file's checksum.

    Raises :class:`BackupError` naming what is wrong.
    """
    with _Archive(archive) as opened:
        manifest = opened.manifest()
        _check_files(opened, manifest)
        return _info(opened, manifest)


def _check_files(opened: _Archive, manifest: dict[str, Any]) -> None:
    problems = [p for e in [*manifest["collections"], *manifest["sidecars"]]
                if (p := opened.check(e))]
    if problems:
        raise BackupError(f"{opened.path}: {'; '.join(problems)}")


def _info(opened: _Archive, manifest: dict[str, Any]) -> BackupInfo:
    return BackupInfo(
        path=opened.path, created_at=float(manifest.get("created_at") or 0.0),
        bytes=opened.size(), id=str(manifest.get("id") or ""),
        label=str(manifest.get("label") or ""), auto=manifest.get("auto") is True,
        store_name=str(manifest.get("store_name") or ""),
        store_id=str(manifest.get("store_id") or ""), collections=manifest["collections"])


def list_backups(directory: str | Path = DEFAULT_DIR) -> list[BackupInfo]:
    """The backups in *directory*, newest first, without checking their files."""
    found = []
    base = Path(directory).expanduser()
    if not base.is_dir():
        return []
    for path in base.iterdir():
        if path.name.startswith("."):
            continue  # being written, or cut off while it was
        legacy = path.is_dir() and (path / _CHROMA_FILE).exists()
        if not legacy and not path.name.endswith((BACKUP_SUFFIX, BACKUP_SUFFIX + ".tar")):
            continue
        try:
            with _Archive(path) as opened:
                found.append(_info(opened, opened.manifest()))
        except (BackupError, OSError):
            size = path.stat().st_size if path.is_file() else sum(
                p.stat().st_size for p in path.rglob("*") if p.is_file())
            found.append(BackupInfo(path=path, created_at=path.stat().st_mtime, bytes=size,
                                    state="legacy" if legacy else "incomplete"))
    return sorted(found, key=lambda b: (b.created_at, b.path.name), reverse=True)


def prune_backups(directory: str | Path, store_path: str | Path, keep: int, *,
                  auto_only: bool = False) -> list[Path]:
    """Delete all but the newest *keep* backups of one store.

    Backups of other stores, incomplete ones and copies made by older versions
    are left alone; with *auto_only* so are those somebody asked for.
    """
    if keep < 1:
        raise ValueError("keep must be >= 1")
    mine = [b for b in list_backups(directory)
            if b.state == "ok" and b.store_id == store_id(store_path)
            and (b.auto or not auto_only)]
    removed = []
    for old in mine[keep:]:
        if old.path.is_dir():
            # Without its manifest first: half of it must not look like a backup.
            (old.path / MANIFEST).unlink()
            shutil.rmtree(old.path)
        else:
            old.path.unlink()
        removed.append(old.path)
    return removed


def restore(
    archive: str | Path,
    to: str | Path,
    *,
    collections: Iterable[str] | None = None,
    force: bool = False,
    regenerate_vectors: bool = False,
    dry_run: bool = False,
    embedding_function: Callable[[list[str]], list[list[float]]] | None = None,
    embedder_name: str | None = None,
    allow_embedder_mismatch: bool = False,
    lock_timeout: float = 5.0,
    actor: str = "lib",
) -> RestoreSummary:
    """Make the store at *to* what it was when *archive* was written.

    The whole store is replaced, by all collections of the backup or by those
    named in *collections*. With *force* an existing store is moved to
    ``<to>.pre-restore-<time>/``, with the files that belong to it.

    Vectors are restored as they are, without calling the embedder, which must
    be the one that made them; *allow_embedder_mismatch* restores them anyway
    and *regenerate_vectors* embeds the text again. ``dry_run`` checks and
    reports, and writes nothing.

    Raises :class:`BackupError`, with the target as it was.
    """
    target = Path(os.path.realpath(os.path.expanduser(str(to))))
    with _Archive(archive) as opened:
        manifest = opened.manifest()
        _check_files(opened, manifest)
        chosen = _choose(manifest, collections)
        if _open_here(target) and not dry_run:
            raise BackupBusyError(f"this process has {target} open; close it first "
                                  f"(store.client.close())")
        existing = _existing(target, chosen)
        _check_target(target, existing, force=force)
        summary = RestoreSummary(
            path=target, collections={c["name"]: c["rows_exported"] for c in chosen},
            created_at=float(manifest.get("created_at") or 0.0), dry_run=dry_run,
            vectors_regenerated=regenerate_vectors)
        if manifest.get("quiesced") is False:
            summary.warnings.append("the backup was made while the store was being written")
        if not regenerate_vectors and (bare := [
                c["name"] for c in chosen if not c.get("vectors", True) and c["rows_exported"]]):
            raise BackupError(f"the backup has no vectors for {', '.join(bare)}; "
                              f"restore with regenerate_vectors (--regenerate-vectors)")
        if dry_run:
            return summary

        def connect(path: Path, name: str, **options: Any) -> MemoryStore:
            return MemoryStore(str(path), name, embedding_function=embedding_function,
                               embedder_name=embedder_name, actor=actor,
                               unclean_exit="report", max_memories=0, **options)

        # On the same filesystem as the target, so that moving it is a rename.
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f"{target.name}.restoring-{os.getpid()}-{int(time.time())}")
        staging.mkdir(mode=0o700)
        built = staging / target.name
        ids = {}
        try:
            for entry in chosen:
                ids[entry["name"]] = _build(
                    opened, entry, staging, connect, summary,
                    regenerate=regenerate_vectors, any_embedder=allow_embedder_mismatch)
        except _WrongEmbedder:
            shutil.rmtree(staging)  # nothing in it to look at
            raise
        except Exception:
            log.warning("the restore failed; what it had built is in %s", staging)
            raise
        for entry in manifest["sidecars"]:
            _place_sidecar(opened, entry, chosen, ids, target, staging,
                           embedder=not regenerate_vectors)
        if regenerate_vectors:
            for entry in chosen:
                if record := load_record(built, entry["name"]):
                    _rekey(staging, target, entry["name"], record)
        # What the copy under construction kept beside itself.
        for left in inventory(built, summary.collections):
            if left.collection:
                left.path.unlink(missing_ok=True)
    head = Journal(target.parent / "journal.log").head() if existing else 0
    summary.replaced = _swap(staging, target, existing, lock_timeout)
    # Numbers a reader of the old journal has seen must not come again.
    Journal(target.parent / "journal.log").start_after(head)
    for name, count in summary.collections.items():
        store = connect(target, name)
        try:
            store.links_reindex()
            store.journal.append(JournalEntry(
                ts=time.time(), op="restore_backup", actor=actor, id="", before=None, after=None,
                meta={"backup": str(manifest.get("id") or ""), "count": count}))
        finally:
            store.client.close()
    return summary


def _choose(manifest: dict[str, Any], names: Iterable[str] | None) -> list[dict[str, Any]]:
    entries = {c["name"]: c for c in manifest["collections"]}
    wanted = list(entries) if names is None else list(dict.fromkeys(names))
    if missing := [n for n in wanted if n not in entries]:
        raise BackupError(f"the backup has no collection {', '.join(missing)} "
                          f"(it has {', '.join(entries) or 'none'})")
    return [entries[n] for n in wanted]


def _open_here(target: Path) -> bool:
    """Whether this process has the store open. Chroma would go on using the
    files that were moved away."""
    systems = getattr(SharedSystemClient, "_identifier_to_system", {})
    return any(os.path.realpath(str(path)) == str(target) for path in list(systems))


def _existing(target: Path, chosen: Sequence[dict[str, Any]]) -> list[str] | None:
    """The collections of a store in the way, ``None`` when there is nothing."""
    names = {c["name"] for c in chosen}
    if target.is_dir() and any(target.iterdir()):
        if not (target / _CHROMA_FILE).exists():
            raise BackupError(f"{target} exists and is not a store")
        # Not through Chroma, which writes to a store by opening it.
        try:
            with closing(sqlite3.connect(f"{(target / _CHROMA_FILE).as_uri()}?mode=ro",
                                         uri=True)) as db:
                names.update(name for name, in db.execute("SELECT name FROM collections"))
        except sqlite3.Error as exc:  # it may be damaged: that is why we are here
            log.warning("cannot list the collections of %s: %s", target, exc)
        return sorted(names)
    if target.exists() and not target.is_dir():
        raise BackupError(f"{target} is a file")
    beside = [f for f in inventory(target, names) if f.spec.backup]
    return sorted(names) if beside else None


def _check_target(target: Path, existing: list[str] | None, *, force: bool) -> None:
    neighbours = [p for p in target.parent.glob("*") if p != target
                  and (p / _CHROMA_FILE).exists()] if target.parent.is_dir() else []
    if neighbours:
        raise BackupError(
            f"another store, {neighbours[0].name}, is in the same directory and shares its "
            f"journal and trash; restore to a directory of its own, for example "
            f"{target.parent / 'restored' / target.name}")
    if existing is None:
        return
    if not force:
        raise BackupError(f"there is a store at {target}; --force moves it aside")
    for name in existing:
        if spool.server_present(target, name):
            raise BackupBusyError(f"a server has collection {name!r} of {target} open; "
                                  f"stop it first")


def _archive_model(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = json.loads(f.readline(_MAX_MANIFEST))
    return str((header.get("source") or {}).get("embedding_model") or "")


def _build(opened: _Archive, entry: dict[str, Any], staging: Path,
           connect: Callable[..., MemoryStore], summary: RestoreSummary, *,
           regenerate: bool, any_embedder: bool) -> str:
    """Import one collection into the store being built, and try it.
    Returns the id Chroma gave it."""
    name = entry["name"]
    source = staging / f"{name}.ahkai"
    opened.extract(entry, source)
    store = connect(staging / summary.path.name, name, journal_enabled=False)
    try:
        if not regenerate and entry["rows_exported"]:
            _check_embedder(store, entry, any_embedder or store._allow_embedder_mismatch)
            # Checked, so the vectors go in under the name they came with.
            store._embedder_label = _archive_model(source)
            store._probed_dim = entry["embedder"]["dim"]
        result = store.import_(source, regenerate_vectors=regenerate)
        if result.errors:
            summary.warnings.append(
                f"collection {name!r}: {len(result.errors)} memories could not be restored, "
                f"starting with {result.errors[0][0]}: {result.errors[0][1]}")
        count = store.collection.count()
        if count != entry["rows_exported"] - len(result.errors):
            raise BackupError(f"collection {name!r}: {count} memories were restored "
                              f"out of {entry['rows_exported']}")
        _try_out(store, name)
        summary.collections[name] = count
        return str(store.collection.id)
    finally:
        store.client.close()
        source.unlink()


def _check_embedder(store: MemoryStore, entry: dict[str, Any], any_embedder: bool) -> None:
    if any_embedder:
        return
    wrote = entry["embedder"]
    mine = store._embedding_identity()
    comparable = store._identity_named and wrote.get("named", True)
    if comparable and mine == wrote["name"]:
        return
    # Names that say nothing are compared by what the embedder produces.
    dim = 0 if comparable else store._embedder_dim()
    if comparable or dim and wrote["dim"] and dim != wrote["dim"]:
        raise _WrongEmbedder(
            f"collection {entry['name']!r} was embedded by {wrote['name']!r} (dimension "
            f"{wrote['dim']}) and this installation uses {mine!r}"
            f"{f' (dimension {dim})' if dim else ''}; configure that embedder, restore with "
            f"--regenerate-vectors, or keep the vectors with AI_HOUKAI_ALLOW_EMBEDDER_MISMATCH=1")


def _try_out(store: MemoryStore, name: str) -> None:
    """A search has to work, and find a memory by its own vector."""
    row = store.collection.get(limit=1, include=["embeddings"])
    if not row["ids"]:
        return
    if not store.vector_index_ok():
        raise BackupError(f"collection {name!r}: the restored vector index does not work")
    got = store.collection.query(query_embeddings=[list(map(float, row["embeddings"][0]))],
                                 n_results=1, include=["distances"])
    # Another memory with the very same text is as good an answer.
    if got["ids"][0][:1] != row["ids"] and (got["distances"] or [[1.0]])[0][0] > 1e-4:
        raise BackupError(f"collection {name!r}: a restored memory is not found by its vector")


def _place_sidecar(opened: _Archive, entry: dict[str, Any], chosen: Sequence[dict[str, Any]],
                   ids: dict[str, str], target: Path, staging: Path, *, embedder: bool) -> None:
    """Copy one file under the name, and with the content, it needs there."""
    name = entry["file"].partition("/")[2]
    spec, key = sidecar_spec(name) or (None, "")
    if spec is None or spec.name == "embedder" and not embedder:
        return
    collection = ""
    if key:
        owner = next((c for c in chosen if c["store_key"] == key), None)
        if owner is None:
            return  # of a collection that is not being restored
        collection = owner["name"]
        name = name.replace(key, store_key(target, collection))
    path = staging / name
    opened.extract(entry, path)
    if spec.rewrite == "scope" and name != "journal.seq":
        _rewrite_journal(path, {c["journal_scope"]: journal_scope(target, c["name"])
                                for c in chosen})
    elif spec.rewrite:
        content = read_json(path)
        if content is not None:
            content[spec.rewrite] = str(target) if spec.rewrite == "store" else ids[collection]
            write_json(path, content)


def _rekey(staging: Path, target: Path, name: str, record: Any) -> None:
    """Leave a record in *staging* as the store at *target* will look for it."""
    save_record(staging / target.name, name, record)
    path = staging / f"embedder.{store_key(staging / target.name, name)}.json"
    content = read_json(path)
    if content is not None:
        write_json(staging / f"embedder.{store_key(target, name)}.json",
                   {**content, "store": str(target)})


def _rewrite_journal(path: Path, scopes: dict[str, str]) -> None:
    """Make entries of the moved collections belong to them again, or undo
    would refuse every one."""
    tmp = path.with_name(path.name + ".tmp")
    packed = path.suffix == ".gz"
    with (gzip.open(path, "rb") if packed else open(path, "rb")) as source, \
            (gzip.open(tmp, "wb") if packed else open(tmp, "wb")) as out:
        try:
            for line in source:
                text = line.rstrip(b"\r\n")
                out.write(rescope(text, scopes) + line[len(text):])
        except (EOFError, gzip.BadGzipFile, zlib.error):
            pass  # damaged long before the backup; readers stop there too
    os.chmod(tmp, 0o600)
    # Archives are dropped by age, which is the age of what they hold.
    shutil.copystat(path, tmp)
    os.replace(tmp, path)


def _swap(staging: Path, target: Path, existing: list[str] | None,
          lock_timeout: float) -> Path | None:
    """Put what was built in place of what is there; all of it or nothing."""
    aside: Path | None = None
    moved: list[tuple[Path, Path]] = []
    with ExitStack() as held:
        for name in existing or ():
            lock = store_parent(target) / f"write.{store_key(target, name)}.lock"
            if not held.enter_context(write_lock(lock, shared=False, timeout=lock_timeout)):
                raise BackupBusyError(f"collection {name!r} of {target} is being written; "
                                      f"what was built is in {staging}")
        try:
            if existing is not None:
                stamp = time.strftime("%Y%m%dT%H%M%S")
                aside = target.with_name(f"{target.name}.pre-restore-{stamp}")
                aside.mkdir(mode=0o700)
                for old in inventory(target, existing):
                    if old.spec.name not in ("lock", "process", "unreadable", "rebuild"):
                        _move(old.path, aside / old.name, moved)
                if target.exists():
                    _move(target, aside / target.name, moved)
            elif target.exists():
                target.rmdir()  # empty
            files = [p for p in staging.rglob("*") if p.is_file()
                     and target.name != p.relative_to(staging).parts[0]
                     and (spec := sidecar_spec(p.relative_to(staging).as_posix()))
                     and spec[0].backup]
            for path in files:
                _move(path, target.parent / path.relative_to(staging), moved)
            _move(staging / target.name, target, moved)
        except BaseException:
            for source, there in reversed(moved):
                there.rename(source)
            raise
    shutil.rmtree(staging, ignore_errors=True)
    return aside


def _move(source: Path, target: Path, moved: list[tuple[Path, Path]]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)
    moved.append((source, target))
