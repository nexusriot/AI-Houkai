"""Whole-store backups: making, checking, listing and restoring them."""

from __future__ import annotations

import json
import shutil
import tarfile
import threading
import time
from pathlib import Path

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from typer.testing import CliRunner

from ai_houkai import backup as backups
from ai_houkai import spool
from ai_houkai.backup import BackupBusyError, BackupError, restore, verify
from ai_houkai.cli.main import app
from ai_houkai.maintenance.scheduler import MaintenanceScheduler
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.journal import Journal, JournalEntry, rescope
from ai_houkai.sidecar import SIDECARS, inventory, sidecar_spec, store_key, write_lock
from ai_houkai.testing import FakeEmbedder


def _open(path: Path, name: str = "main", **kw) -> MemoryStore:
    kw.setdefault("embedding_function", FakeEmbedder())
    return MemoryStore(str(path), name, **kw)


def _restore(archive, to, **kw):
    kw.setdefault("embedding_function", FakeEmbedder())
    return restore(archive, to, **kw)


@pytest.fixture()
def store(tmp_path):
    store = _open(tmp_path / "live" / "chroma")
    yield store
    store.client.close()


@pytest.fixture()
def full(store):
    """A store with something in every file kept beside it."""
    a, b, c, d = (store.remember(f"memory {w}", tags=[w]) for w in ("a", "b", "c", "d"))
    store.link(a.id, b.id, "refines")
    store.supersede(c.id, a.id)
    store.trash(d.id)
    store.fact_assert("Ada", "works_on", "Engine")
    store.ingest("# Notes\n\nSome text that is long enough to be kept as a chunk.",
                 source="text:notes")
    registry = store.entity_registry()
    registry.people["Ada"] = "Ada"
    registry.save(registry.path_for(store.path, store.collection_name))
    other = _open(Path(store.path), "second")
    other.remember("in another collection")
    other.client.close()
    return store


def _rows(store) -> dict:
    res = store.collection.get(include=["embeddings", "metadatas"])
    return {m.id: (m.to_dict(), list(v)) for m, v in zip(
        store.get_many(res["ids"]).values(), res["embeddings"])}


def _contents(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("tar", [False, True])
def test_a_round_trip_loses_nothing(full, tmp_path, tar):
    last = full.remember("the last one")
    made = full.backup(tmp_path / "backups", tar=tar, label="before the move")
    assert made.path.name.endswith(".ahkbak.tar" if tar else ".ahkbak")
    assert made.quiesced and not made.warnings
    info = verify(made.path)
    assert (info.label, info.state, info.store_name) == ("before the move", "ok", "chroma")
    result = _restore(made.path, tmp_path / "new" / "place")
    assert result.collections == {"main": full.count(), "second": 1}
    assert result.warnings == [] and result.replaced is None

    copy = _open(tmp_path / "new" / "place")
    before, after = _rows(full), _rows(copy)
    assert before.keys() == after.keys()
    for mid, (row, vector) in before.items():
        assert after[mid][0] == row
        assert after[mid][1] == pytest.approx(vector, abs=1e-6)
    assert [e.memory_id for e in copy.trash_list()] == [e.memory_id for e in full.trash_list()]
    assert [s.source for s in copy.list_sources()] == ["text:notes"]
    again = copy.ingest("# Notes\n\nSome text that is long enough to be kept as a chunk.",
                        source="text:notes")
    assert again.status == "unchanged"
    assert "Ada" in copy.entity_registry().people
    assert copy.fact_query("Ada") == full.fact_query("Ada")
    assert copy.embedder_status()["state"] == "match"
    assert copy.links_status()["indexed"]
    assert copy.links_reindex(check=True).differing == []
    assert copy.journal.verify().ok
    entry = next(e for e in copy.journal.read(op="remember") if e.id == last.id)
    assert copy.undo(entry) and copy.get(last.id) is None
    copy.client.close()


def test_the_backup_says_nothing_about_where_it_was_made(full, tmp_path):
    made = full.backup(tmp_path / "b")
    here = str(tmp_path).encode()
    for name, content in _contents(made.path).items():
        if name.endswith(".json"):
            assert here not in content, name


def test_every_file_beside_a_store_is_accounted_for(full, tmp_path):
    spool.write_snapshot(full.path, full.collection_name, "hello", projects={"a": "hi"})
    MaintenanceScheduler(full, state_path=str(
        Path(full.path).parent / f"maintenance.state.{store_key(full.path, 'main')}.json")).tick()
    full.journal._rotate()
    full.remember("after the rotation")
    parent = Path(full.path).parent
    names = [p.relative_to(parent).as_posix() for p in parent.rglob("*")
             if p.is_file() and Path(full.path) not in p.parents]
    assert len(names) > 12
    assert [n for n in names if sidecar_spec(n) is None] == []
    for name in names:
        assert [s.name for s in SIDECARS if s.match(name)] == [sidecar_spec(name)[0].name], name
    kinds = {f.spec.name for f in inventory(full.path, ["main"])}
    assert kinds >= {"journal", "trash", "embedder", "sources", "entities", "links", "wakeup",
                     "maintenance", "lock"}
    made = full.backup(tmp_path / "b")
    manifest = json.loads((made.path / "manifest.json").read_text())
    assert {s["spec"] for s in manifest["sidecars"]} == {
        "journal", "trash", "embedder", "sources", "entities", "maintenance"}


def test_writers_wait_for_it(store, tmp_path):
    """What is restored is what the journal says had happened by then."""
    stop = threading.Event()

    def write():
        i = 0
        while not stop.is_set():
            store.remember_many([f"row {i} {j}" for j in range(3)])
            i += 1
    writer = threading.Thread(target=write)
    writer.start()
    try:
        while store.count() < 9:
            pass
        made = store.backup(tmp_path / "b")
        while store.journal.head() < made.journal_head_seq + 5:
            pass
    finally:
        stop.set()
        writer.join()
    _restore(made.path, tmp_path / "copy" / "chroma")
    copy = _open(tmp_path / "copy" / "chroma")
    ids = set(copy.collection.get(include=[])["ids"])
    assert ids == {e.id for e in store.journal.read(op="remember")
                   if e.seq <= made.journal_head_seq}
    assert len(ids) % 3 == 0 and copy.count() < store.count()
    copy.client.close()


def test_a_busy_store(store, tmp_path):
    store.remember("one")
    holding, release = threading.Event(), threading.Event()

    def hold():
        with write_lock(store._write_lock_path):
            holding.set()
            release.wait(10)
    thread = threading.Thread(target=hold)
    thread.start()
    try:
        holding.wait(10)
        with pytest.raises(BackupBusyError):
            store.backup(tmp_path / "b", lock_timeout=0.05)
        assert list((tmp_path / "b").iterdir()) == []
        made = store.backup(tmp_path / "b", lock=False)
    finally:
        release.set()
        thread.join()
    assert made.quiesced is False
    result = _restore(made.path, tmp_path / "c" / "chroma")
    assert any("being written" in w for w in result.warnings)


def test_damage_is_found_before_anything_is_written(full, tmp_path):
    made = full.backup(tmp_path / "b")
    for file in _contents(made.path):
        bad = tmp_path / "bad.ahkbak"
        shutil.copytree(made.path, bad)
        raw = bytearray((bad / file).read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        (bad / file).write_bytes(raw)
        if file != "manifest.json":
            with pytest.raises(BackupError, match="damaged"):
                verify(bad)
        with pytest.raises(BackupError):
            _restore(bad, tmp_path / "x" / "chroma")
        shutil.rmtree(bad)
    assert not (tmp_path / "x").exists()


def test_incomplete_and_foreign_archives_are_refused(full, tmp_path):
    made = full.backup(tmp_path / "b")
    manifest = json.loads((made.path / "manifest.json").read_text())

    def with_manifest(**changes):
        (made.path / "manifest.json").write_text(json.dumps({**manifest, **changes}))
        return pytest.raises(BackupError)
    with with_manifest(complete=False):
        verify(made.path)
    with with_manifest(version=99):
        verify(made.path)
    with with_manifest(format="something"):
        verify(made.path)
    for name in ("../../evil", "sidecars/../../evil", "sidecars/.bashrc", "sidecars/x.lock",
                 "/etc/passwd", "collections/main.ahkai"):
        with with_manifest(sidecars=[{**manifest["sidecars"][0], "file": name}]):
            verify(made.path)
    (made.path / "manifest.json").unlink()
    with pytest.raises(BackupError, match="cut off"):
        _restore(made.path, tmp_path / "x" / "chroma")
    with pytest.raises(BackupError, match="no backup"):
        verify(tmp_path / "nothing")
    (tmp_path / "text.ahkbak.tar").write_text("not a tar")
    with pytest.raises(BackupError, match="not a backup"):
        verify(tmp_path / "text.ahkbak.tar")


def test_a_tar_cannot_name_files_elsewhere(full, tmp_path):
    made = full.backup(tmp_path / "b", tar=True)
    with tarfile.open(made.path) as tar:
        assert all(m.uname == "" and not m.name.startswith("/") for m in tar.getmembers())


def test_an_existing_store_is_moved_aside(full, tmp_path):
    made = full.backup(tmp_path / "b")
    kept = {m.id for m in full.list_recent(50)}
    late = full.remember("after the backup")
    head = full.journal.head()
    path = Path(full.path)
    full.client.close()
    before = _contents(path)
    with pytest.raises(BackupError, match="--force"):
        _restore(made.path, path)
    assert _restore(made.path, path, force=True, dry_run=True).replaced is None
    assert _contents(path) == before

    result = _restore(made.path, path, force=True)
    assert _contents(result.replaced / "chroma").keys() == before.keys()
    assert (result.replaced / "journal.log").exists()
    old, new = _open(result.replaced / "chroma"), _open(path)
    assert old.get(late.id).text == "after the backup"
    assert new.get(late.id) is None and {m.id for m in new.list_recent(50)} == kept
    # A reader of the feed that was up to date is told, however late it asks.
    page = new.changes(head)
    assert page.reset and page.changes[0].seq > head
    assert new.journal.verify().ok
    old.client.close()
    new.client.close()


def test_leftovers_of_a_store_count_as_one(full, tmp_path):
    made = full.backup(tmp_path / "b")
    path = Path(full.path)
    full.client.close()
    shutil.rmtree(path)
    with pytest.raises(BackupError, match="--force"):
        _restore(made.path, path)
    result = _restore(made.path, path, force=True)
    assert (result.replaced / "journal.log").exists()


def test_targets_that_are_refused(full, tmp_path):
    made = full.backup(tmp_path / "b")
    with pytest.raises(BackupBusyError, match="this process"):
        _restore(made.path, full.path, force=True)
    full.client.close()
    with pytest.raises(BackupError, match="another store"):
        _restore(made.path, Path(full.path).parent / "beside")
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "file.txt").write_text("mine")
    with pytest.raises(BackupError, match="not a store"):
        _restore(made.path, tmp_path / "folder", force=True)
    with pytest.raises(BackupError, match="is a file"):
        _restore(made.path, tmp_path / "folder" / "file.txt", force=True)
    with spool.hold_presence(full.path, "second"):
        with pytest.raises(BackupBusyError, match="second"):
            _restore(made.path, full.path, force=True)
    assert not list(Path(full.path).parent.glob("*.restoring-*"))


def test_a_failure_while_moving_puts_everything_back(full, tmp_path, monkeypatch):
    made = full.backup(tmp_path / "b")
    path = Path(full.path)
    full.client.close()
    before = {n: c for n, c in _contents(path.parent).items() if not n.endswith(".lock")}
    real = backups._move

    def move(source, target, moved):
        if target == path:
            raise OSError("disk full")
        real(source, target, moved)
    monkeypatch.setattr(backups, "_move", move)
    with pytest.raises(OSError):
        _restore(made.path, path, force=True)
    after = {n: c for n, c in _contents(path.parent).items()
             if not n.endswith(".lock") and ".restoring-" not in n}
    assert after == before


def test_only_some_collections(full, tmp_path):
    made = full.backup(tmp_path / "b", collections=["second"])
    assert [c["name"] for c in made.collections] == ["second"]
    with pytest.raises(BackupError, match="no such collection"):
        full.backup(tmp_path / "b", collections=["nope"])
    whole = full.backup(tmp_path / "b")
    with pytest.raises(BackupError, match="no collection nope"):
        _restore(whole.path, tmp_path / "x" / "chroma", collections=["nope"])
    assert _restore(whole.path, tmp_path / "x" / "chroma",
                    collections=["second"]).collections == {"second": 1}


class _Counting(FakeEmbedder):
    calls = 0

    def __call__(self, input):  # noqa: A002
        type(self).calls += 1
        return super().__call__(input)


def test_nothing_is_embedded(tmp_path):
    store = _open(tmp_path / "a" / "chroma", embedder_name="model-a")
    store.remember_many([f"row {i}" for i in range(30)])
    made = store.backup(tmp_path / "b")
    store.client.close()
    counting = _Counting()
    _restore(made.path, tmp_path / "c" / "chroma", embedding_function=counting,
             embedder_name="model-a")
    assert _Counting.calls == 0


@pytest.mark.parametrize("name", [None, "model-b"])
def test_another_embedder(tmp_path, name):
    store = _open(tmp_path / "a" / "chroma", embedder_name=name and "model-a")
    mem = store.remember("hello")
    made = store.backup(tmp_path / "b")
    store.client.close()
    target = tmp_path / "c" / "chroma"
    other = {"embedding_function": FakeEmbedder(dim=8), "embedder_name": name}
    with pytest.raises(BackupError, match="dimension 32"):
        _restore(made.path, target, **other)
    assert not list(target.parent.iterdir())
    assert _restore(made.path, target, regenerate_vectors=True, **other).vectors_regenerated
    copy = _open(target, **other)
    assert copy.recall("hello")[0][0].id == mem.id
    assert copy.embedder_status()["state"] == "match"
    copy.client.close()
    _restore(made.path, tmp_path / "d" / "chroma", allow_embedder_mismatch=True, **other)
    kept = _open(tmp_path / "d" / "chroma", **other)
    assert kept._stored_vector_dim() == 32
    assert kept.embedder_status()["state"] == "mismatch"
    kept.client.close()


def test_a_backup_without_vectors(store, tmp_path, monkeypatch):
    store.remember("hello")
    real = store._write_archive
    monkeypatch.setattr(store, "_write_archive",
                        lambda *a, **k: real(*a, **{**k, "include_vectors": False}))
    made = store.backup(tmp_path / "b")
    assert "embed its text again" in made.warnings[0]
    with pytest.raises(BackupError, match="regenerate"):
        _restore(made.path, tmp_path / "c" / "chroma")
    _restore(made.path, tmp_path / "c" / "chroma", regenerate_vectors=True)


def test_destinations(store, tmp_path):
    assert store.backup(tmp_path / "x.ahkbak").path == tmp_path / "x.ahkbak"
    with pytest.raises(BackupError, match="already exists"):
        store.backup(tmp_path / "x.ahkbak")
    with pytest.raises(BackupError, match="named"):
        store.backup(tmp_path / "x.ahkbak", tar=True)
    names = {store.backup(tmp_path / "many").path.name for _ in range(3)}
    assert len(names) == 3
    assert (tmp_path / "x.ahkbak").stat().st_mode & 0o077 == 0


def test_pruning_keeps_the_newest_of_this_store(store, tmp_path):
    folder = tmp_path / "b"
    other = _open(tmp_path / "elsewhere" / "chroma")
    foreign = other.backup(folder).path
    other.client.close()
    asked_for = store.backup(folder).path
    auto = [store.backup(folder, auto=True).path for _ in range(4)]
    (folder / "20200101T000000").mkdir()
    (folder / "20200101T000000" / "chroma.sqlite3").write_text("")
    (folder / "cut.ahkbak").mkdir()
    states = {b.path.name: b.state for b in backups.list_backups(folder)}
    assert states["20200101T000000"] == "legacy" and states["cut.ahkbak"] == "incomplete"
    assert backups.prune_backups(folder, store.path, 3, auto_only=True) == [auto[0]]
    assert set(backups.prune_backups(folder, store.path, 3)) == {asked_for}
    left = {p for p in folder.iterdir()}
    assert left == {foreign, *auto[1:], folder / "20200101T000000", folder / "cut.ahkbak"}
    with pytest.raises(ValueError):
        backups.prune_backups(folder, store.path, 0)


def test_scheduled(store, tmp_path):
    store.remember("one")
    folder = tmp_path / "b"

    def scheduler(name, **kw):
        return MaintenanceScheduler(
            store, state_path=str(tmp_path / f"{name}.json"), decay_every=None,
            reflect_every=None, purge_every=None, backup_dir=str(folder), **kw)
    assert scheduler("off").tick().ran_backup is False
    first = scheduler("a", backup_every=3600, backup_keep=2)
    assert "backup written" in first.tick().summary()
    assert first.tick().ran_backup is False
    # The schedule of another collection of the same store finds it done.
    second = scheduler("b", backup_every=3600).tick()
    assert second.ran_backup and second.backup_path is None and second.backup_error is None
    for _ in range(3):
        store.backup(folder, auto=True)
    import_time = time.time() + 7200
    assert first.tick(now=import_time).backup_path
    assert len(list(folder.iterdir())) == 2
    (tmp_path / "file").write_text("")
    failed = MaintenanceScheduler(store, state_path=str(tmp_path / "c.json"), backup_every=60,
                                  backup_dir=str(tmp_path / "file")).tick()
    assert failed.backup_error and "backup FAILED" in failed.summary()


def test_moving_an_entry_keeps_its_checksum_honest(tmp_path):
    old, new = "a" * 64, "b" * 64
    journal = Journal(tmp_path / "journal.log", scope=old)
    journal.append(JournalEntry(ts=1.0, op="remember", actor="lib", id="x", before=None,
                                after={"text": f'"scope":"{old}"'}, meta={}))
    line = journal.path.read_bytes()
    moved = rescope(line.strip(), {old: new})
    journal.path.write_bytes(moved + b"\n")
    assert journal.verify().ok
    entry = next(Journal(journal.path).read())
    assert entry.scope == new and entry.after["text"] == f'"scope":"{old}"'
    broken = line.strip().replace(b"remember", b"rememxer")
    journal.path.write_bytes(rescope(broken, {old: new}) + b"\n")
    assert journal.verify().files[0].bad_crc == [1]
    assert rescope(b"torn {", {old: new}) == b"torn {"


def test_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("ai_houkai.memory_system.store.local_embedder", lambda m: FakeEmbedder())
    path = tmp_path / "live" / "chroma"

    def run(*args, code=0):
        SharedSystemClient.clear_system_cache()  # each command is a process of its own
        result = CliRunner().invoke(app, ["--store", str(path), "--collection", "main", *args])
        assert result.exit_code == code, result.output
        return result.output
    assert "does not exist" in run("backup", code=1)
    run("remember", "the answer is 42")
    folder = tmp_path / "home" / ".ai_houkai" / "backups"
    assert "1 memories" in run("backup")
    made = next(folder.iterdir())
    assert made.name in run("backup", "list", "--format", "json")
    assert "main" in run("backup", "list")
    assert "is whole" in run("backup", "verify", str(made))
    for _ in range(3):
        run("backup", str(folder), "--tar", "--keep", "3")
    assert len(list(folder.iterdir())) == 3 and not made.exists()
    newest = backups.list_backups(folder)[0].path
    run("nuke", "--yes")
    assert "--force" in run("backup", "restore", str(newest), code=1)
    assert "Would restore" in run("backup", "restore", str(newest), "--force", "--dry-run")
    assert "previous store is in" in run("backup", "restore", str(newest), "--force")
    assert "the answer is 42" in run("recall", "the answer is 42", "--format", "json")
    assert "houkai backup restore" in run("restore", str(newest), code=2)
    shutil.copytree(path, folder / "20200101T000000")
    assert "legacy" in run("backup", "list")
    assert "cp -r" in run("backup", "restore", str(folder / "20200101T000000"), code=2)
    assert "no backup" in run("backup", "verify", str(tmp_path / "none"), code=1)
