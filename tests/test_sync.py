"""Stores on several machines, kept the same through a shared folder."""

from __future__ import annotations

import gzip
import json
import random
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

import ai_houkai.cli.config as config
import ai_houkai.mcp_server.server as srv
from ai_houkai.backup import restore
from ai_houkai.cli.main import app
from ai_houkai.maintenance.scheduler import MaintenanceScheduler
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.quota import QuotaExceededError
from ai_houkai.memory_system.replica import CONFLICT_TAG
from ai_houkai.memory_system.sync import SYNC_SUFFIX, SyncError
from ai_houkai.testing import FakeEmbedder


@pytest.fixture()
def folder(tmp_path) -> Path:
    (tmp_path / "shared").mkdir()
    return tmp_path / "shared"


@pytest.fixture()
def machine(tmp_path):
    """Opens the store of a machine, by name."""
    opened: list[MemoryStore] = []

    def open_(name: str, **options) -> MemoryStore:
        store = MemoryStore(str(tmp_path / name / "c"), embedding_function=FakeEmbedder(),
                            **options)
        opened.append(store)
        return store
    yield open_
    for store in opened:
        store.client.close()


def _rows(store: MemoryStore) -> dict[str, dict]:
    rows = {}
    for mem in store._get_all_memories():
        row = mem.to_dict()
        rows[mem.id] = {**row, "tags": sorted(row["tags"]), **{
            k: round(v, 3) for k, v in row.items() if isinstance(v, float)}}
    return rows


def _meet(folder: Path, *stores: MemoryStore) -> dict[str, dict]:
    """Rounds until nobody has anything new; all are then the same."""
    for _ in range(4):
        reports = [s.sync_with(folder) for s in stores]
        if not any(r.sent or r.added or r.updated or r.deleted for r in reports):
            break
    else:
        pytest.fail("the stores never come to rest")
    first = _rows(stores[0])
    for store in stores[1:]:
        assert _rows(store) == first
    return first


def _file(folder: Path, store: MemoryStore) -> Path:
    replica = json.loads(store._sync_state_path.read_text())["replica"]
    return folder / store.collection_name / f"{replica}{SYNC_SUFFIX}"


class TestTwoMachines:
    def test_everything_about_a_memory_arrives(self, machine, folder):
        a, b = machine("a"), machine("b")
        old = a.remember("the depot opens at eight")
        mem = a.remember("the depot opens at seven", type="procedural", tags=["x", "y"],
                         pinned=True, source="s", trust="reported", valid_from=5.0,
                         anchors=[{"repo": "r", "path": "a.py", "find": "seven"}])
        a.supersede(old.id, mem.id)
        a.link(mem.id, a.remember("another").id, "related")
        a.fact_assert("depot", "opens_at", "seven")
        rows = _meet(folder, a, b)
        assert len(rows) == 4 and rows[old.id]["superseded_by"] == mem.id
        assert b.recall("the depot opens at seven", k=1)[0][0].id == mem.id
        assert b.links_reindex(check=True).differing == []
        entry = b.journal.tail(1, op="import")[0]
        assert entry.actor == "sync" and entry.meta == {"from": "sync"}

    def test_a_round_with_nothing_new_writes_nothing(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("one")
        _meet(folder, a, b)
        before = {p: p.read_bytes() for p in folder.rglob(f"*{SYNC_SUFFIX}")}
        heads = a.journal.head(), b.journal.head()
        assert not a.sync_with(folder).published and not b.sync_with(folder).published
        assert {p: p.read_bytes() for p in folder.rglob(f"*{SYNC_SUFFIX}")} == before
        assert (a.journal.head(), b.journal.head()) == heads

    def test_edits_and_deletions_both_ways(self, machine, folder):
        a, b = machine("a"), machine("b")
        one, two, three = (a.remember(t).id for t in ("one", "two", "three"))
        _meet(folder, a, b)
        b.edit(one, text="one, corrected")
        b.forget(two)
        a.edit(three, tags=["late"])
        rows = _meet(folder, a, b)
        assert set(rows) == {one, three} and rows[one]["text"] == "one, corrected"
        assert rows[three]["tags"] == ["late"]
        assert a.recall("one, corrected", k=1)[0][0].id == one, "the new text was embedded"
        assert [e.memory_id for e in a.trash_list()] == [two], "deleted elsewhere is recoverable"
        a.trash_restore(two)
        assert two in _meet(folder, a, b)

    def test_one_text_edited_on_both(self, machine, folder):
        a, b = machine("a"), machine("b")
        mid = a.remember("start").id
        _meet(folder, a, b)
        a.edit(mid, text="by a")
        b.edit(mid, text="by b")
        rows = _meet(folder, a, b)
        assert rows[mid]["text"] == "by b"
        (kept,) = [r for i, r in rows.items() if i != mid]
        assert (kept["text"], kept["superseded_by"]) == ("by a", mid)
        assert kept["tags"] == [CONFLICT_TAG]
        b.forget(kept["id"])
        assert list(_meet(folder, a, b)) == [mid]

    def test_deleted_on_one_and_rewritten_on_the_other(self, machine, folder):
        a, b = machine("a"), machine("b")
        mid = a.remember("start").id
        _meet(folder, a, b)
        b.edit(mid, text="still needed")
        a.forget(mid)
        assert _meet(folder, a, b)[mid]["text"] == "still needed"

    def test_superseded_by_one_that_was_deleted(self, machine, folder):
        a, b = machine("a"), machine("b")
        old, new = a.remember("old").id, a.remember("new").id
        _meet(folder, a, b)
        a.supersede(old, new)
        b.forget(new)
        assert _meet(folder, a, b)[old]["superseded_by"] == "", "not hidden for good"

    def test_use_on_one_counts_on_the_other_and_is_not_journaled(self, machine, folder):
        a, b = machine("a"), machine("b")
        mid = a.remember("one").id
        _meet(folder, a, b)
        for _ in range(3):
            a.recall("one", k=1)
        head = b.journal.head()
        assert _meet(folder, a, b)[mid]["access_count"] == 3
        assert b.journal.head() == head

    def test_collections_do_not_mix(self, machine, folder):
        a, b = machine("a"), machine("b", collection="other")
        a.remember("one")
        a.sync_with(folder)
        b.sync_with(folder)
        assert b.count() == 0

    def test_erased_memories_go_everywhere(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("CANARY of alice", tags=["t"])
        with a.scoped(owner_id="alice"):
            a.remember("CANARY of alice, scoped")
        _meet(folder, a, b)
        a.erase_scope({"owner_id": "alice"}, apply=True)
        assert len(_meet(folder, a, b)) == 1
        assert "scoped" not in gzip.decompress(_file(folder, a).read_bytes()).decode()


class TestManyMachines:
    def test_one_round_each_is_enough_for_the_last(self, machine, folder):
        stores = [machine(n) for n in "abc"]
        for store in stores:
            store.remember(f"from {store.path}")
        for store in stores:
            store.sync_with(folder)
        assert stores[2].count() == 3 and len(_meet(folder, *stores)) == 3

    @pytest.mark.parametrize("seed", range(4))
    def test_random_histories_end_the_same(self, machine, folder, seed):
        g = random.Random(seed)
        stores = [machine(n) for n in "abc"]
        for step in range(45):
            s = g.choice(stores)
            ids = [m.id for m in s.list_recent(50, include_superseded=True)]
            op = g.random()
            if op < .25 or len(ids) < 2:
                s.remember(f"text {step}", tags=g.sample("xyz", 1))
            elif op < .45:
                s.edit(g.choice(ids), text=f"text {step}")
            elif op < .55:
                s.edit(g.choice(ids), tags=g.sample("xyz", 2), importance=g.random())
            elif op < .65:
                s.forget(g.choice(ids))
            elif op < .75:
                old, new = g.sample(ids, 2)
                try:
                    s.supersede(old, new)
                except ValueError:      # it would have been a circle
                    pass
            elif op < .8:
                s.link(*g.sample(ids, 2))
            else:
                s.sync_with(folder)
        rows = _meet(folder, *stores)
        for row in rows.values():
            assert not row["superseded_by"] or row["superseded_by"] in rows
        for store in stores:
            assert store.links_reindex(check=True).differing == []


class TestStoresThatMoved:
    def test_a_copied_store_is_another_machine(self, machine, folder, tmp_path):
        a = machine("a")
        mid = a.remember("start").id
        a.sync_with(folder)
        a.client.close()
        shutil.copytree(tmp_path / "a", tmp_path / "b")
        a, b = machine("a"), machine("b")
        # The sidecars are named after the path; put it where the copy looks.
        shutil.copy(a._sync_state_path, b._sync_state_path)
        a.edit(mid, tags=["a"])
        b.edit(mid, tags=["b"])
        assert _meet(folder, a, b)[mid]["tags"] == ["a", "b"]
        assert _file(folder, a) != _file(folder, b)

    def test_a_state_that_went_back_does_not_write_as_who_it_was(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("one")
        _meet(folder, a, b)
        was = a._sync_state_path.read_text()
        a.remember("two")
        a.sync_with(folder)
        a._sync_state_path.write_text(was)
        a.remember("three")
        assert len(_meet(folder, a, b)) == 3
        assert len(a.sync_status(folder)["stores"]) == 3

    def test_an_old_backup_catches_up(self, machine, folder, tmp_path):
        a, b = machine("a"), machine("b")
        kept, gone = a.remember("kept").id, a.remember("gone").id
        a.backup(tmp_path / "x.ahkbak")
        _meet(folder, a, b)
        b.edit(kept, text="kept, and corrected")
        b.forget(gone)
        _meet(folder, a, b)
        a.client.close()
        restore(tmp_path / "x.ahkbak", tmp_path / "r" / "c",
                embedding_function=FakeEmbedder())
        r = machine("r")
        assert r.count() == 2
        rows = _meet(folder, r, b)
        live = [row["text"] for row in rows.values() if not row["superseded_by"]]
        assert live == ["kept, and corrected"] and gone not in rows

    def test_an_emptied_store_does_not_empty_the_others(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember_many([f"fact {i}" for i in range(30)])
        _meet(folder, a, b)
        a.nuke()
        with pytest.raises(SyncError, match="30 of 30"):
            a.sync_with(folder)
        assert a.sync_with(folder, rejoin=True).added == 30
        assert len(_meet(folder, a, b)) == 30
        a.nuke()
        a.sync_with(folder, allow_deletes=True)
        assert _meet(folder, a, b) == {} and len(b.trash_list()) == 30


class TestFiles:
    def test_what_cannot_be_read_is_left_out_and_read_later(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("one")
        a.sync_with(folder)
        whole = _file(folder, a).read_bytes()
        plain = gzip.decompress(whole)
        for broken in (whole[:len(whole) // 2], b"", b"not gzip",
                       gzip.compress(plain.replace(b'{"end":true}\n', b"")),
                       gzip.compress(plain.replace(b'"version": 1', b'"version": 99'))):
            _file(folder, a).write_bytes(broken)
            report = b.sync_with(folder)
            assert report.warnings and report.peers[0]["state"] == "unreadable"
            assert b.count() == 0
        _file(folder, a).write_bytes(whole)
        assert b.sync_with(folder).added == 1

    def test_one_bad_memory_does_not_hold_up_the_rest(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("good")
        bad = a.remember("bad").id
        a.sync_with(folder)
        text = gzip.decompress(_file(folder, a).read_bytes()).decode()
        _file(folder, a).write_bytes(gzip.compress(
            text.replace(f'"id":"{bad}"', '"id":"../../x"').encode()))
        report = b.sync_with(folder)
        assert report.added == 1 and "1 memories" in report.warnings[0]
        a.edit(bad, tags=["mended"])
        assert len(_meet(folder, a, b)) == 2

    def test_what_a_sync_program_leaves_is_ignored(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("one")
        a.sync_with(folder)
        mine = _file(folder, a)
        shutil.copy(mine, mine.with_name(f"{mine.stem} (conflicted copy){SYNC_SUFFIX}"))
        assert len(b.sync_with(folder).peers) == 1

    def test_a_folder_that_is_not_there(self, machine, tmp_path):
        with pytest.raises(SyncError, match="mounted"):
            machine("a").sync_with(tmp_path / "usb")
        assert not (tmp_path / "usb").exists()

    def test_the_state_beside_the_store_holds_no_text(self, machine, folder):
        a = machine("a")
        a.remember("CANARY")
        a.sync_with(folder)
        assert "CANARY" not in a._sync_state_path.read_text()

    def test_sealed_with_the_stores_key(self, machine, folder):
        pytest.importorskip("cryptography")
        a = machine("a", encryption_key="k" * 20)
        b, other = machine("b", encryption_key="k" * 20), machine("other")
        a.remember("CANARY")
        a.sync_with(folder)
        assert _file(folder, a).read_bytes().startswith(b"AHKAIENC1")
        assert len(list(folder.rglob("*.*"))) == 1, "nothing unsealed is left in the folder"
        assert b.sync_with(folder).added == 1
        report = other.sync_with(folder)
        assert report.added == 0 and len(report.warnings) == 2


class TestLimits:
    def test_a_dry_run_changes_nothing(self, machine, folder):
        a, b = machine("a"), machine("b")
        a.remember("one")
        a.sync_with(folder)
        b.remember("two")
        before = sorted(folder.rglob("*"))
        report = b.sync_with(folder, dry_run=True)
        assert (report.added, report.sent, report.published) == (1, 1, False)
        assert b.count() == 1 and sorted(folder.rglob("*")) == before
        assert not b._sync_state_path.exists()

    def test_more_than_the_cap_is_refused_whole(self, machine, folder):
        a, b = machine("a"), machine("b", max_memories=2, quota_policy="lru")
        a.remember_many(["one", "two", "three"])
        a.sync_with(folder)
        with pytest.raises(QuotaExceededError):
            b.sync_with(folder)
        assert b.count() == 0

    def test_a_store_that_redacts_does_so_with_what_arrives(self, machine, folder):
        a, b = machine("a"), machine("b", privacy="redact")
        a.remember("write to bob@example.com")
        for _ in range(3):
            a.sync_with(folder)
            b.sync_with(folder)
        assert "bob@" not in b.list_recent(1)[0].text
        assert not b.sync_with(folder).updated, "it comes to rest"

    def test_read_only(self, machine, folder):
        a = machine("a")
        a.remember("one")
        a.enter_read_only()
        assert a.sync_with(folder, dry_run=True).sent == 1
        with pytest.raises(RuntimeError):
            a.sync_with(folder)


class TestSurfaces:
    def test_every_tick_syncs_when_a_folder_is_set(self, machine, folder, tmp_path):
        a, b = machine("a"), machine("b")
        a.remember("one")

        def tick(store: MemoryStore, where: Path):
            return MaintenanceScheduler(
                store, decay_every=None, reflect_every=None, purge_every=None,
                state_path=str(tmp_path / f"{Path(store.path).parent.name}.json"),
                sync_dir=str(where)).tick()
        assert tick(a, folder).ran_sync
        result = tick(b, folder)
        assert result.synced == 1 and "sync took in 1" in result.summary()
        failed = tick(b, tmp_path / "usb")
        assert "does not exist" in failed.sync_error and "sync FAILED" in failed.summary()

    def test_mcp_uses_the_configured_folder_only(self, machine, folder, monkeypatch):
        a = machine("a")
        a.remember("one")
        monkeypatch.setattr(srv, "_store", a)
        monkeypatch.delenv("AI_HOUKAI_SYNC_DIR", raising=False)
        assert srv.sync() == {"ok": False, "error": "no sync folder is set up on this server"}
        monkeypatch.setenv("AI_HOUKAI_SYNC_DIR", str(folder))
        assert srv.sync(dry_run=True)["sent"] == 1
        assert srv.sync()["published"] is True
        monkeypatch.setenv("AI_HOUKAI_SYNC_DIR", str(folder / "no"))
        assert "does not exist" in srv.sync()["error"]

    def test_cli(self, tmp_path, folder, monkeypatch):
        monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.toml")
        monkeypatch.delenv("AI_HOUKAI_SYNC_DIR", raising=False)

        def run(name: str, *args: str):
            return CliRunner().invoke(app, ["--store", str(tmp_path / name / "c"), *args])

        assert run("a", "sync").exit_code == 2
        (tmp_path / "config.toml").write_text(f'[sync]\ndir = "{folder}"\n')
        run("a", "remember", "one")
        assert "no store has synced" in run("a", "sync", "--status").output
        assert "1 changed here" in run("a", "sync").output
        assert "Would take in: 1 added" in run("b", "sync", "--dry-run").output
        assert json.loads(run("b", "sync", str(folder), "-f", "json").output)["added"] == 1
        listed = run("b", "sync", "--status").output
        assert listed.count("(this store)") == 1 and len(listed.splitlines()) == 3
        assert run("a", "sync", str(tmp_path / "no")).exit_code == 1
