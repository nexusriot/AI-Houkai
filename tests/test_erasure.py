"""Erasing a scope: afterwards its content is in none of the store's files."""

from __future__ import annotations

import gzip
import json
import sqlite3
import struct
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as mcp_mod
from ai_houkai.cli.main import app
from ai_houkai.crypto import generate_key
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.autolinks import autolinks_path
from ai_houkai.memory_system.corecall import corecall_path
from ai_houkai.memory_system.erasure import (NOTES, RECEIPT_PREFIX, find_residue,
                                             scrub_index_slack,
                                             scrub_vector_store)
from ai_houkai.memory_system.models import ReadOnlyError, ScopeError
from ai_houkai.memory_system.sources import ledger_dir
from ai_houkai.sidecar import SIDECARS, sidecar_spec
from ai_houkai.spool import project_wakeups_path, wakeup_path, write_snapshot
from ai_houkai.testing import make_store

CANARY = "ZEBRAQUARTZ"
ALICE = {"owner_id": "alice"}


def make(tmp_path, **kwargs):
    return make_store(tmp_path / "db" / "chroma", **kwargs)


@pytest.fixture()
def store(tmp_path):
    s = make(tmp_path, corecall=True)
    yield s
    s.client.close()


def write_as_alice(s, n=8):
    """Everything a scope can leave behind; returns the ids."""
    with s.scoped(owner_id="alice", agent_id="a1"):
        ids = [s.remember(f"alice {CANARY} {i} keeps the harbour ledger", tags=["h"]).id
               for i in range(max(n, 8))]
        s.edit(ids[0], text=f"alice {CANARY} edited the ledger once")
        s.trash(ids[1])
        s.forget(ids[2])
        s.link(ids[3], ids[4])
        s.supersede(ids[5], ids[6])
        s.ingest(f"Harbour notes.\n\n{CANARY} moored at pier nine.\n", source="text:pier")
        s.fact_assert("Alice", "berth", f"{CANARY} pier nine")
        s.diary_write("a1", f"{CANARY} diary of the day")
        s.edit(ids[7], pinned=True)
        for _ in range(3):
            s.recall("harbour ledger", k=3)
    return ids


def write_as_bob(s):
    with s.scoped(owner_id="bob"):
        return s.remember("bob keeps the lighthouse log").id


def residue(tmp_path, *, index=True):
    """Where the canary is. Chroma writes its index files with unused room
    that holds whatever the process had in memory, and this process has the
    canary in memory for as long as the test runs: so after the store is
    opened again, *index* is switched off."""
    return [hit for hit in find_residue(tmp_path / "db", [CANARY.encode()])
            if index or not hit["file"].endswith("data_level0.bin")]


class TestGate:
    """The tier's gate: plant a value in one scope, erase the scope, and search
    every file under the store directory for it."""

    def test_nothing_of_the_scope_is_left_on_disk(self, tmp_path, store):
        write_as_alice(store)
        bob = write_as_bob(store)
        store.corecall_stats()
        write_snapshot(store.path, store.collection_name, f"- {CANARY} pinned note\n")
        assert residue(tmp_path), "the value is on disk before the erasure"

        receipt = store.erase_scope(ALICE, apply=True)

        assert residue(tmp_path) == []
        assert receipt["complete"] and receipt["verified"] and receipt["residue"] == []
        assert receipt["vector_store"]["vacuumed"] and receipt["vector_store"]["error"] is None
        assert store.get(bob).text == "bob keeps the lighthouse log"
        assert store.count() == 1
        store.client.close()
        again = make(tmp_path)
        assert again.count() == 1
        assert [m.id for m, _ in again.recall("lighthouse log", mode="semantic")] == [bob]
        assert residue(tmp_path, index=False) == []
        again.client.close()

    def test_with_an_encrypted_journal(self, tmp_path):
        s = make(tmp_path, encryption_key=generate_key())
        write_as_alice(s)
        bob = write_as_bob(s)
        receipt = s.erase_scope(ALICE, apply=True)
        assert receipt["complete"] and residue(tmp_path) == []
        assert s.journal.verify().ok and s.get(bob) is not None
        assert not any(CANARY in json.dumps(e.before or e.after or {})
                       for e in s.journal.read(include_archives=True))
        s.client.close()


class TestReceipt:
    def test_what_it_says(self, tmp_path, store):
        ids = write_as_alice(store)
        receipt = store.erase_scope(ALICE, apply=True)
        path = Path(receipt["receipt"])
        on_disk = json.loads(path.read_text())
        assert path.parent == tmp_path / "db" and path.name.startswith(RECEIPT_PREFIX)
        assert on_disk["kind"] == "erasure" and on_disk["collection"] == store.collection_name
        assert on_disk["memories"] >= len(ids) - 2 and on_disk["trash"] == 1
        assert on_disk["journal_entries"] > on_disk["memories"]
        assert on_disk["notes"] == list(NOTES)
        assert set(on_disk["scope_sha256"]) == {"owner_id"}
        assert len(on_disk["ids_sha256"]) == 64

    def test_it_names_nobody(self, store):
        write_as_alice(store)
        receipt = store.erase_scope(ALICE, apply=True)
        text = Path(receipt["receipt"]).read_text()
        assert "alice" not in text and CANARY not in text

    def test_it_is_a_known_file_and_is_backed_up(self, tmp_path, store):
        write_as_alice(store, n=2)
        name = Path(store.erase_scope(ALICE, apply=True)["receipt"]).name
        spec, _ = sidecar_spec(name)
        assert spec.name == "receipt" and spec.backup
        assert any(s.name == "keycheck" and s.backup for s in SIDECARS)

    def test_the_journal_notes_the_erasure(self, store):
        write_as_alice(store, n=2)
        receipt = store.erase_scope(ALICE, apply=True)
        last = store.journal.tail(1)[0]
        assert last.op == "erase" and last.meta["receipt"] == Path(receipt["receipt"]).name
        assert last.meta["memories"] == receipt["memories"] and "alice" not in json.dumps(
            last.meta)


class TestDryRun:
    def test_counts_and_changes_nothing(self, tmp_path, store):
        write_as_alice(store)
        before = sorted((p.name, p.stat().st_size) for p in (tmp_path / "db").iterdir()
                        if p.is_file())
        count = store.count()
        plan = store.erase_scope(ALICE)
        assert plan["applied"] is False and plan["memories"] > 0 and plan["trash"] == 1
        assert plan["journal_entries"] > 0
        assert store.count() == count
        assert before == sorted((p.name, p.stat().st_size)
                                for p in (tmp_path / "db").iterdir() if p.is_file())
        assert not list((tmp_path / "db").glob(RECEIPT_PREFIX + "*"))

    def test_an_empty_scope_erases_nothing(self, tmp_path, store):
        bob = write_as_bob(store)
        receipt = store.erase_scope({"owner_id": "nobody"}, apply=True)
        assert receipt["memories"] == receipt["trash"] == 0 and receipt["complete"]
        assert store.get(bob) is not None and store.journal.verify().ok


class TestScopes:
    def test_one_agent_of_an_owner(self, store):
        with store.scoped(owner_id="alice", agent_id="a1"):
            store.remember(f"{CANARY} written by the first agent")
        with store.scoped(owner_id="alice", agent_id="a2"):
            kept = store.remember("written by the second agent").id
        with store.scoped(owner_id="carol", agent_id="a1"):
            other = store.remember("another owner's first agent").id
        store.erase_scope({"owner_id": "alice", "agent_id": "a1"}, apply=True)
        assert store.count() == 2 and store.get(kept) and store.get(other)

    def test_a_session(self, store):
        with store.scoped(owner_id="alice", session_id="s1"):
            store.remember(f"{CANARY} said in the first session")
        with store.scoped(owner_id="alice", session_id="s2"):
            kept = store.remember("said in the second session").id
        store.erase_scope({"session_id": "s1"}, apply=True)
        assert [m.id for m in store.list_recent()] == [kept]

    def test_what_an_erased_memory_had_superseded_comes_back(self, store):
        """It would stay hidden for good behind an id that no longer exists."""
        with store.scoped(owner_id="alice"):
            older = store.remember("the depot opens at eight").id
        with store.scoped(owner_id="alice", session_id="s1"):
            newer = store.remember(f"{CANARY} the depot opens at seven").id
        mine = store.remember("nobody's note on opening hours").id
        store.supersede(older, newer)
        store.supersede(mine, newer)
        assert older not in [m.id for m in store.list_recent()]
        store.erase_scope({"session_id": "s1"}, apply=True)
        assert sorted(m.id for m in store.list_recent()) == sorted([older, mine])
        assert not store.get(older).superseded_by and not store.get(mine).superseded_by
        with store.scoped(owner_id="alice"):
            assert [m.id for m, _ in store.recall("the depot opens at eight", k=1)] == [older]

    def test_unscoped_memories_belong_to_nobody(self, store):
        plain = store.remember("written before anyone had a scope").id
        write_as_alice(store, n=2)
        store.erase_scope(ALICE, apply=True)
        assert store.get(plain) is not None

    def test_another_collection_is_left_alone(self, tmp_path, store):
        other = make_store(tmp_path / "db" / "chroma", collection="other")
        with other.scoped(owner_id="alice"):
            kept = other.remember("alice in another collection").id
        with store.scoped(owner_id="alice"):
            store.remember(f"{CANARY} in this collection")
        store.erase_scope(ALICE, apply=True)
        assert other.get(kept) is not None
        assert [e.op for e in other.journal.read(include_archives=True)] == ["remember"]
        other.client.close()

    def test_a_scope_is_required(self, store):
        with pytest.raises(ValueError, match="needs a scope"):
            store.erase_scope({})
        with pytest.raises(ScopeError):
            store.erase_scope({"tenant": "x"})

    def test_not_from_within_a_scope(self, store):
        with store.scoped(owner_id="alice"):
            with pytest.raises(ScopeError):
                store.erase_scope(ALICE, apply=True)

    def test_not_on_a_read_only_store(self, tmp_path, store):
        write_as_alice(store, n=2)
        store.client.close()
        ro = make(tmp_path, read_only=True)
        assert ro.erase_scope(ALICE)["memories"] > 0
        with pytest.raises(ReadOnlyError):
            ro.erase_scope(ALICE, apply=True)
        ro.client.close()


class TestHistory:
    def test_the_journal_keeps_its_numbering(self, store):
        write_as_alice(store)
        head = store.journal.head()
        store.erase_scope(ALICE, apply=True)
        report = store.journal.verify()
        assert report.ok and report.head == head + 1
        blanked = [e for e in store.journal.read(include_archives=True) if e.op == "erased"]
        assert blanked and all(e.id == "" and e.before is None and e.after is None
                               and e.meta == {} and e.actor == "erasure" for e in blanked)

    def test_the_past_no_longer_holds_it(self, store):
        ids = write_as_alice(store)
        bob = write_as_bob(store)
        moment = time.time()
        store.erase_scope(ALICE, apply=True)
        assert [m.id for m in store.state_at(moment)] == [bob]
        assert store.get_at(ids[0], moment) is None
        assert store.history(ids[0]) == []
        assert store.versions(ids[0]) == []

    def test_nothing_of_it_can_be_undone(self, store):
        write_as_alice(store, n=3)
        store.erase_scope(ALICE, apply=True)
        for entry in store.journal.read(include_archives=True):
            if entry.op in ("erased", "erase"):
                assert store.undo(entry) is False
        assert store.count() == 0 and store.trash_list() == []

    def test_a_reader_of_changes_starts_over(self, store):
        write_as_alice(store, n=2)
        seen = store.changes(0).next
        store.erase_scope(ALICE, apply=True)
        page = store.changes(seen)
        assert page.reset and [c.kind for c in page.changes] == ["reset"]
        assert store.changes(0).reset

    def test_what_was_forgotten_long_ago_goes_too(self, tmp_path, store):
        with store.scoped(owner_id="alice"):
            gone = store.remember(f"{CANARY} forgotten before the erasure").id
            store.forget(gone)
        assert store.count() == 0 and residue(tmp_path)
        receipt = store.erase_scope(ALICE, apply=True)
        assert receipt["memories"] == 0 and receipt["journal_entries"] == 2
        assert residue(tmp_path) == []

    def test_rotated_archives_are_cleaned(self, tmp_path, store):
        write_as_alice(store, n=3)
        store.journal._rotate()
        write_as_bob(store)
        store.erase_scope(ALICE, apply=True)
        assert residue(tmp_path) == [] and store.journal.verify().ok
        assert len(list((tmp_path / "db").glob("journal-*.log.gz"))) == 1

    def test_a_damaged_line_about_it_is_dropped(self, tmp_path, store):
        ids = write_as_alice(store, n=2)
        with open(store.journal.path, "ab") as f:
            f.write(f'{{"seq":999,"op":"remember","id":"{ids[0]}","after":{{"text":"{CANARY} torn'
                    .encode() + b"\n")
            f.write(b'{"torn line about nothing\n')
        store.erase_scope(ALICE, apply=True)
        assert CANARY.encode() not in store.journal.path.read_bytes()
        assert b"torn line about nothing" in store.journal.path.read_bytes()


class TestRecords:
    def test_the_records_beside_the_store(self, tmp_path, store):
        ids = write_as_alice(store)
        bob = write_as_bob(store)
        with store.scoped(owner_id="bob"):
            store.ingest("Lighthouse notes.\n\nThe lamp was trimmed.\n", source="text:lamp")
        store.corecall_stats()
        key_path = autolinks_path(store.path, store.collection_name)
        key_path.write_text(json.dumps({"v": 1, "edges": [
            {"src": ids[3], "dst": ids[4], "shared": ["harbour"]},
            {"src": bob, "dst": bob, "shared": ["lamp"]}]}))
        write_snapshot(store.path, store.collection_name, "- pinned\n",
                       projects={"a": "- pinned\n"})
        receipt = store.erase_scope(ALICE, apply=True)
        assert receipt["sources"] == 1 and receipt["auto_links"] == 1
        assert receipt["corecall_pairs"] > 0
        assert json.loads(key_path.read_text())["edges"] == [
            {"src": bob, "dst": bob, "shared": ["lamp"]}]
        pairs = json.loads(corecall_path(store.path, store.collection_name).read_text())
        assert not any(set(k.split("|")) & set(ids) for k in pairs["pairs"])
        assert not set(pairs["seen"]) & set(ids)
        left = list(ledger_dir(store.path, store.collection_name).rglob("*.json"))
        assert len(left) == 1 and "text:lamp" in left[0].read_text()
        assert not wakeup_path(store.path, store.collection_name).exists()
        assert not project_wakeups_path(store.path, store.collection_name).exists()
        assert store.pinned_changed
        with store.scoped(owner_id="bob"):
            assert [s.source for s in store.list_sources()] == ["text:lamp"]

    def test_the_link_index_follows(self, store):
        ids = write_as_alice(store)
        bob = write_as_bob(store)
        store.link(bob, ids[3])
        store.erase_scope(ALICE, apply=True)
        assert store.neighbors(bob) == []
        assert store.neighbors(bob, direction="in") == []


class TestIndexSlack:
    """Chroma's index file has room for vectors it does not hold yet, filled
    with whatever was in memory."""

    def index(self, folder, used, room=10, each=16, version=1, filler=b"x"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "header.bin").write_bytes(struct.pack("<IQQQQ", version, 0, room, used, each)
                                            + bytes(64))
        (folder / "data_level0.bin").write_bytes(filler * (room * each))
        return folder / "data_level0.bin"

    def test_unused_room_is_zeroed_and_used_room_kept(self, tmp_path):
        data = self.index(tmp_path / "seg", used=3)
        assert scrub_index_slack(tmp_path) == 1
        assert data.read_bytes() == b"x" * 48 + bytes(112)
        assert scrub_index_slack(tmp_path) == 0, "nothing left to do"
        # The per-slot counts beside the vectors are allocated the same way.
        counts = data.with_name("length.bin")
        counts.write_bytes(b"y" * 40)
        assert scrub_index_slack(tmp_path) == 1
        assert counts.read_bytes() == b"y" * 12 + bytes(28)
        counts.write_bytes(b"y" * 41)
        assert scrub_index_slack(tmp_path) == 0, "a size it does not expect"

    def test_a_full_index_is_left(self, tmp_path):
        data = self.index(tmp_path / "seg", used=10)
        assert scrub_index_slack(tmp_path) == 0 and data.read_bytes() == b"x" * 160

    @pytest.mark.parametrize("oddity", [{"version": 2}, {"used": 11}, {"each": 0}, {"each": 15}])
    def test_a_layout_it_does_not_know_is_not_touched(self, tmp_path, oddity):
        data = self.index(tmp_path / "seg", **{"used": 3, **oddity})
        if oddity.get("each") == 15:
            data.write_bytes(b"x" * 160)
        before = data.read_bytes()
        assert scrub_index_slack(tmp_path) == 0 and data.read_bytes() == before

    def test_a_short_header_or_a_missing_file(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "header.bin").write_bytes(b"short")
        (tmp_path / "b").mkdir()
        (tmp_path / "b" / "header.bin").write_bytes(bytes(100))
        assert scrub_index_slack(tmp_path) == 0

    def test_the_real_index_still_answers(self, tmp_path, store):
        write_as_alice(store, n=2)
        bob = write_as_bob(store)
        planted = 0
        for data in (tmp_path / "db").rglob("data_level0.bin"):
            for part in (data, data.with_name("length.bin")):
                part.write_bytes(CANARY.encode().ljust(part.stat().st_size, b"!"))
                planted += 1
        receipt = store.erase_scope(ALICE, apply=True)
        assert receipt["vector_store"]["index_files"] == planted
        assert receipt["complete"] and residue(tmp_path) == []
        store.client.close()
        again = make(tmp_path)
        assert [m.id for m, _ in again.recall("lighthouse log", mode="semantic")] == [bob]
        again.client.close()


class TestResidue:
    def test_what_it_cannot_clean_it_reports(self, tmp_path, store):
        write_as_alice(store, n=2)
        stray = tmp_path / "db" / "old.rebuild.ahkai"
        stray.write_text(f"alice {CANARY} 0 keeps the harbour ledger")
        receipt = store.erase_scope(ALICE, apply=True)
        assert receipt["verified"] is False and receipt["complete"] is False
        assert receipt["residue"] == [{"file": "old.rebuild.ahkai", "hits": 1}]
        assert json.loads(Path(receipt["receipt"]).read_text())["residue"] == receipt["residue"]

    def test_verification_can_be_skipped(self, tmp_path, store):
        write_as_alice(store, n=2)
        receipt = store.erase_scope(ALICE, apply=True, verify=False)
        assert receipt["verified"] is None and receipt["residue"] == [] and receipt["complete"]

    def test_the_search_reads_packed_files_and_escaped_text(self, tmp_path):
        (tmp_path / "a.gz").write_bytes(gzip.compress(b"x needle-one y"))
        (tmp_path / "b.json").write_text(json.dumps({"t": "caf\u00e9 needle"}))
        (tmp_path / "c.lock").write_text("needle-one")
        assert find_residue(tmp_path, [b"needle-one"]) == [{"file": "a.gz", "hits": 1}]
        assert find_residue(tmp_path, []) == []

    def test_an_unexpected_vector_store_is_reported_not_guessed_at(self, tmp_path):
        db = tmp_path / "other.sqlite3"
        sqlite3.connect(db).execute("create table embeddings_queue (seq_id integer)").close()
        result = scrub_vector_store(db, ["x"])
        assert result["vacuumed"] is False and "not laid out" in result["error"]
        assert scrub_vector_store(tmp_path / "dir-missing" / "no.sqlite3", [])["error"]

    def test_long_texts_and_many_memories(self, tmp_path, store):
        with store.scoped(owner_id="alice"):
            store.remember_many([{"text": f"{CANARY} line {i} " + "and more " * 80}
                                 for i in range(260)])
        receipt = store.erase_scope(ALICE, apply=True)
        assert receipt["memories"] == 260 and receipt["complete"]
        assert residue(tmp_path) == []


class TestSurfaces:
    def run(self, tmp_path, *args):
        return CliRunner().invoke(app, ["--store", str(tmp_path / "db" / "chroma"), *args])

    def seed(self, tmp_path):
        s = make_store(tmp_path / "db" / "chroma", collection="ai_houkai")
        write_as_alice(s, n=3)
        bob = write_as_bob(s)
        s.client.close()
        return bob

    def test_cli_counts_first(self, tmp_path):
        self.seed(tmp_path)
        result = self.run(tmp_path, "privacy", "erase", "--owner", "alice")
        assert result.exit_code == 0 and "Would erase" in result.stdout
        assert residue(tmp_path)

    def test_cli_apply(self, tmp_path):
        self.seed(tmp_path)
        result = self.run(tmp_path, "privacy", "erase", "--owner", "alice", "--apply",
                          "--yes", "--format", "json")
        assert result.exit_code == 0, result.output
        receipt = json.loads(result.stdout)
        assert receipt["complete"] and Path(receipt["receipt"]).is_file()
        assert residue(tmp_path) == []

    def test_cli_asks_before_erasing(self, tmp_path):
        self.seed(tmp_path)
        result = CliRunner().invoke(app, ["--store", str(tmp_path / "db" / "chroma"),
                                          "privacy", "erase", "--owner", "alice", "--apply"],
                                    input="n\n")
        assert "Aborted" in result.stdout and residue(tmp_path)

    def test_cli_exits_non_zero_when_something_is_left(self, tmp_path):
        self.seed(tmp_path)
        (tmp_path / "db" / "old.rebuild.ahkai").write_text(
            f"alice {CANARY} 0 keeps the harbour ledger")
        result = self.run(tmp_path, "privacy", "erase", "--owner", "alice", "--apply", "--yes")
        assert result.exit_code == 1 and "still found in old.rebuild.ahkai" in result.output

    def test_cli_needs_a_scope(self, tmp_path):
        assert self.run(tmp_path, "privacy", "erase", "--apply", "--yes").exit_code != 0

    def test_http(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "db" / "chroma"), collection="erase_http")
        write_as_alice(store, n=3)
        server = make_server(port=0, store=store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(body, headers=None):
            req = Request(f"http://127.0.0.1:{server.server_address[1]}/erase",
                          data=json.dumps(body).encode(), method="POST",
                          headers={"Content-Type": "application/json", **(headers or {})})
            try:
                with urlopen(req) as resp:
                    return resp.status, json.loads(resp.read())
            except HTTPError as e:
                return e.code, json.loads(e.read())
        try:
            status, plan = post({"owner_id": "alice"})
            assert status == 200 and plan["applied"] is False and plan["memories"] > 0
            assert post({"owner_id": "alice", "apply": True})[0] == 400
            assert post({"apply": True, "confirm": "ERASE"})[0] == 400
            assert post({"owner_id": "alice", "apply": True, "confirm": "ERASE"},
                        {"X-Houkai-Owner": "alice"})[0] in (400, 403)
            status, receipt = post({"owner_id": "alice", "apply": True, "confirm": "ERASE"})
            assert status == 200 and receipt["complete"] and store.count() == 0
        finally:
            server.shutdown()
            server.server_close()
            store.client.close()
        assert residue(tmp_path) == []

    def test_mcp(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "db" / "chroma"))
        monkeypatch.setenv("AI_HOUKAI_COLLECTION", "erase_mcp")
        monkeypatch.setattr(mcp_mod, "_store", None)
        try:
            write_as_alice(mcp_mod.get_store(), n=3)
            assert mcp_mod.erase_scope(owner_id="alice")["memories"] > 0
            refused = mcp_mod.erase_scope(owner_id="alice", apply=True)
            assert refused["applied"] is False and "confirm" in refused["error"]
            done = mcp_mod.erase_scope(owner_id="alice", apply=True, confirm="ERASE")
            assert done["complete"] and mcp_mod.get_store().count() == 0
        finally:
            if mcp_mod._store is not None:
                mcp_mod._store.client.close()
                mcp_mod._store = None
        assert residue(tmp_path) == []
