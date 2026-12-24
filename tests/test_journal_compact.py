"""Compacting the journal: older history folded into one entry per memory."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as mcp_mod
from ai_houkai.cli.main import app
from ai_houkai.crypto import generate_key
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.journal import Journal, JournalEntry
from ai_houkai.memory_system.models import ReadOnlyError, ScopeError
from ai_houkai.memory_system.timeline import replay
from ai_houkai.sidecar import sidecar_spec
from ai_houkai.testing import make_store

LEGACY = Path(__file__).parent / "fixtures" / "journal_0_40_1.jsonl"


@pytest.fixture()
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma")
    yield s
    s.client.close()


def pause():
    """A moment no entry is written in, and the time in the middle of it."""
    time.sleep(0.02)
    now = time.time()
    time.sleep(0.02)
    return now


def picture(store, moment):
    return sorted((m.id, m.text, m.superseded_by or "", tuple(sorted(m.tags)),
                   tuple(sorted((link.to, link.rel) for link in m.links)))
                  for m in store.state_at(moment))


def busy(store):
    """A history with every kind of entry in it; returns the moments worth
    asking about, the first of them the line to compact at."""
    a = store.remember("the first version of the plan", tags=["plan"])
    b = store.remember("something soon forgotten")
    c = store.remember("a note that gets linked")
    store.edit(a.id, text="the second version of the plan")
    store.forget(b.id)
    store.link(a.id, c.id, rel="related")
    old = store.remember("an old decision")
    new = store.remember("a newer decision")
    store.supersede(old.id, new.id)
    undone = store.remember("written and then undone")
    store.undo(store.journal.tail(1)[0])
    cut = pause()
    store.edit(a.id, text="the third version of the plan")
    store.unlink(a.id, c.id)
    later = store.remember("written after the line")
    middle = pause()
    store.forget(later.id)
    store.restore(old.id)
    return [cut, middle, time.time() + 1], {"a": a.id, "undone": undone.id}


class TestAcceptance:
    """After a compaction ``journal verify`` passes and ``state_at`` still
    answers for the history that was kept."""

    def test_verify_passes_and_kept_history_answers_the_same(self, store):
        moments, _ = busy(store)
        before = [picture(store, m) for m in moments]
        head = store.journal.head()

        summary = store.compact_journal(before=moments[0])

        assert summary.folded > summary.snapshots > 0
        report = store.journal.verify()
        assert report.ok and report.gaps == [] and report.head == head + 1
        assert [picture(store, m) for m in moments] == before

    def test_what_was_folded_is_one_entry_per_memory(self, store):
        moments, ids = busy(store)
        alive = {m.id for m in store.state_at(moments[0])}
        store.compact_journal(before=moments[0])
        entries = list(store.journal.read(include_archives=True))
        snapshots = [e for e in entries if e.op == "snapshot"]
        assert {e.id for e in snapshots} == alive and len(snapshots) == len(alive)
        assert ids["undone"] not in alive
        assert all(e.actor == "compact" and e.before is None for e in snapshots)
        assert entries[len(snapshots)].ts >= moments[0]
        assert entries[-1].op == "compact"

    def test_before_the_line_the_journal_no_longer_knows(self, store):
        moments, ids = busy(store)
        first_write = next(store.journal.read(include_archives=True)).ts
        store.compact_journal(before=moments[0])
        assert store.state_at(first_write) == []
        versions = [e.op for e in store.history(ids["a"])]
        assert versions[0] == "snapshot" and "edit" in versions

    def test_the_numbers_have_no_hole(self, store):
        moments, _ = busy(store)
        store.compact_journal(before=moments[0])
        seqs = [e.seq for e in store.journal.read(include_archives=True)]
        assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))
        assert store.journal.oldest() == seqs[0] > 1


class TestReaders:
    def test_a_reader_inside_the_folded_part_starts_over(self, store):
        moments, _ = busy(store)
        store.compact_journal(before=moments[0])
        oldest = store.journal.oldest()
        assert store.changes(0).reset
        page = store.changes(oldest)
        assert page.reset and page.changes[0].kind == "reset"

    def test_a_reader_past_it_carries_on(self, store):
        moments, _ = busy(store)
        cursor = store.changes(0, limit=5000).next
        store.remember("written before compacting")
        store.compact_journal(before=moments[0])
        page = store.changes(cursor)
        assert not page.reset and [c.kind for c in page.changes] == ["upsert"]

    def test_a_folded_entry_cannot_be_undone(self, store):
        moments, _ = busy(store)
        store.compact_journal(before=moments[0])
        snapshot = next(store.journal.read(include_archives=True))
        count = store.count()
        assert store.undo(snapshot) is False and store.count() == count

    def test_what_was_kept_can_still_be_undone(self, store):
        moments, ids = busy(store)
        store.edit(ids["a"], text="one more version")
        store.compact_journal(before=moments[0])
        last_edit = [e for e in store.journal.read(include_archives=True)
                     if e.op == "edit" and e.id == ids["a"]][-1]
        assert store.undo(last_edit) is True
        assert store.get(ids["a"]).text == "the third version of the plan"


class TestFiles:
    def test_several_archives_become_one(self, tmp_path, store):
        for i in range(3):
            store.remember(f"memory of archive {i}")
            store.journal._rotate()
            time.sleep(1.05)   # archive names go by the second
        cut = pause()
        store.remember("kept as written")
        summary = store.compact_journal(before=cut)
        assert summary.files_removed == 2 and summary.snapshots == 3
        assert len(list((tmp_path / "db").glob("journal-*.log.gz"))) == 1
        assert store.journal.verify().ok and len(store.state_at(time.time())) == 4

    def test_lines_after_the_line_are_kept_byte_for_byte(self, store):
        moments, _ = busy(store)
        lines = [l for l in store.journal.path.read_bytes().splitlines() if l]
        store.compact_journal(before=moments[0])
        archive = next(store.journal.path.parent.glob("journal-*.log.gz"))
        now = gzip.decompress(archive.read_bytes()).splitlines()
        kept = [l for l in lines if json.loads(l)["ts"] >= moments[0]]
        assert kept and now[-len(kept):] == kept

    def test_nothing_older_than_the_line_changes_nothing(self, tmp_path, store):
        store.remember("recent")
        files = sorted(p.name for p in (tmp_path / "db").iterdir())
        size = store.journal.path.stat().st_size
        summary = store.compact_journal(keep_days=30)
        assert summary.folded == 0 and summary.snapshots == 0
        assert sorted(p.name for p in (tmp_path / "db").iterdir()) == files
        assert store.journal.path.stat().st_size == size

    def test_a_second_run_does_nothing(self, store):
        moments, _ = busy(store)
        store.compact_journal(before=moments[0])
        head = store.journal.head()
        archive = next(store.journal.path.parent.glob("journal-*.log.gz"))
        content = archive.read_bytes()
        again = store.compact_journal(before=moments[0])
        assert again.folded == 0 and store.journal.head() == head
        assert archive.read_bytes() == content

    def test_a_later_line_folds_the_earlier_snapshots_in(self, store):
        moments, _ = busy(store)
        store.compact_journal(before=moments[0])
        final = picture(store, moments[2])
        summary = store.compact_journal(before=moments[2])
        assert summary.folded and store.journal.verify().ok
        assert picture(store, time.time() + 1) == final
        ops = {e.op for e in store.journal.read(include_archives=True)}
        assert ops == {"snapshot", "compact"}

    def test_the_archive_keeps_its_age(self, store):
        store.remember("old enough")
        store.journal._rotate()
        archive = next(store.journal.path.parent.glob("journal-*.log.gz"))
        long_ago = time.time() - 40 * 86_400
        os.utime(archive, (long_ago, long_ago))
        store.compact_journal(before=time.time())
        assert abs(archive.stat().st_mtime - long_ago) < 2, "retention goes by age"

    def test_an_interrupted_compaction_is_finished_by_the_next_reader(self, tmp_path, store):
        for i in range(2):
            store.remember(f"memory of archive {i}")
            store.journal._rotate()
            time.sleep(1.05)
        journal = store.journal
        first, second = journal._archives()
        state: dict = {}
        for entry in journal.read(include_archives=True):
            replay(state, entry)
        lines = [JournalEntry(ts=time.time(), op="snapshot", actor="compact", id=mid,
                              before=None, after=row, meta={}, scope=journal.scope,
                              seq=n + 1).to_line().encode().rstrip(b"\n")
                 for n, (mid, row) in enumerate(state.items())]
        tmp = journal._stage(second, lines)
        journal._compact_path.write_text(json.dumps(
            {"v": 1, "target": second.name, "tmp": tmp.name, "remove": [first.name]}))
        spec, _ = sidecar_spec(journal._compact_path.name)
        assert spec.name == "temporary"

        fresh = Journal(journal.path, scope=journal.scope)
        assert [e.op for e in fresh.read(include_archives=True)] == ["snapshot", "snapshot"]
        assert not first.exists() and not tmp.exists() and not journal._compact_path.exists()
        assert fresh.verify().ok

    def test_a_plan_cannot_reach_outside_the_folder(self, tmp_path, store):
        outside = tmp_path / "precious.txt"
        outside.write_text("keep me")
        store.remember("x")
        store.journal._compact_path.write_text(json.dumps(
            {"v": 1, "target": "../precious.txt", "tmp": "../precious.txt",
             "remove": ["../precious.txt", "chroma", "embedder.json"]}))
        list(store.journal.read(include_archives=True))
        assert outside.read_text() == "keep me" and (tmp_path / "db" / "chroma").is_dir()
        assert not store.journal._compact_path.exists()

    def test_damaged_lines_in_the_folded_part_are_dropped(self, store):
        store.remember("before the damage")
        with open(store.journal.path, "ab") as f:
            f.write(b'{"seq":2,"ts":1.0,"op":"remem\n')
        store.remember("after the damage")
        assert not store.journal.verify().ok
        summary = store.compact_journal(before=time.time() + 1)
        assert summary.unreadable == 1 and summary.snapshots == 2
        assert store.journal.verify().ok

    def test_a_file_still_being_compressed_is_left(self, tmp_path, store):
        store.remember("in a file another process is packing")
        store.journal._rotate()
        archive = next((tmp_path / "db").glob("journal-*.log.gz"))
        plain = archive.with_suffix("")
        plain.write_bytes(gzip.decompress(archive.read_bytes()))
        archive.unlink()
        assert store.compact_journal(before=time.time() + 1).folded == 0
        assert plain.exists()


class TestCollectionsAndFormats:
    def test_every_collection_of_the_journal_is_folded_on_its_own(self, tmp_path, store):
        other = make_store(tmp_path / "db" / "chroma", collection="other")
        mine = store.remember("mine, first")
        store.edit(mine.id, text="mine, second")
        theirs = other.remember("theirs, first")
        other.edit(theirs.id, text="theirs, second")
        cut = pause()
        store.compact_journal(before=cut)
        assert [m.text for m in store.state_at(time.time())] == ["mine, second"]
        assert [m.text for m in other.state_at(time.time())] == ["theirs, second"]
        assert [e.op for e in other.journal.read(include_archives=True)] == ["snapshot"]
        assert other.journal.verify().ok
        other.client.close()

    def test_a_nuke_and_scoped_rows(self, store):
        with store.scoped(owner_id="alice"):
            store.remember("alice's")
        with store.scoped(owner_id="bob"):
            kept = store.remember("bob's").id
        with store.scoped(owner_id="alice"):
            store.nuke()
        store.compact_journal(before=time.time() + 1)
        assert [m.id for m in store.state_at(time.time() + 1)] == [kept]
        with store.scoped(owner_id="alice"):
            assert store.state_at(time.time() + 1) == []

    def test_an_encrypted_journal(self, tmp_path):
        s = make_store(tmp_path / "db" / "chroma", encryption_key=generate_key())
        moments, _ = busy(s)
        before = [picture(s, m) for m in moments]
        s.compact_journal(before=moments[0])
        assert s.journal.verify().ok and [picture(s, m) for m in moments] == before
        archive = next((tmp_path / "db").glob("journal-*.log.gz"))
        assert b"version of the plan" not in gzip.decompress(archive.read_bytes())
        s.client.close()

    def test_a_journal_from_before_numbering(self, tmp_path):
        folder = tmp_path / "db"
        folder.mkdir()
        shutil.copy(LEGACY, folder / "journal.log")
        journal = Journal(folder / "journal.log")
        states: dict = {}
        for entry in journal.read(include_archives=True):
            replay(states.setdefault(entry.scope, {}), entry)
        summary = journal.compact(time.time(), replay)
        assert summary.folded and journal.verify().ok
        after: dict = {}
        for entry in journal.read(include_archives=True):
            assert entry.op == "snapshot"
            replay(after.setdefault(entry.scope, {}), entry)
        assert after == {scope: rows for scope, rows in states.items() if rows}


class TestRefusals:
    def test_keep_days_must_make_sense(self, store):
        for bad in (-1, "7", True, None):
            with pytest.raises(ValueError, match="keep_days"):
                store.compact_journal(keep_days=bad)

    def test_not_within_a_scope(self, store):
        with store.scoped(owner_id="alice"):
            with pytest.raises(ScopeError):
                store.compact_journal()

    def test_not_on_a_read_only_store(self, tmp_path, store):
        store.remember("x")
        store.client.close()
        ro = make_store(tmp_path / "db" / "chroma", read_only=True)
        with pytest.raises(ReadOnlyError):
            ro.compact_journal(keep_days=0)
        ro.client.close()

    def test_a_store_without_a_journal(self, tmp_path):
        s = make_store(tmp_path / "quiet" / "chroma", journal_enabled=False)
        s.remember("unjournaled")
        assert s.compact_journal(keep_days=0).folded == 0
        s.client.close()


class TestSurfaces:
    def seed(self, tmp_path):
        s = make_store(tmp_path / "db" / "chroma", collection="ai_houkai")
        a = s.remember("first")
        s.edit(a.id, text="second")
        s.client.close()

    def run(self, tmp_path, *args):
        return CliRunner().invoke(app, ["--store", str(tmp_path / "db" / "chroma"), *args])

    def test_cli(self, tmp_path):
        self.seed(tmp_path)
        assert "Nothing to fold" in self.run(tmp_path, "journal", "compact").stdout
        time.sleep(0.01)
        result = self.run(tmp_path, "journal", "compact", "--keep-days", "0",
                          "--format", "json")
        assert result.exit_code == 0, result.output
        summary = json.loads(result.stdout)
        assert summary["folded"] == 2 and summary["snapshots"] == 1
        assert self.run(tmp_path, "journal", "verify").exit_code == 0
        assert "second" in self.run(tmp_path, "state-at", "now").stdout

    def test_cli_before_and_text_output(self, tmp_path):
        self.seed(tmp_path)
        time.sleep(0.01)
        text = self.run(tmp_path, "journal", "compact", "--before",
                        str(time.time() + 5)).stdout
        assert "Folded 2 entries into 1" in text and "History is whole from" in text

    def test_http(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "db" / "chroma"), collection="compact_http")
        a = store.remember("first")
        store.edit(a.id, text="second")
        server = make_server(port=0, store=store)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            req = Request(f"http://127.0.0.1:{server.server_address[1]}/journal/compact",
                          data=json.dumps({"keep_days": 0}).encode(), method="POST",
                          headers={"Content-Type": "application/json"})
            time.sleep(0.01)
            with urlopen(req) as resp:
                summary = json.loads(resp.read())
            assert summary["folded"] == 2 and summary["snapshots"] == 1
            assert store.journal.verify().ok
        finally:
            server.shutdown()
            server.server_close()
            store.client.close()

    def test_mcp(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "db" / "chroma"))
        monkeypatch.setenv("AI_HOUKAI_COLLECTION", "compact_mcp")
        monkeypatch.setattr(mcp_mod, "_store", None)
        try:
            mcp_mod.remember("first")
            time.sleep(0.01)
            assert mcp_mod.compact_journal(keep_days=0)["snapshots"] == 1
            assert mcp_mod.compact_journal(keep_days=0)["folded"] == 0
        finally:
            if mcp_mod._store is not None:
                mcp_mod._store.client.close()
                mcp_mod._store = None
