"""Tracked ingest: the source ledger, incremental updates and crash recovery."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.http_server import server as http
from ai_houkai.mcp_server import server as mcp_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system import sources as sources_module
from ai_houkai.memory_system.sources import (
    INGEST_REMOTE_MAX_CHUNKS,
    ledger_dir,
)
from ai_houkai.memory_system.store import ReadOnlyError
from ai_houkai.testing import FakeEmbedder

SRC = "text:doc"


def paragraphs(n: int, *, edit: dict[int, str] | None = None) -> list[str]:
    edit = edit or {}
    return [edit.get(i, f"Paragraph number {i} says something about topic {i}.")
            for i in range(n)]


def doc(n: int, **kw) -> str:
    return "\n\n".join(paragraphs(n, **kw))


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.texts: list[str] = []

    def __call__(self, input):  # noqa: A002
        self.texts += list(input)
        return super().__call__(input)


class SpyCollection:
    """Counts collection calls, and optionally fails after N writes."""

    WRITES = {"add", "update", "upsert", "delete"}

    def __init__(self, inner, budget=None):
        self.inner, self.calls, self.budget = inner, [], budget

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            self.calls.append((name, kwargs))
            if name in self.WRITES and self.budget is not None:
                self.budget.spend()
            return attr(*args, **kwargs)
        return call


class Crash(Exception):
    pass


class Budget:
    """Lets N writes through, then "kills the process" at every later one."""

    def __init__(self, n):
        self.left = n

    def spend(self):
        if self.left <= 0:
            raise Crash
        self.left -= 1


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(path=str(tmp_path / "chroma"), collection="docs",
                    embedding_function=CountingEmbedder())
    yield s
    s.client.close()


def rows(store, source=SRC):
    """Live tracked rows as {index: text}, asserting indices are unique."""
    live = [m for m in store._get_all_memories()
            if m.source == source and m.chunk_index >= 0 and not m.superseded_by]
    out = {m.chunk_index: m.text for m in live}
    assert len(out) == len(live), "two live rows share an index"
    return out


def journal_len(store):
    return len(list(store.journal.read()))


def test_a_repeat_ingest_touches_nothing(store):
    first = store.ingest(doc(5), source=SRC)
    assert (first.status, first.added, first.chunk_total) == ("created", 5, 5)
    assert rows(store) == dict(enumerate(paragraphs(5)))
    embedded, journaled = len(store._embed_fn.texts), journal_len(store)
    spy = store.collection = SpyCollection(store.collection)
    again = store.ingest(doc(5), source=SRC)
    assert (again.status, again.kept, again.ids) == ("unchanged", 5, first.ids)
    assert spy.calls == []
    assert len(store._embed_fn.texts) == embedded
    assert journal_len(store) == journaled


def test_chunks_the_store_removed_are_not_filed_again(store):
    """Pruned and consolidated chunks stay gone until asked for."""
    first = store.ingest(doc(6), source=SRC)
    store.forget(first.ids[1])
    summary = store.remember("a summary of paragraph three")
    store.supersede(first.ids[3], summary.id)
    assert store.ingest(doc(6), source=SRC).status == "unchanged"

    changed = store.ingest(doc(6, edit={5: "The last paragraph was rewritten."}), source=SRC)
    assert (changed.added, changed.kept, changed.retired, changed.removed) == (1, 3, 2, 1)
    assert changed.added + changed.kept + changed.retired == changed.chunk_total
    status = store.source_status(SRC)
    assert (status.live, status.retired) == (4, 2)

    back = store.ingest(doc(6, edit={5: "The last paragraph was rewritten."}),
                        source=SRC, restore_missing=True)
    assert (back.added, back.retired) == (2, 0)
    assert set(rows(store)) == set(range(6))


def test_a_different_recipe_rechunks(store):
    text = "One sentence here now. " * 10
    a = store.ingest(text, source=SRC, max_chars=400)
    b = store.ingest(text, source=SRC, max_chars=100)
    assert b.status == "updated" and b.chunk_total > a.chunk_total
    assert store.ingest(text, source=SRC, max_chars=100).status == "unchanged"


def test_a_whitespace_only_edit_replaces_that_chunk(store):
    """`content_hash` would call these the same text."""
    first = store.ingest(doc(4), source=SRC)
    res = store.ingest(doc(4, edit={2: paragraphs(4)[2].replace(" says", "  says")}),
                       source=SRC)
    assert (res.added, res.kept, res.removed) == (1, 3, 1)
    assert "  says" in rows(store)[2]
    assert [i for i in first.ids if i not in res.ids] == [first.ids[2]]


def test_editing_one_paragraph_embeds_one_chunk(store):
    first = store.ingest(doc(40), source=SRC)
    other = store.remember("an unrelated note")
    store.link(first.ids[7], other.id)
    store.recall(paragraphs(40)[7], k=1)
    before = {m.id: m.to_dict() for m in store._get_all_memories()}
    store._embed_fn.texts.clear()
    spy = store.collection = SpyCollection(store.collection)
    res = store.ingest(doc(40, edit={20: "Something else entirely is written here."}),
                       source=SRC)
    assert store._embed_fn.texts == ["Something else entirely is written here."]
    assert [n for n, _ in spy.calls if n in spy.WRITES] == ["add", "delete"]
    after = {m.id: m.to_dict() for m in store._get_all_memories()}
    assert (res.added, res.kept, res.removed) == (1, 39, 1)
    for mid in after.keys() & before.keys():
        assert after[mid] == before[mid]


def test_an_inserted_paragraph_shifts_indices_without_journaling(store):
    first = store.ingest(doc(10), source=SRC)
    n = journal_len(store)
    text = "A brand new opening paragraph goes here.\n\n" + doc(10)
    res = store.ingest(text, source=SRC)
    assert res.ids[1:] == first.ids
    assert rows(store)[0].startswith("A brand new")
    assert rows(store)[10] == paragraphs(10)[9]
    assert journal_len(store) == n + 1
    replayed = store.get_at(first.ids[0], 9e9)
    assert replayed.chunk_index == -1


def test_boilerplate_repeated_in_one_source_is_kept_twice(store):
    text = "\n\n".join(["The same legal footer appears here."] * 2 + [paragraphs(1)[0]])
    assert store.ingest(text, source=SRC).added == 3
    shorter = "\n\n".join(["The same legal footer appears here.", paragraphs(1)[0]])
    res = store.ingest(shorter, source=SRC)
    assert (res.added, res.kept, res.removed) == (0, 2, 1)
    assert set(rows(store)) == {0, 1}


def test_a_source_can_shrink_to_nothing(store):
    store.ingest(doc(3), source=SRC)
    res = store.ingest("tiny", source=SRC)
    assert (res.status, res.chunk_total, res.removed) == ("updated", 0, 3)
    assert rows(store) == {}
    assert store.ingest("tiny", source=SRC).status == "unchanged"


def test_stale_chunks_are_recoverable_and_stay_recovered(store):
    first = store.ingest(doc(3), source=SRC)
    store.ingest(doc(2), source=SRC)
    assert store.get(first.ids[2]) is None
    assert store.trash_restore(first.ids[2]).text == paragraphs(3)[2]
    store.ingest(doc(1), source=SRC)
    assert store.get(first.ids[2]) is not None


def test_stale_keep_detaches(store):
    first = store.ingest(doc(3), source=SRC)
    store.ingest(doc(2), source=SRC, on_stale="keep")
    kept = store.get(first.ids[2])
    assert kept.chunk_index == -1
    store.ingest(doc(1), source=SRC)
    assert store.get(first.ids[2]) is not None
    assert store.forget_source(SRC, dry_run=False) == 1
    assert store.get(first.ids[2]) is not None


def test_stale_supersede_points_at_the_replacement(store):
    first = store.ingest(doc(4), source=SRC)
    res = store.ingest(doc(3, edit={1: "A replacement for paragraph one."}),
                       source=SRC, on_stale="supersede")
    assert store.get(first.ids[1]).superseded_by == res.ids[1]
    assert store.get(first.ids[3]) is None  # nothing at its index: trashed


def test_a_hand_edited_chunk_gives_way_to_the_source(store):
    first = store.ingest(doc(3), source=SRC)
    store.edit(first.ids[1], text="Edited by hand after it was filed.")
    assert store.ingest(doc(3), source=SRC).status == "unchanged"
    res = store.ingest(doc(4), source=SRC)
    assert (res.added, res.removed) == (2, 1)
    assert rows(store) == dict(enumerate(paragraphs(4)))


def test_a_new_type_or_trust_reaches_kept_rows(store):
    first = store.ingest(doc(3), source=SRC)
    res = store.ingest(doc(3), source=SRC, type="semantic", trust="reported")
    assert (res.status, res.added, res.ids) == ("updated", 0, first.ids)
    assert {(store.get(i).type, store.get(i).trust) for i in res.ids} == {
        ("semantic", "reported")}


def test_slices_finish_a_large_source(store):
    seen = []
    for _ in range(5):
        r = store.ingest(doc(100), source=SRC, max_chunks=32)
        seen.append((r.status, r.complete, r.added))
    assert seen == [("created", False, 32), ("resumed", False, 32),
                    ("resumed", False, 32), ("resumed", True, 4), ("unchanged", True, 0)]
    assert rows(store) == dict(enumerate(paragraphs(100)))


def test_dry_run_plans_without_writing(store):
    plan = store.ingest(doc(5), source=SRC, dry_run=True)
    assert (plan.added, plan.ids, plan.dry_run) == (5, [], True)
    assert store.count() == 0 and store.list_sources() == []
    assert not ledger_dir(store.path, "docs").exists()


@pytest.mark.parametrize("bad", [
    {"source": "/etc/passwd"}, {"source": "text:"}, {"source": "http://x"},
    {"chunker": "words"}, {"on_stale": "delete"}, {"max_chars": 0}, {"min_chars": -1},
    {"batch_size": 0}, {"max_chunks": 0}, {"type": "fact"}, {"trust": "sure"},
    {"tags": ["a,b"]},
])
def test_bad_arguments_are_refused_before_any_write(store, bad):
    with pytest.raises(ValueError):
        store.ingest(doc(2), **{"source": SRC, **bad})
    assert store.count() == 0
    assert not list(ledger_dir(store.path, "docs").glob("*.json"))


def test_oversized_text_is_refused(store, monkeypatch):
    monkeypatch.setattr(sources_module, "INGEST_MAX_CHARS", 10)
    with pytest.raises(ValueError, match="limit"):
        store.ingest(doc(1), source=SRC)


def test_nuke_and_recreation_reset_the_ledger(store):
    store.ingest(doc(3), source=SRC)
    store.nuke()
    assert store.ingest(doc(3), source=SRC).added == 3
    store.client.delete_collection("docs")
    again = MemoryStore(path=store.path, collection="docs",
                        embedding_function=CountingEmbedder())
    assert again.ingest(doc(3), source=SRC).added == 3
    again.client.close()


def test_a_read_only_store_reports_but_never_writes(store):
    store.ingest(doc(3), source=SRC)
    store.enter_read_only()
    before = sorted(p.name for p in ledger_dir(store.path, "docs").iterdir())
    assert store.ingest(doc(3), source=SRC).status == "unchanged"
    for call in (lambda: store.ingest(doc(4), source=SRC),
                 lambda: store.ingest(doc(4), source="text:new"),
                 lambda: store.forget_source(SRC, dry_run=False)):
        with pytest.raises(ReadOnlyError):
            call()
    assert sorted(p.name for p in ledger_dir(store.path, "docs").iterdir()) == before


def test_listing_and_forgetting_sources(store):
    store.ingest(doc(3), source="text:a")
    store.ingest(doc(2), source="file:/b")
    assert [s.source for s in store.list_sources()] == ["file:/b", "text:a"]
    assert [s.source for s in store.list_sources(prefix="text:")] == ["text:a"]
    assert store.source_status("text:none") is None
    assert store.forget_source("text:a") == 3
    assert store.count() == 5
    assert store.forget_source("text:a", dry_run=False) == 3
    assert len(store.trash_list()) == 3
    assert store.forget_source("file:/b", dry_run=False, hard=True) == 2
    assert len(store.trash_list()) == 3 and store.list_sources() == []


def _final_state(store):
    status = store.source_status(SRC)
    return rows(store), status.state, status.live, status.chunk_total


# The second version edits, inserts, drops and moves chunks, so its ingest goes
# through every step of the algorithm.
V1 = doc(8)
V2 = "\n\n".join(["An inserted introduction paragraph.", *paragraphs(8)[:3],
                  "Paragraph four was replaced by this one.", *paragraphs(8)[5:7],
                  "And there is a closing paragraph too."])


def _crash_run(tmp_path, monkeypatch, after, *, drop_manifest=False, on_stale="trash"):
    """Ingest V1, die after *after* writes of V2, then run V2 again."""
    store = MemoryStore(path=str(tmp_path / "chroma"), collection="docs",
                        embedding_function=FakeEmbedder())
    store.ingest(V1, source=SRC, batch_size=3)
    real, real_write = store.collection, sources_module.write_json
    budget = Budget(after)
    store.collection = SpyCollection(real, budget)

    def write(*args, **kwargs):
        budget.spend()
        return real_write(*args, **kwargs)

    monkeypatch.setattr(sources_module, "write_json", write)
    crashed = False
    try:
        store.ingest(V2, source=SRC, batch_size=2, on_stale=on_stale)
    except Crash:
        crashed = True
    store.collection = real
    monkeypatch.setattr(sources_module, "write_json", real_write)
    if crashed:
        if drop_manifest:
            store._manifest_path(SRC).unlink(missing_ok=True)
        res = store.ingest(V2, source=SRC, batch_size=2, on_stale=on_stale)
        assert res.complete
        if not drop_manifest and after:
            assert res.status == "resumed"
    state = _final_state(store)
    assert store.ingest(V2, source=SRC).status == "unchanged"
    live = [m for m in store._get_all_memories() if not m.superseded_by]
    assert len(live) == 8, "a duplicate or an orphan was left behind"
    store.client.close()
    return crashed, state


@pytest.mark.parametrize("on_stale", ["trash", "supersede"])
@pytest.mark.parametrize("drop_manifest", [False, True])
def test_a_crash_at_any_write_is_finished_by_the_next_run(
        tmp_path, monkeypatch, drop_manifest, on_stale):
    want = (dict(enumerate(V2.split("\n\n"))), "complete", 8, 8)
    crashes = 0
    for after in range(40):
        crashed, state = _crash_run(tmp_path / str(after), monkeypatch, after,
                                    drop_manifest=drop_manifest, on_stale=on_stale)
        assert state == want, f"crash after {after} writes"
        if not crashed:
            break
        crashes += 1
    else:
        pytest.fail("the ingest never ran to completion")
    assert crashes >= 8


def test_a_corrupt_manifest_is_set_aside_and_rebuilt(store):
    first = store.ingest(doc(4), source=SRC)
    path = store._manifest_path(SRC)
    path.write_text("{ not json")
    res = store.ingest(doc(4), source=SRC)
    assert (res.status, res.added, res.ids) == ("unchanged", 0, first.ids)
    assert list(path.parent.glob("*.corrupt-*"))


def test_an_archive_carries_its_sources(store, tmp_path):
    """For text sources; the transcript case is in test_transcripts."""
    store.ingest(doc(4), source=SRC)
    store.export(str(tmp_path / "a.ahkai"))
    fresh = MemoryStore(path=str(tmp_path / "other" / "chroma"), collection="docs",
                        embedding_function=CountingEmbedder())
    fresh.import_(str(tmp_path / "a.ahkai"))
    assert fresh.ingest(doc(4), source=SRC).status == "unchanged"
    renamed = fresh.import_(str(tmp_path / "a.ahkai"), on_conflict="rename")
    assert renamed.renamed == 4
    assert len(rows(fresh)) == 4
    fresh.client.close()


def cli(tmp_path, *args, ok=True):
    res = CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"),
                                   "--collection", "docs", *args])
    assert (res.exit_code == 0) == ok, res.output
    return res.output


def cli_rows(tmp_path):
    return json.loads(cli(tmp_path, "list", "--format", "json", "--limit", "100"))


def test_cli_tracks_files_and_directories(tmp_path):
    docs = tmp_path / "docs"
    (docs / ".hidden").mkdir(parents=True)
    (docs / ".hidden" / "x.md").write_text(doc(1))
    (docs / "a.md").write_text(doc(3))
    (docs / "b.txt").write_text(doc(2))
    assert "Stored 5 memories." in cli(tmp_path, "ingest", str(docs), "--yes")
    (docs / "a.md").write_text(doc(3, edit={0: "The first paragraph is new now."}))
    out = cli(tmp_path, "ingest", str(docs), "--yes")
    assert "Stored 1 memories." in out and "2 kept" in out
    listed = json.loads(cli(tmp_path, "sources", "list", "--format", "json"))
    assert {s["source"] for s in listed} == {
        f"file:{(docs / n).resolve()}" for n in ("a.md", "b.txt")}
    source = f"file:{(docs / 'a.md').resolve()}"
    assert "Would remove 3" in cli(tmp_path, "sources", "forget", source)
    assert "Trashed 3" in cli(tmp_path, "sources", "forget", source, "--apply", "--yes")
    assert len(cli_rows(tmp_path)) == 2


def test_cli_leaves_old_untracked_rows_until_asked(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text(doc(3))
    cli(tmp_path, "ingest", str(notes), "-s", "ingest:notes.md", "--yes")
    old = {r["id"]: r for r in cli_rows(tmp_path)}
    cli(tmp_path, "ingest", str(notes), "--yes")
    now = {r["id"]: r for r in cli_rows(tmp_path)}
    assert len(now) == 6 and all(now[i] == r for i, r in old.items())
    out = cli(tmp_path, "ingest", str(notes), "--yes", "--adopt-legacy", "ingest:notes.md")
    assert "Trashed 3" in out
    assert not old.keys() & {r["id"] for r in cli_rows(tmp_path)}
    cli(tmp_path, "ingest", str(notes), "-s", "x", "--classify", ok=False)


def test_collections_copy_and_delete_carry_the_ledger(tmp_path):
    notes = tmp_path / "n.md"
    notes.write_text(doc(3))
    cli(tmp_path, "ingest", str(notes), "--yes")
    cli(tmp_path, "collections", "copy", "docs", "docs2", "--yes")
    res = CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"), "--collection", "docs2",
                                   "ingest", str(notes), "--yes"])
    assert "unchanged" in res.output
    cli(tmp_path, "collections", "delete", "docs2", "--yes")
    assert not ledger_dir(tmp_path / "chroma", "docs2").exists()


@pytest.mark.parametrize("surface", ["mcp", "http"])
def test_remote_ingest_never_opens_a_file(tmp_path, monkeypatch, store, surface):
    """A path is stored as text, not read."""
    secret = tmp_path / "secret-file-that-exists.txt"
    secret.write_text("the content that must not be read by anyone")
    monkeypatch.setattr(mcp_server, "_store", store)
    real_open, real_read = builtins.open, Path.read_text

    def guarded(path, *args, **kwargs):
        assert str(path) != str(secret), "the named file was opened"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (
        pytest.fail("read") if self == secret else real_read(self, *a, **k)))
    body = {"text": str(secret), "source": f"file:{secret}", "min_chars": 1}
    if surface == "mcp":
        res = mcp_server.ingest(**body)
    else:
        status, res = http._ingest(store, None, {}, body)
        assert status == 200
    assert res["status"] == "created"
    mem = store.get(res["ids"][0])
    assert mem.text == str(secret) and mem.trust == "reported"


def test_remote_surfaces_cap_one_call(store, monkeypatch):
    monkeypatch.setattr(mcp_server, "_store", store)
    text = doc(INGEST_REMOTE_MAX_CHUNKS + 10)
    first = mcp_server.ingest(text, SRC, max_chunks=10_000)
    assert (first["complete"], first["added"]) == (False, INGEST_REMOTE_MAX_CHUNKS)
    assert http._ingest(store, None, {}, {"text": text, "source": SRC})[1]["complete"]
    assert "error" in mcp_server.ingest("x", "no-scheme")
    assert mcp_server.list_sources("text:")[0]["live"] == INGEST_REMOTE_MAX_CHUNKS + 10
    assert http._sources(store, None, {"prefix": ["file:"]}, None)[1] == {"sources": []}
    assert mcp_server.forget_source(SRC)["would_remove"] == INGEST_REMOTE_MAX_CHUNKS + 10
    assert http._forget_source(store, None, {}, {"source": SRC, "dry_run": False})[1][
        "removed"] == INGEST_REMOTE_MAX_CHUNKS + 10
