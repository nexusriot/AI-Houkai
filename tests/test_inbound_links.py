"""Incoming links kept on the row they point at."""

from __future__ import annotations

import json
import random

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.maintenance.scheduler import MaintenanceScheduler
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system import link_index
from ai_houkai.memory_system.journal import JournalEntry
from ai_houkai.memory_system.link_index import link_index_path
from ai_houkai.memory_system.models import LINK_RELS, Link, parse_inbound
from ai_houkai.testing import FakeEmbedder


def _open(tmp_path, name="store", **kw) -> MemoryStore:
    return MemoryStore(path=str(tmp_path / name), collection="links",
                       embedding_function=FakeEmbedder(), **kw)


@pytest.fixture()
def linked(tmp_path):
    store = _open(tmp_path)
    yield store
    store.client.close()


def _edges(pairs) -> set:
    return {(m.id, rel) for m, rel in pairs}


def _assert_right(store: MemoryStore) -> None:
    """What is stored is what the links say, row by row."""
    scan = store._incoming_scan()
    res = store.collection.get(include=["metadatas"])
    assert store._links_indexed()
    for mid, meta in zip(res["ids"], res["metadatas"]):
        assert not meta.get("links_in_overflow")
        assert {(e.src, e.rel) for e in parse_inbound(meta)} == set(scan.get(mid, ())), mid
    assert store.links_reindex(check=True).differing == []


@pytest.fixture()
def no_scan(monkeypatch):
    """Fails a test that reads the collection without saying which rows."""
    def watch(store):
        real = type(store.collection).get

        def get(self, ids=None, where=None, limit=None, **kw):
            assert ids is not None or where is not None or limit is not None, "full scan"
            return real(self, ids=ids, where=where, limit=limit, **kw)
        monkeypatch.setattr(type(store.collection), "get", get)
    return watch


def _step(store: MemoryStore, rng: random.Random, i: int, tmp_path) -> None:
    ids = store.collection.get(include=[])["ids"]
    op = rng.choice(["remember"] * 3 + ["link"] * 6 + [
        "unlink", "supersede", "restore", "forget", "trash", "trash_restore", "merge",
        "edit", "refresh", "undo", "undo", "forget_many", "import"])
    if op == "remember" or len(ids) < 4:
        store.remember(f"memory number {i}")
        return
    a, b = rng.sample(ids, 2)
    if op == "link":
        store.link(a, b, rng.choice(LINK_RELS))
    elif op == "unlink":
        links = [(m.id, lnk) for m in store.get_many(ids).values() for lnk in m.links]
        if links:
            src, lnk = rng.choice(links)
            store.unlink(src, lnk.to, rng.choice([lnk.rel, None]))
    elif op in ("supersede", "merge"):
        try:
            getattr(store, op)(a, b)
        except ValueError:
            pass
    elif op == "restore":
        store.restore(a)
    elif op == "forget":
        store.forget(a)
    elif op == "forget_many":
        store.forget_many([a, b])
    elif op == "trash":
        store.trash(a)
    elif op == "trash_restore":
        if entries := store.trash_list():
            store.trash_restore(rng.choice(entries).memory_id)
    elif op == "edit":
        store.edit(a, text=f"edited {i}")
    elif op == "refresh":
        store._refresh_links(a, [b])
    elif op == "undo":
        store.undo(rng.choice(store.journal.tail(12)))
    elif rng.random() < 0.3:
        archive = str(tmp_path / "again.ahkai")
        if rng.random() < 0.5 or not (tmp_path / "again.ahkai").exists():
            store.export(archive)
        else:
            store.import_(archive, on_conflict=rng.choice(["skip", "overwrite", "rename"]))


@pytest.mark.parametrize("seed", range(10))
def test_the_index_follows_any_sequence_of_changes(linked, tmp_path, seed):
    rng = random.Random(seed)
    for i in range(100):
        _step(linked, rng, i, tmp_path)
        if i % 25 == 24:
            _assert_right(linked)


def test_reads_do_not_scan_an_indexed_collection(linked, no_scan):
    a, b, c, d = (linked.remember(t).id for t in ("one", "two", "three", "four"))
    linked.link(a, b, "refines")
    linked.link(b, c, "related")
    linked.link(d, c, "example_of")
    no_scan(linked)
    assert _edges(linked.neighbors(c, direction="in")) == {(b, "related"), (d, "example_of")}
    assert _edges(linked.neighbors(b)) == {(a, "refines"), (c, "related")}
    assert linked.find_path(a, d) == [(a, ""), (b, "refines"), (c, "related"), (d, "example_of")]
    graph = linked.subgraph([c], depth=2, direction="in")
    assert set(graph.edges) == {(b, c, "related"), (d, c, "example_of"), (a, b, "refines")}
    linked.merge(a, c)
    assert _edges(linked.neighbors(a, direction="in")) == {(b, "related"), (d, "example_of")}


def test_subgraph_directions(linked):
    a, b, c = (linked.remember(t).id for t in ("one", "two", "three"))
    linked.link(a, b)
    linked.link(b, c)
    assert linked.subgraph([b]).edges == [(b, c, "related")]
    assert linked.subgraph([b], direction="in").edges == [(a, b, "related")]
    assert set(linked.subgraph([b], direction="both").nodes) == {a, b, c}
    with pytest.raises(ValueError):
        linked.subgraph([b], direction="sideways")


def _random_graph(store: MemoryStore, seed: int, n: int = 25, edges: int = 32) -> list[str]:
    rng = random.Random(seed)
    ids = [m.id for m in store.remember_many([f"node {i}" for i in range(n)])]
    for _ in range(edges):
        store.link(*rng.sample(ids, 2), rng.choice(LINK_RELS))
    return ids


@pytest.mark.parametrize("seed", range(4))
def test_an_unindexed_collection_gives_the_same_answers(linked, seed):
    ids = _random_graph(linked, seed)
    rng = random.Random(seed)
    pairs = [rng.sample(ids, 2) for _ in range(40)]

    def answers():
        return ([{m.id for m, _ in linked.neighbors(i, depth=2)} for i in ids],
                [sorted((m.id, r) for m, r in linked.neighbors(i, direction="in")) for i in ids],
                [len(linked.find_path(*p, max_depth=4)) for p in pairs])
    indexed = answers()
    for path in (linked.find_path(*p) for p in pairs):
        for (x, _), (y, rel) in zip(path, path[1:]):
            links = [(m.id, lnk.to) for m in linked.get_many([x, y]).values()
                     for lnk in m.links if lnk.rel == rel]
            assert (x, y) in links or (y, x) in links
    linked._links_record_path.unlink()
    assert answers() == indexed


def test_a_path_takes_few_reads(linked, monkeypatch):
    ids = [m.id for m in linked.remember_many([f"step {i}" for i in range(7)])]
    for a, b in zip(ids, ids[1:]):
        linked.link(a, b)
    calls = []
    real = type(linked.collection).get
    monkeypatch.setattr(type(linked.collection), "get",
                        lambda self, *a, **k: calls.append(k) or real(self, *a, **k))
    assert [i for i, _ in linked.find_path(ids[0], ids[6])] == ids
    assert linked.find_path(ids[0], ids[6], max_depth=5) == []
    assert len(calls) <= 12


def test_an_old_collection_is_scanned_until_it_is_indexed(tmp_path):
    store = _open(tmp_path)
    a, b = store.remember("one").id, store.remember("two").id
    # Left as a version without the index would have it.
    store._links_record_path.unlink()
    store.link(a, b)
    assert "links_in" not in store.collection.get(ids=[b])["metadatas"][0]
    assert _edges(store.neighbors(b, direction="in")) == {(a, "related")}
    assert store.links_status()["indexed"] is False
    assert not store.links_reindex(check=True).built
    first = store.links_reindex()
    assert first.built and first.edges == 1 and first.differing == [b]
    assert store.links_reindex().differing == []
    assert store.links_status() == {"indexed": True, "edges": 1, "overflowed": 0}
    store.client.close()


def test_check_finds_a_damaged_list(linked):
    a, b = linked.remember("one").id, linked.remember("two").id
    linked.link(a, b)
    linked._rows_patch({b: {"links_in": '[{"from":"nobody","rel":"related"}]'}})
    assert linked.links_reindex(check=True).differing == [b]
    assert linked.links_reindex(check=True).differing == [b]  # checking repairs nothing
    linked.links_reindex()
    _assert_right(linked)


@pytest.mark.parametrize("op, after, stale", [
    ("link", None, True), ("forget", None, True), ("export", None, False),
    ("remember", {"links": []}, False),
    ("remember", {"links": [{"to": "x", "rel": "related"}]}, True)])
def test_writes_by_an_older_version_are_noticed(tmp_path, op, after, stale, caplog):
    store = _open(tmp_path)
    store.remember("one")
    entry = JournalEntry(ts=store.journal.tail(1)[0].ts + 60, op=op, actor="lib", id="x",
                         before=None, after=after, meta={}, scope=store.journal.scope)
    with open(store.journal.path, "a", encoding="utf-8") as f:
        f.write(entry.to_line())
    store.client.close()
    again = _open(tmp_path)
    assert again.links_status()["indexed"] is not stale
    assert ("out of date" in caplog.text) is stale
    again.client.close()


def test_an_unclean_exit_and_a_read_only_store(tmp_path, monkeypatch):
    store = _open(tmp_path)
    store.remember("one")
    store.client.close()
    record = link_index_path(store.path, "links")
    monkeypatch.setattr(link_index.inflight, "abandoned", lambda *a: [record])
    reader = _open(tmp_path, read_only=True)
    assert reader.links_status()["indexed"] is False
    assert record.exists()  # not a reader's to remove
    reader.client.close()
    assert _open(tmp_path).links_status()["indexed"] is False
    assert not record.exists()


def test_the_record_moves_forward_so_that_opening_stays_cheap(tmp_path, monkeypatch):
    store = _open(tmp_path)
    store.remember_many([f"row {i}" for i in range(20)])
    store.client.close()
    monkeypatch.setattr(link_index, "_RECHECK_AFTER", 5)
    _open(tmp_path).client.close()
    record = json.loads(link_index_path(store.path, "links").read_text())
    assert record["checked_seq"] == 20 and record["built_seq"] == 0


def test_a_failed_update_costs_the_index_and_not_the_link(linked, monkeypatch):
    a, b = linked.remember("one").id, linked.remember("two").id

    def fail(*args, **kwargs):
        raise RuntimeError("database is locked")
    with monkeypatch.context() as m:
        m.setattr(linked, "_apply_edges", fail)
        linked.link(a, b)
    assert not linked.links_status()["indexed"]
    assert _edges(linked.neighbors(b, direction="in")) == {(a, "related")}


def test_a_row_with_very_many_links_is_scanned_for(linked, monkeypatch):
    monkeypatch.setattr(link_index, "INBOUND_CAP", 20)
    hub = linked.remember("hub").id
    others = [m.id for m in linked.remember_many([f"spoke {i}" for i in range(26)])]
    linked._add_links([(o, hub) for o in others[:20]], "related")
    assert linked.links_status()["overflowed"] == 0
    linked._add_links([(o, hub) for o in others[20:]], "related")
    assert linked.links_status()["overflowed"] == 1
    assert linked.collection.get(ids=[hub])["metadatas"][0]["links_in"] == ""
    assert _edges(linked.neighbors(hub, direction="in")) == {(o, "related") for o in others}
    linked._remove_links([(o, hub) for o in others[:20]], "related")
    assert len(linked.neighbors(hub, direction="in")) == 6
    linked.links_reindex()
    assert linked.links_status() == {"indexed": True, "edges": 6, "overflowed": 0}


def test_an_edit_can_be_undone_after_somebody_links_to_it(linked):
    a, b = linked.remember("before").id, linked.remember("other").id
    linked.edit(a, text="after")
    entry = linked.journal.tail(1)[0]
    linked.link(b, a)
    assert linked.undo(entry) is True
    assert linked.get(a).text == "before"
    _assert_right(linked)


def test_a_stale_copy_does_not_erase_incoming_links(linked):
    a, b = linked.remember("one"), linked.remember("two")
    stale = linked.get(b.id)
    linked.link(a.id, b.id)
    stale.tags = ["late"]
    linked._rows_update([stale])
    _assert_right(linked)


def test_nothing_derived_leaves_in_snapshots(linked, tmp_path):
    a, b = linked.remember("one"), linked.remember("two")
    linked.link(a.id, b.id)
    mem = linked.get(b.id)
    assert [(e.src, e.rel) for e in mem.inbound] == [(a.id, "related")]
    assert not {"inbound", "links_in", "stored_links"} & {*mem.to_dict(), *mem.to_metadata()}
    mem.links.append(Link(to=a.id, rel="related"))
    assert (a.id, "related") not in mem.stored_links


def test_import_into_an_empty_store_and_rebuilding_vectors(linked, tmp_path):
    _random_graph(linked, 3)
    linked.export(str(tmp_path / "all.ahkai"))
    linked.rebuild_vectors()
    _assert_right(linked)
    target = _open(tmp_path, "target")
    target.import_(str(tmp_path / "all.ahkai"))
    _assert_right(target)
    target.nuke()
    assert target.links_status() == {"indexed": True, "edges": 0, "overflowed": 0}
    target.client.close()


def test_a_store_that_was_not_indexed_stays_so_after_an_import(linked, tmp_path):
    linked.remember("one")
    linked.export(str(tmp_path / "all.ahkai"))
    linked._links_record_path.unlink()
    linked.import_(str(tmp_path / "all.ahkai"), on_conflict="rename")
    assert not linked.links_status()["indexed"]


@pytest.mark.parametrize("wanted", [True, False])
def test_maintenance_indexes_once(linked, tmp_path, wanted):
    a, b = linked.remember("one").id, linked.remember("two").id
    linked.link(a, b)
    linked._links_record_path.unlink()
    scheduler = MaintenanceScheduler(linked, state_path=str(tmp_path / "m.json"),
                                     links_reindex=wanted)
    result = scheduler.tick()
    assert result.links_indexed == (1 if wanted else None)
    assert ("link index built (1)" in result.summary()) is wanted
    assert scheduler.tick().links_indexed is None


def test_cli(linked):
    a, b = linked.remember("one").id, linked.remember("two").id
    linked.link(a, b)

    def run(*args):
        return CliRunner().invoke(app, ["--store", linked.path, "--collection", "links", *args])
    assert run("links", "reindex", "--check").exit_code == 0
    linked._links_record_path.unlink()
    assert run("links", "reindex", "--check").exit_code == 1
    built = run("links", "reindex")
    assert built.exit_code == 0 and "Indexed 1 link(s)" in built.stdout
    linked._rows_patch({b: {"links_in": ""}})
    assert run("links", "reindex", "--check").exit_code == 1
