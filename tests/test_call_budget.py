"""How many requests an operation may make.

Embedding and database calls are what an operation costs, in time and, with a
hosted embedder, in money. Each test counts them at two sizes: the number must
not grow with the number of memories involved.
"""
from __future__ import annotations

from collections import Counter

import pytest

from ai_houkai.memory_system import DecayEngine, ExpandSpec, MemoryStore
from ai_houkai.testing import FakeEmbedder

WRITES = ("add", "update", "upsert", "delete")


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list[str]] = []

    def __call__(self, input):  # noqa: A002 - Chroma's parameter name
        self.calls.append(list(input))
        return super().__call__(input)


class Budget:
    """A store whose collection and embedder calls are counted."""

    def __init__(self, path, monkeypatch) -> None:
        self.embedder = CountingEmbedder()
        self.store = MemoryStore(path=path, embedding_function=self.embedder)
        self.db: Counter[str] = Counter()
        cls = type(self.store.collection)
        for name in ("get", "query", *WRITES):
            monkeypatch.setattr(cls, name, self._counted(name, getattr(cls, name)))

    def _counted(self, name, real):
        def call(collection, *args, **kwargs):
            self.db[name] += 1
            return real(collection, *args, **kwargs)
        return call

    def spent(self, operation) -> dict[str, int]:
        self.db.clear()
        self.embedder.calls.clear()
        operation()
        return {**self.db, "embed": len(self.embedder.calls)}


@pytest.fixture
def budget(tmp_path, monkeypatch):
    return Budget(tmp_path / "store", monkeypatch)


def _items(n: int, label: str) -> list[dict]:
    return [{"text": f"{label} fact number {i} about subsystem {label}{i}"} for i in range(n)]


def _fill(store, n: int, label: str) -> list[str]:
    return [m.id for m in store.remember_many(_items(n, label))]


@pytest.mark.parametrize("policy", ["warn", "supersede", "raise"])
def test_a_conflict_checked_write_embeds_its_text_once(budget, policy):
    _fill(budget.store, 5, "seed")
    spent = budget.spent(lambda: budget.store.remember("a brand new fact", on_conflict=policy))
    assert spent == {"add": 1, "query": 1, "embed": 1}


@pytest.mark.parametrize("n", [3, 40])
def test_a_batch_write_is_one_request_of_each_kind(budget, n):
    store = budget.store
    _fill(store, 5, "seed")
    assert budget.spent(lambda: store.remember_many(
        _items(n, "conf"), on_conflict="supersede")) == {"add": 1, "query": 1, "embed": 1}
    assert budget.spent(lambda: store.remember_many(
        _items(n, "idem"), idempotent=True)) == {"add": 1, "get": 1, "embed": 1}
    assert budget.spent(lambda: store.remember_many(
        _items(n, "idem"), idempotent=True)) == {"get": 1, "update": 1, "embed": 0}


@pytest.mark.parametrize("n", [3, 20])
def test_a_checkpoint_is_one_request_of_each_kind(budget, n):
    _fill(budget.store, 5, "seed")
    spent = budget.spent(lambda: budget.store.checkpoint(_items(n, "note")))
    assert spent == {"get": 1, "query": 1, "add": 1, "embed": 1}


def test_auto_context_embeds_its_angles_together(budget):
    _fill(budget.store, 10, "seed")
    spent = budget.spent(lambda: budget.store.auto_context_pack(
        "fix the cache eviction in the parcel router, then update the ledger export "
        "and check the token refresh"))
    assert spent["query"] > 1, "the task must fan out for this to mean anything"
    assert spent["embed"] == 1
    assert spent["update"] == 1


@pytest.mark.parametrize("n", [3, 30])
def test_bulk_removal_does_not_go_row_by_row(budget, n):
    store = budget.store
    ids = _fill(store, n, "gone")
    assert budget.spent(lambda: store.forget_many(ids)) == {"get": 2, "delete": 1, "embed": 0}
    ids = _fill(store, n, "trashed")
    assert budget.spent(lambda: store.trash_many(ids)) == {"get": 2, "delete": 1, "embed": 0}
    _fill(store, n, "weak")
    spent = budget.spent(lambda: DecayEngine(store, min_score=2.0).prune(dry_run=False))
    assert store.count() == 0
    assert spent == {"get": 3, "delete": 1, "embed": 0}


@pytest.mark.parametrize("n", [3, 30])
def test_a_tag_rename_is_one_read_and_one_write(budget, n):
    budget.store.remember_many([{**item, "tags": ["old"]} for item in _items(n, "tagged")])
    spent = budget.spent(lambda: budget.store.rename_tag("old", "new"))
    assert spent == {"get": 1, "update": 1, "embed": 0}


@pytest.mark.parametrize("n", [3, 30])
def test_a_graph_walk_reads_once_per_hop_not_per_node(budget, n):
    store = budget.store
    hub, *leaves = _fill(store, n + 1, "node")
    for leaf in leaves:
        store.link(hub, leaf, "related")
    found: list = []
    assert budget.spent(lambda: found.extend(
        store.neighbors(hub, direction="out")))["get"] == 2
    assert len(found) == n
    # both: one pass for incoming edges, the start, and the one hop's nodes
    assert budget.spent(lambda: store.neighbors(hub, depth=2))["get"] == 3
    assert budget.spent(lambda: store.subgraph([hub], depth=2))["get"] == 2
    assert budget.spent(lambda: store.recall(
        "node fact", k=2, expand=ExpandSpec(depth=1, cap=n))).get("get", 0) <= 1


@pytest.mark.parametrize("lines", [40, 400])
def test_removing_a_source_does_not_go_chunk_by_chunk(budget, lines):
    store = budget.store
    text = "\n\n".join(f"Paragraph {i} describes component {i} in some detail."
                       for i in range(lines))
    store.ingest(text, source="text:doc", max_chars=200)
    spent = budget.spent(lambda: store.forget_source("text:doc", dry_run=False))
    assert spent["delete"] == 1
    assert spent["get"] <= 3


def test_a_page_of_recent_memories_loads_only_its_own_texts(budget, monkeypatch):
    store = budget.store
    _fill(store, 30, "seed")
    loaded = []
    real = type(store.collection).get

    def spy(collection, *args, **kwargs):
        res = real(collection, *args, **kwargs)
        loaded.append(len(res["documents"] or ()))
        return res

    monkeypatch.setattr(type(store.collection), "get", spy)
    page = store.list_recent(4)
    assert len(page) == 4 and all(m.text for m in page)
    assert sum(loaded) == 4


def test_every_row_of_a_bulk_removal_can_be_undone_alone(budget):
    store = budget.store
    ids = _fill(store, 3, "gone")
    store.forget_many(ids)
    entries = [e for e in store.journal.tail(20) if e.op == "forget"]
    assert {e.id for e in entries} == set(ids)
    assert store.undo(next(e for e in entries if e.id == ids[1]))
    assert store.get(ids[1]) is not None and store.get(ids[0]) is None


@pytest.mark.parametrize("remove", ["trash_many", "forget_many"])
def test_a_row_removed_with_its_superseder_comes_back_visible(budget, remove):
    store = budget.store
    old, new = _fill(store, 2, "chain")
    store.supersede(old, new)
    getattr(store, remove)([new, old])
    if remove == "trash_many":
        assert store.trash_restore(old) is not None
    else:
        assert store.undo(next(e for e in store.journal.tail(20)
                               if e.op == "forget" and e.id == old))
    assert store.get(old).superseded_by == ""
    assert [m.id for m in store.list_recent(5)] == [old]


def test_a_survivor_is_released_when_its_superseder_goes_in_bulk(budget):
    store = budget.store
    old, new, other = _fill(store, 3, "chain")
    store.supersede(old, new)
    store.forget_many([other, new])
    assert store.get(old).superseded_by == ""


def test_a_checkpoint_matches_its_own_earlier_items(budget):
    same = "the deploy needs two approvals"
    result = budget.store.checkpoint([{"text": same}, {"text": ""}, {"text": same}])
    assert result.added == 1 and result.duplicates == 1
    assert result.ids == [result.ids[0]] * 2
    assert [e["index"] for e in result.errors] == [1]
    assert budget.store.count() == 1


def test_get_many_keeps_the_order_asked_for(budget):
    a, b, c = _fill(budget.store, 3, "seed")
    assert list(budget.store.get_many([c, "missing", a, c])) == [c, a]
    assert budget.store.get_many([]) == {}
