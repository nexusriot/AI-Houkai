"""How many requests an operation may make.

Embedding and database calls are what an operation costs, in time and, with a
hosted embedder, in money. Each test counts them at two sizes: the number must
not grow with the number of memories involved.
"""
from __future__ import annotations

import random
from collections import Counter

import pytest

from ai_houkai import embed
from ai_houkai.embed import EmbeddingError, EmbeddingRefused, OpenAICompatibleEmbedder
from ai_houkai.eval import EvalCase, evaluate
from ai_houkai.memory_system import (DecayEngine, ExpandSpec, Memory, MemoryStore,
                                     ReflectionEngine, reflection)
from ai_houkai.testing import FakeEmbedder, make_store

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


def _row_spy(store, monkeypatch) -> list[int]:
    rows: list[int] = []
    real = type(store.collection).get

    def spy(collection, *args, **kwargs):
        res = real(collection, *args, **kwargs)
        rows.append(len(res["ids"]))
        return res

    monkeypatch.setattr(type(store.collection), "get", spy)
    return rows


def test_the_newest_page_does_not_read_the_whole_store(budget, monkeypatch):
    store = budget.store
    _fill(store, 300, "seed")
    newest = [store.remember(f"note {i} written last").id for i in range(5)]
    rows = _row_spy(store, monkeypatch)
    assert {m.id for m in store.list_recent(5)} == set(newest)
    assert sum(rows) < 60  # of 305
    rows.clear()
    store.list_recent(5)
    assert sum(rows) <= 20, "a store known to be big is not measured again"


def test_the_newest_page_after_a_big_store_became_small(budget):
    store = budget.store
    _fill(store, 60, "seed")
    assert len(store.list_recent(5)) == 5
    kept = store.list_recent(60)[-3:]
    for m in store.list_recent(60)[:-3]:
        store.forget(m.id)
    assert {m.id for m in store.list_recent(5)} == {m.id for m in kept}


def _set_dates(store, dates) -> None:
    """Give the rows, in insertion order, these creation dates."""
    res = store.collection.get(include=["metadatas"])
    for meta, date in zip(res["metadatas"], dates):
        meta["created_at"] = date
    store.collection.update(ids=res["ids"], metadatas=res["metadatas"])


@pytest.mark.parametrize("dates", [
    [1000.0 + i for i in range(200)],                              # as written
    [2000.0 - i for i in range(200)],                              # newest first
    [5000.0 + i for i in range(150)] + [10.0 + i for i in range(50)],  # old import last
    [1000.0 + (i * 7919) % 200 for i in range(200)],               # shuffled
    [1000.0 + i // 40 for i in range(200)],                        # many equal
], ids=["ordered", "reversed", "import", "shuffled", "ties"])
@pytest.mark.parametrize("hidden", ["superseded_by", "expires_at"])
def test_the_newest_page_equals_a_full_scan(budget, dates, hidden):
    store = budget.store
    _fill(store, 200, "seed")
    _set_dates(store, dates)
    res = store.collection.get(include=["metadatas"])
    for i, meta in enumerate(res["metadatas"]):
        if i % 3 == 0:
            meta[hidden] = "other" if hidden == "superseded_by" else 1.0
    store.collection.update(ids=res["ids"], metadatas=res["metadatas"])
    for limit in (0, 1, 7, 20, 60):
        everything = store.list_recent(100_000)[:limit]
        assert store.list_recent(limit) == everything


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


def _export_of(tmp_path, n: int):
    source = make_store(tmp_path / "source")
    for i in range(n):
        source.remember(f"archived note {i}")
    path = tmp_path / "notes.ahkai"
    source.export(path, include_vectors=False)
    return path


def test_an_import_stops_when_the_embedder_is_down(tmp_path, monkeypatch):
    """It asked once more for every row, then called itself a success."""
    path, asked = _export_of(tmp_path, 30), []

    def post(*args):
        asked.append(1)
        raise EmbeddingError("http://embedder unreachable: refused")

    monkeypatch.setattr(embed, "_post_json", post)
    target = MemoryStore(str(tmp_path / "target"),
                         embedding_function=OpenAICompatibleEmbedder("", "m", "http://embedder"))
    with pytest.raises(EmbeddingError):
        target.import_(path)
    assert len(asked) == 1


def test_an_import_leaves_out_only_the_text_the_embedder_refuses(tmp_path, monkeypatch):
    path = _export_of(tmp_path, 5)

    def post(url, payload, headers, timeout):
        if any("note 3" in text for text in payload["input"]):
            raise EmbeddingRefused("too long")
        return {"data": [{"index": i, "embedding": [1.0, float(i), 2.0]}
                         for i in range(len(payload["input"]))]}

    monkeypatch.setattr(embed, "_post_json", post)
    target = MemoryStore(str(tmp_path / "target"),
                         embedding_function=OpenAICompatibleEmbedder("", "m", "http://embedder"))
    summary = target.import_(path)
    assert (summary.imported, len(summary.errors)) == (4, 1)


def test_an_evaluation_embeds_its_questions_together(budget, monkeypatch):
    store = budget.store
    _fill(store, 5, "seed")
    calls: list[int] = []
    real = type(store._chroma_ef).__call__

    def spy(self, input):  # noqa: A002 — Chroma's own argument name
        calls.append(len(input))
        return real(self, input)

    monkeypatch.setattr(type(store._chroma_ef), "__call__", spy)
    cases = [EvalCase(query=f"evaluation question {i}", relevant_ids=["x"]) for i in range(40)]
    result = evaluate(store, cases)
    assert result.n == 40 and sum(calls) <= 40 and len(calls) <= 2


def test_reflection_can_summarise_clusters_already_found(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    for i in range(6):
        store.remember("the nightly job failed again", type="episodic")
        store.remember(f"unrelated {i * 991} thing", type="episodic")
    engine = ReflectionEngine(store, similarity_threshold=0.9)
    groups = engine.clusters()
    plain = [m.text for m in engine.reflect(dry_run=True)]
    assert groups and plain
    monkeypatch.setattr(engine, "_cluster", lambda *a: pytest.fail("clustered twice"))
    assert [m.text for m in engine.reflect(dry_run=True, groups=groups)] == plain


@pytest.mark.parametrize("threshold", [-1.0, 0.0, 0.3, 0.75])
def test_clusters_are_the_same_without_numpy(tmp_path, monkeypatch, threshold):
    rng = random.Random(4)
    vectors = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(60)] + [[0.0] * 6]
    engine = ReflectionEngine(make_store(tmp_path), similarity_threshold=threshold)
    mems = [Memory(id=str(i), text="t", type="episodic", polarity=rng.choice([-1, 0, 0, 1]),
                   importance=rng.random()) for i in range(len(vectors))]
    fast = engine._cluster(mems, vectors)
    monkeypatch.setattr(reflection, "_np", None)
    assert engine._cluster(mems, vectors) == fast
