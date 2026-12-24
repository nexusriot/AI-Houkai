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
from ai_houkai.cli import output
from ai_houkai.embed import EmbeddingError, EmbeddingRefused, OpenAICompatibleEmbedder
from ai_houkai.eval import EvalCase, evaluate
from ai_houkai.memory_system import (DecayEngine, ExpandSpec, Memory, MemoryStore,
                                     ReflectionEngine, journal, recall, reflection, textmath)
from ai_houkai.memory_system.textmath import _cosine_sim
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
    # both: a row lists its incoming links too, so nothing more is read
    assert budget.spent(lambda: store.neighbors(hub, depth=2))["get"] == 2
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


def _locks(monkeypatch) -> list[str]:
    taken: list[str] = []
    real = journal.exclusive_lock
    monkeypatch.setattr(journal, "exclusive_lock",
                        lambda path, **kw: (taken.append(path.name), real(path, **kw))[1])
    return taken


@pytest.mark.parametrize("n", [3, 40])
def test_a_bulk_write_takes_the_journal_lock_once(budget, monkeypatch, n):
    store = budget.store
    locks = _locks(monkeypatch)
    ids = _fill(store, n, "row")
    assert len(locks) == 1
    store.feedback(ids, "helpful")
    assert len(locks) == 2
    store.rename_tag("none", "other")
    store.forget_many(ids)
    assert len(locks) == 3
    assert [e.op for e in store.journal.tail(3 * n)].count("forget") == n


@pytest.mark.parametrize("n", [1, 30])
def test_links_are_written_with_the_ends_they_point_at(budget, n):
    store = budget.store
    new, *old = _fill(store, n + 1, "chain")
    assert budget.spent(lambda: store._supersede_pairs([(i, new) for i in old])) == {
        "get": 2, "update": 1, "embed": 0}
    a, b = _fill(store, 2, "pair")
    assert budget.spent(lambda: store.link(a, b)) == {"get": 2, "update": 1, "embed": 0}
    assert budget.spent(lambda: store.unlink(a, b)) == {"get": 2, "update": 1, "embed": 0}


@pytest.mark.parametrize("n", [3, 40])
def test_bringing_a_row_back_reads_only_rows_with_links(budget, monkeypatch, n):
    store = budget.store
    a, b, *_ = _fill(store, n, "row")
    store.link(a, b)
    rows = []
    cls = type(store.collection)
    real = cls.get
    monkeypatch.setattr(cls, "get", lambda self, *args, **kw: (
        got := real(self, *args, **kw), rows.append(len(got["ids"])))[0])
    store.trash(b)
    rows.clear()
    assert store.trash_restore(b)
    assert sum(rows) <= 3
    store.forget(b)
    entry = next(e for e in store.journal.tail(5) if e.op == "forget")
    rows.clear()
    assert store.undo(entry)
    assert sum(rows) <= 3
    assert [m.id for m, _ in store.neighbors(b, direction="in")] == [a]


@pytest.mark.parametrize("items", [0, 4])
def test_a_checkpoint_embeds_its_diary_entry_with_the_items(budget, items):
    store = budget.store
    spent = budget.spent(lambda: store.checkpoint(
        _items(items, "note"), diary={"agent": "x", "entry": "what happened"}))
    assert spent["embed"] == spent["add"] == 1
    assert store.count() == items + 1


def test_undoing_an_edit_embeds_only_a_changed_text(budget):
    store = budget.store
    (mid,) = _fill(store, 1, "row")
    store.edit(mid, importance=0.9)
    assert budget.spent(lambda: store.undo(store.journal.tail(1)[0]))["embed"] == 0
    store.edit(mid, text="another text")
    assert budget.spent(lambda: store.undo(store.journal.tail(1)[0]))["embed"] == 1


@pytest.mark.parametrize("n", [3, 40])
def test_an_import_looks_for_collisions_in_one_read(budget, tmp_path, n):
    store = budget.store
    ids = _fill(store, n, "row")
    store.export(tmp_path / "x.ahkai")
    store.forget_many(ids)
    assert budget.spent(lambda: store.import_(
        tmp_path / "x.ahkai", on_conflict="error"))["get"] <= 6


@pytest.mark.parametrize("consolidate", [False, True, "hard"])
def test_reflection_embeds_its_summaries_together(budget, consolidate):
    store = budget.store
    groups = [store.remember_many([
        {"text": f"group {g} note {i}", "type": "episodic"} for i in range(3)]) for g in range(10)]
    engine = ReflectionEngine(store)
    made: list = []
    spent = budget.spent(lambda: made.extend(
        engine.reflect(consolidate=consolidate, groups=groups)))
    assert len(made) == 10 and spent["embed"] == spent["add"] == 1
    if consolidate is True:
        assert all(store.get(m.id).superseded_by == new.id
                   for new, group in zip(made, groups) for m in group)


def test_summaries_made_before_a_failure_are_kept_once(budget):
    store = budget.store
    groups = [store.remember_many([
        {"text": f"group {g} note {i}", "type": "episodic"} for i in range(3)]) for g in range(4)]
    made = iter(["first", "second"])
    with pytest.raises(StopIteration):
        ReflectionEngine(store, summarizer=lambda _: next(made)).reflect(groups=groups)
    assert sorted(m.text for m in store.list_recent(20) if m.source == "reflection") == [
        "first", "second"]


def test_short_ids_are_found_in_one_read_of_the_ids(budget, monkeypatch):
    store = budget.store
    ids = _fill(store, 30, "row")
    monkeypatch.setattr(MemoryStore, "_get_all_memories",
                        lambda self: pytest.fail("loads every memory"))
    full: list = []
    assert budget.spent(lambda: full.extend(output.resolve_id_prefixes(
        store, [i[:13] for i in ids]))) == {"get": 1, "embed": 0}
    assert full == ids
    with pytest.raises(ValueError, match="No memory"):
        output.resolve_id_prefixes(store, ["zzzz"])
    with pytest.raises(ValueError, match="Ambiguous"):
        output.resolve_id_prefixes(store, [""])


def test_bulk_writes_fill_the_requests_of_a_hosted_embedder(tmp_path, monkeypatch):
    """Batches of 128 cost twice the requests an embedder that takes 256 needs."""
    sizes: list[int] = []

    def post(url, payload, headers, timeout):
        sizes.append(len(payload["input"]))
        return {"data": [{"index": i, "embedding": FakeEmbedder()._vector(text)}
                         for i, text in enumerate(payload["input"])]}
    monkeypatch.setattr(embed, "_post_json", post)
    store = MemoryStore(str(tmp_path / "s"), embedding_function=OpenAICompatibleEmbedder(
        "", "m", "http://embedder"))
    texts = [f"text number {i}" for i in range(300)]
    paragraphs = "\n\n".join(f"## Head {i}\n\nParagraph {i} has quite enough words in it to "
                             f"become a chunk of its own." for i in range(300))
    for write in (lambda: store.remember_many(texts),
                  lambda: store.checkpoint([f"{t} again" for t in texts]),
                  lambda: store.ingest(paragraphs, source="text:big", max_chunks=None)):
        sizes.clear()
        write()
        assert len(sizes) == 2 and sizes[0] == 256
    sizes.clear()
    store.rebuild_vectors()
    assert len(sizes) == -(-store.count() // 256)
    store.client.close()


@pytest.mark.parametrize("regenerate", [False, True])
def test_an_import_embeds_again_only_when_told_to(budget, tmp_path, regenerate):
    """Asked to, it used to keep the vectors of the file if the model's name fitted."""
    _fill(budget.store, 5, "row")
    budget.store.export(tmp_path / "x.ahkai")
    budget.store.nuke()
    budget.embedder.calls.clear()
    budget.store.import_(tmp_path / "x.ahkai", regenerate_vectors=regenerate)
    embedded = [t for call in budget.embedder.calls for t in call if "fact number" in t]
    assert len(embedded) == (5 if regenerate else 0)
    assert len(budget.store.recall("row fact number 1", k=5)) == 5


def _picked_pair_by_pair(scored, k, vectors, diversity, dedup):
    """The choice as it is defined: every candidate against every one selected."""
    values = [s for _, s in scored]
    low, span = min(values), max(values) - min(values)
    pool, chosen = list(scored), []
    while pool and len(chosen) < k:
        best = None
        for i, (mem, score) in enumerate(pool):
            known = mem.id in vectors
            sims = [_cosine_sim(vectors[mem.id], vectors[c.id]) for c, _ in chosen
                    if known and c.id in vectors]
            nearest = max(sims, default=0.0)
            if dedup is not None and sims and nearest >= dedup:
                continue
            value = score if diversity is None else (
                diversity * ((score - low) / span if span > 1e-12 else 1.0)
                - (1 - diversity) * nearest)
            if best is None or value > best[0]:
                best = (value, i)
        if best is None:
            break
        chosen.append(pool.pop(best[1]))
    return chosen


@pytest.mark.parametrize("plain", [False, True], ids=["numpy", "python"])
@pytest.mark.parametrize("diversity, dedup", [(0.5, None), (0.0, None), (1.0, 0.9),
                                              (None, 0.8), (0.3, 0.7)])
def test_diverse_results_are_the_ones_defined(tmp_path, monkeypatch, plain, diversity, dedup):
    if plain:
        monkeypatch.setattr(textmath, "_np", None)
    store, rng = make_store(tmp_path / "s"), random.Random(4)
    for _ in range(8):
        n = rng.randint(1, 30)
        scored = sorted(((Memory(id=f"m{i}", text=str(i), type="semantic"), rng.random())
                         for i in range(n)),
                        key=lambda hit: -hit[1])
        # A few directions, so that near-duplicates occur; some rows have no
        # vector, and one is all zeros.
        vectors = {m.id: [round(rng.gauss(0, 1)) + rng.gauss(0, 0.05) for _ in range(4)]
                   for m, _ in scored if rng.random() < 0.9}
        if vectors:
            vectors[next(iter(vectors))] = [0.0] * 4
        k = rng.randint(1, n + 2)
        got = store._mmr_select(scored, k, vectors, diversity, dedup)
        assert [m.text for m, _ in got] == [
            m.text for m, _ in _picked_pair_by_pair(scored, k, vectors, diversity, dedup)]
    store.client.close()


@pytest.mark.parametrize("k", [5, 40])
def test_diverse_results_take_one_row_of_comparisons_each(tmp_path, monkeypatch, k):
    """All pairs were compared for every result: k=40 took a second."""
    rows = []
    real = recall._similar_to

    def counted(vectors):
        row = real(vectors)
        return lambda i: rows.append(i) or row(i)
    monkeypatch.setattr(recall, "_similar_to", counted)
    store = make_store(tmp_path / "s")
    _fill(store, 80, "row")
    assert len(store.recall("fact", k=k, diversity=0.5)) == k
    assert len(rows) == k - 1
    store.client.close()


def test_a_checkpoint_finds_its_own_duplicates(tmp_path):
    class Same(FakeEmbedder):
        def __call__(self, input):  # noqa: A002 - Chroma's parameter name
            return super().__call__([t.split(" v")[0] for t in input])
    store = MemoryStore(str(tmp_path / "s"), embedding_function=Same())
    done = store.checkpoint([f"decision {i} v{v}" for v in range(3) for i in range(4)])
    assert (store.count(), done.duplicates) == (4, 8)
    assert done.ids == done.ids[:4] * 3
    store.client.close()
