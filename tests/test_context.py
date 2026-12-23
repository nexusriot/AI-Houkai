"""Neighbouring chunks around a hit, and packs that show them."""

from __future__ import annotations

import time

import pytest

from ai_houkai.memory_system.context import CONTEXT_MAX_CHARS
from ai_houkai.testing import FakeEmbedder, make_store

DOC = "\n\n".join(f"Paragraph {w} has its own words about the {w} subject matter."
                  for w in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"))
SOURCE = "text:doc"


def words(mem_or_text):
    text = mem_or_text if isinstance(mem_or_text, str) else mem_or_text["text"]
    return text.split()[1]


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    result = s.ingest(DOC, source=SOURCE, max_chars=70)
    assert result.added == 7
    s.ids = result.ids
    yield s
    s.client.close()


def ask(store, name, **kw):
    """Recall one chunk by its exact text, so the fake embedder ranks it first."""
    text = next(m.text for m in store.list_recent(50) if f" {name} " in m.text)
    kw.setdefault("k", 1)
    return store.recall(text, touch=False, **kw)


def around(row):
    return [words(c) for c in row[2]["context_before"]], [
        words(c) for c in row[2]["context_after"]]


def test_no_context_is_the_old_shape(store):
    assert ask(store, "delta", k=3) == ask(store, "delta", k=3, context=0)
    assert all(len(row) == 2 for row in ask(store, "delta", k=3))


def test_neighbours_come_in_source_order(store):
    [row] = ask(store, "delta", context=2)
    assert row[2]["chunk_index"] == 3
    assert around(row) == (["bravo", "charlie"], ["echo", "foxtrot"])
    [first] = ask(store, "alpha", context=2)
    assert around(first) == ([], ["bravo", "charlie"])


def test_explain_keeps_its_own_data(store):
    [row] = ask(store, "delta", context=1, explain=True, mode="hybrid")
    assert "cosine" in str(row[2]) and row[2]["context_after"]


def test_a_memory_without_a_source_has_none(store):
    store.remember("a memory written by hand")
    [row] = store.recall("a memory written by hand", k=1, context=2)
    assert row[2] == {"context_before": [], "context_after": [], "chunk_index": -1}


@pytest.mark.parametrize("hide", ["expired", "superseded", "untrusted", "ended"])
def test_a_neighbour_must_be_admissible(store, hide):
    target = store.ids[4]
    if hide == "expired":
        store.collection.update(ids=[target], metadatas=[{"expires_at": time.time() - 5}])
    elif hide == "superseded":
        store.supersede(target, store.remember("something else").id)
    elif hide == "untrusted":
        store.edit(target, trust="untrusted")
    else:
        store.collection.update(ids=[target], metadatas=[{"valid_until": time.time() - 5}])
    [row] = ask(store, "delta", context=1, min_trust="reported")
    assert around(row) == (["charlie"], [])


def test_scope_filters_do_not_hide_a_neighbour(store):
    store.edit(store.ids[3], tags=["mine"])
    [row] = ask(store, "delta", context=1, tag="mine")
    assert around(row) == (["charlie"], ["echo"])


def test_reading_context_is_not_a_recall(store, monkeypatch):
    text = store.get(store.ids[3]).text
    calls = []
    real = FakeEmbedder.__call__
    monkeypatch.setattr(FakeEmbedder, "__call__",
                        lambda self, input: calls.append(input) or real(self, input))
    store.recall(text, k=1, context=2)
    assert len(calls) == 1
    counts = [store.get(i).access_count for i in store.ids]
    assert counts == [0, 0, 0, 1, 0, 0, 0]


def test_a_hit_is_not_repeated_as_context(store):
    rows = ask(store, "delta", k=7, context=1)
    assert len(rows) == 7
    assert all(around(r) == ([], []) for r in rows)


def test_context_is_bounded(store, tmp_path):
    big = "\n\n".join(f"Part {i} " + "word " * 300 for i in range(5))
    store.ingest(big, source="text:big", max_chars=1600)
    mid = next(m for m in store.list_recent(50) if m.source == "text:big" and m.chunk_index == 2)
    [row] = store.recall(mid.text, k=1, context=2)
    near = row[2]["context_before"] + row[2]["context_after"]
    assert 0 < sum(len(c["text"]) for c in near) <= CONTEXT_MAX_CHARS
    assert {c["chunk_index"] for c in near} == {1, 3}


def test_far_apart_hits_never_load_the_whole_source(store, monkeypatch):
    fetched = []
    real = type(store.collection).get

    def spy(self, *a, **kw):
        res = real(self, *a, **kw)
        if "$and" in str(kw.get("where")):
            fetched.append(len(res["ids"]))
        return res

    hits = [store.get(store.ids[0]), store.get(store.ids[6])]
    monkeypatch.setattr(type(store.collection), "get", spy)
    store._neighbour_context(hits, 1, lambda m: True)
    assert fetched == [4], "two rows around each hit, in one read"


@pytest.mark.parametrize("bad", [-1, 11, 1.5, True, "1"])
def test_bad_values(store, bad):
    with pytest.raises(ValueError, match="context"):
        store.recall("x", context=bad)


def count(text):
    return len(text.split())


def test_a_pack_joins_neighbouring_hits(store):
    """The chunk between two hits is rendered once."""
    store.nuke()
    ids = store.ingest(DOC, source=SOURCE, max_chars=70).ids
    ranked = [(store.get(ids[1]), 0.9), (store.get(ids[3]), 0.8)]
    extras = store._neighbour_context([m for m, _ in ranked], 1, lambda m: True)
    res = store._pack_ranked(ranked, token_budget=500, count_fn=count, header="",
                             extras=extras)
    order = [w for w in res.text.replace("\n", " ").split()
             if w in ("alpha", "bravo", "charlie", "delta", "echo")]
    assert order == [w for w in ("alpha", "bravo", "charlie", "delta", "echo") for _ in "ab"]
    assert res.text.count("▸") == 2 and res.text.count("- (episodic)") == 1
    assert len(res.items) == 2 and sum(i.tokens for i in res.items) == res.used_tokens


@pytest.mark.parametrize("fence", [False, True])
def test_a_pack_with_context_keeps_its_budget(store, fence):
    text = store.get(store.ids[3]).text
    for budget in range(0, 160, 7):
        res = store.recall_pack(text, token_budget=budget, token_counter=count, context=1,
                                header="", fence=fence, touch=False)
        assert res.used_tokens <= budget
        assert sum(i.tokens for i in res.items) == res.used_tokens
        if not fence:
            assert count(res.text) <= budget


def test_a_run_too_big_for_the_budget_falls_back_to_the_hit(store):
    text = store.get(store.ids[3]).text
    alone = count(store._pack_line(store.get(store.ids[3])))
    res = store.recall_pack(text, token_budget=alone, token_counter=count, context=2, header="")
    assert res.truncated and "▸" not in res.text and text in res.text


def test_a_pack_marks_the_least_trusted_part(store):
    store.edit(store.ids[3], trust="reported")
    text = store.get(store.ids[3]).text
    res = store.recall_pack(text, max_items=1, context=1, token_counter=count, token_budget=400, header="")
    assert res.text.startswith("- (episodic) [reported] ")


def test_doubtful_context_marks_a_trusted_hit(store):
    store.edit(store.ids[4], trust="untrusted")
    text = store.get(store.ids[3]).text
    res = store.recall_pack(text, max_items=1, context=1, token_counter=count, token_budget=400, header="")
    assert "[untrusted]" in res.text.split("\n")[0]
