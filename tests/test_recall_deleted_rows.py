"""A recall that runs while another process deletes what it finds."""

from __future__ import annotations

import pytest

from ai_houkai.testing import make_store


@pytest.fixture()
def racing(tmp_path, monkeypatch):
    """A store whose first hit loses its row while the query runs, the way
    Chroma reports it: the id is there, the metadata is None."""
    store = make_store(tmp_path / "s")
    ids = [m.id for m in store.remember_many([f"row number {i}" for i in range(6)])]
    real = type(store.collection).query
    gone: list[str] = []

    def query(self, *args, **kwargs):
        res = real(self, *args, **kwargs)
        for q, found in enumerate(res["ids"]):
            if found:
                gone.append(found[0])
                res["metadatas"][q][0] = None
                res["documents"][q][0] = None
        return res
    monkeypatch.setattr(type(store.collection), "query", query)
    return store, ids, gone


@pytest.mark.parametrize("options", [
    {}, {"mode": "hybrid"}, {"diversity": 0.3}, {"dedup_threshold": 0.99}, {"explain": True},
    {"mode": "hybrid", "lexical_index": "corpus"}])
def test_a_recall_leaves_out_a_row_deleted_meanwhile(racing, options):
    store, ids, gone = racing
    found = {row[0].id for row in store.recall("row number 3", k=6, **options)}
    assert gone and found <= set(ids)
    if options.get("lexical_index") != "corpus":
        assert gone[0] not in found and len(found) == 5


def test_writes_that_look_for_neighbours_survive_it(racing):
    store, _, gone = racing
    assert store.remember("row number 3 again", on_conflict="supersede").id
    assert store.checkpoint(["row number 4 once more"]).added == 1
    store.find_conflicts()
    assert gone
