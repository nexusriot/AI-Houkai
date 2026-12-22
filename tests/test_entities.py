"""Entity extraction, the registry, and entities as filter and signal."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import HybridWeights, RememberItem
from ai_houkai.memory_system.entities import (MAX_ENTITIES, EntityRegistry, auto_entities,
                                              entity_key, extract_entities, idf_overlap,
                                              is_generic_entity)
from ai_houkai.testing import FakeEmbedder, make_store

CASES = json.loads((Path(__file__).parent / "fixtures" / "entities_cases.json").read_text())


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


@pytest.fixture
def auto(store):
    store._entity_fn = extract_entities
    return store


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["text"][:30])
def test_extraction(case):
    assert extract_entities(case["text"]) == case["entities"]


@pytest.mark.parametrize("name", [
    "utils", "README", "app.js", "os.path", "TODO", "/app", "index", "package.json",
    "main.py", "src/main.py", "console.log", "Bash", "content", "MAX_SIZE", "12.5", "x",
])
def test_generic_names_say_nothing(name):
    assert is_generic_entity(name)
    assert name not in extract_entities(f"we use `{name}` and {name} here")


@pytest.mark.parametrize("name", ["ChatStore", "kestrel-infra", "Kubernetes", "PgBouncer",
                                  "store.baseURL", "docs/ROLLOUT_PLAN.md"])
def test_specific_names_pass(name):
    assert not is_generic_entity(name)


@pytest.mark.parametrize("a,b", [
    ("src/Main.zig", "main"), ("API  Gateway", "api gateway"), ("Café", "Cafe\u0301"),
    ("mcp_server.py", "mcp_server"),
])
def test_spellings_that_are_one_name(a, b):
    assert entity_key(a) == entity_key(b)


def test_a_method_is_not_its_class():
    assert entity_key("ChatStore.send") != entity_key("ChatStore")


def test_the_list_is_capped():
    text = " and ".join(f"`some-tool-{i}`" for i in range(60))
    assert len(extract_entities(text)) == MAX_ENTITIES


def test_the_registry_adds_folds_and_blocks():
    registry = EntityRegistry(people={"ana": {}}, projects=["alpha"],
                              aliases={"k8s": "Kubernetes"}, blocked=["Envoy"])
    assert extract_entities("on K8S, ana ran alpha behind Envoy", registry=registry) \
        == ["alpha", "ana", "Kubernetes"]
    assert extract_entities("the Kubernetes API", registry=registry) == ["Kubernetes"]


def test_nothing_is_recorded_unless_asked(store):
    mem = store.remember("We moved Kestrel to Hetzner")
    assert store.get(mem.id).entities == []
    assert store.collection.get(ids=[mem.id])["metadatas"][0]["entities"] == ""


def test_a_zero_weight_changes_nothing(auto):
    for i in range(12):
        auto.remember(f"note {i} on the Kestrel rollout with Hetzner")
    for fusion in ("weighted", "rrf"):
        runs = [[(m.id, s, e) for m, s, e in auto.recall(
            "the Kestrel rollout", mode="hybrid", fusion=fusion, weights=w, explain=True,
            touch=False)] for w in (HybridWeights(), HybridWeights(entity=0.0))]
        assert [(i, pytest.approx(s, abs=1e-6)) for i, s, _ in runs[1]] \
            == [(i, s) for i, s, _ in runs[0]]
        assert "entity" not in json.dumps([e for *_, e in runs[0]])


def test_a_callers_own_list_wins(auto):
    mem = auto.remember("Kestrel runs on Hetzner", entities=["Billing Team"])
    assert auto.get(mem.id).entities == ["Billing Team"]
    [one] = auto.remember_many([RememberItem(text="Kestrel again", entities=("Ops",))])
    assert one.entities == ["Ops"]
    assert auto.remember("we like Kestrel", entities=[]).entities == []


@pytest.mark.parametrize("bad", [["a;b"], [""], [3], "abc", ["x" * 200]])
def test_bad_lists_are_refused(store, bad):
    with pytest.raises(ValueError):
        store.remember("x", entities=bad)


def test_editing(auto):
    mem = auto.remember("we picked Kestrel")
    assert auto.edit(mem.id, text="we picked Falcon").entities == ["Falcon"]
    assert auto.edit(mem.id, tags=["t"]).entities == ["Falcon"]
    assert auto.edit(mem.id, entities=["Mine"]).entities == ["Mine"]
    assert auto.undo(auto.history(mem.id)[-1])
    assert auto.get(mem.id).entities == ["Falcon"]


def test_merging_keeps_both_sides(auto):
    a, b = auto.remember("we use Kestrel"), auto.remember("we use Falcon")
    assert auto.merge(a.id, b.id).entities == ["Falcon", "Kestrel"]


def test_the_filter_ignores_case_and_covers_expansion(auto):
    a = auto.remember("we run Kestrel in Frankfurt")
    b = auto.remember("lunch is at noon")
    auto.link(a.id, b.id)
    for name in ("kestrel", "KESTREL"):
        assert [m.id for m, _ in auto.recall("anything", entity=name)] == [a.id]
    assert auto.recall("anything", entity="Falcon") == []
    assert [p.memory.id for p in auto.recall_pack("x", entity="Kestrel").items] == [a.id]


def test_overlap_weighs_rare_names_more():
    pool = [["Kestrel"], ["Kestrel"], ["Kestrel", "Hetzner"], ["Hetzner"], []]
    scores = [s for s, _ in idf_overlap(["Kestrel", "Hetzner"], pool)]
    assert scores[2] == pytest.approx(1.0) and scores[4] == 0.0
    assert scores[3] > scores[0] > 0
    assert idf_overlap(["Nobody"], pool)[0] == (0.0, [])


@pytest.mark.parametrize("fusion", ["weighted", "rrf"])
def test_the_channel_lifts_a_shared_name(auto, fusion):
    for i in range(8):
        auto.remember(f"filler number {i} about lunch")
    hit = auto.remember("a record on Kestrel")
    rows = auto.recall("status of Kestrel", mode="hybrid", fusion=fusion, explain=True,
                       weights=HybridWeights(entity=5.0))
    assert rows[0][0].id == hit.id
    assert "entity" in json.dumps(rows[0][2])
    if fusion == "weighted":
        assert rows[0][2]["entities"] == ["Kestrel"]


def test_backfill_writes_without_embedding(store, monkeypatch):
    mem = store.remember("we run Kestrel in Frankfurt")
    store.remember("nothing here")
    monkeypatch.setattr(FakeEmbedder, "__call__", None)
    assert store.backfill_entities()["memories"] == 1
    assert store.get(mem.id).entities == []
    assert store.backfill_entities(apply=True)["applied"]
    assert store.get(mem.id).entities == ["Frankfurt", "Kestrel"]
    assert store.history(mem.id)[-1].actor == "entities"
    assert store.backfill_entities()["memories"] == 0


def test_export_and_import_keep_them(auto, tmp_path):
    mem = auto.remember("we run Kestrel")
    auto.export(str(tmp_path / "x.ahkai"))
    other = make_store(tmp_path / "other" / "chroma", collection="docs")
    other.import_(str(tmp_path / "x.ahkai"))
    assert other.get(mem.id).entities == ["Kestrel"]
    other.client.close()


def test_the_registry_file_is_followed(auto):
    path = EntityRegistry.path_for(auto.path, "docs")
    args = ["--store", str(auto.path), "--collection", "docs", "entities"]
    run = CliRunner()
    assert run.invoke(app, [*args, "alias", "bird", "Kestrel"]).exit_code == 0
    assert run.invoke(app, [*args, "add", "ana", "--person"]).exit_code == 0
    assert run.invoke(app, [*args, "block", "Hetzner"]).exit_code == 0
    assert path.exists()
    assert auto.remember("ana moved bird to Hetzner").entities == ["ana", "Kestrel"]
    assert [m.text for m, _ in auto.recall("x", entity="BIRD")] == ["ana moved bird to Hetzner"]
    path.write_text('{"blocked": {}}')
    assert run.invoke(app, [*args, "show"]).exit_code == 1


def test_the_switch(monkeypatch):
    monkeypatch.delenv("AI_HOUKAI_AUTO_ENTITIES", raising=False)
    assert auto_entities() is None and auto_entities(True) is extract_entities
    monkeypatch.setenv("AI_HOUKAI_AUTO_ENTITIES", "1")
    assert auto_entities() is extract_entities
    monkeypatch.setenv("AI_HOUKAI_AUTO_ENTITIES", "0")
    assert auto_entities(True) is None
