"""recall(project=): other projects' memories are left out, common ones stay."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as srv
from ai_houkai.cli.main import app
from ai_houkai.http_server import server as http
from ai_houkai.memory_system import ExpandSpec
from ai_houkai.memory_system.projects import in_project
from ai_houkai.testing import make_store


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


def fill(store):
    return {name: store.remember(f"deploy with {name}", type="semantic", tags=tags).id
            for name, tags in {"alpha": ["project:alpha"], "beta": ["project:beta"],
                               "both": ["project:alpha", "project:beta"],
                               "common": ["ops"]}.items()}


@pytest.mark.parametrize("tags, project, fits", [
    (["project:a"], None, True), (["project:a"], "a", True), (["project:A"], " a ", True),
    (["project:a"], "b", False), (["project:a", "project:b"], "b", True),
    ([], "b", True), (["x"], "b", True), (["project:a_b"], "a,b", True),
])
def test_what_fits_a_project(tags, project, fits):
    assert in_project(tags, project) is fits


@pytest.mark.parametrize("options", [
    {}, {"mode": "hybrid"}, {"mode": "hybrid", "lexical_index": "corpus"},
    {"diversity": 0.3}, {"include_superseded": True, "include_expired": True},
])
def test_other_projects_are_left_out_of_every_kind_of_recall(store, options):
    ids = fill(store)
    found = {m.id for m, _ in store.recall("deploy with", k=10, project="Alpha", **options)}
    assert found == {ids["alpha"], ids["both"], ids["common"]}


@pytest.mark.parametrize("project", [None, ""])
def test_without_a_project_nothing_changes(store, project):
    fill(store)
    assert [(m.id, s) for m, s in store.recall("deploy", k=10, project=project, touch=False)] \
        == [(m.id, s) for m, s in store.recall("deploy", k=10, touch=False)]


@pytest.mark.parametrize("rerank", [False, True])
def test_a_link_does_not_lead_into_another_project(store, rerank):
    ids = fill(store)
    store.link(ids["alpha"], ids["beta"], rel="refines")
    spec = ExpandSpec(rels=("refines",), rerank=rerank)
    k = 4 if rerank else 1     # expanded memories compete for the k places, or come on top
    assert ids["beta"] in {m.id for m, _ in store.recall("deploy with alpha", k=k, expand=spec)}
    assert ids["beta"] not in {m.id for m, _ in store.recall(
        "deploy with alpha", k=k, expand=spec, project="alpha")}


@pytest.mark.parametrize("options", [{}, {"mode": "hybrid"},
                                     {"include_superseded": True, "include_expired": True}])
def test_a_crowd_of_other_projects_does_not_hide_ours(store, options):
    store.remember_many([{"text": "release the api gateway", "type": "semantic",
                          "tags": ["project:beta"]} for _ in range(150)], on_conflict="ignore")
    ours = store.remember("release notes live in the wiki", type="semantic",
                          tags=["project:alpha"], on_conflict="ignore")
    hits = store.recall("release the api gateway", k=3, project="alpha", **options)
    assert [m.id for m, _ in hits] == [ours.id]


def test_looking_further_stops_where_rows_are_too_far_away(store, monkeypatch):
    store.remember_many([{"text": f"unrelated matter {i}", "type": "semantic",
                          "tags": ["project:beta"]} for i in range(60)], on_conflict="ignore")
    asked = []
    query = store._vector_query
    monkeypatch.setattr(store, "_vector_query",
                        lambda **kw: asked.append(kw["n_results"]) or query(**kw))
    assert store.recall("zebra", k=2, project="alpha", min_cosine=0.99) == []
    assert asked == [8]


def test_packs_leave_out_other_projects_pinned_ones_too(store):
    ids = fill(store)
    rule = store.remember("beta rule", pinned=True, tags=["project:beta"]).id
    ours = store.remember("common rule", pinned=True).id
    packed = {p.memory.id for p in store.recall_pack(
        "deploy with", include_pinned=True, project="alpha").items}
    assert ours in packed and ids["alpha"] in packed
    assert not packed & {rule, ids["beta"]}
    packed = {p.memory.id for p in store.auto_context_pack("deploy with", project="alpha").items}
    assert ids["alpha"] in packed and ids["beta"] not in packed


class TestSurfaces:
    """Every way in passes the project on."""

    def test_mcp(self, store, monkeypatch):
        ids = fill(store)
        monkeypatch.setattr(srv, "_store", store)
        for found in (srv.recall("deploy with", k=10, project="alpha"),
                      srv.recall_pack("deploy with", project="alpha")["items"],
                      srv.auto_context("deploy with", project="alpha")["items"]):
            assert {hit["id"] for hit in found} == {ids["alpha"], ids["both"], ids["common"]}

    def test_http(self, store):
        ids = fill(store)
        ours = {ids["alpha"], ids["both"], ids["common"]}
        _, got = http._recall(store, None, {"query": ["deploy with"], "project": ["alpha"]}, {})
        _, posted = http._recall(store, None, {}, {"query": "deploy with", "project": "alpha"})
        assert {h["id"] for h in got["results"]} == {h["id"] for h in posted["results"]} == ours
        _, pack = http._recall_pack(store, None, {}, {"query": "deploy with", "project": "alpha"})
        _, auto = http._auto_context(store, None, {}, {"task": "deploy with", "project": "alpha"})
        for body in (pack, auto):
            assert ids["beta"] not in str(body) and ids["alpha"] in str(body)

    @pytest.mark.parametrize("command", ["recall", "pack", "auto-context"])
    def test_cli(self, command, tmp_path):
        def run(*args):
            out = CliRunner().invoke(app, ["--store", str(tmp_path / "c"), *args])
            assert out.exit_code == 0, out.output
            return out.output

        run("remember", "deploy alpha by hand", "--tag", "project:alpha")
        run("remember", "deploy beta by robot", "--tag", "project:beta")
        text = run(command, "deploy", "--project", "alpha", "--format", "json")
        assert "by hand" in text and "by robot" not in text
