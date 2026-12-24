"""Links proposed from which memories are recalled together."""

from __future__ import annotations

import json
import threading
import time
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as mcp_mod
from ai_houkai.cli.config import load_corecall
from ai_houkai.cli.main import app
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.autolinks import autolinks_path
from ai_houkai.memory_system.cards import CARD_TAG
from ai_houkai.memory_system.corecall import MAX_PAIRS, TOP, corecall_path
from ai_houkai.sidecar import SIDECARS
from ai_houkai.testing import FakeEmbedder


def make(tmp_path, **kwargs):
    return MemoryStore(path=str(tmp_path / "chroma"), embedding_function=FakeEmbedder(),
                       embedder_name="fake", **kwargs)


@pytest.fixture()
def store(tmp_path):
    s = make(tmp_path, corecall=True)
    yield s
    s.client.close()


def seed(store, n=3):
    return [store.remember(f"memory number {i} about topic {i}") for i in range(n)]


def recall_all(store, times=3, k=3):
    for _ in range(times):
        store.recall("memory", k=k)


def links_of(store, mem):
    return [(lnk.to, lnk.rel) for lnk in store.get(mem.id).links]


class TestCounting:
    def test_off_by_default_nothing_is_written(self, tmp_path):
        s = make(tmp_path)
        seed(s)
        recall_all(s)
        assert not corecall_path(s.path, s.collection_name).exists()
        assert s.plan_corecall_links()["links"] == []
        assert s.corecall_stats() == {"enabled": False, "recalls": 0, "pairs": 0, "links": 0}
        s.client.close()

    def test_recalls_count_pairs(self, store):
        seed(store)
        recall_all(store, times=4)
        stats = store.corecall_stats()
        assert stats == {"enabled": True, "recalls": 4, "pairs": 3, "links": 0}
        saved = json.loads(corecall_path(store.path, store.collection_name).read_text())
        assert set(saved["pairs"].values()) == {4} and set(saved["seen"].values()) == {4}

    def test_a_recall_that_does_not_touch_is_not_counted(self, store):
        seed(store)
        for _ in range(3):
            store.recall("memory", k=3, touch=False)
        assert store.corecall_stats()["recalls"] == 0

    def test_one_result_is_no_pair(self, store):
        seed(store, 1)
        recall_all(store)
        assert store.corecall_stats()["pairs"] == 0

    def test_only_the_best_few_of_a_recall_count(self, store):
        seed(store, TOP + 3)
        store.recall("memory", k=TOP + 3)
        assert store.corecall_stats()["pairs"] == TOP * (TOP - 1) // 2

    def test_source_cards_are_not_counted(self, store):
        seed(store)
        card = store.remember("memory index of a source", tags=[CARD_TAG])
        store.recall("memory", k=10)
        saved = json.loads(corecall_path(store.path, store.collection_name).read_text())
        assert len(saved["seen"]) == 3 and card.id not in saved["seen"]

    def test_counts_survive_a_restart_and_add_up(self, tmp_path):
        s = make(tmp_path, corecall=True)
        seed(s)
        recall_all(s, times=2)
        s.corecall_stats()
        s.client.close()
        again = make(tmp_path, corecall=True)
        recall_all(again, times=2)
        assert again.corecall_stats()["recalls"] == 4
        again.client.close()

    def test_the_least_seen_pairs_are_forgotten_first(self, store, monkeypatch):
        path = corecall_path(store.path, store.collection_name)
        pairs = {f"a{i:05d}|b{i:05d}": 1 for i in range(MAX_PAIRS)}
        path.write_text(json.dumps({"v": 1, "recalls": 9, "seen": {}, "pairs": pairs}))
        seed(store)
        store._corecall_flushed = time.monotonic()   # hold both recalls in memory
        recall_all(store, times=2)
        store.corecall_stats()   # writes them
        saved = json.loads(path.read_text())
        assert len(saved["pairs"]) == MAX_PAIRS and sum(v == 2 for v in saved["pairs"].values()) == 3

    def test_a_damaged_sidecar_is_started_again(self, store):
        path = corecall_path(store.path, store.collection_name)
        path.write_text("{ not json")
        seed(store)
        recall_all(store)
        assert store.corecall_stats()["recalls"] == 3

    def test_a_read_only_store_counts_nothing(self, tmp_path):
        s = make(tmp_path, corecall=True)
        seed(s)
        s.client.close()
        ro = make(tmp_path, corecall=True, read_only=True)
        for _ in range(3):
            ro.recall("memory", k=3)
        assert ro.plan_corecall_links()["links"] == []
        assert not corecall_path(ro.path, ro.collection_name).exists()
        ro.client.close()

    def test_the_sidecar_is_known_to_backup(self, store):
        name = corecall_path(store.path, store.collection_name).name
        spec = next(s for s in SIDECARS if s.match(name))
        assert spec.name == "corecall" and spec.backup


class TestPlan:
    def test_pairs_seen_often_enough_are_proposed(self, store):
        mems = seed(store)
        recall_all(store, times=2)
        assert store.plan_corecall_links()["links"] == []
        recall_all(store, times=1)
        plan = store.plan_corecall_links()
        assert plan["kind"] == "corecall" and plan["recalls"] == 3 and len(plan["links"]) == 3
        entry = plan["links"][0]
        assert entry["count"] == 3 and entry["weight"] == 1.0
        assert {entry["src"], entry["dst"]} <= {m.id for m in mems}
        assert entry["preview_src"].startswith("memory number")
        assert all(links_of(store, m) == [] for m in mems), "a plan writes nothing"

    def test_min_count_and_caps(self, store):
        seed(store, 4)
        recall_all(store, times=2, k=4)
        assert len(store.plan_corecall_links(min_count=2)["links"]) == 6
        assert len(store.plan_corecall_links(min_count=2, max_links=2)["links"]) == 2
        capped = store.plan_corecall_links(min_count=2, max_per_memory=1)["links"]
        ends = [e for link in capped for e in (link["src"], link["dst"])]
        assert len(capped) == 2 and len(set(ends)) == 4
        assert store.plan_corecall_links(min_count=2, max_per_memory=0)["links"] == []

    @pytest.mark.parametrize("kwargs", [{"min_count": 0}, {"max_links": -1},
                                        {"max_per_memory": -1}])
    def test_bad_arguments(self, store, kwargs):
        with pytest.raises(ValueError):
            store.plan_corecall_links(**kwargs)

    def test_pairs_already_linked_by_anyone_are_left_out(self, store):
        a, b, c = seed(store)
        store.link(b.id, a.id, "refines")
        recall_all(store)
        pairs = [{e["src"], e["dst"]} for e in store.plan_corecall_links()["links"]]
        assert {a.id, b.id} not in pairs and len(pairs) == 2

    def test_memories_that_are_gone_or_superseded_are_left_out(self, store):
        a, b, c = seed(store)
        recall_all(store)
        store.forget(a.id)
        d = store.remember("a replacement")
        store.supersede(b.id, d.id)
        assert store.plan_corecall_links()["links"] == []

    def test_the_plan_is_the_same_twice(self, store):
        seed(store, 4)
        recall_all(store, k=4)
        assert store.plan_corecall_links() == store.plan_corecall_links()


class TestApplyAndPrune:
    def test_apply_links_and_records_where_they_came_from(self, store):
        mems = seed(store)
        recall_all(store)
        plan = store.plan_corecall_links()
        assert store.apply_corecall_links(plan) == {"applied": 3, "skipped": 0}
        assert sum(len(links_of(store, m)) for m in mems) == 3
        assert all(rel == "related" for m in mems for _, rel in links_of(store, m))
        edges = json.loads(autolinks_path(store.path, store.collection_name).read_text())["edges"]
        assert {e["origin"] for e in edges} == {"corecall"} and edges[0]["count"] == 3
        assert list(store.journal.read())[-1].actor == "corecall"
        assert store.corecall_stats()["links"] == 3
        assert all(m.tags == [] for m in store.list_recent(limit=10)), "tags are not touched"

    def test_applying_twice_adds_nothing(self, store):
        seed(store)
        recall_all(store)
        plan = store.plan_corecall_links()
        store.apply_corecall_links(plan)
        seq = list(store.journal.read())[-1].seq
        assert store.apply_corecall_links(plan) == {"applied": 0, "skipped": 3}
        assert list(store.journal.read())[-1].seq == seq
        assert store.plan_corecall_links()["links"] == []

    def test_an_edited_plan_applies_what_is_left(self, store):
        seed(store)
        recall_all(store)
        plan = store.plan_corecall_links()
        plan["links"] = plan["links"][:1]
        assert store.apply_corecall_links(plan)["applied"] == 1

    @pytest.mark.parametrize("plan", [{}, {"kind": "autolinks", "links": []},
                                      {"kind": "corecall", "links": [{"src": 1, "dst": "b"}]},
                                      {"kind": "corecall", "links": "all"}, None])
    def test_a_plan_that_is_not_one_is_refused(self, store, plan):
        with pytest.raises(ValueError, match="not a plan"):
            store.apply_corecall_links(plan)

    def test_the_two_kinds_of_plan_are_not_interchangeable(self, store):
        seed(store)
        recall_all(store)
        with pytest.raises(ValueError):
            store.apply_autolinks(store.plan_corecall_links())
        with pytest.raises(ValueError):
            store.apply_corecall_links(store.plan_autolinks())

    def test_prune_removes_exactly_these_links(self, store):
        a, b, c = seed(store)
        mine = store.remember("a note of my own")
        store.link(mine.id, a.id, "related")
        recall_all(store, k=3)
        store.apply_corecall_links(store.plan_corecall_links())
        derived = store.corecall_stats()["links"]
        assert derived >= 1
        assert store.prune_autolinks()["stale"] == [], "the name-based prune leaves them alone"
        dry = store.prune_autolinks(corecall=True)
        assert len(dry["stale"]) == derived and dry["removed"] == 0
        assert store.corecall_stats()["links"] == derived
        assert store.prune_autolinks(corecall=True, apply=True)["removed"] == derived
        assert store.corecall_stats()["links"] == 0
        assert links_of(store, mine) == [(a.id, "related")], "a link made by hand stays"
        assert list(store.journal.read())[-1].actor == "corecall"

    def test_a_link_removed_by_hand_is_no_longer_counted_as_derived(self, store):
        seed(store)
        recall_all(store)
        plan = store.plan_corecall_links()
        store.apply_corecall_links(plan)
        first = plan["links"][0]
        store.unlink(first["src"], first["dst"])
        assert store.corecall_stats()["links"] == 2

    def test_name_based_and_use_based_links_share_the_per_memory_budget_separately(self, store):
        seed(store)
        recall_all(store)
        store.apply_corecall_links(store.plan_corecall_links(max_per_memory=1))
        assert store.corecall_stats()["links"] == 1
        assert store.plan_corecall_links(max_per_memory=1)["links"] == []

    def test_within_a_scope_only_its_own_memories_are_linked(self, store):
        with store.scoped(owner_id="alice"):
            seed(store)
            recall_all(store)
        with store.scoped(owner_id="bob"):
            assert store.plan_corecall_links()["links"] == []
        with store.scoped(owner_id="alice"):
            assert len(store.plan_corecall_links()["links"]) == 3


class TestSurfaces:
    def test_the_setting(self, monkeypatch):
        monkeypatch.delenv("AI_HOUKAI_CORECALL", raising=False)
        assert load_corecall() == {"corecall": False}
        monkeypatch.setenv("AI_HOUKAI_CORECALL", "1")
        assert load_corecall() == {"corecall": True}
        monkeypatch.setenv("AI_HOUKAI_CORECALL", "no")
        assert load_corecall() == {"corecall": False}

    def test_cli(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_CORECALL", "1")

        def run(*args):
            return CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"), *args])
        for i in range(3):
            run("remember", f"memory number {i} about topic {i}")
        assert "Counting" in run("links", "suggest", "--corecall").output
        for _ in range(3):
            run("recall", "memory", "-k", "3")
        plan = tmp_path / "plan.json"
        res = run("links", "suggest", "--corecall", "--out", str(plan))
        assert res.exit_code == 0 and "   3x  " in res.output, res.output
        assert "Linked 3 pair(s)" in run("links", "apply", str(plan)).output
        assert "Would unlink 0 pair(s)" in run("links", "prune-auto").output
        dry = run("links", "prune-auto", "--corecall")
        assert "recalled together 3x" in dry.output and "Would unlink 3 pair(s)" in dry.output
        assert "Unlinked 3 pair(s)" in run("links", "prune-auto", "--corecall", "--apply").output

    def test_http(self, tmp_path):
        store = make(tmp_path, corecall=True)
        server = make_server(port=0, store=store)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def call(method, path, body=None):
            req = Request(base + path, method=method,
                          data=None if body is None else json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req) as resp:
                return json.loads(resp.read())
        try:
            for i in range(3):
                call("POST", "/memories", {"text": f"memory number {i} about topic {i}"})
            for _ in range(3):
                call("GET", "/recall?query=memory&k=3")
            plan = call("POST", "/links/suggest", {"basis": "corecall"})
            assert plan["kind"] == "corecall" and len(plan["links"]) == 3
            assert call("POST", "/links/apply", {"plan": plan}) == {"applied": 3, "skipped": 0}
            assert call("POST", "/links/suggest", {})["kind"] == "autolinks"
        finally:
            server.shutdown()
            server.server_close()
            store.client.close()

    def test_mcp(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "chroma"))
        monkeypatch.setenv("AI_HOUKAI_CORECALL", "1")
        monkeypatch.setattr(mcp_mod, "_store", None)
        try:
            for i in range(3):
                mcp_mod.remember(f"memory number {i} about topic {i}")
            for _ in range(3):
                mcp_mod.recall("memory", k=3)
            plan = mcp_mod.suggest_links(basis="corecall")
            assert plan["kind"] == "corecall" and len(plan["links"]) == 3
            assert mcp_mod.apply_links(plan)["applied"] == 3
            assert "error" in mcp_mod.suggest_links(basis="vibes")
            assert mcp_mod.suggest_links()["kind"] == "autolinks"
        finally:
            if mcp_mod._store is not None:
                mcp_mod._store.client.close()
            mcp_mod._store = None
