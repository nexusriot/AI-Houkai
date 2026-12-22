"""Link proposals from shared names, and what is remembered about them."""

from __future__ import annotations

import json
import time
from collections import Counter

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.maintenance.scheduler import MaintenanceScheduler
from ai_houkai.memory_system.autolinks import StalePlanError, autolinks_path
from ai_houkai.testing import make_store


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


def add(store, name, *entities, **kw):
    return store.remember(f"memory {name}", entities=list(entities), **kw)


def fill(store, n):
    for i in range(n):
        add(store, f"filler {i}", f"Only{i}")


def pairs(plan):
    return {frozenset((e["src"], e["dst"])) for e in plan["links"]}


def test_shared_names_are_proposed_with_the_evidence(store):
    a, b = add(store, "a", "Kestrel", "Hetzner"), add(store, "b", "kestrel", "Hetzner")
    fill(store, 6)
    before = store.collection.get()
    [entry] = store.plan_autolinks()["links"]
    assert (entry["src"], entry["dst"]) == (b.id, a.id)
    assert entry["shared_entities"] == ["Hetzner", "kestrel"]
    assert entry["preview_dst"] == "memory a" and entry["weight"] > 0
    assert store.collection.get() == before


def test_one_common_name_is_not_enough(store):
    for i in range(5):
        add(store, f"m{i}", "Kestrel")
    fill(store, 100)
    assert store.plan_autolinks()["links"] == []


def test_a_rare_name_is_enough_alone(store):
    a, b = add(store, "a", "Kestrel"), add(store, "b", "Kestrel")
    fill(store, 5)
    assert pairs(store.plan_autolinks()) == {frozenset((a.id, b.id))}


def test_a_name_that_is_everywhere_links_nothing(store):
    for i in range(20):
        add(store, f"m{i}", "Kestrel", "Hetzner")
    assert store.plan_autolinks()["links"] == []


def test_ineligible_pairs_are_left_out(store):
    a, b = add(store, "a", "One", "Two"), add(store, "b", "One", "Two")
    store.link(b.id, a.id, "refines")
    c, d = add(store, "c", "Three", "Four"), add(store, "d", "Three", "Four")
    store.supersede(c.id, d.id)
    add(store, "e", "Five", "Six")
    add(store, "f", "Five", "Six", expires_at=time.time() + 0.01)
    fill(store, 6)
    time.sleep(0.02)
    assert store.plan_autolinks()["links"] == []


def test_the_budget_holds_across_cycles(store):
    for i in range(8):
        add(store, f"m{i}", "One", "Two")
    fill(store, 20)
    for _ in range(4):
        store.apply_autolinks(store.plan_autolinks(max_per_memory=2))
    degree = Counter()
    for mem in store.list_recent(100):
        for lnk in mem.links:
            degree.update((mem.id, lnk.to))
    assert degree and max(degree.values()) == 2
    assert store.plan_autolinks(max_per_memory=2)["links"] == []


def test_every_memory_is_connected_before_any_gets_more(store):
    # Four share strong evidence; two others share a weaker pair.
    for i in range(4):
        add(store, f"strong {i}", "One", "Two", "Three")
    x, y = add(store, "x", "Rare"), add(store, "y", "Rare")
    fill(store, 20)
    plan = store.plan_autolinks(max_links=3)
    assert frozenset((x.id, y.id)) in pairs(plan)
    assert len(plan["links"]) == 3
    assert store.plan_autolinks(max_links=0)["links"] == []


def test_applied_links_are_attributed_and_undone_one_by_one(store):
    add(store, "a", "One", "Two"), add(store, "b", "One", "Two")
    add(store, "c", "Three", "Four"), add(store, "d", "Three", "Four")
    fill(store, 6)
    plan = store.plan_autolinks()
    assert store.apply_autolinks(plan) == {"applied": 2, "skipped": 0}
    entries = [e for e in store.journal.tail(20) if e.op == "link"]
    assert [e.actor for e in entries] == ["autolink"] * 2
    assert store.undo(entries[0])
    assert sum(len(m.links) for m in store.list_recent(50)) == 1
    assert store.apply_autolinks(plan, force=True) == {"applied": 1, "skipped": 1}


def test_a_stale_plan_is_refused(store):
    a = add(store, "a", "One", "Two")
    add(store, "b", "One", "Two")
    fill(store, 6)
    plan = json.loads(json.dumps(store.plan_autolinks()))
    store.forget(a.id)
    with pytest.raises(StalePlanError):
        store.apply_autolinks(plan)
    assert store.apply_autolinks(plan, force=True) == {"applied": 0, "skipped": 1}


@pytest.mark.parametrize("plan", [{}, [], {"kind": "topics", "links": []},
                                  {"kind": "autolinks", "links": [{"src": 1}]}])
def test_something_else_is_not_a_plan(store, plan):
    with pytest.raises(ValueError, match="plan"):
        store.apply_autolinks(plan)


def test_pruning_touches_only_links_made_here(store):
    a, b = add(store, "a", "One", "Two"), add(store, "b", "One", "Two")
    c = add(store, "c", "Other")
    fill(store, 6)
    store.apply_autolinks(store.plan_autolinks())
    store.link(a.id, c.id)
    assert store.prune_autolinks()["stale"] == []
    store.edit(a.id, entities=["Changed"])
    assert len(store.prune_autolinks()["stale"]) == 1
    assert sum(len(m.links) for m in store.list_recent(50)) == 2
    assert store.prune_autolinks(apply=True)["removed"] == 1
    assert [lnk.to for lnk in store.get(a.id).links] == [c.id]
    assert store.get(b.id).links == []


def test_losing_the_record_leaves_the_links(store):
    a = add(store, "a", "One", "Two")
    b = add(store, "b", "One", "Two")
    fill(store, 6)
    store.apply_autolinks(store.plan_autolinks())
    autolinks_path(store.path, "docs").unlink()
    store.edit(a.id, entities=[])
    assert store.prune_autolinks(apply=True) == {"stale": [], "removed": 0, "kept": 0}
    assert store.get(b.id).links


def test_the_command_line_round_trip(store, tmp_path):
    add(store, "a", "One", "Two"), add(store, "b", "One", "Two")
    fill(store, 6)
    args = ["--store", str(store.path), "--collection", "docs", "links"]
    run, plan = CliRunner(), tmp_path / "plan.json"
    res = run.invoke(app, [*args, "suggest", "--out", str(plan)])
    assert res.exit_code == 0 and "One, Two" in res.output
    assert "Linked 1" in run.invoke(app, [*args, "apply", str(plan)]).output
    assert "Would unlink 0" in run.invoke(app, [*args, "prune-auto"]).output
    plan.write_text("nope")
    assert run.invoke(app, [*args, "apply", str(plan)]).exit_code != 0


@pytest.mark.parametrize("on,count", [(False, 0), (True, 1)])
def test_maintenance_links_only_when_told_to(store, tmp_path, on, count):
    add(store, "a", "One", "Two"), add(store, "b", "One", "Two")
    fill(store, 6)
    result = MaintenanceScheduler(store, state_path=tmp_path / "s.json", decay_every=None,
                                  autolink_apply=on).tick()
    assert (result.autolinked, result.autolink_error) == (count, None)
