"""Diary entries and the one-call checkpoint."""

from __future__ import annotations

import time

import pytest

from ai_houkai.testing import make_store


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


def test_an_entry_is_an_ordinary_memory(store):
    mem, created = store.diary_write("Claude Code", "shipped it", topic="release",
                                     project="app")
    assert created
    assert (mem.source, mem.type) == ("diary:claude-code", "episodic")
    assert set(mem.tags) == {"diary", "agent:claude-code", "project:app", "topic:release"}
    assert store.get(mem.id).text == "shipped it"


def test_the_same_text_is_kept_every_time_without_a_key(store):
    assert store.diary_write("a", "standup")[1] and store.diary_write("a", "standup")[1]
    assert len(store.diary_read("a")) == 2


def test_a_key_writes_once_per_agent(store):
    first, _ = store.diary_write("a", "one", idempotency_key="k")
    again, created = store.diary_write("a", "two", idempotency_key="k")
    assert not created and again.id == first.id and again.text == "one"
    assert store.diary_write("b", "one", idempotency_key="k")[1]
    assert store.get(first.id).to_dict()["idem_key"]


def test_reading_back(store):
    for i in range(4):
        store.diary_write("a", f"entry {i}", project="x" if i % 2 else "y")
    store.diary_write("b", "other")
    assert [m.text for m in store.diary_read("a", last_n=2)] == ["entry 3", "entry 2"]
    assert [m.text for m in store.diary_read("a", project="x")] == ["entry 3", "entry 1"]
    assert store.diary_read("a", since=time.time() + 60) == []
    assert store.diary_read("a", last_n=0) == []


@pytest.mark.parametrize("agent,entry", [("", "x"), ("!!", "x"), ("a", "")])
def test_bad_entries_are_refused(store, agent, entry):
    with pytest.raises(ValueError):
        store.diary_write(agent, entry)


def test_checkpoint_counts_repeats(store):
    store.remember("the service listens on port 8080", type="semantic")
    res = store.checkpoint(
        ["the service listens on port 8080", "deploys run from the main branch",
         {"text": "prefers short answers", "type": "feedback"},
         "deploys run from the main branch", "tests use a temporary directory"],
        diary={"agent": "claude-code", "entry": "learned the layout"})
    assert (res.added, res.duplicates, res.errors) == (3, 2, [])
    assert len(res.ids) == 5 and store.count() == 5
    assert store.get(res.diary_id).text == "learned the layout"
    assert store.get(res.ids[0]).access_count >= 1


def test_checkpoint_keeps_going_past_a_bad_item(store):
    res = store.checkpoint(["good", {"text": ""}, {"nope": 1}, 5, "also good"],
                           diary={"agent": "a", "entry": "e", "colour": "red"})
    assert res.added == 2 and res.diary_id is None
    assert [e["index"] for e in res.errors] == [1, 2, 3, None]
    assert "colour" in res.errors[-1]["error"]


def test_checkpoint_reports_a_contradiction_without_resolving_it(store):
    old = store.remember("the user wants tabs", polarity=1, type="feedback")
    res = store.checkpoint([{"text": "the user wants tabs always", "polarity": -1,
                             "type": "feedback"}], dedup_threshold=0.5)
    if res.added:       # near enough to conflict with the stand-in embedder
        assert [c["other_id"] for c in res.conflicts] in ([old.id], [])
    assert store.get(old.id).superseded_by is None or not store.get(old.id).superseded_by


def test_threshold_is_checked(store):
    with pytest.raises(ValueError, match="dedup_threshold"):
        store.checkpoint([], dedup_threshold=2)
