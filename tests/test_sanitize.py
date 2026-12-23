"""The query sanitiser: which part of an over-long query is searched for."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ai_houkai.mcp_server.server as srv
from ai_houkai.http_server import server as http_mod
from ai_houkai.memory_system.sanitize import (
    MAX_QUERY_CHARS,
    SAFE_QUERY_CHARS,
    remote_default,
    sanitize_query,
)

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "sanitize_cases.json").read_text("utf-8"))
QUESTION = "How do we roll back a release?"
LONG = ("You are a careful assistant working on a big project. " * 60)[:2970] \
    + "\n" + QUESTION


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_table(case):
    raw = "boilerplate " * (case.get("pad", 0) // 12) + case["raw"]
    got = sanitize_query(raw)
    assert (got.clean, got.method) == (case["clean"], case["method"])
    assert got.original_length == len(raw)
    assert got.truncated is (got.method != "passthrough")


def test_exactly_the_safe_length_passes_through():
    raw = ("word " * SAFE_QUERY_CHARS)[:SAFE_QUERY_CHARS - 1] + "x"
    assert len(raw) == SAFE_QUERY_CHARS
    assert sanitize_query(raw).method == "passthrough"
    assert sanitize_query(raw).clean == raw


def test_tail_truncation_never_splits_a_word():
    words = [f"token{i:04d}" for i in range(200)]
    got = sanitize_query(" ".join(words))
    assert got.method == "tail_truncation" and got.truncated
    assert len(got.clean) <= MAX_QUERY_CHARS
    assert got.clean.split() == words[-len(got.clean.split()):]


def test_an_unbroken_blob_is_still_capped():
    got = sanitize_query("x" * 1000)
    assert got.clean == "x" * MAX_QUERY_CHARS


def test_a_version_number_is_not_a_sentence_end():
    raw = "context " * 40 + "\nWhat changed in v1.2 of the API?"
    assert sanitize_query(raw).clean == "What changed in v1.2 of the API?"


def test_a_long_prompt_recalls_what_its_question_recalls(fake_store):
    for i in range(12):
        fake_store.remember(f"note number {i} about something")
    fake_store.remember(QUESTION)
    bare = fake_store.recall(QUESTION, k=3, touch=False)
    long = fake_store.recall(LONG, k=3, touch=False, sanitize_query=True)
    assert [m.id for m, _ in long] == [m.id for m, _ in bare]
    raw = fake_store.recall(LONG, k=3, touch=False)
    assert [m.id for m, _ in raw] != [m.id for m, _ in bare]


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_a_short_query_is_unaffected(fake_store, monkeypatch, mode):
    for i in range(8):
        fake_store.remember(f"note number {i} about something")
    monkeypatch.setattr("ai_houkai.memory_system.recall.time.time",
                        lambda now=4102444800.0: now)
    query = "q" * SAFE_QUERY_CHARS
    off = fake_store.recall(query, k=5, mode=mode, touch=False)
    on = fake_store.recall(query, k=5, mode=mode, touch=False, sanitize_query=True)
    assert [(m.id, s) for m, s in on] == [(m.id, s) for m, s in off]


def test_explain_reports_what_was_searched_for(fake_store):
    fake_store.remember(QUESTION)
    hits = fake_store.recall(LONG, sanitize_query=True, explain=True)
    assert hits[0][2]["_query"] == {
        "clean": QUESTION, "method": "question_extraction",
        "original_length": len(LONG), "truncated": True}
    assert "_query" not in fake_store.recall(LONG, explain=True)[0][2]


def test_auto_context_extracts_phrases_from_the_clean_task(fake_store):
    fake_store.remember(QUESTION)
    pack = fake_store.auto_context_pack(LONG, sanitize_query=True)
    assert pack.queries[0] == QUESTION
    assert not any("careful" in q for q in pack.queries)


@pytest.mark.parametrize("value,expected", [
    ("", True), ("1", True), ("0", False), ("false", False), ("OFF", False)])
def test_remote_default_follows_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("AI_HOUKAI_SANITIZE_QUERY", value)
    assert remote_default() is expected


class TestRemoteSurfaces:
    @pytest.fixture()
    def seen(self, fake_store, monkeypatch):
        fake_store.remember(QUESTION)
        monkeypatch.setattr(srv, "_store", fake_store)
        monkeypatch.delenv("AI_HOUKAI_SANITIZE_QUERY", raising=False)
        return fake_store

    def test_mcp_cleans_by_default_and_can_be_told_not_to(self, seen):
        on = srv.recall(query=LONG, explain=True)
        assert on[0]["explain"]["_query"]["clean"] == QUESTION
        off = srv.recall(query=LONG, explain=True, sanitize_query=False)
        assert "_query" not in off[0]["explain"]

    def test_mcp_default_is_configurable(self, seen, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_SANITIZE_QUERY", "0")
        assert "_query" not in srv.recall(query=LONG, explain=True)[0]["explain"]

    def test_http_reports_the_query_at_the_top_level(self, seen):
        _, body = http_mod._recall(seen, None, {}, {"query": LONG, "explain": True})
        assert body["query"]["clean"] == QUESTION
        assert "_query" not in body["results"][0]["explain"]

    def test_http_get_takes_the_parameter(self, seen):
        params = {"query": [LONG], "explain": ["true"], "sanitize_query": ["false"]}
        _, body = http_mod._recall(seen, None, params, None)
        assert "query" not in body
