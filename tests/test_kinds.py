"""The heuristic kind classifier and what it does to an ingested chunk."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.kinds import KINDS, classify_kind
from ai_houkai.testing import FakeEmbedder
from ai_houkai.transcripts import NormalizedTranscript, Turn

CASES = json.loads((Path(__file__).parent / "fixtures" / "kind_cases.json").read_text())

TEXT = ("We decided to go with Postgres instead of MySQL.\n\n"
        "The nightly backup keeps failing with an error.\n\n"
        "The office is on the fourth floor of the building.")


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(path=str(tmp_path / "chroma"), collection="docs",
                    embedding_function=FakeEmbedder())
    yield s
    s.client.close()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["text"][:30] or "empty")
def test_cases(case):
    assert classify_kind(case["text"], user_text=case.get("user")) == case["kind"]


def test_every_kind_has_a_case():
    assert {c["kind"] for c in CASES} == {*KINDS, None}


def test_off_by_default(store):
    ids = store.ingest(TEXT, source="text:a").ids
    assert all(store.get(i).tags == [] and store.get(i).type == "episodic" for i in ids)


def test_classified_chunks_get_a_tag_and_type(store):
    ids = store.ingest(TEXT, source="text:a", classify=True, tags=["x"]).ids
    got = [(m.type, m.tags) for m in map(store.get, ids)]
    assert got == [("semantic", ["x", "kind:decision"]), ("episodic", ["x", "kind:problem"]),
                   ("episodic", ["x"])]


def test_turning_it_on_later_reaches_filed_chunks(store):
    first = store.ingest(TEXT, source="text:a", tags=["x"])
    on = store.ingest(TEXT, source="text:a", tags=["x"], classify=True)
    assert on.ids == first.ids and store.get(on.ids[0]).tags == ["x", "kind:decision"]
    store.ingest(TEXT, source="text:a", tags=["x"])
    assert store.get(on.ids[0]).tags == ["x"] and store.get(on.ids[0]).type == "episodic"


def test_only_the_user_can_state_a_preference(store):
    def filed(asked, answered, sid):
        t = NormalizedTranscript("plain", sid, None,
                                 (Turn("user", asked), Turn("assistant", answered)))
        return store.get(store.ingest_transcript(t, classify=True).ids[0])

    said = filed("I prefer short commit messages, always.", "Understood, will do.", "s1")
    assert said.type == "feedback" and "kind:preference" in said.tags
    heard = filed("What will you do about the logs?", "I prefer to check them first.", "s2")
    assert heard.type == "episodic" and "kind:preference" not in heard.tags
