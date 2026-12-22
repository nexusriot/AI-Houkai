"""Source cards: their text, their upkeep, and how they are used in recall."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import ExpandSpec
from ai_houkai.memory_system.cards import CARD_CHARS, build_card_text, llm_topics
from ai_houkai.memory_system.store import Memory
from ai_houkai.testing import make_store

SOURCE = "text:runbook"
PARTS = ["# Release runbook\nWe deployed the payment gateway and fixed the login page.",
         "## Rolling back\nRun the rollback target with the previous version tag again.",
         "Afterwards we removed the old build cache, because it was never used at all.",
         "The last paragraph talks about nothing in particular, only to be long enough."]
DOC = "\n\n".join(PARTS)


@pytest.fixture
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


def ingest(store, text=DOC, **kw):
    kw.setdefault("card", True)
    return store.ingest(text, source=SOURCE, max_chars=90, **kw)


def cards(store):
    return [m for m in store.list_recent(100) if "card" in m.tags]


def chunk(text, at=0.0, **kw):
    return Memory(id=str(id(text)), text=text, type="episodic", created_at=at, **kw)


def test_the_text_is_built_from_the_chunks():
    chunks = [chunk(p, 86400.0 * i, entities=e) for i, (p, e) in enumerate(
        zip(PARTS, (["Kestrel"], ["Hetzner"], ["kestrel", "Falcon"], [])))]
    text = build_card_text(SOURCE, chunks)
    assert text == build_card_text(SOURCE, chunks)
    assert text.split("\n") == [
        "Release runbook",
        "Topics: Rolling back, payment gateway, login page, old build cache",
        "Mentions: Kestrel, Falcon, Hetzner",
        "Span: 1970-01-01 – 1970-01-04, 4 chunks"]


@pytest.mark.parametrize("source,text,title", [
    ("file:/a/b/notes.md", "no headings here", "notes.md"),
    ("text:my-id", "no headings here", "my-id"),
    ("transcript:claude:1", "> how do I\nanswer", "how do I"),
])
def test_titles(source, text, title):
    assert build_card_text(source, [chunk(text)]).split("\n")[0] == title


def test_a_card_is_short():
    body = "\n".join(f"## A rather long heading number {i} on things" for i in range(40))
    names = [f"Some Quite Long Name {i}" for i in range(20)]
    text = build_card_text(SOURCE, [chunk(body, entities=names)])
    assert len(text) <= CARD_CHARS and "Span:" in text


def test_no_card_unless_asked(store):
    assert ingest(store, card=False).card_id is None
    assert len(store.list_recent(100)) == 4


def test_what_a_card_holds(store):
    res = ingest(store, tags=["project:x", "other"], trust="reported", importance=0.9)
    [card] = cards(store)
    assert card.id == res.card_id == store.source_status(SOURCE).card_id
    assert (card.type, card.source, card.trust) == ("semantic", f"card:{SOURCE}", "reported")
    assert card.tags == ["card", "project:x"] and card.importance == pytest.approx(0.6)
    assert {(lnk.to, lnk.rel) for lnk in card.links} == {(i, "derived_from") for i in res.ids}
    assert store.history(card.id)[0].actor == "ingest"


def test_repeating_an_ingest_leaves_the_card_alone(store):
    card_id = ingest(store).card_id
    before = store.get(card_id).to_dict()
    for kw in ({}, {"card": False}):
        assert ingest(store, **kw).card_id == card_id
    assert store.get(card_id).to_dict() == before
    assert len(store.history(card_id)) == 1


def test_a_card_can_be_asked_for_later(store):
    ingest(store, card=False)
    res = ingest(store)
    assert res.status == "unchanged" and store.get(res.card_id)


def test_a_change_updates_the_card_in_place(store):
    first = ingest(store)
    second = ingest(store, DOC.replace("# Release runbook", "# Shipping runbook"), card=False)
    assert second.card_id == first.card_id
    [card] = cards(store)
    assert card.text.startswith("Shipping runbook")
    assert {lnk.to for lnk in card.links} == set(second.ids)
    assert all(store.get(lnk.to) for lnk in card.links)


def test_the_same_text_only_moves_the_links(store):
    first = ingest(store)
    text = store.get(first.card_id).text
    second = ingest(store, DOC.replace("only to be long enough", "just to be long enough"))
    card = store.get(first.card_id)
    assert card.text == text and {lnk.to for lnk in card.links} == set(second.ids)


def test_a_source_that_shrinks_loses_its_card(store):
    ingest(store)
    assert ingest(store, PARTS[3]).card_id is None
    assert cards(store) == []


def test_an_interrupted_ingest_still_ends_with_a_correct_card(store, monkeypatch):
    first = ingest(store)
    with monkeypatch.context() as m:
        m.setattr(type(store), "_sync_card", lambda *a: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError):
            ingest(store, DOC.replace("Rolling back", "Going back"))
    res = ingest(store, DOC.replace("Rolling back", "Going back"))
    assert res.status == "unchanged" and res.card_id == first.card_id
    card = store.get(res.card_id)
    assert "Going back" in card.text and {lnk.to for lnk in card.links} == set(res.ids)


def test_a_partial_ingest_waits_with_the_card(store):
    assert ingest(store, max_chunks=2).card_id is None
    assert cards(store) == []
    assert ingest(store, max_chunks=2).card_id


def test_many_chunks_are_sampled_evenly(store):
    text = "\n\n".join(f"Paragraph {i} is about the topic with number {i}." for i in range(120))
    res = store.ingest(text, source=SOURCE, max_chars=50, card=True)
    links = [lnk.to for lnk in store.get(res.card_id).links]
    assert len(links) == 50 == len(set(links))
    assert res.ids.index(links[-1]) > 110


@pytest.mark.parametrize("hard", [True, False])
def test_forgetting_a_source_takes_the_card(store, hard):
    ingest(store)
    assert store.forget_source(SOURCE) == 4 and cards(store)
    assert store.forget_source(SOURCE, dry_run=False, hard=hard) == 4
    assert store.list_recent(100) == []


QUERY = ExpandSpec(rels=("derived_from",), cap=6, score=0.9, rerank=True, score_by="query")


def test_a_card_only_nominates(store):
    """Chunks that say nothing on the query stay out, unlike with "hop"."""
    card = store.get(ingest(store).card_id)
    for i in range(30):
        store.remember(f"release runbook entry {i}")
    ids = {lnk.to for lnk in card.links}
    query = card.text
    chunks = {}
    for by in ("hop", "query"):
        spec = ExpandSpec(rels=("derived_from",), cap=6, score=0.99, rerank=True, score_by=by)
        rows = store.recall(query, k=5, mode="semantic", overfetch=1, expand=spec, touch=False)
        chunks[by] = [m.id for m, _ in rows if m.id in ids]
    assert len(chunks["hop"]) == 4 and len(chunks["query"]) < 4


def test_a_nominated_row_is_scored_like_any_other(store):
    a = store.remember("alpha one")
    b = store.remember("beta two")
    store.link(a.id, b.id, "derived_from")
    rows = store.recall("alpha one", k=5, mode="semantic", touch=False)
    own = {m.id: s for m, s in rows}
    spec = ExpandSpec(rels=("derived_from",), rerank=True, score=0.5, score_by="query")
    got = store.recall("alpha one", k=1, overfetch=1, mode="semantic", expand=spec,
                       explain=True, touch=False)
    assert got[0][0].id == a.id
    pool = store._nominate(
        {"ids": [[a.id]], "documents": [[a.text]], "metadatas": [[a.to_metadata()]],
         "distances": [[0.0]], "embeddings": [[]]}, "alpha one", [(store.get(a.id), 1.0)], 1,
        spec, lambda res, expl: store._semantic_filter(res, None, False), lambda m: True,
        None, False)
    assert dict((m.id, s) for m, s in pool)[b.id] == pytest.approx(own[b.id] * 0.5, abs=1e-4)


def test_nominations_obey_filters_and_the_cap(store):
    a = store.remember("alpha one")
    others = [store.remember(f"beta {i}") for i in range(6)]
    for m in others:
        store.link(a.id, m.id, "derived_from")
    store.edit(others[0].id, trust="untrusted")
    spec = ExpandSpec(rels=("derived_from",), cap=2, rerank=True, score_by="query")
    rows = store.recall("alpha one", k=10, overfetch=1, mode="semantic", expand=spec,
                        min_trust="trusted", touch=False)
    assert others[0].id not in [m.id for m, _ in rows]


def test_a_bad_value_is_refused(store):
    with pytest.raises(ValueError, match="score_by"):
        store.recall("x", expand=ExpandSpec(score_by="magic"))


@pytest.mark.parametrize("spec", [
    None, QUERY, ExpandSpec(rels=("derived_from",), cap=6),
    ExpandSpec(rels=("derived_from",), cap=6, rerank=True)])
def test_cards_can_be_left_out(store, spec):
    card = store.get(ingest(store).card_id)
    rows = store.recall(card.text, k=5, expand=spec, exclude_tags=("card",), touch=False)
    assert rows and card.id not in [m.id for m, _ in rows]
    assert card.id in [m.id for m, _ in store.recall(card.text, k=5, touch=False)]


def test_a_left_out_card_still_brings_its_chunks(store):
    card = store.get(ingest(store).card_id)
    for i in range(30):
        store.remember(f"filler {i}")
    rows = store.recall(card.text, k=1, overfetch=1, exclude_tags=("card",), touch=False,
                        expand=ExpandSpec(rels=("derived_from",), cap=6))
    assert {lnk.to for lnk in card.links} <= {m.id for m, _ in rows}


def test_packs_leave_cards_out_when_following_them(store):
    card = store.get(ingest(store).card_id)
    ids = lambda **kw: [i.memory.id for i in store.recall_pack(card.text, **kw).items]
    assert card.id in ids()
    assert card.id not in ids(expand=QUERY)
    assert card.id in ids(expand=QUERY, exclude_tags=())


@pytest.mark.parametrize("bad", ["card"])
def test_exclude_tags_is_a_list(store, bad):
    with pytest.raises(ValueError, match="exclude_tags"):
        store.recall("x", exclude_tags=bad)


def test_a_model_can_write_the_topics(store):
    class Model:
        endpoint = "http://localhost"

        def complete(self, system, user, *, json_mode=False):
            assert "payment gateway" in user
            return json.dumps({"topics": ["release process", 3]})
    res = ingest(store, card_topics_fn=llm_topics(Model()))
    assert "Topics: release process\n" in store.get(res.card_id).text


def test_the_command_line(store, tmp_path):
    path = tmp_path / "runbook.md"
    path.write_text(DOC)
    args = ["--store", str(store.path), "--collection", "docs", "ingest", str(path),
            "--max-chars", "90", "--yes"]
    run = CliRunner()
    assert run.invoke(app, [*args, "--cards", "maybe"]).exit_code == 2
    assert run.invoke(app, args).exit_code == 0
    assert cards(store) == []
    # Asking for a card later works, although no chunk is new.
    assert run.invoke(app, [*args, "--cards", "on"]).exit_code == 0
    [card] = cards(store)
    assert card.text.startswith("Release runbook")
