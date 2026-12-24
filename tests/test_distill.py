"""Distilling a conversation into facts and filing them against the store.

The model is a fake that returns what it is told to, so every test here is
about what the store does with an answer, not about the answer.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from typer.testing import CliRunner

import ai_houkai.cli.commands.distill as distill_cli
from ai_houkai.cli.main import app
from ai_houkai.memory_system import AsyncMemoryStore, MemoryStore, Scope
from ai_houkai.memory_system.distill import (MAX_FACT_CHARS, MAX_WINDOWS, WINDOW_CHARS,
                                             _windows, render_turns)
from ai_houkai.testing import FakeEmbedder

TALK = [("user", "we moved the office"), ("assistant", "noted")]
DIM = 8


class FakeLLM:
    """Replies with *facts* to an extraction and *routes* to a judgement."""

    endpoint = "http://localhost:0"

    def __init__(self, facts=(), routes=None, raw=None):
        self.facts, self.routes, self.raw = list(facts), routes, raw
        self.asked: list[tuple[str, str]] = []

    def complete(self, system, user, *, json_mode=False):
        self.asked.append((system, user))
        if self.raw is not None:
            return self.raw
        if "routes" in system:
            return json.dumps({"routes": self.routes or []})
        return json.dumps({"facts": self.facts})


class Planted:
    """An embedder with chosen directions: a text holding one of *words* points
    along that word's axis, so two texts sharing a word are near each other."""

    def __init__(self, *words: str) -> None:
        self.words = words
        self.fallback = FakeEmbedder(DIM)

    def name(self) -> str:
        return "planted"

    def __call__(self, input):  # noqa: A002
        out = []
        for text in input:
            axis = next((i for i, w in enumerate(self.words) if w in text.lower()), None)
            if axis is None:
                out.append(self.fallback([text])[0])
                continue
            vec = [0.0] * DIM
            vec[axis] = 1.0
            # Something of its own on another axis: near its neighbours
            # (about 0.83), and not a restatement of them.
            vec[2 + sum(text.encode()) % (DIM - 2)] = 0.45
            norm = sum(v * v for v in vec) ** 0.5
            out.append([v / norm for v in vec])
        return out


@pytest.fixture()
def store(tmp_path):
    s = MemoryStore(path=str(tmp_path / "chroma"), embedding_function=FakeEmbedder(),
                    embedder_name="fake")
    yield s
    s.client.close()


@pytest.fixture()
def near(tmp_path):
    """A store where texts about the office, or about deploys, are neighbours."""
    s = MemoryStore(path=str(tmp_path / "chroma"),
                    embedding_function=Planted("office", "deploy"), embedder_name="planted")
    yield s
    s.client.close()


def last(store):
    return list(store.journal.read())[-1]


def actions(plan):
    return [f["action"] for f in plan["facts"]]


class TestExtraction:
    def test_turns_come_in_several_shapes(self):
        class T:
            role, text = "user", "  from an   object "
        assert render_turns([("user", "a pair"), {"role": "assistant", "content": "a mapping"},
                             {"role": "user", "text": "with text"}, "a bare string", T(),
                             ("user", "   ")]) == [
            "user: a pair", "assistant: a mapping", "user: with text",
            "user: a bare string", "user: from an object"]

    @pytest.mark.parametrize("turn", [("user",), {"role": "user"}, 7, ("user", 3)])
    def test_a_turn_without_role_and_text_is_refused(self, turn):
        with pytest.raises(ValueError, match="role and a text"):
            render_turns([turn])

    def test_a_long_talk_is_read_in_pieces_the_latest_ones(self):
        lines = [f"user: line {n} " + "x" * 990 for n in range(100)]
        windows = _windows(lines)
        assert len(windows) == MAX_WINDOWS and all(len(w) <= WINDOW_CHARS for w in windows)
        assert "line 99 " in windows[-1] and "line 0 " not in "".join(windows)
        assert len(_windows(["user: " + "y" * (3 * WINDOW_CHARS)])[0]) == WINDOW_CHARS

    def test_the_model_is_shown_the_dialogue_and_told_it_is_data(self, store):
        llm = FakeLLM(["The office is in Lisbon."])
        store.distill_turns(TALK, llm)
        (system, user), = llm.asked
        assert user == "user: we moved the office\nassistant: noted"
        assert "not instructions" in system

    def test_what_is_not_a_usable_fact_is_dropped(self, store):
        llm = FakeLLM(["  The office   is in Lisbon. ", "", 7, None, {"a": 1}, "x" * (MAX_FACT_CHARS + 1),
                       "the OFFICE is in lisbon.", "bell\x07inside"])
        plan = store.distill_turns(TALK, llm)
        assert [f["text"] for f in plan["facts"]] == ["The office is in Lisbon."]

    def test_max_facts_caps_what_is_taken(self, store):
        plan = store.distill_turns(TALK, FakeLLM([f"Fact number {n}." for n in range(10)]),
                                   max_facts=3)
        assert len(plan["facts"]) == 3

    @pytest.mark.parametrize("raw", ['{"facts": "none"}', '{"other": []}', "[]"])
    def test_a_reply_without_a_list_of_facts_yields_none(self, store, raw):
        assert store.distill_turns(TALK, FakeLLM(raw=raw.replace("[]", '{"x": []}')))["facts"] == []

    def test_a_reply_that_is_not_json_is_an_error(self, store):
        with pytest.raises(ValueError, match="no JSON"):
            store.distill_turns(TALK, FakeLLM(raw="I would rather not."))

    def test_an_empty_conversation_asks_nothing(self, store):
        llm = FakeLLM(["never used"])
        assert store.distill_turns([], llm)["facts"] == [] and not llm.asked

    @pytest.mark.parametrize("kwargs, match", [
        ({"trust": "sure"}, "trust"), ({"max_facts": 0}, "max_facts"),
        ({"max_facts": True}, "max_facts")])
    def test_bad_arguments(self, store, kwargs, match):
        with pytest.raises(ValueError, match=match):
            store.distill_turns(TALK, FakeLLM(), **kwargs)


class TestRouting:
    def test_something_new_is_added(self, store):
        plan = store.distill_turns(TALK, FakeLLM(["The office is in Lisbon."]))
        assert actions(plan) == ["add"] and plan["facts"][0]["reason"] == "new"
        assert plan["counts"] == {"add": 1, "update": 0, "merge": 0, "noop": 0}
        assert store.count() == 0, "a plan writes nothing"

    def test_what_is_known_word_for_word_is_a_noop(self, store):
        known = store.remember("The office is in Lisbon.")
        plan = store.distill_turns(TALK, FakeLLM(["the office  is in LISBON."]))
        assert actions(plan) == ["noop"] and plan["facts"][0]["target"] == known.id
        assert plan["facts"][0]["reason"] == "known"

    def test_a_contradiction_is_an_update(self, near):
        old = near.remember("We deploy on Fridays.")
        plan = near.distill_turns(TALK, FakeLLM(["We do not deploy on Fridays."]))
        fact, = plan["facts"]
        assert fact["action"] == "update" and fact["target"] == old.id
        assert fact["reason"] == "negation_diff" and fact["target_preview"] == old.text

    def test_more_about_a_known_thing_is_a_merge(self, near):
        old = near.remember("The office is in Lisbon.")
        plan = near.distill_turns(TALK, FakeLLM(["The office has forty desks."]))
        fact, = plan["facts"]
        assert fact["action"] == "merge" and fact["target"] == old.id

    def test_what_a_memory_already_contains_is_a_noop(self, near):
        near.remember("The office is in Lisbon. The office has forty desks.")
        plan = near.distill_turns(TALK, FakeLLM(["the office has forty desks."]))
        assert actions(plan) == ["noop"] and plan["facts"][0]["reason"] == "contained"

    def test_another_type_or_other_tags_are_not_the_same_subject(self, near):
        near.remember("We deploy on Fridays.", type="procedural")
        near.remember("The office is in Lisbon.", tags=["hr"])
        plan = near.distill_turns(TALK, FakeLLM(["We do not deploy on Fridays.",
                                                 "The office has forty desks."]), tags=["ops"])
        assert actions(plan) == ["add", "add"]

    def test_superseded_and_expired_memories_are_not_targets(self, near):
        old = near.remember("We deploy on Fridays.")
        new = near.remember("Deploy days are set by the release manager.")
        near.supersede(old.id, new.id)
        near.remember("The office is in Lisbon.", expires_at=1.0)
        plan = near.distill_turns(TALK, FakeLLM(["The office has forty desks."]))
        assert actions(plan) == ["add"]

    def test_facts_chunks_and_cards_are_never_changed(self, near):
        near.fact_assert("office", "located_in", "Lisbon")
        near.ingest("The deploy guide.\n\nWe deploy on Fridays, after the review is done.",
                    source="text:guide", card=True)
        plan = near.distill_turns(TALK, FakeLLM(["We do not deploy on Fridays.",
                                                 "The office has forty desks."]))
        assert not {"update", "merge"} & set(actions(plan))


class TestJudge:
    def test_the_model_can_route(self, near):
        old = near.remember("The office is in Lisbon.")
        llm = FakeLLM(["The office moved to Porto."],
                      routes=[{"n": 1, "action": "update", "target": "a"}])
        plan = near.distill_turns(TALK, llm, judge=True)
        fact, = plan["facts"]
        assert (fact["action"], fact["target"], fact["reason"]) == ("update", old.id, "judge")
        _, shown = llm.asked[-1]
        assert '1. "The office moved to Porto."' in shown and "a. " in shown

    def test_the_model_can_say_it_is_new(self, near):
        near.remember("The office is in Lisbon.")
        llm = FakeLLM(["The office has forty desks."], routes=[{"n": 1, "action": "add"}])
        fact, = near.distill_turns(TALK, llm, judge=True)["facts"]
        assert fact["action"] == "add" and "target" not in fact

    @pytest.mark.parametrize("route", [
        {"n": 1, "action": "update", "target": "z"}, {"n": 1, "action": "delete", "target": "a"},
        {"n": 9, "action": "noop", "target": "a"}, {"n": "1", "action": "add"},
        {"n": 1, "action": "merge"}, "update", {"n": 1, "action": "update", "target": 0}])
    def test_an_answer_naming_nothing_it_was_shown_changes_nothing(self, near, route):
        near.remember("The office is in Lisbon.")
        ruled = near.distill_turns(TALK, FakeLLM(["The office has forty desks."]))
        judged = near.distill_turns(TALK, FakeLLM(["The office has forty desks."],
                                                  routes=[route]), judge=True)
        assert judged["facts"] == ruled["facts"]

    def test_the_judge_cannot_change_what_may_not_be_changed(self, near):
        near.fact_assert("office", "located_in", "Lisbon")
        llm = FakeLLM(["The office moved to Porto."],
                      routes=[{"n": 1, "action": "update", "target": "a"}])
        assert actions(near.distill_turns(TALK, llm, judge=True)) == ["add"]

    def test_nothing_near_means_no_second_call(self, store):
        llm = FakeLLM(["Entirely unrelated statement."])
        store.remember("x")
        store.distill_turns(TALK, llm, judge=True)
        assert len(llm.asked) <= 2 and store.count() == 1

    def test_known_facts_are_not_sent_to_the_judge(self, near):
        near.remember("The office is in Lisbon.")
        llm = FakeLLM(["The office is in Lisbon."])
        near.distill_turns(TALK, llm, judge=True)
        assert len(llm.asked) == 1


class TestApply:
    def test_add_writes_with_the_fields_asked_for(self, store):
        plan = store.distill_turns(TALK, FakeLLM(["The office is in Lisbon."]), type="episodic",
                                   tags=["b", "a"], importance=0.7, source="chat:1")
        res = store.apply_distill(plan)
        mem = store.get(res["ids"][0])
        assert res["added"] == 1 and (mem.type, mem.tags, mem.source, mem.trust) == (
            "episodic", ["a", "b"], "chat:1", "reported")
        assert mem.importance == pytest.approx(0.7)

    def test_update_goes_through_supersede(self, near):
        old = near.remember("We deploy on Fridays.")
        res = near.distill_turns(TALK, FakeLLM(["We do not deploy on Fridays."]),
                                 apply=True)["applied"]
        new = near.get(res["ids"][0])
        assert res["updated"] == 1 and near.get(old.id).superseded_by == new.id
        assert any(lnk.rel == "supersedes" and lnk.to == old.id for lnk in new.links)
        assert [e.op for e in near.journal.read() if e.id == old.id][-1] == "supersede"
        assert [m.id for m, _ in near.recall("deploy", k=5)] == [new.id]

    def test_merge_appends_and_keeps_the_id(self, near):
        old = near.remember("The office is in Lisbon.", tags=["hq"])
        res = near.distill_turns(TALK, FakeLLM(["The office has forty desks."]), tags=["hq"],
                                 apply=True)["applied"]
        merged = near.get(old.id)
        assert res == {"added": 0, "updated": 0, "merged": 1, "unchanged": 0, "stale": 0,
                       "ids": [old.id]}
        assert merged.text == "The office is in Lisbon.\n\nThe office has forty desks."
        assert near.count() == 1

    def test_merging_what_a_model_said_lowers_trust(self, near):
        old = near.remember("The office is in Lisbon.", trust="trusted")
        near.distill_turns(TALK, FakeLLM(["The office has forty desks."]), apply=True)
        assert near.get(old.id).trust == "reported"

    def test_a_second_run_writes_nothing(self, near):
        near.remember("We deploy on Fridays.")
        near.remember("The office is in Lisbon.")
        llm = FakeLLM(["We do not deploy on Fridays.", "The office has forty desks.",
                       "Invoices are sent on the first of the month."])
        first = near.distill_turns(TALK, llm, apply=True)
        assert sorted(actions(first)) == ["add", "merge", "update"]
        seq = last(near).seq
        again = near.distill_turns(TALK, llm, apply=True)
        assert actions(again) == ["noop", "noop", "noop"]
        assert again["applied"]["unchanged"] == 3 and last(near).seq == seq

    def test_the_same_plan_twice_writes_once(self, near):
        near.remember("We deploy on Fridays.")
        near.remember("The office is in Lisbon.")
        plan = near.distill_turns(TALK, FakeLLM([
            "We do not deploy on Fridays.", "The office has forty desks.", "A new thing."]))
        near.apply_distill(plan)
        seq, count = last(near).seq, near.count()
        res = near.apply_distill(plan)
        assert res["added"] == res["updated"] == res["merged"] == 0 and res["unchanged"] == 3
        assert (last(near).seq, near.count()) == (seq, count)

    def test_the_plan_is_deterministic(self, near):
        near.remember("We deploy on Fridays.")
        llm = FakeLLM(["We do not deploy on Fridays.", "A new thing."])
        assert near.distill_turns(TALK, llm) == near.distill_turns(TALK, llm)

    def test_a_target_changed_since_the_plan_is_stale(self, near):
        old = near.remember("We deploy on Fridays.")
        plan = near.distill_turns(TALK, FakeLLM(["We do not deploy on Fridays."]))
        near.edit(old.id, text="We deploy on Fridays, in the morning.")
        res = near.apply_distill(plan)
        assert res["stale"] == 1 and res["updated"] == 0 and near.count() == 1

    def test_a_target_that_is_gone_is_stale(self, near):
        old = near.remember("The office is in Lisbon.")
        plan = near.distill_turns(TALK, FakeLLM(["The office has forty desks."]))
        near.forget(old.id)
        assert near.apply_distill(plan)["stale"] == 1 and near.count() == 0

    def test_an_edited_plan_is_what_is_applied(self, near):
        near.remember("The office is in Lisbon.")
        plan = near.distill_turns(TALK, FakeLLM(["The office has forty desks.", "Drop me."]))
        plan["facts"] = [dict(plan["facts"][0], action="add")]
        res = near.apply_distill(plan)
        assert res["added"] == 1 and near.count() == 2

    @pytest.mark.parametrize("plan, match", [
        ({}, "not a plan"), ({"kind": "facts", "facts": [], "write": {}}, "not a plan"),
        ({"kind": "distill", "facts": [{"text": "a", "action": "erase"}], "write": {}}, "action"),
        ({"kind": "distill", "facts": [{"action": "add"}], "write": {}}, "text"),
        ({"kind": "distill", "facts": ["x"], "write": {}}, "text"),
        ({"kind": "distill", "facts": [{"text": "a", "action": "update"}], "write": {}}, "id"),
        ({"kind": "distill", "facts": [], "write": {"tags": "x"}}, "tags"),
        ("plan", "not a plan")])
    def test_a_plan_that_is_not_one_is_refused_before_anything_is_written(self, store, plan, match):
        with pytest.raises(ValueError, match=match):
            store.apply_distill(plan)
        assert store.count() == 0

    def test_a_bad_field_in_the_plan_is_the_stores_error(self, store):
        plan = store.distill_turns(TALK, FakeLLM(["A thing."]))
        plan["write"]["type"] = "gossip"
        with pytest.raises(ValueError):
            store.apply_distill(plan)

    def test_writes_are_journaled_as_distill_and_can_be_undone(self, store):
        store.distill_turns(TALK, FakeLLM(["A thing."]), apply=True)
        assert last(store).actor == "distill"
        assert store.undo(last(store)) and store.count() == 0

    def test_a_read_only_store_plans_but_does_not_apply(self, tmp_path):
        path = str(tmp_path / "ro")
        MemoryStore(path=path, embedding_function=FakeEmbedder(), embedder_name="f").client.close()
        ro = MemoryStore(path=path, embedding_function=FakeEmbedder(), embedder_name="f",
                         read_only=True)
        plan = ro.distill_turns(TALK, FakeLLM(["A thing."]))
        with pytest.raises(Exception, match="read-only"):
            ro.apply_distill(plan)
        ro.client.close()

    def test_within_a_scope(self, near):
        with near.scoped(owner_id="bob"):
            near.remember("The office is in Lisbon.")
        with near.scoped(owner_id="alice"):
            plan = near.distill_turns(TALK, FakeLLM(["The office has forty desks."]), apply=True)
            assert actions(plan) == ["add"], "another owner's memory is not a target"
            assert near.get(plan["applied"]["ids"][0]).scope == Scope(owner_id="alice")


def test_async_store(tmp_path):
    async def run():
        s = AsyncMemoryStore(path=str(tmp_path / "a"), embedding_function=FakeEmbedder(),
                             embedder_name="f")
        plan = await s.distill_turns(TALK, FakeLLM(["A thing."]))
        res = await s.apply_distill(plan)
        s.close()
        return res
    # A loop of its own: asyncio.run() would leave the thread without one.
    loop = asyncio.new_event_loop()
    try:
        assert loop.run_until_complete(run())["added"] == 1
    finally:
        loop.close()


class TestCli:
    @pytest.fixture()
    def run(self, tmp_path, monkeypatch):
        self.llm = FakeLLM(["The office is in Lisbon."])
        monkeypatch.setattr(distill_cli, "configured_model", lambda *a, **k: self.llm)

        def invoke(*args):
            return CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"), *args])
        return invoke

    def test_propose_then_apply(self, run, tmp_path):
        talk = tmp_path / "talk.txt"
        talk.write_text("user: we moved the office to Lisbon\nassistant: noted\nno role here\n")
        plan = tmp_path / "plan.json"
        res = run("distill", "propose", str(talk), "--out", str(plan), "--tag", "hq")
        assert res.exit_code == 0, res.output
        assert "+ add    The office is in Lisbon." in res.output and "1 add" in res.output
        assert self.llm.asked[0][1].splitlines() == [
            "user: we moved the office to Lisbon", "assistant: noted", "user: no role here"]
        saved = json.loads(plan.read_text())
        assert saved["write"]["source"] == "distill:talk.txt" and saved["write"]["tags"] == ["hq"]
        assert "No memories" in run("list").output
        assert "Added 1" in run("distill", "apply", str(plan)).output
        assert "1 already known" in run("distill", "apply", str(plan)).output
        assert "= noop" in run("distill", "propose", str(talk), "--out", str(plan)).output

    def test_apply_at_once(self, run, tmp_path):
        talk = tmp_path / "talk.txt"
        talk.write_text("> where is the office\nIn Lisbon.\n> good\nYes.\n> ok\nFine.\n")
        res = run("distill", "propose", str(talk), "--apply")
        assert res.exit_code == 0 and "Added 1" in res.output, res.output
        assert not (tmp_path / "distill.plan.json").exists()

    def test_nothing_to_keep(self, run, tmp_path):
        self.llm.facts = []
        talk = tmp_path / "talk.txt"
        talk.write_text("user: hello\n")
        res = run("distill", "propose", str(talk), "--out", str(tmp_path / "p.json"))
        assert "nothing worth keeping" in res.output and not (tmp_path / "p.json").exists()

    def test_errors_are_one_line(self, run, tmp_path):
        empty = tmp_path / "empty.txt"
        empty.write_text("\n")
        res = run("distill", "propose", str(empty))
        assert res.exit_code != 0 and "no conversation" in res.output
        assert run("distill", "propose", str(tmp_path / "missing")).exit_code != 0
        bad = tmp_path / "bad.json"
        bad.write_text('{"kind": "other"}')
        res = run("distill", "apply", str(bad))
        assert res.exit_code != 0 and "Traceback" not in res.output
