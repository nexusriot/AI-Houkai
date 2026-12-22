"""Topics: one model call to name them, stored vectors to place memories."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.autolinks import StalePlanError
from ai_houkai.memory_system.topics import _sample, apply_topics, assign_topics, plan_topics


class AxisEmbedder:
    """Texts about deploys and billing on two axes; anything else on a third."""

    def __init__(self):
        self.calls = 0

    def __call__(self, input):
        self.calls += 1
        return [[1.0 if "deploy" in t else 0.0, 1.0 if "bill" in t else 0.0,
                 0.0 if "deploy" in t or "bill" in t else 1.0, 0.01] for t in input]


class Model:
    endpoint = "http://localhost:1"

    def __init__(self, *topics):
        self.topics, self.prompt = topics, ""

    def complete(self, system, user, *, json_mode=False):
        self.prompt = user
        topics = []
        for name, word in self.topics:
            numbers = [int(line[1:line.index("]")]) for line in user.splitlines()
                       if line.startswith("[") and word in line]
            topics.append({"name": name, "description": word, "keywords": [word],
                           "samples": [*numbers, 999, "x", True]})
        return "Sure:\n```json\n" + json.dumps({"topics": topics}) + "\n```"


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(path=str(tmp_path / "db" / "chroma"), collection="docs",
                    embedding_function=AxisEmbedder())
    for i in range(4):
        s.remember(f"deploy note {i}")
        s.remember(f"billing note {i}", type="episodic")
    s.remember("lunch is at noon")
    yield s
    s.client.close()


PLAN = [("Release Work", "deploy"), ("billing", "bill")]


def tags(store):
    return {m.text: m.tags for m in store.list_recent(100)}


def test_propose_then_apply(store):
    model = Model(*PLAN)
    plan = plan_topics(store, model)
    assert [t["name"] for t in plan["topics"]] == ["release-work", "billing"]
    assert all(len(t["exemplars"]) == 4 for t in plan["topics"])
    assert not any(tags(store).values())
    result = apply_topics(store, json.loads(json.dumps(plan)))
    assert {n: t["count"] for n, t in result["topics"].items()} == {
        "release-work": 4, "billing": 4}
    assert result["unplaced"] == 1
    assert tags(store)["deploy note 1"] == ["topic:release-work"]
    assert tags(store)["lunch is at noon"] == []
    mem = next(m for m in store.list_recent(100) if m.text == "deploy note 1")
    assert store.history(mem.id)[-1].actor == "topics"


def test_a_chosen_topic_is_never_replaced_and_nothing_is_embedded(store):
    mine = store.remember("deploy by hand", tags=["topic:mine", "x"])
    plan = plan_topics(store, Model(*PLAN))
    before = store._embed_fn.calls
    apply_topics(store, plan)
    assert store._embed_fn.calls == before
    assert store.get(mine.id).tags == ["topic:mine", "x"]


def test_names_in_use_are_offered_to_the_model(store):
    store.remember("deploy by hand", tags=["topic:releases"])
    model = Model(*PLAN)
    plan_topics(store, model)
    assert "releases" in model.prompt.split("Memories:")[0]


def test_a_stale_plan_is_refused(store):
    plan = plan_topics(store, Model(*PLAN))
    store.remember("deploy something new")
    with pytest.raises(StalePlanError):
        apply_topics(store, plan)
    assert apply_topics(store, plan, force=True)["topics"]["release-work"]["count"] == 5


def test_an_edited_plan_is_honoured(store):
    plan = plan_topics(store, Model(*PLAN))
    plan["topics"] = [{**plan["topics"][0], "name": "shipping"}]
    assert set(assign_topics(store, plan)["assignments"].values()) == {"shipping"}
    plan["topics"] *= 2
    with pytest.raises(ValueError, match="twice"):
        assign_topics(store, plan)


@pytest.mark.parametrize("topics", [[], [{}], [{"name": "!!"}], [3]])
def test_unusable_topics(store, topics):
    with pytest.raises(ValueError):
        plan_topics(store, topics=topics)


def test_a_reply_without_topics_is_an_error(store):
    class Vague(Model):
        def complete(self, *a, **k):
            return "I cannot help with that."
    with pytest.raises(ValueError, match="JSON"):
        plan_topics(store, Vague())


def test_sampling_is_repeatable_and_covers_every_type(store):
    mems = store.list_recent(100)
    first = _sample(mems, 4, 0)
    assert [m.id for m in first] == [m.id for m in _sample(mems, 4, 0)]
    assert len(first) == 4 and {m.type for m in first} == {"semantic", "episodic"}
    assert len(_sample(mems, 100, 0)) == len(mems)


def test_the_command_line_with_your_own_topics(store, tmp_path, monkeypatch):
    mine, plan = tmp_path / "topics.json", tmp_path / "plan.json"
    mine.write_text(json.dumps([{"name": "deploys", "description": "deploy work"}]))
    monkeypatch.setattr("ai_houkai.memory_system.store.local_embedder",
                        lambda *_: AxisEmbedder())
    args = ["--store", str(store.path), "--collection", "docs", "topics"]
    run = CliRunner()
    res = run.invoke(app, [*args, "propose", "--from-file", str(mine), "--out", str(plan)])
    assert res.exit_code == 0, res.output
    assert "4  deploys" in res.output
    res = run.invoke(app, [*args, "apply", str(plan)])
    assert "Tagged 4 memories" in res.output
    assert run.invoke(app, [*args, "propose", "--out", str(plan)]).exit_code == 1
