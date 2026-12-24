"""The fact layer: assertion, closing, crash recovery, history, normalising."""

from __future__ import annotations

import json
import random
import time

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import DecayEngine, ReflectionEngine, facts
from ai_houkai.memory_system.autolinks import StalePlanError
from ai_houkai.memory_system.curation import MergeError
from ai_houkai.memory_system.facts import load_vocabulary, normalise_predicate
from ai_houkai.testing import make_store

DAY = 86400.0
T0 = 1_700_000_000.0


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(facts, "user_vocabulary_path", lambda: tmp_path / "predicates.json")
    s = make_store(tmp_path / "db" / "chroma", collection="docs")
    yield s
    s.client.close()


def objects(mems):
    return sorted(m.fact_object for m in mems)


def journal(store):
    return list(store.journal.tail(1000))


def test_a_fact_is_a_memory(store):
    res = store.fact_assert("Maya", "Works on", "billing-service", source="chat")
    mem = store.get(res.memory.id)
    assert (res.action, res.closed) == ("created", [])
    assert mem.text == "Maya works on billing-service"
    assert (mem.type, mem.tags, mem.source) == ("semantic", ["fact"], "chat")
    assert mem.fact_fields() == {"fact_subject": "maya", "fact_predicate": "works_on",
                                 "fact_object": "billing-service"}
    assert mem.entities == ["Maya"] and mem.valid_from
    assert store.fact_assert("api", "owns", "Ana").memory.entities == ["Ana", "api"]
    assert store.history(mem.id)[0].actor == "fact"
    assert store.recall("Maya works on billing-service", k=1)[0][0].id == mem.id


def test_stating_it_again_writes_nothing(store):
    first = store.fact_assert("API", "owns", "Ana")
    before = journal(store)
    again = store.fact_assert(" api ", "OWNS", "ana")
    assert (again.action, again.memory.id) == ("unchanged", first.memory.id)
    assert journal(store) == before and store.collection.count() == 1


def test_restating_can_only_raise_importance(store):
    a = store.fact_assert("api", "owns", "Ana", importance=0.5).memory
    store.fact_assert("api", "owns", "Ana", importance=0.2)
    assert store.get(a.id).importance == 0.5
    store.fact_assert("api", "owns", "Ana", importance=0.9)
    assert store.get(a.id).importance == 0.9


def test_a_new_value_ends_the_old_one(store):
    old = store.fact_assert("api", "owns", "Ana", valid_from=T0).memory
    res = store.fact_assert("api", "owns", "Ben", valid_from=T0 + DAY)
    assert (res.action, res.closed) == ("superseded", [old.id])
    old = store.get(old.id)
    assert (old.valid_until, old.superseded_by) == (T0 + DAY, res.memory.id)
    at = lambda t: objects(store.fact_query("api", "owns", as_of=t).active)
    assert at(T0 - 1) == []
    assert at(T0) == at(T0 + DAY - 1) == ["Ana"]
    assert at(T0 + DAY) == at(T0 + 9 * DAY) == ["Ben"]


@pytest.mark.parametrize("offset", [0.0, -DAY])
def test_the_past_is_closed(store, offset):
    """Refused before anything is written."""
    store.fact_assert("api", "owns", "Ana", valid_from=T0)
    before, count = journal(store), store.collection.count()
    with pytest.raises(ValueError, match="inserted into the past"):
        store.fact_assert("api", "owns", "Ben", valid_from=T0 + offset)
    assert journal(store) == before and store.collection.count() == count


def test_a_changed_extension_is_a_changed_value(store):
    store.fact_assert("api", "entrypoint", "src/app.py", valid_from=T0)
    assert store.fact_assert("api", "entrypoint", "src/app.js").action == "superseded"


def test_many_values_live_side_by_side(store):
    store.fact_assert("api", "uses", "Redis")
    assert store.fact_assert("api", "uses", "Postgres").action == "created"
    assert objects(store.fact_query("api", "uses").active) == ["Postgres", "Redis"]
    res = store.fact_assert("api", "uses", "Falcon", single_valued=True)
    assert len(res.closed) == 2


def test_assertions_within_one_clock_tick(store, monkeypatch):
    monkeypatch.setattr(facts.time, "time", lambda: T0)
    store.fact_assert("api", "owns", "Ana")
    assert store.fact_assert("api", "owns", "Ben").action == "superseded"


class Row:
    """The least of a memory that assertion works with."""

    def __init__(self, n, subject, predicate, obj, start):
        self.id, self.text = str(n), f"{subject} {predicate} {obj}"
        self.fact_subject, self.fact_predicate, self.fact_object = subject, predicate, obj
        self.valid_from, self.valid_until, self.created_at = start, 0.0, start
        self.superseded_by, self.superseded_at, self.expires_at = "", 0.0, 0.0
        self.importance, self.trust = 0.5, "trusted"


class facts_nullcontext:
    def __init__(self, *_):
        pass

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class Books(facts.FactsMixin):
    """Facts over a list, so thousands of histories take seconds."""

    def __init__(self):
        self.rows = []

    def _fact_rows(self, subject=None, predicate=None):
        return [r for r in self.rows if subject in (None, r.fact_subject)
                and predicate in (None, r.fact_predicate)]

    def as_actor(self, _):
        return facts_nullcontext()

    def _build_memory(self, text, type, tags, importance, source, *, valid_from, **kw):
        return Row(len(self.rows), "", "", "", valid_from)

    def _make_room(self, n, keep=()):
        pass

    _quota_waived = _write_lock = facts_nullcontext

    def _as_stored(self, text):
        return text

    def _add_built(self, mems):
        self.rows += mems

    def get(self, mid):
        return self.rows[int(mid)]

    def edit(self, mid, **changes):
        row = self.get(mid)
        until = changes.get("valid_until", row.valid_until)
        assert not until or until > row.valid_from      # what the store enforces
        for name, value in changes.items():
            setattr(row, name, value)
        return row

    def _end_facts(self, rows, ts):
        return [self.edit(r.id, valid_until=ts).id for r in rows]

    def _supersede_many(self, olds, new):
        for old in olds:
            assert old != new and not self.get(old).superseded_by
            self.get(old).superseded_by, self.get(old).superseded_at = new, T0


def check_history(book, ts):
    starts = [r.valid_from for r in book.rows]
    for t in ts:
        active = book.fact_query("s", "owns", as_of=t).active
        assert len(active) == (1 if starts and t >= min(starts) else 0), (t, starts)


def test_exactly_one_value_at_any_time():
    """10 000 random histories, asked at and around every boundary."""
    rng = random.Random(7)
    for _ in range(10_000):
        book, seen = Books(), []
        for _ in range(rng.randint(1, 7)):
            obj, t = rng.choice("abc"), T0 + rng.randint(0, 12)
            count = len(book.rows)
            current = next((r for r in book.rows if not r.valid_until), None)
            late = current and current.fact_object != obj and current.valid_from >= t
            if late:
                with pytest.raises(ValueError):
                    book.fact_assert("s", "owns", obj, valid_from=t)
                assert len(book.rows) == count
                continue
            res = book.fact_assert("s", "owns", obj, valid_from=t)
            assert (len(book.rows) == count) == (res.action == "unchanged")
            seen.append(t)
        check_history(book, {x for t in seen for x in (t - 0.5, t, t + 0.5)})
        chain = [r for r in book.rows if not r.superseded_by]
        assert len(chain) == 1


def test_random_histories_on_a_real_store(store):
    rng = random.Random(3)
    for n in range(12):
        t = T0
        for _ in range(5):
            t += rng.randint(1, 5)
            store.fact_assert(f"subject {n}", "owns", rng.choice("abc"), valid_from=t)
        for probe in range(int(T0), int(t) + 2):
            active = store.fact_query(f"subject {n}", "owns", as_of=probe).active
            first = store.fact_timeline(f"subject {n}")[0].valid_from
            assert len(active) == (probe >= first)


class Crash(RuntimeError):
    pass


@pytest.mark.parametrize("step", ["_end_facts", "_supersede_many"])
@pytest.mark.parametrize("dated", [True, False])
def test_repeating_after_a_crash_finishes_the_job(store, monkeypatch, step, dated):
    old = store.fact_assert("api", "owns", "Ana", valid_from=T0).memory
    when = {"valid_from": T0 + DAY} if dated else {}

    def crash(self, *a, **kw):
        raise Crash
    with monkeypatch.context() as m:
        m.setattr(type(store), step, crash)
        with pytest.raises(Crash):
            store.fact_assert("api", "owns", "Ben", **when)
    assert store.collection.count() == 2

    res = store.fact_assert("api", "owns", "Ben", **when)
    assert (res.action, res.closed) == ("unchanged", [old.id])
    assert objects(store.fact_query("api", "owns").active) == ["Ben"]
    old = store.get(old.id)
    assert old.superseded_by == res.memory.id and old.valid_until == res.memory.valid_from
    before = journal(store)
    assert store.fact_assert("api", "owns", "Ben", **when).closed == []
    assert journal(store) == before


def test_decay_never_takes_a_fact(store):
    store.fact_assert("api", "owns", "Ana", valid_from=T0, importance=0.0)
    store.fact_assert("api", "owns", "Ben", importance=0.0)
    other = store.remember("an old note", importance=0.0)
    later = time.time() + 400 * DAY
    assert [m.id for m in DecayEngine(store).prune(now=later)] == [other.id]
    store.trash_purge_expired(30, now=later)
    assert objects(store.fact_timeline("api")) == ["Ana", "Ben"]


def test_retracting(store):
    store.fact_assert("api", "uses", "Redis", valid_from=T0)
    store.fact_assert("api", "uses", "Kafka", valid_from=T0)
    assert store.fact_retract("api", "uses", "redis", ended=T0 + DAY) == 1
    assert objects(store.fact_query("api", "uses").active) == ["Kafka"]
    assert objects(store.fact_query("api", "uses", as_of=T0).active) == ["Kafka", "Redis"]
    assert store.fact_retract("api", "uses") == 1
    assert store.fact_retract("api", "uses") == 0
    assert store.collection.count() == 2


def test_an_end_before_the_start_writes_nothing(store):
    store.fact_assert("api", "uses", "Redis", valid_from=T0 - DAY)
    store.fact_assert("api", "uses", "Kafka", valid_from=T0 + DAY)
    before = journal(store)
    for ended in (T0, T0 + DAY):
        with pytest.raises(ValueError, match="cannot end"):
            store.fact_retract("api", "uses", ended=ended)
    assert journal(store) == before


def test_recall_as_of_finds_the_value_of_that_time(store):
    store.fact_assert("api", "owns", "Ana", valid_from=T0)
    store.fact_assert("api", "owns", "Ben", valid_from=T0 + DAY)
    at = lambda **kw: objects(m for m, _ in store.recall("api owns Ana", touch=False, **kw))
    assert at() == ["Ben"]
    assert at(as_of=T0 + 5) == ["Ana"]
    assert at(as_of=T0 + DAY) == ["Ben"]


def test_history_buckets(store):
    now = time.time()
    store.fact_assert("api", "uses", "Old", valid_from=T0)
    store.fact_retract("api", "uses", "Old", ended=T0 + DAY)
    store.fact_assert("api", "uses", "Now", valid_from=T0)
    store.fact_assert("api", "uses", "Soon", valid_from=now + DAY)
    res = store.fact_query("api", include_history=True)
    assert [objects(b) for b in (res.active, res.historical, res.future)] == [
        ["Now"], ["Old"], ["Soon"]]
    res = store.fact_query("api")
    assert objects(res.active) == ["Now"] and not res.historical and not res.future


def test_a_value_replaced_from_a_future_date_still_holds(store):
    store.fact_assert("api", "owns", "Ana", valid_from=T0)
    store.fact_assert("api", "owns", "Ben", valid_from=time.time() + DAY)
    assert objects(store.fact_query("api", "owns").active) == ["Ana"]


def test_a_hand_superseded_fact_held_until_then(store):
    a = store.fact_assert("api", "uses", "A", valid_from=T0).memory
    b = store.remember("something else")
    store.supersede(a.id, b.id)
    assert store.fact_query("api", "uses").active == []
    assert objects(store.fact_query("api", "uses", as_of=T0 + 1).active) == ["A"]


def test_subject_resolution(store):
    store.fact_assert("Maya Lind", "status", "away")
    res = store.fact_query("maya")
    assert objects(res.active) == ["away"] and res.resolved_from == "maya"
    assert objects(store.fact_query("Lind", "status").active) == ["away"]
    store.fact_assert("Maya Berg", "status", "here")
    res = store.fact_query("Maya")
    assert res.active == [] and res.candidates == ["maya berg", "maya lind"]
    assert store.fact_query("may").candidates == []
    # A known subject with no such predicate is an answer, not a miss.
    store.fact_assert("Maya", "owns", "x")
    assert store.fact_query("Maya", "status").candidates == []


def test_filters(store):
    store.fact_assert("api", "uses", "Redis")
    store.fact_assert("web", "uses", "Vite", trust="untrusted")
    store.remember("not a fact")
    assert objects(store.fact_query().active) == ["Redis", "Vite"]
    assert objects(store.fact_query(predicate="uses", min_trust="trusted").active) == ["Redis"]


def test_the_timeline(store):
    for i, owner in enumerate(("Ana", "Ben", "Ana")):
        store.fact_assert("api", "owns", owner, valid_from=T0 + i * DAY)
    assert [m.fact_object for m in store.fact_timeline("API")] == ["Ana", "Ben", "Ana"]
    assert [m.fact_object for m in store.fact_timeline("api", limit=2)] == ["Ben", "Ana"]
    with pytest.raises(ValueError):
        store.fact_timeline("api", limit=0)


@pytest.mark.parametrize("args", [
    ("", "p", "o"), ("s", "", "o"), ("s", "p", " "), ("s\0", "p", "o"), ("s", "p", "o\0"),
    ("s" * 129, "p", "o"), ("s", "p" * 65, "o"), ("s", "p", "o" * 257), ("s", "a.b", "o"),
    ("s", "__", "o"), (1, "p", "o"),
])
def test_bad_values(store, args):
    with pytest.raises(ValueError):
        store.fact_assert(*args)
    assert store.collection.count() == 0


@pytest.mark.parametrize("when", [0, -1, float("nan"), float("inf"), True, "today"])
def test_bad_times(store, when):
    with pytest.raises(ValueError):
        store.fact_assert("s", "p", "o", valid_from=when)
    with pytest.raises(ValueError):
        store.fact_retract("s", "p", ended=when)


def test_reflection_leaves_facts_alone(store):
    for i in range(4):
        store.remember("the same event happened", type="episodic")
        mem = store.fact_assert("api", "uses", f"thing {i}").memory
        store.edit(mem.id, type="episodic")
    engine = ReflectionEngine(store, min_cluster_size=2)
    grouped = [m for group in engine.clusters() for m in group]
    assert grouped and not any(m.fact_predicate for m in grouped)


def test_merging_facts(store):
    a = store.fact_assert("api", "uses", "Redis").memory
    b = store.fact_assert("api", "uses", "redis 7").memory
    c = store.fact_assert("web", "uses", "Redis").memory
    note = store.remember("a note")
    for x, y in ((a, c), (a, note), (note, a)):
        with pytest.raises(MergeError):
            store.merge(x.id, y.id)
    assert store.merge(a.id, b.id)


def test_the_vocabulary(store, tmp_path):
    assert load_vocabulary(tmp_path / "none.json")["owns"]["single_valued"] is True
    res = store.fact_assert("api", "work on", "x")
    assert not res.predicate_in_vocabulary and res.suggestions[0] == "works_on"
    assert store.fact_assert("api", "owns", "x").suggestions == []
    own = tmp_path / "predicates.json"
    own.write_text('{"Reports to": {"single_valued": false}, "owns": {"single_valued": false}}')
    store.fact_assert("api", "owns", "y")
    assert objects(store.fact_query("api", "owns").active) == ["x", "y"]
    assert store.fact_assert("a", "reports_to", "b").predicate_in_vocabulary
    own.write_text('["owns", "or not"]')
    with pytest.raises(ValueError, match="predicates.json"):
        store.fact_assert("api", "owns", "z")


def test_predicate_forms():
    assert normalise_predicate(" Depends-On ") == "depends_on"


def test_normalising_by_spelling(store):
    old = store.fact_assert("Maya", "work_on", "billing", trust="reported",
                            importance=0.9, valid_from=T0).memory
    store.fact_assert("Maya", "enjoys", "tea")
    before = {m.id for m in store.fact_timeline("maya")}
    plan = json.loads(json.dumps(store.plan_fact_normalize()))
    [entry] = plan["facts"]
    assert (entry["id"], entry["new_predicate"]) == (old.id, "works_on")
    assert {m.id for m in store.fact_timeline("maya")} == before
    assert store.apply_fact_normalize(plan) == {"applied": 1, "stale": 0}
    timeline = store.fact_timeline("maya")
    assert before < {m.id for m in timeline}
    [new] = store.fact_query("maya", "works_on").active
    assert (new.text, new.trust, new.importance) == ("Maya works on billing", "reported", 0.9)
    assert store.get(old.id).valid_until == new.valid_from
    with pytest.raises(StalePlanError):
        store.apply_fact_normalize(plan)
    assert store.apply_fact_normalize(plan, force=True) == {"applied": 0, "stale": 1}


def test_a_rewrite_does_not_end_another_value(store):
    store.fact_assert("Maya", "owns", "api")
    store.fact_assert("Maya", "own", "web")
    store.apply_fact_normalize(store.plan_fact_normalize())
    assert objects(store.fact_query("Maya", "owns").active) == ["api", "web"]


class Model:
    endpoint = "http://localhost"

    def __init__(self, *entries):
        self.entries, self.prompt = entries, ""

    def complete(self, system, user, *, json_mode=False):
        self.prompt = user
        return json.dumps({"facts": self.entries})


def test_normalising_with_a_model(store):
    store.fact_assert("Maya Lind", "leads_team_for", "billing")
    good = {"n": 1, "predicate": "owns", "object": "team for billing"}
    model = Model({"n": 7, "predicate": "owns", "object": "x"}, {"n": 1}, "junk",
                  {"n": 1, "predicate": "made_up", "object": "x"}, good)
    plan = store.plan_fact_normalize(model)
    assert '["Maya Lind", "leads_team_for", "billing"]' in model.prompt
    assert [(f["new_predicate"], f["new_object"]) for f in plan["facts"]] == [
        ("owns", "team for billing")]
    store.apply_fact_normalize(plan)
    assert store.fact_query("Maya Lind", "owns").active[0].text \
        == "Maya Lind owns team for billing"


@pytest.mark.parametrize("plan", [{}, [], {"kind": "facts", "facts": [{}]},
                                  {"kind": "facts", "facts": [{"id": "x"}]}])
def test_something_else_is_not_a_plan(store, plan):
    with pytest.raises(ValueError):
        store.apply_fact_normalize(plan)


def test_export_and_import(store, tmp_path):
    store.fact_assert("api", "owns", "Ana", valid_from=T0)
    store.fact_assert("api", "owns", "Ben", valid_from=T0 + DAY)
    store.export(str(tmp_path / "x.ahkai"), include_superseded=True)
    other = make_store(tmp_path / "other" / "chroma", collection="docs")
    assert other.import_(str(tmp_path / "x.ahkai")).errors == []
    assert objects(other.fact_query("api", as_of=T0).active) == ["Ana"]
    other.client.close()


def test_a_store_without_facts_is_unchanged(store):
    mem = store.remember("Maya owns the api")
    assert store.get(mem.id).fact_fields() == dict.fromkeys(mem.fact_fields(), "")
    assert store.fact_query().active == [] and store.plan_fact_normalize()["facts"] == []


def test_the_command_line(store, tmp_path):
    base = ["--store", str(store.path), "--collection", "docs", "fact"]

    def run(*args, code=0):
        res = CliRunner().invoke(app, [*base, *args])
        assert res.exit_code == code, res.output
        return res.output

    run("assert", "api", "owns", "Ana", "--from", "2023-01-01")
    assert "Ended 1 earlier" in run("assert", "api", "owns", "Ben", "--from", "2024-01-01")
    assert "close ones: works_on" in run("assert", "Ana", "work_on", "billing")
    assert "Ana" in run("query", "api", "--as-of", "2023-06-01")
    out = run("query", "api", "owns", "--history")
    assert out.index("Holds:") < out.index("Ben") < out.index("Ended:") < out.index("Ana")
    assert json.loads(run("query", "api", "--format", "json"))["active"][0]["fact_object"] == "Ben"
    assert run("timeline", "api").count("\n") == 2
    assert "past" in run("assert", "api", "owns", "Cy", "--from", "2020-01-01", code=1)
    plan = str(tmp_path / "plan.json")
    assert "1 fact(s)" in run("normalize", "plan", "--out", plan)
    assert "Rewrote 1" in run("normalize", "apply", plan)
    assert "Ended 1" in run("retract", "api", "owns")
    assert "No facts" in run("query", "api")


@pytest.mark.parametrize("asked", ["BILLING API", "billing_api", "Billing-API "])
def test_a_subject_is_found_however_its_words_are_joined(store, asked):
    store.fact_assert("billing-api", "owned_by", "team-core")
    store.fact_assert("old billing-api", "owned_by", "nobody")
    res = store.fact_query(asked)
    assert objects(res.active) == ["team-core"]
    assert store.fact_query("billing").candidates == []
    assert store.fact_query("- -").active == []


def test_a_retraction_or_a_plan_is_one_write_whatever_its_size(store, monkeypatch):
    for i in range(12):
        store.fact_assert("api", "listens_on", f"port {i}", single_valued=False,
                          valid_from=T0 + i, importance=i / 20)
    plan = {"kind": "facts", "facts": [
        {"id": m.id, "new_predicate": "serves_on", "new_object": m.fact_object}
        for m in store.fact_query("api").active]}
    calls = []
    for name in ("add", "update", "get"):
        real = getattr(type(store.collection), name)
        monkeypatch.setattr(type(store.collection), name, lambda self, *a, _r=real, _n=name, **k: (
            calls.append(_n), _r(self, *a, **k))[1])
    assert store.apply_fact_normalize(plan, force=True) == {"applied": 12, "stale": 0}
    assert calls.count("add") == 1 and calls.count("update") == 1
    calls.clear()
    assert store.fact_retract("api", "serves_on") == 12
    assert calls == ["get", "update"]
    assert store.fact_query("api").active == []
    assert len(store.fact_timeline("api")) == 24


def test_a_plan_restating_two_facts_alike_adds_one(store):
    a = store.fact_assert("api", "listens_on", "8080", single_valued=False, valid_from=T0,
                          importance=0.2).memory
    b = store.fact_assert("api", "bound_to", "8080", single_valued=False, valid_from=T0,
                          importance=0.9).memory
    assert store.apply_fact_normalize({"kind": "facts", "facts": [
        {"id": m.id, "new_predicate": "port", "new_object": "8080"} for m in (a, b)]},
        force=True) == {"applied": 2, "stale": 0}
    (only,) = store.fact_query("api").active
    assert (only.fact_predicate, only.importance) == ("port", 0.9)
    entry = store.journal.tail(1)[0]
    assert store.undo(entry), "each step can still be undone alone"


def test_a_full_store_does_not_evict_the_fact_being_replaced(tmp_path):
    store = make_store(tmp_path / "full", max_memories=5, quota_policy="lru")
    old = store.fact_assert("api", "owns", "Ana", valid_from=T0).memory
    for i in range(4):
        store.remember(f"filler {i}")
    res = store.fact_assert("api", "owns", "Ben")
    assert res.closed == [old.id] and store.count() <= 5
