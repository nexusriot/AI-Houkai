"""The retrieval-quality gate.

Ranks the committed corpus with its recorded vectors and fails when a gated
metric drops below the recorded baseline. A change that improves ranking
regenerates the baseline in the same commit::

    AI_HOUKAI_UPDATE_BASELINE=1 pytest tests/test_eval_gate.py

See tests/fixtures/eval/README.md.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ai_houkai.eval import check_baseline, evaluate, metrics_by_tag
from ai_houkai.cli.commands.eval_cmd import load_goldset
from ai_houkai.memory_system import HybridWeights, RECALL_PRESETS
from ai_houkai.testing import EVAL_CONFIGS, load_eval_fixture

FIXTURE = Path(__file__).parent / "fixtures" / "eval"
BASELINE = FIXTURE / "baseline.json"
TOLERANCE = 0.02


def _cases(split: str):
    return [c for c in load_goldset(FIXTURE / "goldset.jsonl") if split in c.tags]


# What kind of question a case is; see fixtures/eval/build.py.
CATEGORIES = ("paraphrase", "entity", "span", "lexical", "multihop", "temporal", "noanswer")
# A category has fewer cases than the whole set, so one case moves it further.
CATEGORY_TOLERANCE = 0.05


def _scores(store) -> dict[str, dict]:
    cases = _cases("test")
    out = {}
    for name, kwargs in EVAL_CONFIGS.items():
        result = evaluate(store, cases, **kwargs)
        out[name] = {**result.metrics(), "_by_category": metrics_by_tag(cases, result, CATEGORIES)}
    return out


@pytest.fixture()
def fixture_store(tmp_path):
    # Per test: conftest stops every Chroma system after each one.
    store = load_eval_fixture(FIXTURE, tmp_path)
    yield store
    store.client.close()


@pytest.fixture(scope="module")
def scores(tmp_path_factory):
    store = load_eval_fixture(FIXTURE, tmp_path_factory.mktemp("eval"))
    got = _scores(store)
    store.client.close()
    if os.environ.get("AI_HOUKAI_UPDATE_BASELINE") == "1":
        doc = json.loads(BASELINE.read_text(encoding="utf-8"))
        doc["configs"] = {name: {k: v for k, v in m.items() if k != "_by_category"}
                          for name, m in got.items()}
        doc["categories"] = {name: m["_by_category"] for name, m in got.items()}
        BASELINE.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return got


@pytest.mark.parametrize("config", sorted(EVAL_CONFIGS))
def test_ranking_has_not_regressed(scores, config):
    recorded = json.loads(BASELINE.read_text(encoding="utf-8"))["configs"]
    failures = check_baseline(scores[config], recorded[config], TOLERANCE)
    assert not failures, f"{config}: " + "; ".join(failures)


@pytest.mark.parametrize("config", sorted(EVAL_CONFIGS))
def test_no_category_has_regressed(scores, config):
    """The overall figures can hold while one kind of question gets worse."""
    recorded = json.loads(BASELINE.read_text(encoding="utf-8"))["categories"][config]
    failures = [f"{kind}: {failure}" for kind in CATEGORIES for failure in check_baseline(
        scores[config]["_by_category"][kind], recorded[kind], CATEGORY_TOLERANCE)]
    assert not failures, f"{config}: " + "; ".join(failures)


def test_the_gate_can_fail(scores):
    """A gate that cannot fail protects nothing."""
    raised = {**scores["hybrid"], "ndcg_at_k": scores["hybrid"]["ndcg_at_k"] + 0.03}
    assert check_baseline(scores["hybrid"], raised, TOLERANCE)


def test_a_damaged_ranking_is_caught(fixture_store):
    """Nearly ignoring cosine similarity must trip the gate."""
    recorded = json.loads(BASELINE.read_text(encoding="utf-8"))["configs"]["hybrid"]
    damaged = evaluate(fixture_store, _cases("test"), default_mode="hybrid",
                       weights=HybridWeights(cosine=0.05))
    assert check_baseline(damaged.metrics(), recorded, TOLERANCE)


def test_scores_are_reproducible(scores, tmp_path):
    store = load_eval_fixture(FIXTURE, tmp_path)
    again = _scores(store)
    store.client.close()
    for config, metrics in scores.items():
        assert _flat(again[config]) == pytest.approx(_flat(metrics), abs=1e-4)


def test_scores_do_not_depend_on_the_date(scores, tmp_path, monkeypatch):
    later = time.time() + 400 * 86400
    monkeypatch.setattr(time, "time", lambda: later)
    store = load_eval_fixture(FIXTURE, tmp_path)
    again = _scores(store)
    store.client.close()
    for config, metrics in scores.items():
        assert _flat(again[config]) == pytest.approx(_flat(metrics), abs=1e-3)


def _flat(metrics: dict) -> dict:
    """The overall figures, without the per-category table."""
    return {k: v for k, v in metrics.items() if k != "_by_category"}


def _with_feedback(store):
    return evaluate(store, _cases("test"), **{
        **EVAL_CONFIGS["hybrid"], "weights": HybridWeights(utility=0.05)})


def test_the_feedback_weight_does_nothing_without_feedback(scores, fixture_store):
    assert _with_feedback(fixture_store).metrics() == pytest.approx(
        _flat(scores["hybrid"]), abs=1e-6)


def test_feedback_on_the_right_answers_helps(fixture_store):
    """The quarter of the cases with the worst first hit, told what was right."""
    before = _with_feedback(fixture_store)
    relevant = {c.query: c.relevant for c in _cases("test")}
    ranked = sorted((c for c in before.per_case if "rr" in c), key=lambda c: c["rr"])
    for case in ranked[:len(ranked) // 4]:
        fixture_store.feedback(relevant[case["query"]][:1], "helpful")
    after = _with_feedback(fixture_store)
    print(f"lift: nDCG {before.ndcg_at_k:.4f} -> {after.ndcg_at_k:.4f}, "
          f"MRR {before.mrr:.4f} -> {after.mrr:.4f}")
    assert after.ndcg_at_k >= before.ndcg_at_k and after.mrr >= before.mrr


def test_mistaken_feedback_does_little_harm(fixture_store):
    """One wrong answer per case is called helpful: the best-ranked one."""
    before = _with_feedback(fixture_store)
    relevant = {c.query: set(c.relevant) for c in _cases("test")}
    for case in before.per_case:
        if "rr" in case:
            wrong = [i for i in case["retrieved"] if i not in relevant[case["query"]]]
            fixture_store.feedback(wrong[:1], "helpful")
    after = _with_feedback(fixture_store)
    print(f"harm: nDCG {before.ndcg_at_k:.4f} -> {after.ndcg_at_k:.4f}")
    # Within the gate's own tolerance. On the first, easier gold set this cost
    # under 0.01; with close siblings to confuse (codes, weekly reports) it
    # costs more, which is one reason the weight stays experimental.
    assert before.ndcg_at_k - after.ndcg_at_k <= TOLERANCE


def test_the_fixture_has_the_documented_shape():
    cases = load_goldset(FIXTURE / "goldset.jsonl")
    assert len(cases) >= 300 and len(_cases("dev")) >= 60 and len(_cases("test")) >= 200
    assert sum(c.expect_no_results for c in cases) >= 30
    assert sum(bool(c.relevant_ids) for c in cases) >= 12
    assert len({c.query for c in cases}) == len(cases), "a query appears twice"


def test_every_case_is_of_exactly_one_kind():
    cases = load_goldset(FIXTURE / "goldset.jsonl")
    for case in cases:
        kinds = [t for t in case.tags if t in CATEGORIES]
        assert len(kinds) == 1, f"{case.query!r}: {kinds}"
        assert ("noanswer" in kinds) == case.expect_no_results, case.query
        assert sum(t in ("dev", "test") for t in case.tags) == 1, case.query
    for kind in ("lexical", "multihop", "temporal", "noanswer"):
        assert sum(kind in c.tags for c in cases) >= 30, kind


def test_the_set_leaves_room_to_improve(scores):
    """A set every ranking aces cannot tell a better ranking from a worse one.
    Plain semantic search must miss often enough for a change to show, and the
    kinds must differ, or the tags say nothing."""
    recorded = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert recorded["embedder"] == "all-MiniLM-L6-v2", "rebuild with --embedder default"
    assert scores["semantic"]["hit_rate_at_k"] <= 0.85
    by_kind = scores["semantic"]["_by_category"]
    assert by_kind["multihop"]["hit_rate_at_k"] < by_kind["paraphrase"]["hit_rate_at_k"] - 0.3
    # What the first gold set could not show: lexical matching earns its keep
    # on identifiers.
    assert (scores["hybrid"]["_by_category"]["lexical"]["ndcg_at_k"]
            > by_kind["lexical"]["ndcg_at_k"] + 0.05)


def test_the_graph_profile_earns_its_recommendation(scores):
    """GRAPH_WEIGHTS is recommended for linked stores. That stands only while
    it lifts the questions it is for by two points and costs no kind one."""
    plain, graph = scores["hybrid"]["_by_category"], scores["hybrid+graph"]["_by_category"]
    assert graph["multihop"]["ndcg_at_k"] >= plain["multihop"]["ndcg_at_k"] + 0.02
    for kind in CATEGORIES:
        for metric in ("ndcg_at_k", "no_result_accuracy"):
            if plain[kind][metric] is not None:
                assert graph[kind][metric] >= plain[kind][metric] - 0.01, (kind, metric)


def test_the_linked_preset_earns_its_name(scores):
    """It must find far more of the linked answers, beat the graph profile, and
    cost the plain questions nothing. "span" may drop: answers
    spread over chunks of one source lose places to linked memories, a cost
    the docs state."""
    plain, linked = scores["hybrid"]["_by_category"], scores["linked"]["_by_category"]
    assert linked["multihop"]["hit_rate_at_k"] >= plain["multihop"]["hit_rate_at_k"] + 0.5
    assert scores["linked"]["ndcg_at_k"] >= scores["hybrid+graph"]["ndcg_at_k"] + 0.03
    for kind in ("paraphrase", "entity", "lexical", "temporal"):
        assert linked[kind]["ndcg_at_k"] >= plain[kind]["ndcg_at_k"] - 0.01, kind


def test_the_linked_preset_works_when_the_search_sees_the_whole_store(fixture_store):
    """As in any small store. Without ``lift``, expansion does nothing there."""
    cases = [c for c in _cases("test") if "multihop" in c.tags]
    options = {**EVAL_CONFIGS["linked"], "overfetch": 100}
    spec = replace(RECALL_PRESETS["linked"].expand, lift=False)
    assert evaluate(fixture_store, cases, **options).hit_rate_at_k >= 0.9
    assert evaluate(fixture_store, cases, **options, expand=spec).hit_rate_at_k <= 0.35


def test_the_confident_preset_is_the_measured_configuration(fixture_store):
    cases = _cases("test")[::4]
    named = evaluate(fixture_store, cases, preset="confident")
    assert named.metrics() == evaluate(fixture_store, cases, min_confidence=0.5).metrics()


def test_metrics_by_tag_cover_the_cases(fixture_store):
    cases = _cases("test")
    result = evaluate(fixture_store, cases, **EVAL_CONFIGS["hybrid"])
    by_kind = metrics_by_tag(cases, result, CATEGORIES)
    assert sum(m["n"] for m in by_kind.values()) == len(cases)
    assert by_kind["noanswer"]["ndcg_at_k"] is None
    assert by_kind["noanswer"]["no_result_accuracy"] == pytest.approx(result.no_result_accuracy)
    ranked = [(m["n"], m["ndcg_at_k"]) for kind, m in by_kind.items() if kind != "noanswer"]
    assert sum(n * v for n, v in ranked) / sum(n for n, _ in ranked) == pytest.approx(
        result.ndcg_at_k, abs=1e-4)
    with pytest.raises(ValueError, match="not of these cases"):
        metrics_by_tag(cases[:-1], result)


def test_an_unknown_query_fails_loudly(fixture_store):
    with pytest.raises(KeyError, match="real embedding model"):
        fixture_store.recall("a query with no recorded vector")
