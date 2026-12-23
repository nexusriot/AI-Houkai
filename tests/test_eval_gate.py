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
from pathlib import Path

import pytest

from ai_houkai.eval import check_baseline, evaluate
from ai_houkai.cli.commands.eval_cmd import load_goldset
from ai_houkai.memory_system import HybridWeights
from ai_houkai.testing import EVAL_CONFIGS, load_eval_fixture

FIXTURE = Path(__file__).parent / "fixtures" / "eval"
BASELINE = FIXTURE / "baseline.json"
TOLERANCE = 0.02


def _cases(split: str):
    return [c for c in load_goldset(FIXTURE / "goldset.jsonl") if split in c.tags]


def _scores(store) -> dict[str, dict]:
    cases = _cases("test")
    return {name: evaluate(store, cases, **kwargs).metrics()
            for name, kwargs in EVAL_CONFIGS.items()}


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
        doc["configs"] = got
        BASELINE.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return got


@pytest.mark.parametrize("config", sorted(EVAL_CONFIGS))
def test_ranking_has_not_regressed(scores, config):
    recorded = json.loads(BASELINE.read_text(encoding="utf-8"))["configs"]
    failures = check_baseline(scores[config], recorded[config], TOLERANCE)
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
        assert again[config] == pytest.approx(metrics, abs=1e-4)


def test_scores_do_not_depend_on_the_date(scores, tmp_path, monkeypatch):
    later = time.time() + 400 * 86400
    monkeypatch.setattr(time, "time", lambda: later)
    store = load_eval_fixture(FIXTURE, tmp_path)
    again = _scores(store)
    store.client.close()
    for config, metrics in scores.items():
        assert again[config] == pytest.approx(metrics, abs=1e-3)


def test_the_fixture_has_the_documented_shape():
    cases = load_goldset(FIXTURE / "goldset.jsonl")
    assert len(cases) >= 60 and len(_cases("dev")) >= 20 and len(_cases("test")) >= 40
    assert sum(c.expect_no_results for c in cases) >= 8
    assert sum(bool(c.relevant_ids) for c in cases) >= 12


def test_an_unknown_query_fails_loudly(fixture_store):
    with pytest.raises(KeyError, match="real embedding model"):
        fixture_store.recall("a query with no recorded vector")
