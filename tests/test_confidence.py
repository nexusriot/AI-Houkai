"""How likely the results of a recall answer the question."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.cli.main as cli_main
import ai_houkai.mcp_server.server as mcp_srv
from ai_houkai.cli import config
from ai_houkai.cli.commands.eval_cmd import load_goldset
from ai_houkai.eval import EvalCase, calibrate_confidence
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import AnswerConfidence, AsyncMemoryStore, ExpandSpec, MemoryStore
from ai_houkai.memory_system.confidence import ANSWER_THRESHOLDS, _coverage
from ai_houkai.testing import load_eval_fixture

FIXTURE = Path(__file__).parent / "fixtures" / "eval"
KNOWN = "which port does the gateway use"
UNKNOWN = "who waters the office plants"


class Axes:
    """Texts about the gateway point one way, everything else another."""

    def name(self) -> str:
        return "axes"

    def __call__(self, input):  # noqa: A002
        return [[1.0, 0.1, 0.0] if "gateway" in t else [0.1, 0.3, 1.0] for t in input]


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(path=str(tmp_path / "chroma"), embedding_function=Axes(),
                    answer_threshold=0.5)
    s.remember("The gateway listens on port 8443")
    s.remember("The gateway was rewritten in Rust")
    yield s
    s.client.close()


@pytest.fixture
def mcp(store, monkeypatch):
    monkeypatch.setattr(mcp_srv, "_store", store)
    return mcp_srv


@pytest.fixture
def cli(store, monkeypatch):
    """Run a command on *store*. The root callback builds its own, on the
    user's default path, unless it is handed this one."""
    monkeypatch.setattr(cli_main, "MemoryStore", lambda **kwargs: store)

    def run(*args):
        return CliRunner().invoke(cli_main.app, ["--store", store.path, *args])
    return run


class TestScore:
    def test_a_known_question_beats_an_unknown_one(self, store):
        known = store.answer_confidence(KNOWN, store.recall(KNOWN))
        unknown = store.answer_confidence(UNKNOWN, store.recall(UNKNOWN))
        assert known.answerable is True and unknown.answerable is False
        assert 0 <= unknown.confidence < 0.5 <= known.confidence <= 1

    def test_the_parts_make_the_whole(self, store):
        got = store.answer_confidence(KNOWN, store.recall(KNOWN))
        # port, gateway, use: one memory holds two of the three.
        assert got.coverage == pytest.approx(2 / 3)
        assert got.confidence == pytest.approx((got.cosine + 0.5 * got.coverage) / 1.5)

    def test_ranking_does_not_change_it(self, store):
        scores = {store.answer_confidence(KNOWN, store.recall(KNOWN, **kw)).confidence
                  for kw in ({}, {"mode": "hybrid"}, {"mode": "hybrid", "fusion": "rrf"},
                             {"explain": True}, {"context": 1})}
        assert len(scores) == 1

    def test_memories_do_as_well_as_rows(self, store):
        rows = store.recall(KNOWN)
        assert store.answer_confidence(KNOWN, [m for m, _ in rows]) == \
            store.answer_confidence(KNOWN, rows)

    def test_nothing_found_is_not_answered(self, store):
        assert store.answer_confidence(KNOWN, []) == AnswerConfidence(0.0, False, 0.5, 0.0, 0.0)

    def test_an_opposite_vector_does_not_go_below_zero(self, store):
        store._query_embedding = lambda text: [-1.0, 0.0, 0.0]
        got = store.answer_confidence("zzz", store.recall(KNOWN))
        assert got.cosine < 0 and got.confidence == 0

    @pytest.mark.parametrize("query, text, want", [
        ("what is the port", "The port is open", 1.0),
        ("KES-4012", "see KES-4012 for details", 1.0),
        ("who is it", "it is who", 1.0),         # nothing but stop words: they count
        ("???", "anything", 0.0),
        ("alpha beta", "alpha only", 0.5),
    ])
    def test_coverage(self, query, text, want):
        assert _coverage(query, [text, ""]) == want

    def test_reads_only(self, store):
        rows = store.recall(KNOWN, touch=False)
        store.answer_confidence(KNOWN, rows)
        assert all(m.access_count == 0 for m in store.list_recent(10))

    def test_a_pasted_prompt_is_judged_by_its_question(self, store):
        pasted = "Lorem ipsum dolor sit amet. " * 20 + "\n" + KNOWN + "?"
        rows = store.recall(pasted, sanitize_query=True)
        assert store.answer_confidence(pasted, rows, sanitize_query=True).coverage > \
            store.answer_confidence(pasted, rows).coverage


class TestThreshold:
    def test_unknown_embedder_gives_no_verdict(self, tmp_path):
        s = MemoryStore(path=str(tmp_path / "c"), embedding_function=Axes())
        s.remember("The gateway listens on port 8443")
        got = s.answer_confidence(KNOWN, s.recall(KNOWN))
        assert s.answer_threshold is None and got.answerable is None and got.confidence > 0.5
        s.client.close()

    def test_the_default_model_has_one(self, tmp_path):
        s = MemoryStore(path=str(tmp_path / "c"), embedding_function=Axes(),
                        embedder_name="all-MiniLM-L6-v2")
        assert s.answer_threshold == ANSWER_THRESHOLDS["all-MiniLM-L6-v2"] == 0.5
        s.client.close()

    @pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), "0.5", True])
    def test_bad_values_are_refused(self, store, tmp_path, bad):
        with pytest.raises(ValueError, match="min_confidence"):
            store.recall(KNOWN, min_confidence=bad)
        with pytest.raises(ValueError, match="answer_threshold"):
            MemoryStore(path=str(tmp_path / "x"), embedding_function=Axes(),
                        answer_threshold=bad)

    @pytest.mark.parametrize("env, text, want", [
        (None, "", None), (None, "answer_threshold = 0.42", 0.42),
        ("0.6", "answer_threshold = 0.42", 0.6), ("0", "", 0.0)])
    def test_setting(self, tmp_path, monkeypatch, env, text, want):
        path = tmp_path / "config.toml"
        path.write_text(text)
        monkeypatch.setattr(config, "_CONFIG_FILE", path)
        monkeypatch.delenv("AI_HOUKAI_ANSWER_THRESHOLD", raising=False)
        if env is not None:
            monkeypatch.setenv("AI_HOUKAI_ANSWER_THRESHOLD", env)
        assert config.load_answer() == {"answer_threshold": want}

    @pytest.mark.parametrize("bad", ["high", "2", "nan"])
    def test_a_bad_setting_names_itself(self, monkeypatch, bad):
        monkeypatch.setenv("AI_HOUKAI_ANSWER_THRESHOLD", bad)
        with pytest.raises(ValueError, match="AI_HOUKAI_ANSWER_THRESHOLD"):
            config.load_answer()


class TestGate:
    def test_all_or_nothing(self, store):
        assert store.recall(KNOWN, min_confidence=0.5, touch=False) == \
            store.recall(KNOWN, touch=False) != []
        assert store.recall(UNKNOWN) and store.recall(UNKNOWN, min_confidence=0.5) == []

    def test_declined_results_are_not_touched(self, store):
        store.recall(UNKNOWN, min_confidence=0.5)
        assert all(m.access_count == 0 for m in store.list_recent(10))

    @pytest.mark.parametrize("extra", [{}, {"exclude_tags": ["x"]}])
    def test_declined_results_are_not_expanded(self, store, extra):
        a, b = (m.id for m in store.list_recent(2))
        store.link(a, b, "related")
        spec = ExpandSpec(rels=("related",))
        assert store.recall(UNKNOWN, k=1, expand=spec, **extra)
        assert store.recall(UNKNOWN, k=1, expand=spec, min_confidence=0.5, **extra) == []

    def test_a_pack_keeps_what_is_pinned(self, store):
        store.remember("Never restart the gateway by hand", pinned=True)
        pack = store.recall_pack(UNKNOWN, min_confidence=0.5, include_pinned=True)
        assert [i.memory.text for i in pack.items] == ["Never restart the gateway by hand"]
        assert not store.recall_pack(UNKNOWN, min_confidence=0.5).items
        assert store.recall_pack(KNOWN, min_confidence=0.5).items

    def test_a_declined_recall_can_open_a_gap(self, tmp_path):
        s = MemoryStore(path=str(tmp_path / "c"), embedding_function=Axes(), gap_on_miss=0.01)
        s.remember("The gateway listens on port 8443")
        s.note_recall(UNKNOWN, [m.id for m, _ in s.recall(UNKNOWN)])
        assert not s.gap_list()
        s.note_recall(UNKNOWN, [m.id for m, _ in s.recall(UNKNOWN, min_confidence=0.5)])
        assert [g.text for g in s.gap_list()] == [UNKNOWN]
        s.client.close()


class TestSurfaces:
    def test_mcp(self, mcp):
        plain = mcp.recall(KNOWN)
        assert "confidence" not in plain[0]
        told = mcp.recall(KNOWN, confidence=True)
        assert all(h["answerable"] is True and h["confidence"] > 0.5 for h in told)
        assert mcp.recall(UNKNOWN, confidence=True)[0]["answerable"] is False
        assert mcp.recall(UNKNOWN, min_confidence=0.5) == []
        assert "answerable" in mcp.recall(KNOWN, confidence=True, explain=True)[0]
        assert mcp.recall_pack(UNKNOWN, min_confidence=0.5)["items"] == []

    def test_http(self, store):
        httpd = make_server(host="127.0.0.1", port=0, store=store)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = "http://{}:{}".format(*httpd.server_address)

        def post(route, **body):
            with urlopen(Request(base + route, data=json.dumps(body).encode(),
                                 method="POST")) as r:
                return json.load(r)
        try:
            assert "confidence" not in post("/recall", query=KNOWN)
            for extra in ({}, {"explain": True}, {"context": 1}):
                got = post("/recall", query=KNOWN, confidence=True, **extra)
                assert got["confidence"]["answerable"] is True and got["results"]
            got = post("/recall", query=UNKNOWN, confidence=True, min_confidence=0.5)
            assert got["results"] == [] and got["confidence"]["answerable"] is False
            assert post("/recall_pack", query=UNKNOWN, min_confidence=0.5)["items"] == []
            with urlopen(f"{base}/recall?query=plants&confidence=1&min_confidence=0.5") as r:
                got = json.load(r)
            assert got["results"] == [] and got["confidence"]["threshold"] == 0.5
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)

    def test_cli(self, cli):
        got = cli("recall", KNOWN, "--confidence", "-f", "json")
        assert got.exit_code == 0 and "likely answered" in got.stderr
        assert len(json.loads(got.stdout)) == 2
        got = cli("recall", UNKNOWN, "--confidence", "--min-confidence", "0.5", "-f", "json")
        assert json.loads(got.stdout) == [] and "probably not answered" in got.stderr
        got = cli("pack", UNKNOWN, "--min-confidence", "0.5", "-f", "json")
        assert json.loads(got.stdout)["items"] == []

    def test_async(self, tmp_path):
        async def go():
            s = AsyncMemoryStore(path=str(tmp_path / "c"), embedding_function=Axes(),
                                 answer_threshold=0.5)
            await s.remember("The gateway listens on port 8443")
            got = await s.answer_confidence(KNOWN, await s.recall(KNOWN))
            none = await s.recall(UNKNOWN, min_confidence=0.5)
            packed = await s.recall_pack(UNKNOWN, min_confidence=0.5)
            s.sync.client.close()
            return got, none, packed
        got, none, packed = asyncio.run(go())
        assert got.answerable is True and none == [] and not packed.items


class TestCalibration:
    CASES = [EvalCase(query=KNOWN, relevant_ids=["x"], recall_kwargs={"min_confidence": 1.0}),
             EvalCase(query=UNKNOWN, expect_no_results=True)]

    def test_separates_the_two_kinds(self, store):
        got = calibrate_confidence(store, self.CASES)
        assert got["best"]["kept"] == got["best"]["declined"] == 1.0
        low, high = (store.answer_confidence(q, store.recall(q)).confidence
                     for q in (UNKNOWN, KNOWN))
        assert got["best"]["threshold"] == pytest.approx((low + high) / 2, abs=1e-3)
        assert got["current"]["threshold"] == 0.5

    def test_needs_both_kinds(self, store):
        with pytest.raises(ValueError, match="expect_no_results"):
            calibrate_confidence(store, self.CASES[:1])

    def test_command(self, store, cli, tmp_path):
        gold = tmp_path / "gold.jsonl"
        known = store.recall(KNOWN)[0][0].id
        gold.write_text(json.dumps({"query": KNOWN, "relevant_ids": [known]}) + "\n")
        got = cli("eval", "confidence", str(gold))
        assert got.exit_code == 1 and "expect_no_results" in got.stderr
        with gold.open("a") as f:
            f.write(json.dumps({"query": UNKNOWN, "expect_no_results": True}) + "\n")
        got = cli("eval", "confidence", str(gold))
        assert got.exit_code == 0 and "best" in got.stdout and "declines 100%" in got.stdout
        got = cli("eval", "confidence", str(gold), "--json")
        assert json.loads(got.stdout)["unanswerable"] == 1


def test_the_default_threshold_earns_its_place(tmp_path):
    """On vectors of the default model: chosen on dev, held on test."""
    store = load_eval_fixture(FIXTURE, tmp_path)
    cases = load_goldset(FIXTURE / "goldset.jsonl")
    dev, test = ([c for c in cases if split in c.tags] for split in ("dev", "test"))
    best = calibrate_confidence(store, dev)["best"]
    held = calibrate_confidence(store, test)["current"]
    store.client.close()
    assert best["threshold"] == pytest.approx(held["threshold"], abs=0.02)
    assert held["threshold"] == 0.5
    assert held["kept"] >= 0.94 and held["declined"] >= 0.95
