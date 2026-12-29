"""Named recall presets: what they stand for, what wins, and every surface."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.cli.main as cli_main
import ai_houkai.mcp_server.server as mcp_srv
from ai_houkai.cli.commands.eval_cmd import _config_name
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import AsyncMemoryStore, ExpandSpec, MemoryStore, RECALL_PRESETS
from ai_houkai.memory_system.cards import CARD_TAG
from ai_houkai.memory_system.presets import apply_preset, preset_expand

KNOWN = "which port does the gateway use"
UNKNOWN = "who waters the office plants"
OWNER = "Priya answers for it on weekends"


class Axes:
    """Texts about the gateway point one way, those about plants another, and
    the rest a third; what changed about it lies between the first and last."""

    def name(self) -> str:
        return "axes"

    def __call__(self, input):  # noqa: A002
        return [[0.6, 0.1, 0.8] if "changed" in t else [1.0, 0.1, 0.0] if "gateway" in t else
                [0.1, 1.0, 0.0] if "plants" in t else [0.0, 0.1, 1.0] for t in input]


def _fill(s: MemoryStore) -> MemoryStore:
    """A gateway memory linked to one that shares nothing with the question,
    behind enough weaker matches to keep it out of plain results."""
    port = s.remember("The gateway listens on port 8443")
    for n in range(12):
        s.remember(f"The gateway changed for the {n}th time")
    s.link(port.id, s.remember(OWNER).id, "related")
    return s


@pytest.fixture
def store(tmp_path):
    s = _fill(MemoryStore(path=str(tmp_path / "chroma"), embedding_function=Axes(),
                          answer_threshold=0.5))
    yield s
    s.client.close()


@pytest.fixture
def seen(store, monkeypatch):
    """The options each recall of the store ends up with."""
    calls = []

    def recall(*args, **kwargs):
        calls.append(kwargs)
        return []
    monkeypatch.setattr(store, "recall", recall)
    return calls


@pytest.fixture
def mcp(store, monkeypatch):
    monkeypatch.setattr(mcp_srv, "_store", store)
    return mcp_srv


@pytest.fixture
def cli(store, monkeypatch):
    """Run a command on *store*, never on the user's own."""
    monkeypatch.setattr(cli_main, "MemoryStore", lambda **kwargs: store)
    return lambda *args: CliRunner().invoke(cli_main.app, ["--store", store.path, *args])


@pytest.fixture
def http(store):
    server = make_server(store=store, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, **body):
        req = Request(base + path, json.dumps(body).encode() if body else None,
                      {"Content-Type": "application/json"})
        with urlopen(req) as r:
            return json.loads(r.read())
    yield call
    server.shutdown()
    server.server_close()


def _texts(hits):
    return [h["text"] if isinstance(h, dict) else h[0].text for h in hits]


def _apply(name, **given):
    return apply_preset(name, **{"mode": None, "expand": None, "min_confidence": None,
                                 "answer_threshold": 0.5, **given})


class TestLinked:
    def test_finds_what_is_one_link_away(self, store):
        assert OWNER not in _texts(store.recall(KNOWN, mode="hybrid"))
        assert OWNER in _texts(store.recall(KNOWN, preset="linked"))
        assert OWNER in _texts([(i.memory,) for i in store.recall_pack(
            KNOWN, preset="linked").items])

    def test_is_the_options_it_names(self, store):
        spelled = store.recall(KNOWN, mode="hybrid", touch=False,
                               expand=RECALL_PRESETS["linked"].expand)
        named = store.recall(KNOWN, preset="linked", touch=False)
        assert [(m.id, pytest.approx(s, abs=1e-4)) for m, s in named] == [
            (m.id, s) for m, s in spelled]

    def test_never_returns_more_than_k(self, store):
        assert len(store.recall(KNOWN, k=3, preset="linked")) == 3

    def test_a_pack_leaves_source_cards_out(self, store, seen):
        store.recall_pack(KNOWN, preset="linked")
        assert seen[0]["exclude_tags"] == (CARD_TAG,)


class TestLift:
    """The store is small enough for the search to see all of it, so the linked
    memory is in the pool before any link is followed."""
    SPEC = {"rels": ("related",), "rerank": True}

    def _recall(self, store, **kw):
        return store.recall(KNOWN, mode="hybrid", touch=False, **kw)

    def test_raises_what_the_search_ranked_low(self, store):
        plain = self._recall(store)
        same = self._recall(store, expand=ExpandSpec(**self.SPEC))
        assert _texts(same) == _texts(plain)
        lifted = self._recall(store, expand=ExpandSpec(**self.SPEC, lift=True))
        assert OWNER in _texts(lifted)
        assert dict((m.text, s) for m, s in lifted)[OWNER] == pytest.approx(0.7 * plain[0][1], abs=1e-3)

    def test_never_lowers_and_never_repeats(self, store):
        before = self._recall(store, k=14)
        after = self._recall(store, k=14, expand=ExpandSpec(**self.SPEC, lift=True, score=0.0))
        assert _texts(after) == _texts(before) and len({m.id for m, _ in after}) == 14

    def test_explain_keeps_both_accounts(self, store):
        rows = self._recall(store, explain=True, expand=ExpandSpec(**self.SPEC, lift=True))
        why = next(e for m, _, e in rows if m.text == OWNER)
        assert why["source"] == "graph_expansion" and why["rel"] == "related" and "cosine" in why


class TestConfident:
    def test_answers_or_returns_nothing(self, store):
        assert store.recall(KNOWN, preset="confident")
        assert store.recall(UNKNOWN) and store.recall(UNKNOWN, preset="confident") == []
        assert not store.recall_pack(UNKNOWN, preset="confident").items

    def test_uses_the_threshold_of_the_store(self):
        assert _apply("confident", answer_threshold=0.7) == ("hybrid", None, 0.7)

    def test_refuses_to_guess_a_threshold(self, tmp_path):
        s = _fill(MemoryStore(path=str(tmp_path / "c"), embedding_function=Axes()))
        with pytest.raises(ValueError, match="answer_threshold"):
            s.recall(KNOWN, preset="confident")
        assert s.recall(KNOWN, preset="confident", min_confidence=0.4)
        s.client.close()


class TestWhatWins:
    def test_without_a_preset_nothing_changes(self, store):
        assert store.recall(KNOWN, touch=False) == store.recall(
            KNOWN, mode="semantic", touch=False)
        packed, spelled = (store.recall_pack(KNOWN, touch=False, **kw)
                           for kw in ({}, {"mode": "hybrid"}))
        assert packed.text == spelled.text

    def test_an_option_beside_it(self):
        spec = ExpandSpec(cap=1)
        assert _apply("linked", mode="semantic", expand=spec,
                      min_confidence=0.3) == ("semantic", spec, 0.3)
        assert _apply("confident", min_confidence=0.0)[2] == 0.0

    def test_one_field_keeps_the_rest_of_the_expansion(self):
        got = preset_expand("linked", {"cap": 2})
        assert (got.cap, got.rels, got.rerank) == (2, RECALL_PRESETS["linked"].expand.rels, True)
        assert preset_expand(None, {"cap": 2}) == preset_expand("confident", {"cap": 2}) == \
            ExpandSpec(cap=2)

    @pytest.mark.parametrize("name", ["", "Linked", "best", 3])
    def test_an_unknown_name_is_refused(self, store, name):
        with pytest.raises(ValueError, match="preset"):
            store.recall(KNOWN, preset=name)
        with pytest.raises(ValueError, match="preset"):
            store.recall_pack(KNOWN, preset=name)


class TestSurfaces:
    def test_mcp(self, mcp):
        assert OWNER not in _texts(mcp.recall(KNOWN))
        assert OWNER in _texts(mcp.recall(KNOWN, preset="linked"))
        assert OWNER in _texts(mcp.recall_pack(KNOWN, preset="linked")["items"])
        assert mcp.recall(UNKNOWN, preset="confident") == []
        assert OWNER not in _texts(mcp.recall(KNOWN, preset="linked", expand_cap=0))

    def test_mcp_merges_single_knobs(self, mcp, seen):
        mcp.recall(KNOWN, preset="linked", expand_cap=2, expand_lift=False)
        spec = seen[0]["expand"]
        assert (spec.cap, spec.lift) == (2, False) and "related" in spec.rels

    def test_the_core_profile_offers_it(self):
        manifest = json.loads((Path(__file__).parents[1] / "parity.json").read_text())
        for tool in ("recall", "recall_pack"):
            assert "preset" in manifest["tool_capabilities"][tool]["core_params"]

    def test_http(self, http):
        assert OWNER not in _texts(http("/recall", query=KNOWN)["results"])
        assert OWNER in _texts(http("/recall", query=KNOWN, preset="linked")["results"])
        assert OWNER in _texts(http("/recall?query=gateway+port&preset=linked")["results"])
        assert OWNER in _texts(http("/recall_pack", query=KNOWN, preset="linked")["items"])
        assert http("/recall", query=UNKNOWN, preset="confident")["results"] == []
        off = http("/recall", query=KNOWN, preset="linked", expand={"cap": 0})
        assert OWNER not in _texts(off["results"])

    def test_http_merges_single_knobs(self, http, seen):
        http("/recall", query=KNOWN, preset="linked", expand={"cap": 2, "lift": False})
        spec = seen[0]["expand"]
        assert (spec.cap, spec.lift) == (2, False) and "related" in spec.rels

    @pytest.mark.parametrize("path, body", [
        ("/recall", {"query": KNOWN, "preset": "best"}),
        ("/recall", {"query": KNOWN, "preset": 3}),
        ("/recall", {"query": KNOWN, "preset": "best", "expand": {"cap": 1}}),
        ("/recall_pack", {"query": KNOWN, "preset": "best"}),
        ("/recall?query=gateway&preset=best", {}),
    ])
    def test_http_refuses_an_unknown_name(self, http, path, body):
        with pytest.raises(HTTPError) as err:
            http(path, **body)
        assert err.value.code == 400

    def test_cli(self, cli):
        assert OWNER not in cli("recall", KNOWN, "-f", "json").output
        assert OWNER in cli("recall", KNOWN, "--preset", "linked", "-f", "json").output
        assert OWNER in cli("pack", KNOWN, "--preset", "linked").output
        assert OWNER not in cli("recall", UNKNOWN, "--preset", "confident", "-f", "json").output
        bad = cli("recall", KNOWN, "--preset", "best")
        assert bad.exit_code == 1 and "preset must be one of" in bad.output

    def test_async(self, tmp_path):
        async def run():
            s = AsyncMemoryStore(path=str(tmp_path / "c"), embedding_function=Axes())
            _fill(s.sync)
            got = (await s.recall(KNOWN, preset="linked"),
                   (await s.recall_pack(KNOWN, preset="linked")).items)
            s.sync.client.close()
            return got
        hits, items = asyncio.run(run())
        assert OWNER in _texts(hits) and OWNER in [i.memory.text for i in items]

    def test_eval(self, cli, mcp, store, tmp_path):
        owner = next(m for m in store.list_recent(limit=50) if m.text == OWNER)
        case = {"query": KNOWN, "relevant_ids": [owner.id]}
        gold = tmp_path / "gold.jsonl"
        gold.write_text(json.dumps(case) + "\n")
        for extra, found in (([], 0.0), (["--preset", "linked"], 1.0)):
            got = json.loads(cli("eval", str(gold), "--json", *extra).output)
            assert got["hit_rate_at_k"] == found
        assert mcp.eval_recall([case], preset="linked")["hit_rate_at_k"] == 1.0
        assert "error" in mcp.eval_recall([case], preset="best")

    def test_eval_names_the_configuration(self):
        plain = ("hybrid", "weighted", 5, None, None, None, None, None, None, False, None)
        assert _config_name(*plain) != _config_name(*plain, preset="linked")
