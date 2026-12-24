"""Tests for store runtime metrics (Feature 5, store layer)."""

from __future__ import annotations

import re
import threading
from urllib.request import urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.http_server.server as http_mod
from ai_houkai import prometheus
from ai_houkai.cli.main import app
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.testing import FakeEmbedder


class TestMetrics:
    def test_fresh_store_has_zeroed_counters(self, store: MemoryStore):
        m = store.metrics()
        # All tracked ops start at zero, including the mutators added later
        # (link/unlink/restore/purge_expired/export/import).
        assert m["calls"] == {
            "remember": 0, "recall": 0, "forget": 0, "edit": 0, "supersede": 0,
            "link": 0, "unlink": 0, "restore": 0, "purge_expired": 0,
            "export": 0, "import": 0,
        }
        assert m["recall_latency_ms"]["count"] == 0
        assert m["count"] == 0
        assert m["uptime_seconds"] >= 0

    def test_counters_track_operations(self, store: MemoryStore):
        a = store.remember("first")
        b = store.remember("second")
        store.recall("first", k=2)
        store.recall("second", k=2)
        store.recall("third", k=2)
        store.edit(a.id, importance=0.9)
        store.supersede(old_id=a.id, new_id=b.id)
        store.forget(b.id)

        calls = store.metrics()["calls"]
        assert calls["remember"] == 2
        assert calls["recall"] == 3
        assert calls["edit"] == 1
        assert calls["supersede"] == 1
        assert calls["forget"] == 1

    def test_mutator_counters_track_operations(self, store: MemoryStore):
        # Previously-uncounted mutators must now increment.
        a = store.remember("alpha")
        b = store.remember("beta")
        store.link(a.id, b.id, rel="related")
        store.unlink(a.id, b.id)
        c = store.remember("gamma")
        store.supersede(old_id=c.id, new_id=a.id)
        store.restore(c.id)
        store.purge_expired(dry_run=True)
        calls = store.metrics()["calls"]
        assert calls["link"] == 1
        assert calls["unlink"] == 1
        assert calls["restore"] == 1
        assert calls["purge_expired"] == 1

    def test_recall_latency_recorded(self, store: MemoryStore):
        store.remember("something to find")
        store.recall("something", k=1)
        store.recall("something", k=1)
        lat = store.metrics()["recall_latency_ms"]
        assert lat["count"] == 2
        assert lat["avg"] >= 0.0
        assert lat["max"] >= lat["avg"]

    def test_recall_latency_percentiles(self, store: MemoryStore):
        store.remember("something to find")
        for _ in range(5):
            store.recall("something", k=1)
        lat = store.metrics()["recall_latency_ms"]
        # Percentiles are present and monotonic, and bounded by max.
        assert lat["p50"] <= lat["p95"] <= lat["p99"] <= lat["max"]
        assert lat["p50"] >= 0.0

    def test_empty_recall_still_counts(self, store: MemoryStore):
        # recall on an empty store returns [] early but must still be counted.
        store.recall("nothing here", k=3)
        assert store.metrics()["calls"]["recall"] == 1
        assert store.metrics()["recall_latency_ms"]["count"] == 1

    def test_count_reflects_store_size(self, store: MemoryStore):
        store.remember("a")
        store.remember("b")
        assert store.metrics()["count"] == 2


class TestStageLatency:
    def test_each_recall_stage_is_timed(self, store: MemoryStore):
        store.remember("the depot opens at seven")
        store.remember("the depot closes at nine")
        store.recall("depot hours", k=2)
        store.recall("depot hours", k=2, mode="hybrid", lexical_index="corpus")
        m = store.metrics()
        stages = m["recall_stage_ms"]
        assert {"query", "score", "select", "touch"} <= set(stages)
        assert stages["query"]["count"] == 2 and stages["lexical"]["count"] == 1
        for spent in stages.values():
            assert 0.0 <= spent["avg"] <= spent["max"] <= spent["sum"] + 1e-9
        # The stages are parts of the whole.
        assert sum(s["sum"] for s in stages.values()) <= m["recall_latency_ms"]["sum"] + 0.01

    def test_a_stage_not_reached_is_not_reported(self, store: MemoryStore):
        store.recall("nothing", k=0)
        assert store.metrics()["recall_stage_ms"] == {}
        store.remember("one")
        store.recall("one", k=1, touch=False)
        assert "touch" not in store.metrics()["recall_stage_ms"]
        assert "rerank" not in store.metrics()["recall_stage_ms"]


class TestPrometheus:
    """The text format, checked line by line against its grammar (0.0.4)."""

    NAME = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
    SAMPLE = re.compile(
        rf'^({NAME})(?:\{{((?:[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\\n]|\\\\|\\"|\\n)*",?)*)\}})? '
        r"(-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|Inf|NaN))$")
    HELP = re.compile(rf"^# HELP ({NAME}) \S.*$")
    TYPE = re.compile(rf"^# TYPE ({NAME}) (counter|gauge|summary|histogram|untyped)$")

    def _check(self, page: str) -> dict[str, list[tuple[str, float]]]:
        """Parse *page* strictly; returns {family: [(labels, value)]}."""
        assert page.endswith("\n") and "\n\n" not in page
        families: dict[str, str] = {}
        samples: dict[str, list[tuple[str, float]]] = {}
        helped: set[str] = set()
        current = None
        for line in page.splitlines():
            if m := self.HELP.match(line):
                assert m[1] not in helped, f"two HELP lines for {m[1]}"
                helped.add(m[1])
                current = m[1]
            elif m := self.TYPE.match(line):
                assert m[1] == current, "TYPE must follow the HELP of its family"
                assert m[1] not in families, f"two TYPE lines for {m[1]}"
                families[m[1]] = m[2]
            else:
                m = self.SAMPLE.match(line)
                assert m, f"not a sample line: {line!r}"
                name = m[1]
                family = current
                allowed = {family}
                if families[family] == "summary":
                    allowed |= {family + "_sum", family + "_count"}
                assert name in allowed, f"{name} outside its family {family}"
                if families[family] == "counter":
                    assert name.endswith("_total")
                samples.setdefault(name, []).append((m[2] or "", float(m[3])))
        assert set(families) == helped
        for name, rows in samples.items():
            assert len({labels for labels, _ in rows}) == len(rows), f"{name} repeats a label set"
        return samples

    def test_a_scrape_is_well_formed(self, store: MemoryStore):
        store.remember("the depot opens at seven")
        store.recall("depot", k=1)
        store.recall("depot", k=1, mode="hybrid")
        samples = self._check(prometheus.render(store.metrics()))
        assert samples["ai_houkai_memories"] == [("", 1.0)]
        assert ('op="recall"', 2.0) in samples["ai_houkai_calls_total"]
        assert samples["ai_houkai_recall_latency_seconds_count"] == [("", 2.0)]
        assert {labels for labels, _ in samples["ai_houkai_recall_latency_seconds"]} == {
            'quantile="0.5"', 'quantile="0.95"', 'quantile="0.99"'}
        assert ('stage="query"', 2.0) in samples["ai_houkai_recall_stage_seconds_count"]
        # Seconds, not the milliseconds of the JSON form.
        assert samples["ai_houkai_recall_latency_seconds_sum"][0][1] == pytest.approx(
            store.metrics()["recall_latency_ms"]["sum"] / 1000, abs=1e-6)
        assert "ai_houkai_quota_max_memories" not in samples

    def test_an_idle_store_and_a_cap_are_well_formed_too(self, tmp_path):
        capped = MemoryStore(path=str(tmp_path / "capped"), embedding_function=FakeEmbedder(),
                             max_memories=10, quota_policy="reject")
        try:
            samples = self._check(prometheus.render(capped.metrics(), quota=capped.quota_status()))
            assert samples["ai_houkai_quota_max_memories"] == [("", 10.0)]
            assert samples["ai_houkai_recall_latency_seconds_count"] == [("", 0.0)]
            assert "ai_houkai_recall_stage_seconds_sum" not in samples
        finally:
            capped.client.close()

    def test_a_label_value_is_escaped(self):
        page = prometheus.render({"calls": {'odd"op\\name\n': 1}})
        self._check(page)
        assert r'op="odd\"op\\name\n"' in page

    def test_the_route_serves_it(self, store: MemoryStore):
        store.recall("anything", k=1)
        status, page = http_mod._metrics(store, None, {"format": ["prometheus"]}, None)
        assert status == 200 and page.content_type == prometheus.CONTENT_TYPE
        self._check(page)
        assert http_mod._metrics(store, None, {}, None)[1]["calls"]["recall"] == 1
        with pytest.raises(http_mod.HttpError) as caught:
            http_mod._metrics(store, None, {"format": ["xml"]}, None)
        assert caught.value.status == 400

    def test_the_route_answers_with_the_text_content_type(self, store: MemoryStore):

        httpd = make_server(port=0, store=store)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/metrics?format=prometheus",
                         timeout=30) as resp:
                assert resp.headers["Content-Type"] == prometheus.CONTENT_TYPE
                self._check(resp.read().decode("utf-8"))
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(5)

    def test_the_cli_prints_it(self, tmp_path):

        result = CliRunner().invoke(app, ["--store", str(tmp_path / "c"), "metrics", "--prometheus"])
        assert result.exit_code == 0, result.output
        self._check(result.output)
