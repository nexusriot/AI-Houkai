"""Unit tests for the diagnostics surface: MemoryStore.probe_embedding /
readiness, the HTTP /ready endpoint, and the `houkai doctor` CLI command."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest
from typer.testing import CliRunner

import ai_houkai.http_server.server as http_mod
from ai_houkai.cli.main import app
from ai_houkai import inflight, spool
from ai_houkai.memory_system import MemoryStore, VectorIndexError
from ai_houkai.memory_system.audit import audit, similar_tags
from ai_houkai.memory_system.autolinks import autolinks_path
from ai_houkai.testing import make_store

runner = CliRunner()


class TestProbeAndReadiness:
    def test_probe_embedding_reports_dim(self, store: MemoryStore):
        probe = store.probe_embedding()
        assert probe["ok"] is True
        assert probe["dim"] > 0
        assert probe["latency_ms"] >= 0

    def test_readiness_ok(self, store: MemoryStore):
        r = store.readiness()
        assert r["ready"] is True
        assert r["checks"]["store"]["ok"] is True
        assert r["checks"]["embedder"]["ok"] is True

    def test_readiness_reports_embedder_failure(self, store: MemoryStore):
        # A broken embedding backend flips readiness to not-ready without raising.
        def boom(_texts):
            raise RuntimeError("provider unreachable")

        store._embed_fn = boom
        r = store.readiness()
        assert r["ready"] is False
        assert r["checks"]["embedder"]["ok"] is False
        assert "provider unreachable" in r["checks"]["embedder"]["error"]


class TestReadyEndpoint:
    def test_ready_returns_200_when_ready(self, store: MemoryStore):
        status, payload = http_mod._ready(store, None, None, None)
        assert status == 200
        assert payload["ready"] is True

    def test_ready_returns_503_when_embedder_down(self, store: MemoryStore):
        def boom(_texts):
            raise RuntimeError("down")

        store._embed_fn = boom
        status, payload = http_mod._ready(store, None, None, None)
        assert status == 503
        assert payload["ready"] is False

    def test_ready_route_is_auth_exempt(self, store: MemoryStore):
        # /ready must be reachable without the bearer token (like /health) so
        # readiness probes work without the secret. The exemption short-circuits
        # before any header lookup, so a bare instance is enough to assert it.
        handler_cls = http_mod.build_handler(store, auth_token="s3cret")
        inst = handler_cls.__new__(handler_cls)
        assert inst._authorized("/ready") is True
        assert inst._authorized("/health") is True

    def test_ready_body_is_sanitized(self, store: MemoryStore):
        # Auth-exempt, so /ready must not leak error strings / paths / provider
        # dim+latency — only per-check ok bools.
        def boom(_texts):
            raise RuntimeError("secret /etc/foo provider host unreachable")

        store._embed_fn = boom
        status, payload = http_mod._ready(store, None, None, None)
        assert status == 503
        emb = payload["checks"]["embedder"]
        assert emb == {"ok": False}
        assert payload["checks"]["store"] == {"ok": True}


class TestReadinessCache:
    def test_cache_avoids_reembedding(self, store: MemoryStore):
        calls = {"n": 0}
        orig = store._embed_fn

        def counting(texts):
            calls["n"] += 1
            return orig(texts)

        store._embed_fn = counting
        store.readiness(cache_ttl=60.0)
        store.readiness(cache_ttl=60.0)
        assert calls["n"] == 1, "a ready result within the TTL must be cached"
        store.readiness(cache_ttl=0.0)
        assert calls["n"] == 2, "cache_ttl=0 must always re-probe"

    def test_failure_is_not_cached(self, store: MemoryStore):
        real = store._embed_fn

        def boom(_texts):
            raise RuntimeError("down")

        store._embed_fn = boom
        assert store.readiness(cache_ttl=60.0)["ready"] is False
        # Recovery must be seen immediately — a not-ready result is never cached.
        store._embed_fn = real
        assert store.readiness(cache_ttl=60.0)["ready"] is True


class TestReadinessDeadline:
    """An embedder that never answers must not hold a readiness probe."""

    @pytest.fixture()
    def hung(self, store: MemoryStore):
        """Make the embedder wait until released; yields (release, calls)."""
        release, calls, real = threading.Event(), [], store._embed_fn

        def waiting(texts):
            calls.append(texts)
            release.wait(30)
            return real(texts)

        store._embed_fn = waiting
        yield release, calls
        release.set()
        inflight_probe = store._probe_inflight
        if inflight_probe is not None:
            inflight_probe[0].join(5)

    def test_a_hung_embedder_is_not_ready_within_the_deadline(self, store, hung):
        t0 = time.monotonic()
        r = store.readiness(deadline=0.2)
        assert time.monotonic() - t0 < 5
        assert r["ready"] is False
        assert "TimeoutError" in r["checks"]["embedder"]["error"]
        assert r["checks"]["store"]["ok"] is True

    def test_only_one_probe_is_in_flight(self, store, hung):
        _, calls = hung
        store.readiness(deadline=0.2)
        t0 = time.monotonic()
        # The first probe's deadline has passed: nothing left to wait for.
        assert store.readiness(deadline=0.2)["ready"] is False
        assert time.monotonic() - t0 < 0.15
        assert len(calls) == 1

    def test_recovery_is_seen_once_the_embedder_answers(self, store, hung):
        release, _ = hung
        assert store.readiness(deadline=0.2)["ready"] is False
        release.set()
        store._probe_inflight[0].join(5)
        assert store.readiness(deadline=5)["ready"] is True

    def test_no_deadline_waits_for_the_embedder(self, store, hung):
        release, _ = hung
        threading.Timer(0.2, release.set).start()
        assert store.readiness()["ready"] is True

    def test_failure_ttl_caches_a_failure(self, store: MemoryStore):
        calls = []

        def boom(texts):
            calls.append(texts)
            raise RuntimeError("down")

        store._embed_fn = boom
        assert store.readiness(failure_ttl=60.0)["ready"] is False
        assert store.readiness(failure_ttl=60.0)["ready"] is False
        assert len(calls) == 1
        assert store.readiness()["ready"] is False
        assert len(calls) == 2

    def test_ready_endpoint_answers_503_within_its_deadline(self, store, hung, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_READY_TIMEOUT", "0.2")
        t0 = time.monotonic()
        status, payload = http_mod._ready(store, None, None, None)
        assert time.monotonic() - t0 < 5
        assert status == 503
        assert payload["checks"]["embedder"] == {"ok": False}

    @pytest.mark.parametrize("raw", ["", "soon", "nan", "inf", "0", "-3"])
    def test_an_unusable_deadline_setting_falls_back(self, raw, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_READY_TIMEOUT", raw)
        assert http_mod._ready_deadline() == http_mod.READY_DEADLINE

    def test_the_deadline_setting_is_read(self, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_READY_TIMEOUT", "1.5")
        assert http_mod._ready_deadline() == 1.5


class TestDoctorCommand:
    def _invoke(self, tmp_path, *extra):
        return runner.invoke(
            app,
            ["--store", str(tmp_path / "chroma"), "--collection", "doc_test",
             "doctor", *extra],
        )

    def test_doctor_reports_ready(self, tmp_path):
        result = self._invoke(tmp_path)
        assert result.exit_code == 0, result.output
        assert "OK — ready" in result.output

    def test_doctor_json(self, tmp_path):
        result = self._invoke(tmp_path, "--json")
        assert result.exit_code == 0, result.output
        # The JSON object is the last brace-delimited block in the output.
        start = result.output.index("{")
        report = json.loads(result.output[start:])
        assert report["ok"] is True
        names = {c["name"] for c in report["checks"]}
        assert {"config", "store", "embedder"} <= names


_WRITER = """
import sys
from ai_houkai.testing import FakeEmbedder, make_store

store = make_store(sys.argv[1], collection="docs")
real, calls = FakeEmbedder.__call__, []

def slow(self, input):
    calls.append(1)
    if len(calls) == 2:
        print("writing", flush=True)
        sys.stdin.read()
    return real(self, input)

FakeEmbedder.__call__ = slow
store.remember_many([f"memory {i}" for i in range(6)], batch_size=2)
"""


def _markers(tmp_path):
    return list(tmp_path.glob(".write-in-flight.*"))


@pytest.fixture
def writer(tmp_path):
    """Another process, stopped in the middle of remember_many."""
    proc = subprocess.Popen([sys.executable, "-c", _WRITER, str(tmp_path / "chroma")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline() == "writing\n"
    yield proc
    proc.kill()
    proc.wait()
    proc.stdin.close()
    proc.stdout.close()


def _open(tmp_path, **kw):
    return make_store(tmp_path / "chroma", collection="docs", **kw)


class TestUncleanExit:

    def test_a_killed_writer_is_reported_once(self, tmp_path, writer):
        assert len(_markers(tmp_path)) == 1
        writer.send_signal(signal.SIGKILL)
        writer.wait()
        args = ["--store", str(tmp_path / "chroma"), "--collection", "docs", "doctor", "--json"]
        seen = []
        for _ in range(2):
            report = json.loads(runner.invoke(app, args).output)
            seen += [c["last_exit"] for c in report["checks"] if c["name"] == "last_exit"]
        assert seen == ["unclean", "clean"]
        assert _markers(tmp_path) == []

    def test_a_live_writer_is_not_an_alarm(self, tmp_path, writer):
        store = _open(tmp_path)
        assert store.last_exit == "clean" and len(_markers(tmp_path)) == 1
        store.remember("written meanwhile")
        assert len(_markers(tmp_path)) == 1
        store.client.close()

    def test_a_clean_run_leaves_nothing(self, tmp_path):
        store = _open(tmp_path)
        mem = store.remember("one")
        store.remember_many(["two", "three"])
        store.edit(mem.id, text="four")
        store.forget(mem.id)
        assert _markers(tmp_path) == []
        with pytest.raises(ValueError):
            store.remember("x", entities=["a;b"])
        assert _markers(tmp_path) == []
        store.client.close()

    def test_a_failing_write_clears_its_marker(self, tmp_path):
        def refuse(_):
            raise RuntimeError("no model")
        store = MemoryStore(str(tmp_path / "chroma"), "docs", embedding_function=refuse)
        with pytest.raises(Exception, match="no model"):
            store.remember("one")
        assert _markers(tmp_path) == []
        store.client.close()

    def test_nested_writers_share_one_marker(self, tmp_path):
        where = (tmp_path / "chroma", "docs")
        with inflight.writing(*where):
            with inflight.writing(*where):
                assert len(_markers(tmp_path)) == 1
            assert len(_markers(tmp_path)) == 1
            assert inflight.abandoned(*where) == []
        assert _markers(tmp_path) == []

    def _plant(self, tmp_path):
        with inflight.writing(tmp_path / "chroma", "docs"):
            [mine] = _markers(tmp_path)
        gone = subprocess.Popen([sys.executable, "-c", ""])
        gone.wait()
        marker = mine.with_suffix(f".{gone.pid}")
        marker.touch()
        return marker

    def test_a_damaged_index_is_raised_at_once(self, tmp_path, monkeypatch):
        marker = self._plant(tmp_path)
        monkeypatch.setattr(MemoryStore, "_vector_index_lost", lambda self: True)
        with pytest.raises(VectorIndexError, match="rebuild-vectors"):
            _open(tmp_path)
        # The next open must work, or nothing could rebuild it.
        assert not marker.exists()
        _open(tmp_path).client.close()
        self._plant(tmp_path)
        store = _open(tmp_path, unclean_exit="report")
        assert store.last_exit == "unclean"
        store.client.close()

    def test_a_read_only_store_does_not_look(self, tmp_path):
        _open(tmp_path).client.close()
        marker = self._plant(tmp_path)
        store = _open(tmp_path, read_only=True)
        assert store.last_exit == "clean" and marker.exists()
        store.client.close()

    def test_other_stores_are_not_involved(self, tmp_path):
        self._plant(tmp_path)
        store = make_store(tmp_path / "chroma", collection="other")
        assert store.last_exit == "clean"
        store.client.close()


@pytest.fixture
def untidy(tmp_path):
    """An orphan link, one tag spelled twice, an unfinished source."""
    s = _open(tmp_path)
    a = s.remember("one", tags=["deployment", "shared"])
    b = s.remember("two", tags=["deployments", "shared"])
    s.link(a.id, b.id)
    s.collection.delete(ids=[b.id])
    s.remember("three", tags=["deployments"])
    text = "\n\n".join(f"Paragraph number {i} is long enough to keep." for i in range(6))
    s.ingest(text, source="text:doc", max_chars=50, max_chunks=2)
    s.gone = (a.id, b.id)
    yield s
    s.client.close()


def _by_name(store):
    return {c.name: c for c in audit(store)}


class TestAudit:
    def test_planted_problems_are_found(self, untidy):
        found = _by_name(untidy)
        assert found["orphan_links"].count == 1
        assert found["similar_tags"].examples == ["deployment ~ deployments"]
        assert found["incomplete_sources"].examples == ["text:doc"]
        for name in ("orphan_links", "similar_tags", "incomplete_sources"):
            assert found[name].status == "attention" and found[name].fix.startswith("houkai ")

    def test_the_command_line(self, untidy, tmp_path):
        args = ["--store", str(untidy.path), "--collection", "docs"]
        before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
        res = runner.invoke(app, [*args, "doctor", "--audit"])
        assert res.exit_code == 0 and "fix: houkai unlink" in res.output
        report = json.loads(runner.invoke(app, [*args, "doctor", "--audit", "--json"]).output)
        assert report["ok"] is False
        after = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
        assert before == after
        assert runner.invoke(app, [*args, "doctor", "--audit", "--strict"]).exit_code == 1

    def test_the_suggested_fix_removes_an_orphan(self, untidy):
        args = ["--store", str(untidy.path), "--collection", "docs", "unlink", *untidy.gone]
        res = runner.invoke(app, args)
        assert res.exit_code == 0, res.output
        assert _by_name(untidy)["orphan_links"].status in ("ok", "n/a")

    def test_an_empty_store_has_nothing_to_say(self, tmp_path):
        s = _open(tmp_path)
        assert {c.status for c in audit(s)} == {"n/a"}
        s.client.close()

    def test_the_other_checks(self, tmp_path):
        s = _open(tmp_path)
        for i in range(12):
            s.remember(f"note {i}", tags=["everything"])
        a = s.remember("a", entities=["One", "Two"])
        s.remember("b", entities=["One", "Two"])
        s.apply_autolinks(s.plan_autolinks())
        assert autolinks_path(s.path, "docs").exists()
        s.edit(a.id, entities=[])
        s.fact_assert("api", "leads_team_for", "billing")
        text = "\n\n".join(f"Paragraph number {i} is long enough." for i in range(4))
        ids = s.ingest(text, source="text:doc", max_chars=50, card=True).ids
        s.collection.delete(ids=[ids[0]])
        spool.enqueue(s.path, "docs", "checkpoint", {})
        [job] = spool.pending(s.path, "docs")
        while not spool.record_failure(job, "broken"):
            [job] = spool.pending(s.path, "docs")
        found = _by_name(s)
        for name in ("tag_collapse", "stale_auto_links", "fact_vocabulary",
                     "cards_with_missing_chunks", "failed_hook_jobs", "predicates_used_once"):
            assert found[name].status == "attention", name
        assert found["old_hook_jobs"].status == "ok"
        s.client.close()

    def test_a_job_nobody_picked_up(self, tmp_path, monkeypatch):
        s = _open(tmp_path)
        spool.enqueue(s.path, "docs", "checkpoint", {})
        now = time.time()
        monkeypatch.setattr("ai_houkai.memory_system.audit.time.time", lambda: now + 2 * 86400)
        assert _by_name(s)["old_hook_jobs"].count == 1
        s.client.close()

    def test_which_tags_are_alike(self):
        same = [("deploy", "deploys"), ("ci-cd", "ci_cd"), ("API", "api"),
                ("frontend", "fronted")]
        other = [("level:1", "level:2"), ("phase1", "phase2"), ("auth", "auto"),
                 ("project:ab", "project:ac"), ("testing", "nesting1")]
        for a, b in same:
            assert similar_tags({a: 1, b: 2}) == [(a, b)], (a, b)
        for a, b in other:
            assert similar_tags({a: 1, b: 2}) == [], (a, b)
