"""Integration tests for the stdlib HTTP/REST API server.

Spins up a real ThreadingHTTPServer on an ephemeral port backed by the shared
`store` fixture, then drives it with urllib.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest

import ai_houkai.http_server.server as http_mod
from ai_houkai.http_server import make_server
from ai_houkai.http_server.server import _compress_threshold


@pytest.fixture()
def server(store):
    httpd = make_server(host="127.0.0.1", port=0, store=store)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    yield f"http://{host}:{port}"
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _req(base, method, path, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(base + path, data=data, method=method,
                  headers=headers or {})
    try:
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class TestHttpServer:
    def test_health(self, server):
        status, body = _req(server, "GET", "/health")
        assert status == 200
        assert body["status"] == "ok"
        assert body["count"] == 0

    def test_health_does_not_leak_collection(self, server):
        # /health is liveness-only and must not expose the collection name/topology.
        status, body = _req(server, "GET", "/health")
        assert status == 200 and body["status"] == "ok"
        assert "collection" not in body

    def test_remember_and_get(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "http memory", "type": "semantic",
                             "tags": ["x"], "source": "api"})
        assert status == 201
        assert body["stored"] is True
        mid = body["id"]

        status, got = _req(server, "GET", f"/memories/{mid}")
        assert status == 200
        assert got["text"] == "http memory"
        assert got["source"] == "api"
        assert got["tags"] == ["x"]

    def test_remember_many_batch(self, server):
        status, body = _req(server, "POST", "/memories/batch", {"items": [
            {"text": "batch alpha", "tags": ["t1"]},
            {"text": "batch beta", "type": "procedural", "importance": 0.9},
        ]})
        assert status == 201
        assert body["stored"] == 2 and len(body["memories"]) == 2
        got = {m["text"]: m for m in body["memories"]}
        assert got["batch alpha"]["tags"] == ["t1"]
        assert got["batch beta"]["type"] == "procedural"
        _, health = _req(server, "GET", "/health")
        assert health["count"] == 2

    def test_remember_many_empty(self, server):
        # 200, not 201: nothing was created. See TestSurfaceBoundaries.
        status, body = _req(server, "POST", "/memories/batch", {"items": []})
        assert status == 200 and body["stored"] == 0

    def test_remember_many_rejects_non_object_item(self, server):
        status, _ = _req(server, "POST", "/memories/batch", {"items": ["bare string"]})
        assert status == 400

    def test_remember_many_missing_items_is_400(self, server):
        status, _ = _req(server, "POST", "/memories/batch", {"nope": []})
        assert status == 400

    def test_remember_many_raise_policy_is_400(self, server):
        status, _ = _req(server, "POST", "/memories/batch",
                         {"items": [{"text": "x"}], "on_conflict": "raise"})
        assert status == 400

    def test_recall_get_and_post(self, server):
        _req(server, "POST", "/memories", {"text": "neon authentication flow"})
        _req(server, "POST", "/memories", {"text": "banana bread recipe"})

        status, body = _req(server, "GET", "/recall?query=authentication&k=1")
        assert status == 200
        assert body["results"]
        assert "authentication" in body["results"][0]["text"]

        status, body = _req(server, "POST", "/recall",
                            {"query": "authentication", "k": 1})
        assert status == 200
        assert body["results"][0]["score"] <= 1.0

    def test_recall_source_filter(self, server):
        _req(server, "POST", "/memories", {"text": "alpha", "source": "repo-a"})
        _req(server, "POST", "/memories", {"text": "alpha", "source": "repo-b"})
        status, body = _req(server, "GET", "/recall?query=alpha&k=10&source=repo-a")
        assert status == 200
        assert {r["source"] for r in body["results"]} == {"repo-a"}

    def test_recall_pack(self, server):
        _req(server, "POST", "/memories", {"text": "pack me into context"})
        status, body = _req(server, "POST", "/recall_pack",
                            {"query": "context", "token_budget": 200})
        assert status == 200
        assert "## Relevant memory" in body["text"]
        assert body["budget"] == 200

    def test_list_and_forget(self, server):
        status, body = _req(server, "POST", "/memories", {"text": "ephemeral"})
        mid = body["id"]
        status, body = _req(server, "GET", "/memories?limit=5")
        assert any(m["id"] == mid for m in body["memories"])

        status, body = _req(server, "DELETE", f"/memories/{mid}")
        assert status == 200 and body["forgotten"] is True
        status, _ = _req(server, "GET", f"/memories/{mid}")
        assert status == 404

    def test_links_and_neighbors(self, server):
        _, a = _req(server, "POST", "/memories", {"text": "source node"})
        _, b = _req(server, "POST", "/memories", {"text": "target node"})
        status, _ = _req(server, "POST", "/links",
                        {"src_id": a["id"], "dst_id": b["id"], "rel": "refines"})
        assert status == 200
        status, body = _req(server, "GET",
                           f"/memories/{a['id']}/neighbors?direction=out")
        assert status == 200
        assert any(n["id"] == b["id"] for n in body["neighbors"])

    def test_missing_query_is_400(self, server):
        status, body = _req(server, "GET", "/recall")
        assert status == 400
        assert "query" in body["error"]

    def test_unknown_route_is_404(self, server):
        status, _ = _req(server, "GET", "/nope")
        assert status == 404

    def test_method_not_allowed(self, server):
        status, _ = _req(server, "DELETE", "/recall")
        assert status == 405

    @pytest.mark.parametrize("method", ["PUT", "OPTIONS", "BREW"])
    def test_any_other_method_is_refused_in_json(self, server, method):
        conn = http.client.HTTPConnection(urlsplit(server).netloc)
        conn.request(method, "/memories", body=b"{}")
        reply = conn.getresponse()
        assert reply.headers["Content-Type"] == "application/json"
        assert "error" in json.loads(reply.read())
        if method != "BREW":
            assert reply.status == 405 and reply.headers["Allow"] == "GET, POST"
        conn.close()

    def test_a_malformed_request_is_refused_in_json(self, server):
        with socket.create_connection(urlsplit(server).netloc.split(":")) as conn:
            conn.sendall(b"GET /health HTTP/9.x\r\n\r\n")
            assert b'{"error"' in conn.recv(4096)

    def test_bad_timestamp_is_400(self, server):
        status, body = _req(server, "GET", "/recall?query=x&since=garbage")
        assert status == 400


class TestHttpRecallAdvancedParams:
    """graph-proximity weight + graph-walk expansion (incl. rerank) must be
    reachable over POST /recall and /recall_pack."""

    _HUB = "kubernetes ingress controller configuration"

    def _seed_hub(self, server):
        _, hub = _req(server, "POST", "/memories",
                      {"text": self._HUB, "type": "procedural"})
        for i in range(5):
            _, c = _req(server, "POST", "/memories",
                        {"text": f"unrelated topic {i} apples oranges pears",
                         "type": "episodic"})
            _req(server, "POST", "/links",
                 {"src_id": hub["id"], "dst_id": c["id"], "rel": "refines"})
        return hub

    def test_expand_rerank_respects_k(self, server):
        self._seed_hub(server)
        status, res = _req(server, "POST", "/recall", {
            "query": self._HUB, "k": 1, "mode": "hybrid", "min_cosine": 0.99,
            "expand": {"rels": ["refines"], "cap": 5, "rerank": True},
        })
        assert status == 200
        assert len(res["results"]) <= 1

    def test_expand_legacy_can_exceed_k(self, server):
        self._seed_hub(server)
        status, res = _req(server, "POST", "/recall", {
            "query": self._HUB, "k": 1, "mode": "hybrid", "min_cosine": 0.99,
            "expand": {"rels": ["refines"], "cap": 5, "rerank": False},
        })
        assert status == 200
        assert len(res["results"]) > 1

    def test_graph_weight_accepted(self, server):
        _req(server, "POST", "/memories", {"text": "postgres replication tuning"})
        status, res = _req(server, "POST", "/recall",
                           {"query": "postgres", "mode": "hybrid", "graph": 0.3})
        assert status == 200
        assert isinstance(res["results"], list)

    def test_recall_pack_graph_accepted(self, server):
        _req(server, "POST", "/memories", {"text": "deploy the api to prod"})
        status, res = _req(server, "POST", "/recall_pack",
                           {"query": "deploy", "graph": 0.3, "token_budget": 200})
        assert status == 200
        assert "text" in res


class TestHttpAuth:
    @pytest.fixture()
    def auth_server(self, store):
        httpd = make_server(host="127.0.0.1", port=0, store=store,
                            auth_token="s3cret")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        yield f"http://{host}:{port}"
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

    def test_health_open(self, auth_server):
        status, _ = _req(auth_server, "GET", "/health")
        assert status == 200

    def test_protected_without_token(self, auth_server):
        status, body = _req(auth_server, "GET", "/stats")
        assert status == 401

    def test_protected_with_token(self, auth_server):
        status, _ = _req(auth_server, "GET", "/stats",
                        headers={"Authorization": "Bearer s3cret"})
        assert status == 200

    def test_wrong_token(self, auth_server):
        status, _ = _req(auth_server, "GET", "/stats",
                        headers={"Authorization": "Bearer nope"})
        assert status == 401


class TestHttpTagCoercion:
    def test_remember_string_tag_becomes_single_tag(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "tagged fact", "tags": "solo"})
        assert status == 201
        assert body["tags"] == ["solo"]        # not ["s","o","l","o"]

    def test_edit_string_tag_becomes_single_tag(self, server):
        _, created = _req(server, "POST", "/memories", {"text": "to edit"})
        status, body = _req(server, "PATCH", f"/memories/{created['id']}",
                            {"tags": "renamed"})
        assert status == 200
        assert body["tags"] == ["renamed"]

    def test_remember_tag_list_passes_through(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "multi", "tags": ["a", "b"]})
        assert status == 201
        assert body["tags"] == ["a", "b"]

    def test_remember_non_string_tags_is_400(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "bad tags", "tags": 123})
        assert status == 400
        assert "tags" in body["error"]

    def test_remember_mixed_tag_list_is_400(self, server):
        status, _ = _req(server, "POST", "/memories",
                         {"text": "bad tags", "tags": ["ok", 5]})
        assert status == 400

    def test_edit_empty_list_clears_tags(self, server):
        _, created = _req(server, "POST", "/memories",
                          {"text": "clear me", "tags": ["x"]})
        status, body = _req(server, "PATCH", f"/memories/{created['id']}",
                            {"tags": []})
        assert status == 200
        assert body["tags"] == []


class TestHttpRecallKnobs:
    def test_recall_get_overfetch(self, server):
        _req(server, "POST", "/memories", {"text": "overfetch target"})
        status, body = _req(server, "GET", "/recall?query=overfetch&overfetch=8")
        assert status == 200
        assert body["results"]

    def test_recall_post_overfetch(self, server):
        _req(server, "POST", "/memories", {"text": "overfetch target"})
        status, body = _req(server, "POST", "/recall",
                            {"query": "overfetch", "overfetch": 2})
        assert status == 200
        assert body["results"]

    def test_recall_bad_overfetch_is_400(self, server):
        status, _ = _req(server, "GET", "/recall?query=x&overfetch=lots")
        assert status == 400

    def test_recall_pack_ranking_knobs(self, server):
        _req(server, "POST", "/memories", {"text": "deploy the api"})
        _req(server, "POST", "/memories", {"text": "deploy the api again"})
        status, body = _req(server, "POST", "/recall_pack",
                            {"query": "deploy", "fusion": "rrf",
                             "diversity": 0.5, "dedup_threshold": 0.99,
                             "min_cosine": -1.0})
        assert status == 200
        assert "compressed_groups" in body

    def test_recall_pack_compress(self, server):
        for i in range(4):
            _req(server, "POST", "/memories",
                 {"text": f"deploy the payments api step {i} of the runbook"})
        status, body = _req(server, "POST", "/recall_pack",
                            {"query": "deploy payments", "token_budget": 1,
                             "compress": True, "compress_min_group": 2,
                             "compress_threshold": 0.2})
        assert status == 200
        assert body["truncated"] is True

    def test_recall_pack_bad_diversity_is_400(self, server):
        status, body = _req(server, "POST", "/recall_pack",
                            {"query": "x", "diversity": 3.0})
        assert status == 400

    def test_recall_pack_bad_fusion_is_400(self, server):
        status, _ = _req(server, "POST", "/recall_pack",
                         {"query": "x", "fusion": "blend"})
        assert status == 400


class TestHttpAutoContext:
    def test_auto_context_returns_pack(self, server):
        _req(server, "POST", "/memories",
             {"text": "The deploy pipeline runs through GitHub Actions."})
        status, body = _req(server, "POST", "/auto_context",
                            {"task": "deploy the api to production"})
        assert status == 200
        assert "text" in body and "items" in body
        assert body["queries"][0] == "deploy the api to production"
        assert len(body["queries"]) >= 1

    def test_auto_context_missing_task_is_400(self, server):
        status, body = _req(server, "POST", "/auto_context", {})
        assert status == 400
        assert "task" in body["error"]

    def test_auto_context_bad_mode_is_400(self, server):
        status, _ = _req(server, "POST", "/auto_context",
                         {"task": "x", "mode": "psychic"})
        assert status == 400


def test_run_expands_tilde_in_env_path(monkeypatch, tmp_path):
    """The env-driven console entrypoint must expanduser AI_HOUKAI_PATH."""
    seen = {}
    monkeypatch.setattr(http_mod, "serve", lambda **kw: seen.update(kw))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AI_HOUKAI_PATH", "~/tilde-store/.chroma")
    http_mod.run()
    assert seen["path"] == os.path.join(str(tmp_path), "tilde-store", ".chroma")


class TestKeepAliveBodyDrain:
    """Unread request bodies must not desync HTTP/1.1 keep-alive connections.

    urllib opens a fresh connection per request, so these use
    http.client.HTTPConnection, which reuses one socket like every pooling
    client (requests.Session, reverse proxies).
    """

    @staticmethod
    def _conn(base):
        host, port = base.removeprefix("http://").rsplit(":", 1)
        return http.client.HTTPConnection(host, int(port), timeout=10)

    def _roundtrip(self, conn, method, path, body=None, headers=None):
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        conn.request(method, path,
                     body=json.dumps(body) if body is not None else None,
                     headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, json.loads(data or b"{}")

    def test_unrouted_post_body_does_not_poison_connection(self, server):
        conn = self._conn(server)
        try:
            status, _ = self._roundtrip(conn, "POST", "/nope",
                                        {"text": "hello"})
            assert status == 404
            # Before the drain fix the leftover body bytes were parsed as the
            # start of this request → 400 Bad request syntax + closed socket.
            status, body = self._roundtrip(conn, "GET", "/health")
            assert status == 200
            assert body["status"] == "ok"
        finally:
            conn.close()

    def test_405_with_body_does_not_poison_connection(self, server):
        conn = self._conn(server)
        try:
            status, _ = self._roundtrip(conn, "POST", "/health",
                                        {"junk": "x" * 200})
            assert status == 405
            status, body = self._roundtrip(conn, "GET", "/health")
            assert status == 200 and body["status"] == "ok"
        finally:
            conn.close()

    def test_bodied_get_does_not_poison_connection(self, server):
        conn = self._conn(server)
        try:
            status, _ = self._roundtrip(conn, "GET", "/memories",
                                        {"unexpected": "body"})
            assert status == 200
            status, body = self._roundtrip(conn, "GET", "/health")
            assert status == 200 and body["status"] == "ok"
        finally:
            conn.close()

    def test_401_with_body_does_not_poison_connection(self, store):
        httpd = make_server(host="127.0.0.1", port=0, store=store,
                            auth_token="s3cret")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        conn = self._conn(f"http://{host}:{port}")
        try:
            status, _ = self._roundtrip(conn, "POST", "/memories",
                                        {"text": "no token"})
            assert status == 401
            status, _ = self._roundtrip(
                conn, "GET", "/stats",
                headers={"Authorization": "Bearer s3cret"})
            assert status == 200
        finally:
            conn.close()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)


class TestBodyValidationFixes:
    def test_non_string_text_is_400_not_500(self, server):
        status, body = _req(server, "POST", "/memories", {"text": 123})
        assert status == 400
        assert "text" in body["error"]

    def test_non_string_query_is_400_not_500(self, server):
        status, body = _req(server, "POST", "/recall", {"query": ["a"]})
        assert status == 400
        assert "query" in body["error"]

    def test_null_type_uses_default(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "null type", "type": None})
        assert status == 201
        assert body["type"] == "semantic"

    def test_negative_limit_is_400(self, server):
        status, body = _req(server, "GET", "/memories?limit=-1")
        assert status == 400
        assert "limit" in body["error"]

    def test_neighbors_of_unknown_id_is_404(self, server):
        status, _ = _req(server, "GET",
                         "/memories/00000000-0000-4000-8000-000000000000"
                         "/neighbors")
        assert status == 404

    def test_compress_threshold_zero_not_replaced_by_default(self):
        # `or 0.30` used to swallow an explicit 0.0 ("cluster everything").
        assert _compress_threshold({"compress_threshold": 0.0}) == 0.0
        assert _compress_threshold({"compress_threshold": 0.9}) == 0.9
        assert _compress_threshold({}) == 0.30


class TestMetricsEndpoint:
    def test_metrics_reports_counters(self, server):
        _req(server, "POST", "/memories", {"text": "metric me"})
        _req(server, "GET", "/recall?query=metric&k=3")
        status, body = _req(server, "GET", "/metrics")
        assert status == 200
        assert body["calls"]["remember"] == 1
        assert body["calls"]["recall"] == 1
        assert body["recall_latency_ms"]["count"] == 1
        assert "uptime_seconds" in body


class TestTTLEndpoints:
    def test_remember_ttl_and_get_exposes_expires_at(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "ephemeral", "ttl_seconds": 500})
        assert status == 201
        assert body["expires_at"] is not None
        status, got = _req(server, "GET", "/memories/" + body["id"])
        assert got["expires_at"] is not None

    def test_recall_hides_expired_and_include_expired_shows(self, server):
        _req(server, "POST", "/memories",
             {"text": "soon gone deployment note", "expires_at": 1.0})  # long past
        s, hidden = _req(server, "GET", "/recall?query=deployment%20note&k=5")
        assert all(h["text"] != "soon gone deployment note"
                   for h in hidden["results"])
        s, shown = _req(server, "GET",
                        "/recall?query=deployment%20note&k=5&include_expired=true")
        assert any(h["text"] == "soon gone deployment note"
                   for h in shown["results"])

    def test_edit_sets_expiry(self, server):
        _, mem = _req(server, "POST", "/memories", {"text": "to expire"})
        s, edited = _req(server, "PATCH", "/memories/" + mem["id"],
                         {"expires_at": 1.0})
        assert s == 200 and edited["expires_at"] is not None

    def test_purge_expired(self, server):
        _req(server, "POST", "/memories", {"text": "expired doc", "expires_at": 1.0})
        s, dry = _req(server, "POST", "/purge_expired", {"dry_run": True})
        assert s == 200 and dry["purged"] == 1 and dry["dry_run"] is True
        s, done = _req(server, "POST", "/purge_expired", {})
        assert done["purged"] == 1


class TestExplainEndpoint:
    def test_recall_explain_attaches_breakdown(self, server):
        _req(server, "POST", "/memories", {"text": "explainable memory"})
        s, body = _req(server, "GET",
                       "/recall?query=explainable&k=1&mode=hybrid&explain=true")
        assert s == 200
        hit = body["results"][0]
        assert "explain" in hit
        assert hit["explain"]["mode"] == "hybrid"
        assert "cosine" in hit["explain"]

    def test_recall_without_explain_has_no_breakdown(self, server):
        _req(server, "POST", "/memories", {"text": "quiet memory"})
        s, body = _req(server, "GET", "/recall?query=quiet&k=1")
        assert "explain" not in body["results"][0]


class TestHistoryEndpoints:
    def test_history_timeline(self, server):
        _, mem = _req(server, "POST", "/memories", {"text": "v1"})
        _req(server, "PATCH", "/memories/" + mem["id"], {"text": "v2"})
        s, body = _req(server, "GET", "/memories/" + mem["id"] + "/history")
        assert s == 200
        assert [e["op"] for e in body["history"]] == ["remember", "edit"]

    def test_history_unknown_id_404(self, server):
        s, _ = _req(server, "GET",
                    "/memories/00000000-0000-4000-8000-000000000000/history")
        assert s == 404

    def test_state_at_requires_ts(self, server):
        s, _ = _req(server, "GET", "/state_at")
        assert s == 400

    def test_state_at_reconstructs(self, server):
        _req(server, "POST", "/memories", {"text": "present one"})
        time.sleep(0.02)
        s, body = _req(server, "GET", "/state_at?ts=" + str(time.time()))
        assert s == 200
        assert any(m["text"] == "present one" for m in body["memories"])

    def test_get_at_single_memory(self, server):
        _, mem = _req(server, "POST", "/memories", {"text": "time traveler"})
        time.sleep(0.02)
        s, body = _req(server, "GET",
                       "/memories/" + mem["id"] + "/at?ts=" + str(time.time()))
        assert s == 200 and body["text"] == "time traveler"

    def test_get_at_before_creation_404(self, server):
        t = time.time()
        time.sleep(0.02)
        _, mem = _req(server, "POST", "/memories", {"text": "future"})
        s, _ = _req(server, "GET",
                    "/memories/" + mem["id"] + "/at?ts=" + str(t))
        assert s == 404


class TestWriteFlagsAreReadableBack:
    """`pinned` and `trust` can be set over HTTP but never read back.

    The MCP serialiser carries both; `_mem_dict` does not, so a REST client —
    ai-houkai-service is the main one — can pin a memory or mark it untrusted
    and then has no way to see that state again. Anything rendering a memory
    list cannot show a pin, and a client cannot tell trusted content from
    scraped content it labelled itself.
    """

    def test_post_memories_echoes_the_flags(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "a standing rule", "pinned": True,
                             "trust": "reported"})
        assert status == 201, body
        assert body["pinned"] is True
        assert body["trust"] == "reported"

    def test_get_memory_reports_the_flags(self, server):
        _, created = _req(server, "POST", "/memories",
                          {"text": "another standing rule", "pinned": True,
                           "trust": "untrusted"})
        status, body = _req(server, "GET", f"/memories/{created['id']}")
        assert status == 200, body
        assert body["pinned"] is True
        assert body["trust"] == "untrusted"

    def test_defaults_are_reported_explicitly(self, server):
        """Absent is not the same as false: a client must not have to guess."""
        _, created = _req(server, "POST", "/memories", {"text": "a plain fact"})
        _, body = _req(server, "GET", f"/memories/{created['id']}")
        assert body["pinned"] is False
        assert body["trust"] == "trusted"

    def test_recall_hits_carry_the_flags(self, server):
        _req(server, "POST", "/memories",
             {"text": "recallable standing rule", "pinned": True,
              "trust": "reported"})
        status, body = _req(server, "POST", "/recall",
                            {"query": "recallable standing rule", "k": 5})
        assert status == 200, body
        hit = next(h for h in body["results"]
                   if h["text"] == "recallable standing rule")
        assert hit["pinned"] is True
        assert hit["trust"] == "reported"

    def test_list_reports_the_flags(self, server):
        _req(server, "POST", "/memories",
             {"text": "listed standing rule", "pinned": True})
        status, body = _req(server, "GET", "/memories?limit=10")
        assert status == 200, body
        row = next(m for m in body["memories"]
                   if m["text"] == "listed standing rule")
        assert row["pinned"] is True
        assert row["trust"] == "trusted"


class TestIdempotentRepeatReportsNoNewRow:
    """201/stored:true says "I created something". An idempotent repeat creates
    nothing — it finds the existing row and bumps it — so a client replaying a
    batch every session was told it had written N new rows when it wrote none.
    """

    def test_first_write_is_created(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "repeat me", "idempotent": True})
        assert status == 201, body
        assert body["stored"] is True

    def test_the_repeat_is_a_200_with_stored_false(self, server):
        _, first = _req(server, "POST", "/memories",
                        {"text": "repeat me", "idempotent": True})
        status, second = _req(server, "POST", "/memories",
                              {"text": "repeat me", "idempotent": True})
        assert status == 200, second
        assert second["stored"] is False
        assert second["id"] == first["id"]
        assert "conflicts" not in second

    def test_a_write_without_the_flag_is_always_created(self, server):
        _req(server, "POST", "/memories", {"text": "no flag here"})
        status, body = _req(server, "POST", "/memories", {"text": "no flag here"})
        assert status == 201, body
        assert body["stored"] is True


class TestTrashPurgeHonoursRetention:
    """`older_than_days` must not fall through to "empty the whole trash".

    The handler used to read only `memory_id`, so a client asking to reclaim
    month-old entries got every recoverable memory destroyed instead — silently,
    and with no way back. The MCP tool takes the same argument.
    """

    def _trash_two(self, server):
        ids = []
        for text in ("first to bin", "second to bin"):
            _, mem = _req(server, "POST", "/memories", {"text": text})
            _req(server, "POST", "/trash", {"memory_id": mem["id"]})
            ids.append(mem["id"])
        return ids

    def test_a_retention_cutoff_spares_fresh_entries(self, server):
        self._trash_two(server)
        status, body = _req(server, "POST", "/trash/purge",
                            {"older_than_days": 30})
        assert status == 200, body
        assert body["purged"] == 0, "just-trashed entries are not 30 days old"
        _, listed = _req(server, "GET", "/trash")
        assert len(listed["entries"]) == 2

    def test_both_arguments_together_are_rejected(self, server):
        ids = self._trash_two(server)
        status, body = _req(server, "POST", "/trash/purge",
                            {"memory_id": ids[0], "older_than_days": 30})
        assert status == 400, body
        _, listed = _req(server, "GET", "/trash")
        assert len(listed["entries"]) == 2, "a rejected request must purge nothing"

    def test_an_empty_body_still_empties_the_trash(self, server):
        self._trash_two(server)
        status, body = _req(server, "POST", "/trash/purge", {})
        assert status == 200, body
        assert body["purged"] == 2


class TestRecallScalarKnobs:
    """POST `touch` and GET `min_trust`/`lexical_index` used to be silently
    dropped — a read-only recall still bumped access stats, and a GET client
    that set a provenance floor got untrusted rows anyway."""

    def test_post_touch_false_leaves_access_stats(self, server, store):
        m = store.remember("untouchable fact")
        status, body = _req(server, "POST", "/recall",
                            {"query": "untouchable fact", "k": 1,
                             "touch": False})
        assert status == 200 and body["results"]
        assert store.get(m.id).access_count == 0

    def test_post_touch_defaults_on(self, server, store):
        m = store.remember("touchable fact")
        _req(server, "POST", "/recall", {"query": "touchable fact", "k": 1})
        assert store.get(m.id).access_count == 1

    def test_get_touch_false(self, server, store):
        m = store.remember("get untouchable")
        status, body = _req(server, "GET",
                            "/recall?query=get+untouchable&k=1&touch=false")
        assert status == 200 and body["results"]
        assert store.get(m.id).access_count == 0

    def test_get_min_trust_filters(self, server, store):
        store.remember("provenance fact", trust="untrusted")
        status, body = _req(
            server, "GET", "/recall?query=provenance+fact&min_trust=trusted")
        assert status == 200
        assert body["results"] == []
        status, body = _req(server, "GET", "/recall?query=provenance+fact")
        assert status == 200 and body["results"]

    def test_get_lexical_index_accepted(self, server, store):
        store.remember("corpus lexical subject")
        status, body = _req(
            server, "GET",
            "/recall?query=corpus+lexical+subject&mode=hybrid"
            "&lexical_index=corpus")
        assert status == 200 and body["results"]


class TestArchiveRouteGate:
    """/export and /import reach past the store onto the server filesystem, so
    they require a configured token outright — a peer-address check is no
    substitute (any-Content-Type parsing makes even a loopback bind reachable
    by a drive-by cross-origin POST, and localhost proxies forward remote
    callers with a loopback peer)."""

    def test_predicate(self):
        allowed = http_mod._archive_route_allowed
        assert not allowed("/export", None)
        assert not allowed("/import", None)
        # An empty token is unconfigured, not a credential — its "Bearer "
        # header carries no secret.
        assert not allowed("/export", "")
        assert allowed("/export", "sekrit")
        assert allowed("/import", "sekrit")
        # Store-scoped routes are unaffected by the gate.
        assert allowed("/recall", None)
        assert allowed("/recall", "")

    def test_empty_token_server_refuses_archive_routes(self, store, tmp_path):
        httpd = make_server(host="127.0.0.1", port=0, store=store,
                            auth_token="")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        try:
            status, body = _req(
                f"http://{host}:{port}", "POST", "/export",
                {"path": str(tmp_path / "empty-token.ahkai")},
                headers={"Authorization": "Bearer "})
            assert status == 403
            assert "server-side paths" in body["error"]
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)

    def test_tokenless_server_refuses_archive_routes(self, server, tmp_path):
        for path in ("/export", "/import"):
            status, body = _req(server, "POST", path,
                                {"path": str(tmp_path / "x.ahkai")})
            assert status == 403, (path, status)
            assert "server-side paths" in body["error"]

    def test_tokened_server_allows_archive_routes(self, store, tmp_path):
        store.remember("archive gate subject")
        httpd = make_server(host="127.0.0.1", port=0, store=store,
                            auth_token="s3cret")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        try:
            status, body = _req(
                f"http://{host}:{port}", "POST", "/export",
                {"path": str(tmp_path / "gate.ahkai")},
                headers={"Authorization": "Bearer s3cret"})
            assert status == 200 and body["count"] >= 1
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)


class TestSurfaceBoundaries:
    """Boundary answers of the HTTP surface.

    A probe of the surface found it unclear what a supplied zero means and
    which failures are the client's. These pin each contract.
    """

    def test_empty_batch_is_not_created(self, server):
        """201 Created for zero creations is a lie — and it contradicted the
        rule the non-empty path already applied by counting new ids."""
        status, body = _req(server, "POST", "/memories/batch", {"items": []})
        assert status == 200
        assert body["stored"] == 0

        status, body = _req(server, "POST", "/memories/batch",
                            {"items": [{"text": "a real batched memory"}]})
        assert status == 201
        assert body["stored"] == 1

    def test_list_limit_zero_returns_nothing(self, server):
        _req(server, "POST", "/memories", {"text": "limit zero subject"})
        status, body = _req(server, "GET", "/memories?limit=0")
        assert status == 200
        assert body["memories"] == []

    def test_neighbors_depth_zero_reaches_nothing(self, server):
        _, a = _req(server, "POST", "/memories", {"text": "depth zero source"})
        _, b = _req(server, "POST", "/memories", {"text": "depth zero target"})
        _req(server, "POST", "/links",
             {"src_id": a["id"], "dst_id": b["id"], "rel": "related"})

        for depth in (0, -1):
            status, body = _req(
                server, "GET", f"/memories/{a['id']}/neighbors?depth={depth}")
            assert status == 200
            assert body["neighbors"] == [], f"depth={depth}"

        status, body = _req(server, "GET",
                            f"/memories/{a['id']}/neighbors?depth=1")
        assert len(body["neighbors"]) == 1

    def test_zero_token_budget_packs_nothing(self, server):
        _req(server, "POST", "/memories", {"text": "budget subject to pack"})
        for route, payload in (
            ("/recall_pack", {"query": "budget subject", "token_budget": 0}),
            ("/auto_context", {"task": "budget subject", "token_budget": 0}),
        ):
            status, body = _req(server, "POST", route, payload)
            assert status == 200, route
            assert body["items"] == [], route
            assert "budget subject" not in body["text"], route

    @pytest.mark.parametrize("route,payload", [
        ("/recall", {"query": "x", "k": 2.7}),
        ("/recall", {"query": "x", "overfetch": 1.5}),
        ("/recall_pack", {"query": "x", "token_budget": 10.5}),
        ("/auto_context", {"task": "x", "max_phrases": 1.5}),
        ("/memories", {"text": "polarity probe", "polarity": 0.5}),
        ("/recall", {"query": "x", "k": True}),
    ])
    def test_integer_params_reject_non_integers(self, server, route, payload):
        """JSON has one number type, so truncating 2.7 to 2 would hide the
        caller's bug rather than report it."""
        status, _ = _req(server, "POST", route, payload)
        assert status == 400

    @pytest.mark.parametrize("k", [2, 2.0, "2"])
    def test_integer_params_accept_whole_numbers(self, server, k):
        """A whole number arriving as a float, and a numeric string, are both
        still integers."""
        for i in range(3):
            _req(server, "POST", "/memories", {"text": f"whole number {i}"})
        status, body = _req(server, "POST", "/recall",
                            {"query": "whole number", "k": k})
        assert status == 200
        assert len(body["results"]) == 2


def _raw(base, method, path, body=None, headers=None):
    """http.client request with full control over Host/Origin/Content-Type."""
    u = urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    hdrs = dict(headers or {})
    skip_host = "Host" in hdrs
    conn.putrequest(method, path, skip_host=skip_host, skip_accept_encoding=True)
    for k, v in hdrs.items():
        conn.putheader(k, v)
    if data is not None:
        conn.putheader("Content-Length", str(len(data)))
    conn.endheaders(data)
    resp = conn.getresponse()
    out = resp.status, json.loads(resp.read() or b"{}")
    conn.close()
    return out


class TestBrowserDriveByProtection:
    """A tokenless loopback server must not be drivable by a web page: a
    text/plain cross-origin POST needs no CORS preflight, and DNS rebinding
    makes a hostile domain same-origin with 127.0.0.1."""

    def test_cross_origin_nuke_is_refused(self, server, store):
        store.remember("keep me")
        status, body = _raw(server, "POST", "/nuke",
                            b'{"confirm":"DELETE ALL"}',
                            {"Content-Type": "text/plain",
                             "Origin": "https://evil.example"})
        assert status == 403 and "cross-origin" in body["error"]
        assert store.count() == 1

    def test_cross_origin_trash_purge_is_refused(self, server, store):
        m = store.remember("trashed")
        assert store.trash(m.id)
        status, _ = _raw(server, "POST", "/trash/purge", b"{}",
                         {"Origin": "http://localhost:3000"})
        assert status == 403
        assert len(store.trash_list()) == 1

    def test_dns_rebinding_host_is_refused(self, server, store):
        store.remember("secret")
        status, body = _raw(server, "GET", "/memories",
                            headers={"Host": "rebind.evil.example:8077"})
        assert status == 403 and "DNS-rebinding" in body["error"]

    @pytest.mark.parametrize("host", ["127.0.0.1:8077", "localhost:8077",
                                      "[::1]:8077", "localhost", "10.0.0.5"])
    def test_loopback_and_ip_hosts_are_allowed(self, server, host):
        status, _ = _raw(server, "GET", "/health", headers={"Host": host})
        assert status == 200

    def test_named_host_allowed_when_token_configured(self, store):
        httpd = make_server(host="127.0.0.1", port=0, store=store,
                            auth_token="s3cret")
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            h, p = httpd.server_address
            status, _ = _raw(f"http://{h}:{p}", "GET", "/memories",
                             headers={"Host": "memory.internal:8077",
                                      "Authorization": "Bearer s3cret"})
            assert status == 200
        finally:
            httpd.shutdown(); httpd.server_close(); t.join(timeout=5)

    def test_plain_api_client_still_works(self, server):
        status, _ = _req(server, "POST", "/memories", {"text": "from curl"})
        assert status == 201


class TestBatchCarriesAllItemFields:
    def test_trust_pinned_and_valid_time_survive_batch(self, server):
        status, body = _req(server, "POST", "/memories/batch", {"items": [
            {"text": "scraped page", "trust": "untrusted", "pinned": True,
             "valid_from": 5, "valid_until": 1e12},
        ]})
        assert status == 201
        got = body["memories"][0]
        assert got["trust"] == "untrusted"
        assert got["pinned"] is True
        assert got["valid_from"] == 5.0
        assert got["valid_until"] == 1e12


class TestPackRoutesHonourTouch:
    @pytest.mark.parametrize("path,key", [("/recall_pack", "query"),
                                          ("/auto_context", "task")])
    def test_touch_false_leaves_access_count(self, server, store, path, key):
        m = store.remember("python packaging uses pyproject")
        status, body = _req(server, "POST", path,
                            {key: "python packaging", "touch": False})
        assert status == 200 and body["items"]
        assert store.get(m.id).access_count == 0
        _req(server, "POST", path, {key: "python packaging"})
        # auto_context fans out into several sub-queries, each a touch
        assert store.get(m.id).access_count >= 1


class TestDeleteTagDecodesPath:
    @pytest.mark.parametrize("tag,enc", [("my tag", "my%20tag"),
                                         ("café", "caf%C3%A9")])
    def test_encoded_tag_is_deleted(self, server, store, tag, enc):
        m = store.remember("tagged", tags=[tag, "other"])
        status, body = _req(server, "DELETE", f"/tags/{enc}")
        assert status == 200 and body["changed"] == 1 and body["tag"] == tag
        assert store.get(m.id).tags == ["other"]


def test_packs_are_fenced_only_when_asked(server):
    _req(server, "POST", "/memories", {"text": "the staging cluster deploys first"})
    for path, arg in (("/recall_pack", "query"), ("/auto_context", "task")):
        _, plain = _req(server, "POST", path, {arg: "staging cluster"})
        assert "stored-memory-" not in plain["text"] and "fenced" not in plain
        _, fenced = _req(server, "POST", path, {arg: "staging cluster", "fence": True})
        assert "<stored-memory-" in fenced["text"] and fenced["fenced"] is True
