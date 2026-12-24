"""Read-only mode on both servers and on the store itself."""

from __future__ import annotations

import asyncio
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import ai_houkai.mcp_server.server as srv
from ai_houkai.capabilities import registry
from ai_houkai.http_server import make_server
from ai_houkai.memory_system.store import ReadOnlyError
from ai_houkai.testing import make_store

READ = {name for name, cap in registry().items() if cap.klass == "read"}


@pytest.fixture()
def seeded(tmp_path):
    store = make_store(tmp_path / "chroma")
    for i in range(6):
        store.remember(f"fact number {i}")
    store.client.close()
    return tmp_path


@pytest.fixture()
def read_only(seeded, monkeypatch):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(seeded / "chroma"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "test")
    monkeypatch.setenv("AI_HOUKAI_READ_ONLY", "1")
    monkeypatch.setattr(srv, "_store", None)
    yield seeded
    if srv._store is not None:
        srv._store.client.close()
        srv._store = None


def _await(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def _files(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in root.rglob("*") if p.is_file()}


class TestMcp:
    def test_only_read_tools_are_listed(self, read_only):
        assert {t.name for t in _await(srv.mcp.list_tools())} == READ

    @pytest.mark.parametrize("name", sorted(set(registry()) - READ))
    def test_a_direct_call_is_refused(self, read_only, name):
        got = _await(srv.mcp.call_tool(name, {}))
        assert got.is_error is True
        assert got.structured_content["code"] == "read_only"
        assert "--read-only" in got.structured_content["hint"]
        assert json.loads(got.content[0].text) == got.structured_content

    def test_recalls_write_nothing(self, read_only):
        srv.recall(query="fact number 1")  # opens the store
        before = _files(read_only)
        for i in range(100):
            assert srv.recall(query=f"fact number {i % 6}", mode="hybrid")
        srv.recall_pack(query="fact")
        srv.auto_context(task="fact number two")
        assert _files(read_only) == before

    def test_the_default_offers_everything(self, monkeypatch):
        monkeypatch.delenv("AI_HOUKAI_READ_ONLY", raising=False)
        monkeypatch.delenv("AI_HOUKAI_MCP_PROFILE", raising=False)
        assert {t.name for t in _await(srv.mcp.list_tools())} == set(registry())

    def test_the_flag_sets_the_mode(self, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_READ_ONLY", "")
        monkeypatch.setenv("AI_HOUKAI_MCP_PROFILE", "")
        started = []
        monkeypatch.setattr(srv.mcp, "run", lambda: started.append(
            {t.name for t in _await(srv.mcp.list_tools())}))
        srv.run(["--read-only"])
        assert started == [READ]


class TestHttp:
    @pytest.fixture()
    def base(self, seeded):
        store = make_store(seeded / "chroma")
        httpd = make_server(port=0, store=store, read_only=True, auth_token="t")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        yield "http://%s:%d" % httpd.server_address
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        store.client.close()

    def _call(self, base, route, body=None):
        method, path = route.split(" ", 1)
        path = path.replace("{id}", "x").replace("{tag}", "x")
        data = None if method in ("GET", "DELETE") else json.dumps(body or {}).encode()
        req = Request(base + path, method=method, data=data,
                      headers={"Authorization": "Bearer t"})
        try:
            with urlopen(req) as resp:
                return resp.status, json.loads(resp.read())
        except HTTPError as e:
            return e.code, json.loads(e.read())

    def test_every_changing_route_answers_403(self, base):
        for cap in registry().values():
            for route in cap.routes:
                status, body = self._call(base, route)
                if cap.klass == "read":
                    assert body.get("code") != "read_only", route
                else:
                    assert (status, body["code"]) == (403, "read_only"), route

    def test_reads_still_work(self, base):
        assert self._call(base, "GET /health")[1]["count"] == 6
        status, body = self._call(base, "POST /recall", {"query": "fact number 1"})
        assert status == 200 and body["results"][0]["text"] == "fact number 1"
        assert self._call(base, "GET /memories")[1]["memories"][0]["access_count"] == 0


def test_the_store_refuses_every_change(seeded):
    store = make_store(seeded / "chroma", read_only=True)
    mem = store.list_recent(1)[0]
    for change in (lambda: store.remember("new"), lambda: store.forget(mem.id),
                   lambda: store.edit(mem.id, importance=0.1), store.nuke,
                   lambda: store.edit(mem.id, text="other"), store.rebuild_vectors):
        with pytest.raises(ReadOnlyError):
            change()
    assert store.count() == 6
    assert store.recall(mem.text)[0][0].access_count == 0
    store.client.close()
