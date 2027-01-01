"""The HTTP client: one method per route, on the standard library alone."""

from __future__ import annotations

import http.client
import inspect
import json
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ai_houkai.client import (ROUTES, SCOPE_HEADERS, HoukaiClient, HoukaiConnectionError,
                              HoukaiError)
from ai_houkai.http_server import make_server
from ai_houkai.http_server.server import _ROUTES
from ai_houkai.http_server.server import SCOPE_HEADERS as SERVER_SCOPE_HEADERS
from ai_houkai.testing import make_store

PARITY = json.loads(Path(__file__).parents[1].joinpath("parity.json").read_text())
TOKEN = "s3cret-token"


def serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture()
def live(tmp_path):
    store = make_store(tmp_path / "db" / "chroma")
    server = make_server(port=0, store=store, auth_token=TOKEN)
    yield HoukaiClient(serve(server), token=TOKEN), store
    server.shutdown()
    server.server_close()
    store.client.close()


class Echo(BaseHTTPRequestHandler):
    """Answers every request with what it was sent."""

    seen: list[dict] = []
    reply: tuple[int, dict, bytes] | None = None

    def _answer(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        record = {"method": self.command, "path": self.path, "headers": dict(self.headers),
                  "body": json.loads(body) if body else None}
        type(self).seen.append(record)
        status, headers, payload = type(self).reply or (
            200, {"Content-Type": "application/json"}, json.dumps(record).encode())
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_PATCH = do_DELETE = _answer

    def log_message(self, *args):
        pass


@pytest.fixture()
def echo():
    Echo.seen, Echo.reply = [], None
    server = HTTPServer(("127.0.0.1", 0), Echo)
    yield serve(server)
    server.shutdown()
    server.server_close()


class TestWhatTheServerSendsBack:
    def test_an_answer_that_is_not_http_is_a_connection_error(self):
        """http.client raises its own exceptions for those, which are neither
        an OSError nor a URLError."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def answer():
            conn, _ = listener.accept()
            conn.recv(65536)
            conn.sendall(b"this is not http\r\n\r\n")
            conn.close()
        threading.Thread(target=answer, daemon=True).start()
        client = HoukaiClient(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=5)
        try:
            with pytest.raises(HoukaiConnectionError):
                client.stats()
        finally:
            listener.close()

    @pytest.mark.parametrize("owner", ["Zo\u00eb", "\u30e6\u30fc\u30b6\u30fc", "plain"])
    def test_a_scope_name_in_any_script(self, tmp_path, owner):
        store = make_store(tmp_path / "names")
        server = make_server(port=0, store=store)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            mine = HoukaiClient(base, owner_id=owner)
            stored = mine.remember("a note of mine")["id"]
            assert store.get(stored).owner_id == owner, "the name the CLI and MCP would use"
            with store.scoped(owner_id=owner):
                theirs = store.remember("written in the process").id
            assert {m["id"] for m in mine.list_recent()["memories"]} == {stored, theirs}
            assert HoukaiClient(base, owner_id="someone else").list_recent()["memories"] == []
            # As any other client sends it: the bytes of the name in UTF-8.
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
            conn.putrequest("GET", "/memories")
            conn.putheader("X-Houkai-Owner", owner.encode("utf-8"))
            conn.endheaders()
            assert len(json.loads(conn.getresponse().read())["memories"]) == 2
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            store.client.close()


class TestCoverage:
    """Every route in the parity manifest has a method."""

    def test_the_route_table_is_the_manifest(self):
        assert sorted(ROUTES.values()) == sorted(PARITY["http_routes"])
        assert len(set(ROUTES.values())) == len(ROUTES) == len(PARITY["http_routes"])

    def test_every_entry_is_a_method_and_every_method_an_entry(self):
        public = {name for name, member in inspect.getmembers(HoukaiClient, inspect.isfunction)
                  if not name.startswith("_")} - {"request"}
        assert public == set(ROUTES)

    def test_the_methods_are_named_as_the_tools_are(self):
        tools = set(PARITY["mcp_tools"])
        own = {"health", "recall_get", "import_"}       # GET twin, probe, a Python keyword
        assert set(ROUTES) - own <= tools | {"list_sources", "spool_status"}
        assert "import" in tools

    def test_the_scope_headers_are_the_servers(self):
        assert SCOPE_HEADERS == SERVER_SCOPE_HEADERS

    def test_every_route_answers(self, live, tmp_path, monkeypatch):
        client, store = live
        monkeypatch.setenv("AI_HOUKAI_SYNC_DIR", str(tmp_path))
        store._init_anchors(tmp_path)
        used: list[tuple[str, str]] = []
        send = client.request

        def record(method, path, **kwargs):
            used.append((method, path))
            return send(method, path, **kwargs)
        client.request = record

        a = client.remember("The staging cluster runs in Frankfurt", tags=["infra"])["id"]
        b = client.remember("Backups go to the Dublin bucket", pinned=True)["id"]
        many = client.remember_many([{"text": f"Ticket {i}: fix search"} for i in range(3)])
        c, d, e = [m["id"] for m in many["memories"]]
        assert client.health()["status"] == "ok" and client.ready()["ready"] is True
        assert client.stats()["count"] == 5 and "recall" in json.dumps(client.metrics())
        assert client.metrics("prometheus").startswith("#")
        assert client.get(a)["text"].startswith("The staging") and client.get("nobody") is None
        assert len(client.list_recent(limit=2)["memories"]) == 2
        assert client.edit(a, importance=0.9)["importance"] == 0.9
        assert client.recall("staging cluster", k=2)["results"]
        assert client.recall_get("staging cluster", k=1, explain=True)["results"]
        assert "text" in client.recall_pack("backups", token_budget=200)
        assert "text" in client.auto_context("Move the staging cluster")
        client.feedback([a], "helpful")
        gap = client.gap_open("who owns the billing service")["id"]
        assert client.gap_list()["open"] == 1
        assert client.gap_resolve(gap, a)["answered_by"] == a
        client.link(a, b)
        assert client.neighbors(b, direction="in")["neighbors"]
        client.subgraph([a])
        client.find_path(b, a)
        client.unlink(a, b)
        client.supersede(c, d)
        client.restore(c)
        client.merge(d, e)
        client.find_conflicts()
        assert client.list_tags()["tags"]
        client.rename_tag("infra", "ops")
        client.merge_tags(["ops"], "infra")
        client.delete_tag("infra")
        client.trash(c)
        assert client.trash_list()["entries"]
        client.trash_restore(c)
        client.trash_purge(older_than_days=1)
        client.ingest("# A\n\nA paragraph long enough to be kept as a chunk.", "text:doc")
        assert client.list_sources()["sources"]
        client.forget_source("text:doc", dry_run=False)
        client.checkpoint([{"text": "Chose Terraform"}], diary={"agent": "x", "entry": "day"})
        client.diary_write("x", "more")
        assert len(client.diary_read("x")["entries"]) == 2
        assert b in [item["id"] for item in client.wakeup()["items"]]
        client.spool_status()
        plan = client.suggest_links()
        client.apply_links(plan.get("plan", plan))
        client.fact_assert("staging", "located_in", "Paris")
        assert client.fact_query("staging")["active"]
        client.fact_timeline("staging")
        client.fact_retract("staging", "located_in")
        client.history(a)
        client.versions(a)
        client.state_at(time.time())
        client.get_at(a, time.time())
        client.journal_tail(n=3)
        page = client.changes(0, limit=5)
        assert page["changes"] and client.changes(page["head"], wait=0.05)["changes"] == []
        client.undo(memory_id=client.remember("to be undone")["id"])
        archive = str(tmp_path / "x.ahkai")
        assert client.export(archive)["count"] and client.import_(archive)
        client.backup(str(tmp_path) + "/")
        client.purge_expired(dry_run=True)
        client.pii_scan(limit=5)
        (tmp_path / "a.py").write_text("x = 1\n")
        assert client.edit(b, anchors=["a.py#x = 1"])["anchors"][0]["at"] == "a.py#x = 1"
        assert client.verify_code()["ok"] == client.reanchor([b])["ok"] == 1
        assert client.get(b)["code"] == "ok"
        assert client.sync()["published"] is True
        client.compact_journal(keep_days=30)
        assert client.erase_scope(owner_id="nobody")["applied"] is False
        client.forget(a)
        client.nuke("DELETE ALL")
        assert store.count() == 0

        patterns = {(method, pattern) for method, pattern, *_ in _ROUTES}
        hit = {f"{method} {pattern.pattern}" for method, path in used
               for m, pattern in patterns if m == method and pattern.match(path.split("?")[0])}
        assert len(hit) == len(_ROUTES) == len(ROUTES), "every route of the server was called"


class TestRequests:
    def test_what_is_sent(self, echo):
        client = HoukaiClient(echo + "/", token="tok", owner_id="alice", agent_id="a1",
                              session_id="s1")
        sent = client.edit("id with/slash ?", expires_at=None, tags=["a"])
        assert sent["method"] == "PATCH" and sent["path"] == "/memories/id%20with%2Fslash%20%3F"
        assert sent["body"] == {"expires_at": None, "tags": ["a"]}, "a null is sent as given"
        headers = sent["headers"]
        assert headers["Authorization"] == "Bearer tok"
        assert (headers["X-Houkai-Owner"], headers["X-Houkai-Agent"],
                headers["X-Houkai-Session"]) == ("alice", "a1", "s1")
        assert headers["Content-Type"] == "application/json"

    def test_a_query_string(self, echo):
        sent = HoukaiClient(echo).recall_get("a b&c", k=3, explain=True, touch=False,
                                             exclude_tags=["x", "y"], type=None)
        assert sent["path"] == "/recall?query=a+b%26c&k=3&explain=true&touch=false&exclude_tags=x%2Cy"
        assert sent["body"] is None and "Content-Type" not in sent["headers"]
        assert "Authorization" not in sent["headers"]

    def test_optional_arguments_left_out_are_not_sent(self, echo):
        client = HoukaiClient(echo)
        assert client.link("a", "b")["body"] == {"src_id": "a", "dst_id": "b"}
        assert client.backup()["body"] == {}
        assert client.erase_scope(owner_id="alice")["body"] == {"owner_id": "alice",
                                                                "apply": False}
        assert client.list_recent()["path"] == "/memories"

    def test_any_other_keyword_is_passed_on(self, echo):
        sent = HoukaiClient(echo).remember("x", an_option_from_next_year=7)
        assert sent["body"] == {"text": "x", "an_option_from_next_year": 7}

    def test_a_route_it_does_not_know(self, echo):
        sent = HoukaiClient(echo).request("POST", "/next/year", body={"a": 1}, query={"b": 2})
        assert (sent["method"], sent["path"], sent["body"]) == ("POST", "/next/year?b=2", {"a": 1})

    def test_waiting_for_changes_outlasts_the_wait(self, echo, monkeypatch):
        client = HoukaiClient(echo, timeout=5)
        seen = {}
        send = client._opener.open
        monkeypatch.setattr(client._opener, "open",
                            lambda req, timeout: seen.update(t=timeout) or send(req, timeout=timeout))
        client.changes(7, wait=60)
        assert seen["t"] == 70 and Echo.seen[-1]["path"] == "/changes?since=7&wait=60"
        client.changes(7)
        assert seen["t"] == 5

    @pytest.mark.parametrize("bad", ["", "ftp://x", "localhost:8765", "http://", "http://h?q=1",
                                     "http://h#f"])
    def test_an_address_it_cannot_use(self, bad):
        with pytest.raises(ValueError, match="base_url"):
            HoukaiClient(bad)

    def test_other_arguments_it_refuses(self):
        for kwargs in ({"timeout": 0}, {"timeout": True}, {"timeout": "5"}, {"token": "a\nb"},
                       {"owner_id": " "}, {"agent_id": "a\r\nX-Evil: 1"}, {"session_id": 7}):
            with pytest.raises(ValueError):
                HoukaiClient("http://127.0.0.1:1", **kwargs)
        with pytest.raises(ValueError, match="non-empty"):
            HoukaiClient("http://127.0.0.1:1").get("")

    def test_it_says_where_it_points(self):
        assert repr(HoukaiClient("http://h:1/base/", token="secret")) == \
            "HoukaiClient('http://h:1/base')"


class TestErrors:
    def test_a_refused_value(self, live):
        client, _ = live
        with pytest.raises(HoukaiError) as raised:
            client.recall("x", mode="telepathy")
        error = raised.value
        assert error.status == 400 and "mode" in error.message and "400" in str(error)
        assert error.body == {"error": error.message} and error.code is None

    def test_a_missing_or_wrong_token(self, live):
        client, _ = live
        for token in (None, "wrong"):
            with pytest.raises(HoukaiError) as raised:
                HoukaiClient(client.base_url, token=token).stats()
            assert raised.value.status == 401
        assert HoukaiClient(client.base_url).health()["status"] == "ok"

    def test_a_read_only_server_says_so_by_code(self, tmp_path):
        store = make_store(tmp_path / "db" / "chroma")
        server = make_server(port=0, store=store, read_only=True)
        try:
            client = HoukaiClient(serve(server))
            with pytest.raises(HoukaiError) as raised:
                client.remember("x")
            assert raised.value.status == 403 and raised.value.code == "read_only"
            assert client.stats()["count"] == 0
        finally:
            server.shutdown()
            server.server_close()
            store.client.close()

    def test_a_scope_is_kept_apart(self, live):
        client, _ = live
        alice = HoukaiClient(client.base_url, token=TOKEN, owner_id="alice")
        bob = HoukaiClient(client.base_url, token=TOKEN, owner_id="bob")
        mine = alice.remember("alice's own note")["id"]
        assert alice.get(mine) and bob.get(mine) is None
        assert bob.list_recent()["memories"] == []

    def test_nobody_there(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with pytest.raises(HoukaiConnectionError) as raised:
            HoukaiClient(f"http://127.0.0.1:{port}", timeout=2).health()
        assert isinstance(raised.value, ConnectionError) and raised.value.status == 0
        assert f"GET http://127.0.0.1:{port}/health" in str(raised.value)

    def test_no_answer_in_time(self):
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen(1)
            client = HoukaiClient(f"http://127.0.0.1:{silent.getsockname()[1]}", timeout=0.3)
            with pytest.raises(HoukaiConnectionError):
                client.health()

    def test_a_redirect_is_not_followed(self, echo):
        Echo.reply = (302, {"Location": "http://127.0.0.1:9/elsewhere"}, b"")
        with pytest.raises(HoukaiError) as raised:
            HoukaiClient(echo, token="tok").stats()
        assert raised.value.status == 302 and len(Echo.seen) == 1

    def test_an_answer_that_is_not_json(self, echo):
        Echo.reply = (200, {"Content-Type": "application/json"}, b"<html>")
        with pytest.raises(HoukaiError, match="not JSON"):
            HoukaiClient(echo).stats()
        Echo.reply = (502, {"Content-Type": "text/html"}, b"<html>bad gateway</html>")
        with pytest.raises(HoukaiError) as raised:
            HoukaiClient(echo).stats()
        assert raised.value.status == 502 and "bad gateway" in raised.value.body

    def test_not_ready_is_an_answer(self, echo):
        Echo.reply = (503, {"Content-Type": "application/json"}, b'{"ready": false}')
        assert HoukaiClient(echo).ready() == {"ready": False}
        with pytest.raises(HoukaiError):
            HoukaiClient(echo).stats()


class TestStandingAlone:
    def test_it_needs_nothing_but_the_standard_library(self):
        code = ("import sys, ai_houkai.client as c\n"
                "heavy = [m for m in ('chromadb', 'mcp', 'numpy', 'pydantic', 'typer') "
                "if m in sys.modules]\n"
                "own = sorted(m for m in sys.modules if m.startswith('ai_houkai'))\n"
                "print(heavy, own)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True).stdout.strip()
        assert out == "[] ['ai_houkai', 'ai_houkai.client']"

    def test_its_route_table_names_real_paths(self):
        for name, route in ROUTES.items():
            method, path = route.split(" ")
            assert method in ("GET", "POST", "PATCH", "DELETE") and path.startswith("/")
            assert re.fullmatch(r"[a-z_]+", name)
