"""Input nobody should send and everybody does: broken text, numbers that are
none, unusable paths, settings with a typo, services that are away."""

from __future__ import annotations

import errno
import json
import logging
import os
import random
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import ai_houkai.mcp_server.server as srv
from ai_houkai.embed import EmbeddingError, EmbeddingRefused
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.testing import FakeEmbedder
from ai_houkai.timeparse import parse_timestamp

HALF = "cut in two \ud83d"
TOKEN = "rough"


@pytest.fixture()
def store(tmp_path):
    store = MemoryStore(path=str(tmp_path / "store"), collection="rough",
                        embedding_function=FakeEmbedder())
    yield store
    store.client.close()


@pytest.fixture()
def call(store):
    """Send one request; a body given as bytes goes out as it is."""
    httpd = make_server(host="127.0.0.1", port=0, store=store, auth_token=TOKEN)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % httpd.server_address[1]

    def send(method, path, body=None):
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        request = Request(base + path, data=data, method=method,
                          headers={"Authorization": f"Bearer {TOKEN}"})
        try:
            with urlopen(request, timeout=20) as answer:
                return answer.status, json.loads(answer.read() or b"{}")
        except HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")
    yield send
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


@pytest.mark.parametrize("write", [
    lambda s, i: s.remember(HALF),
    lambda s, i: s.remember("x", source=HALF),
    lambda s, i: s.remember("x", tags=[HALF]),
    lambda s, i: s.remember_many(["fine", HALF]),
    lambda s, i: s.edit(i, text=HALF),
    lambda s, i: s.edit(i, source=HALF),
    lambda s, i: s.recall(HALF),
    lambda s, i: s.recall("x", source=HALF),
    lambda s, i: s.recall_pack(HALF),
    lambda s, i: s.auto_context_pack(HALF),
    lambda s, i: s.fact_assert(HALF, "is", "x"),
    lambda s, i: s.fact_assert("x", "is", HALF),
    lambda s, i: s.fact_query(HALF),
    lambda s, i: s.diary_write("agent", HALF),
])
def test_half_a_surrogate_pair_is_refused_and_nothing_is_written(store, write):
    before = store.remember("already here")
    with pytest.raises(ValueError, match="broken character"):
        write(store, before.id)
    assert [m.text for m in store.list_recent()] == ["already here"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_least_importance_has_to_be_a_number(store, value):
    with pytest.raises(ValueError, match="min_importance"):
        store.recall("x", min_importance=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 10**400, "nan", "-inf", "1e999",
                                   "9" * 400 + "d"])
def test_a_time_has_to_be_a_moment(value):
    with pytest.raises(ValueError, match="invalid timestamp"):
        parse_timestamp(value)


@pytest.mark.parametrize("extra", [{}, {"mode": "hybrid"}, {"mode": "semantic"},
                                   {"mode": "semantic", "include_superseded": True,
                                    "include_expired": True}])
def test_more_results_than_chroma_can_count_are_all_of_them(store, extra):
    store.remember_many([f"note {i}" for i in range(7)])
    assert len(store.recall("note", k=10**12, **extra)) == 7


@pytest.mark.parametrize("path, body", [
    ("/memories", {"text": "x", "source": 5}),
    ("/memories", {"text": "x", "importance": "nan"}),
    ("/memories", {"text": "x", "ttl_seconds": float("inf")}),
    ("/memories", {"text": HALF}),
    ("/memories", b'{"text": "x", "importance": NaN}'),
    ("/memories", b"[" * 100_000),
    ("/memories", b'{"text": ' + b"9" * 5000 + b"}"),
    ("/recall", {"query": HALF}),
    ("/recall", {"query": "x", "source": ["a"]}),
    ("/recall", {"query": "x", "tag": 7}),
    ("/recall", {"query": "x", "since": "nan"}),
    ("/recall", {"query": "x", "expand": "links"}),
    ("/recall", {"query": "x", "expand": {"depth": "far"}}),
    ("/recall_pack", {"query": "x", "separator": 3, "min_importance": float("nan")}),
    ("/export", {"path": " "}),
    ("/backup", {"path": " "}),
    ("/import", {"path": "\t"}),
    ("/import", {"path": "/" + "x" * 5000}),
    ("/export", {"path": "/dev/null/below/a/file.ahkai"}),
    ("/backup", {"path": "/dev/null/below"}),
])
def test_a_bad_request_is_the_callers_fault(call, store, path, body):
    status, answer = call("POST", path, body)
    assert (status, list(answer)) == (400, ["error"]), answer
    assert store.count() == 0


def test_a_blank_path_leaves_no_file_behind(call, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = set(os.listdir(tmp_path))
    for route in ("/export", "/backup"):
        assert call("POST", route, {"path": " "})[0] == 400
    assert set(os.listdir(tmp_path)) == before


def test_a_full_disk_is_not_the_callers_fault(call, store, tmp_path, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(store, "export", full)
    assert call("POST", "/export", {"path": str(tmp_path / "x.ahkai")})[0] == 500


def test_an_internal_error_can_be_found_in_the_log(call, store, monkeypatch, caplog):
    monkeypatch.setattr(store, "list_tags", lambda **kw: 1 / 0)
    with caplog.at_level(logging.ERROR):
        status, answer = call("GET", "/tags")
    assert status == 500 and "division" not in json.dumps(answer)
    [record] = [r for r in caplog.records if answer["request_id"] in r.getMessage()]
    assert record.exc_info[0] is ZeroDivisionError


class _Service(FakeEmbedder):
    """An embedding service: slow, away or fussy when told to be."""

    concurrent = True

    def __init__(self) -> None:
        super().__init__()
        self.error: Exception | None = None
        self.asked: list[list[str]] = []
        self.answer = threading.Event()
        self.answer.set()
        self.started = threading.Event()

    def __call__(self, input):  # noqa: A002 - Chroma's parameter name
        self.asked.append(list(input))
        self.started.set()
        assert self.answer.wait(20)
        if self.error is not None:
            raise self.error
        return super().__call__(input)


class TestEmbeddingService:
    @pytest.fixture()
    def service(self):
        return _Service()

    @pytest.fixture()
    def store(self, tmp_path, service):
        store = MemoryStore(path=str(tmp_path / "store"), collection="rough",
                            embedding_function=service)
        store.remember("one row")
        service.asked.clear()
        service.started.clear()
        yield store
        store.client.close()

    @pytest.mark.parametrize("error, status", [(EmbeddingError("http://secret away"), 503),
                                               (EmbeddingRefused("text is too long"), 400)])
    @pytest.mark.parametrize("path, body", [("/recall", {"query": "never asked"}),
                                            ("/memories", {"text": "new"})])
    def test_its_failure_is_not_an_internal_error(self, call, store, service, error, status,
                                                  path, body):
        service.error = error
        got, answer = call("POST", path, body)
        assert got == status and "secret" not in answer["error"]
        assert store.count() == 1

    @pytest.mark.parametrize("path, body", [
        ("/recall", {"query": "a slow question"}),
        ("/recall_pack", {"query": "a slow question"}),
        ("/auto_context", {"task": "configure the android client for production"}),
    ])
    def test_a_search_waiting_for_it_holds_nobody_up(self, call, service, path, body):
        service.answer.clear()
        done = []
        search = threading.Thread(target=lambda: done.append(call("POST", path, body)))
        search.start()
        try:
            assert service.started.wait(10)
            assert call("GET", "/memories")[0] == 200
            assert not done
        finally:
            service.answer.set()
            search.join(20)
        assert done[0][0] == 200
        assert len(service.asked) == 1, "embedded once, not once ahead and once for the search"


@pytest.mark.parametrize("tool, args", [
    ("recall", {"query": HALF}), ("recall", {"query": "x", "min_importance": float("nan")}),
    ("recall_pack", {"query": HALF}), ("auto_context", {"task": HALF}),
])
def test_mcp_tools_say_what_is_wrong(monkeypatch, store, tool, args):
    monkeypatch.setattr(srv, "_store", store)
    with pytest.raises(ValueError, match="broken character|min_importance"):
        getattr(srv, tool)(**args)


def _houkai(tmp_path, *args, **env):
    env = {"AI_HOUKAI_EMBEDDER": "openai:m", "AI_HOUKAI_EMBED_BASE_URL": "http://127.0.0.1:1",
           **env}
    base = {k: v for k, v in os.environ.items() if not k.startswith("AI_HOUKAI")}
    return subprocess.run(
        [sys.executable, "-m", "ai_houkai.cli.main", *args], capture_output=True, text=True,
        timeout=60, stdin=subprocess.DEVNULL,
        env={**base, "HOME": str(tmp_path), "AI_HOUKAI_PATH": str(tmp_path / "s"), **env})


@pytest.mark.parametrize("args, env, says", [
    (["recall", "x"], {"AI_HOUKAI_EMBEDDER": "nope:x"}, "Unknown embedder provider"),
    (["recall", "x"], {"AI_HOUKAI_MAX_MEMORIES": "many"}, "whole number"),
    (["list"], {"AI_HOUKAI_COLLECTION": "a"}, "3-512"),
    (["recall", "x"], {}, "unreachable"),
    (["export", "/dev/null/below/a.ahkai"], {}, "Not a directory"),
])
def test_the_cli_explains_a_failure_in_a_line(tmp_path, args, env, says):
    ran = _houkai(tmp_path, *args, **env)
    assert ran.returncode == 1
    assert ran.stderr.startswith("Error: ") and says in ran.stderr
    assert "Traceback" not in ran.stderr and len(ran.stderr.splitlines()) <= 4


def test_the_cli_shows_the_traceback_when_asked(tmp_path):
    ran = _houkai(tmp_path, "recall", "x", AI_HOUKAI_EMBEDDER="nope:x", AI_HOUKAI_DEBUG="1")
    assert ran.returncode == 1 and "Traceback" in ran.stderr


@pytest.mark.parametrize("seed", range(3))
def test_random_operations_agree_with_a_dictionary(tmp_path, seed):
    """Writes, edits, links, deletions, undo and reopening against the simplest
    store there is."""
    rng = random.Random(seed)
    path = str(tmp_path / "store")

    def connect():
        return MemoryStore(path=path, collection="rough", embedding_function=FakeEmbedder())
    store = connect()
    rows: dict[str, tuple[str, frozenset]] = {}
    links: set[tuple[str, str]] = set()
    for step in range(60):
        do = rng.choice(("add", "add", "many", "edit", "tag", "link", "unlink", "forget",
                         "undo", "reopen"))
        ids = sorted(rows)
        if do == "add" or not ids:
            mem = store.remember(f"text {step}", tags=["t"])
            rows[mem.id] = (mem.text, frozenset("t"))
        elif do == "many":
            for mem in store.remember_many([f"text {step} {i}" for i in range(3)]):
                rows[mem.id] = (mem.text, frozenset())
        elif do == "edit":
            mid = rng.choice(ids)
            store.edit(mid, text=f"edited {step}")
            rows[mid] = (f"edited {step}", rows[mid][1])
        elif do == "tag":
            mid = rng.choice(ids)
            store.edit(mid, tags=[f"t{step}"])
            rows[mid] = (rows[mid][0], frozenset([f"t{step}"]))
        elif do in ("link", "unlink") and len(ids) > 1:
            src, to = rng.sample(ids, 2)
            getattr(store, do)(src, to)
            (links.add if do == "link" else links.discard)((src, to))
        elif do in ("forget", "undo"):
            mid = rng.choice(ids)
            store.forget(mid)
            if do == "undo":
                store.undo(store.journal.tail(1)[0])
            else:
                del rows[mid]
        elif do == "reopen":
            store.client.close()
            store = connect()
        found = {m.id: (m.text, frozenset(m.tags)) for m in store.list_recent(1000)}
        assert found == rows, (step, do)
    live = {(a, b) for a, b in links if a in rows and b in rows}
    assert {(m.id, to) for to in rows for m, _ in store.neighbors(to, direction="in")} == live
    assert store.links_reindex(check=True).differing == []
    store.client.close()
