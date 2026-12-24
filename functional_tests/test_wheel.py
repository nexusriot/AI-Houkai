"""The built wheel, installed on its own, serving real clients.

CI builds the wheel, installs it with nothing but its declared dependencies
into a fresh environment, and runs this file there with
``AI_HOUKAI_EXPECT_WHEEL=1``: the servers are started as the console scripts
the wheel installs, and everything is done through the two clients a user
would have, :class:`HoukaiClient` for HTTP and the MCP SDK's for MCP.

No model is downloaded: the servers are pointed at a small embedding service
started here, which speaks the OpenAI embeddings API and turns the words of a
text into a vector, so that a search still finds what shares its words.

    python -m build --wheel
    python -m venv /tmp/fresh && /tmp/fresh/bin/pip install dist/*.whl pytest
    cd /tmp && AI_HOUKAI_EXPECT_WHEEL=1 /tmp/fresh/bin/pytest <repo>/functional_tests/test_wheel.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path

import anyio
import pytest
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

import ai_houkai
from ai_houkai.client import ROUTES, HoukaiClient, HoukaiError

REPO = Path(__file__).resolve().parents[1]
EXPECT_WHEEL = os.environ.get("AI_HOUKAI_EXPECT_WHEEL") == "1"
TOKEN = "functional-token"
DIM = 96

pytestmark = pytest.mark.skipif(
    shutil.which("ai-houkai-serve") is None or shutil.which("ai-houkai-mcp") is None,
    reason="needs the installed 'ai-houkai-serve' and 'ai-houkai-mcp' console scripts")


def _vector(text: str) -> list[float]:
    """Words hashed into buckets: texts that share words lie close."""
    vec = [0.0] * DIM
    for word in re.findall(r"\w+", text.lower()):
        vec[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class _Embeddings(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        payload = json.dumps({"data": [{"index": i, "embedding": _vector(t)}
                                       for i, t in enumerate(texts)]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def embedder():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Embeddings)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def env(tmp_path, embedder):
    """The environment both servers are started in: a store of their own, the
    embedding service above, and nothing of the user's configuration."""
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith("AI_HOUKAI_") and k not in ("OPENAI_API_KEY", "PYTHONPATH")}
    return {**keep,
            "HOME": str(tmp_path / "home"), "XDG_CONFIG_HOME": str(tmp_path / "home" / ".config"),
            "AI_HOUKAI_PATH": str(tmp_path / "store" / "chroma"),
            "AI_HOUKAI_COLLECTION": "wheel",
            "AI_HOUKAI_EMBEDDER": "openai:words", "AI_HOUKAI_EMBED_BASE_URL": embedder,
            "AI_HOUKAI_EMBED_API_KEY": "none", "AI_HOUKAI_NOTIFY_INTERVAL": "0.1"}


@pytest.fixture()
def served(env, tmp_path):
    """``ai-houkai-serve`` as its own process, and a client for it."""
    port = _free_port()
    (tmp_path / "home").mkdir()
    log = open(tmp_path / "serve.log", "wb")
    proc = subprocess.Popen(
        ["ai-houkai-serve"], cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT,
        env={**env, "AI_HOUKAI_HTTP_PORT": str(port), "AI_HOUKAI_HTTP_TOKEN": TOKEN})
    client = HoukaiClient(f"http://127.0.0.1:{port}", token=TOKEN, timeout=60)
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                client.health()
                break
            except HoukaiError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    log.flush()
                    raise AssertionError("ai-houkai-serve did not come up:\n"
                                         + (tmp_path / "serve.log").read_text()[-3000:])
                time.sleep(0.2)
        yield client
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.mark.skipif(not EXPECT_WHEEL, reason="set AI_HOUKAI_EXPECT_WHEEL=1 where the wheel "
                                             "is what is installed")
class TestTheInstall:
    def test_the_package_is_the_installed_one(self):
        where = Path(ai_houkai.__file__).resolve()
        assert REPO not in where.parents, f"imported from the source tree: {where}"
        assert "site-packages" in where.parts

    def test_only_the_declared_dependencies_are_needed(self):
        present = {d.metadata["Name"].lower().replace("_", "-") for d in metadata.distributions()}
        for extra in ("sentence-transformers", "torch", "textual", "langchain-core",
                      "llama-index-core"):
            assert extra not in present, f"{extra} is an optional extra, and is installed"
        assert int(metadata.version("mcp").split(".")[0]) == 2

    def test_the_data_files_came_along(self):
        data = Path(ai_houkai.__file__).parent / "data"
        for name in ("tool_capabilities.json", "mcp_prompts.json", "mcp_surface.json",
                     "pii_patterns.json"):
            assert (data / name).is_file(), name

    def test_the_client_starts_without_the_store(self):
        code = ("import sys, ai_houkai.client\n"
                "print([m for m in ('chromadb', 'mcp', 'pydantic') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, cwd="/").stdout.strip()
        assert out == "[]"


class TestHttp:
    def test_a_working_day_through_the_client(self, served, tmp_path):
        client = served
        assert client.health()["status"] == "ok" and client.ready()["ready"] is True

        staging = client.remember("The staging cluster runs in Frankfurt", tags=["infra"],
                                  importance=0.8)["id"]
        backups = client.remember("Nightly backups go to the Dublin bucket", pinned=True)["id"]
        many = client.remember_many([{"text": f"Ticket {i}: the search page is slow"}
                                     for i in range(3)])
        assert many["stored"] == 3 and client.stats()["count"] == 5

        hits = client.recall("where does the staging cluster run", k=3)["results"]
        assert hits[0]["id"] == staging, "the words of the question find the memory"
        assert client.recall_get("nightly backups bucket", k=1)["results"][0]["id"] == backups
        assert "Frankfurt" in client.recall_pack("staging cluster", token_budget=300)["text"]

        assert client.edit(staging, text="The staging cluster runs in Paris")["text"].endswith(
            "Paris")
        assert [v["text"] for v in client.versions(staging)["versions"]][-1].endswith("Frankfurt")
        client.link(staging, backups, rel="related")
        assert [n["id"] for n in client.neighbors(backups, direction="in")["neighbors"]] == [
            staging]

        client.fact_assert("staging", "located_in", "Frankfurt")
        client.fact_assert("staging", "located_in", "Paris")
        assert [f["fact_object"] for f in client.fact_query("staging")["active"]] == ["Paris"]
        client.diary_write("scribe", "Moved staging to Paris")
        assert len(client.diary_read("scribe")["entries"]) == 1
        assert backups in [item["id"] for item in client.wakeup()["items"]]

        page = client.changes(0)
        assert page["changes"] and page["next"] == page["head"]
        forgotten = client.remember("A note that is taken back")["id"]
        client.undo(memory_id=forgotten)
        assert client.get(forgotten) is None
        kinds = {c["kind"] for c in client.changes(page["next"])["changes"]}
        assert kinds == {"upsert", "delete"}

        archive = str(tmp_path / "out.ahkai")
        exported = client.export(archive)
        current = len(client.list_recent(limit=100)["memories"])   # the replaced fact is not
        assert exported["count"] == current and Path(archive).stat().st_size
        with pytest.raises(HoukaiError) as refused:
            client.recall("x", mode="telepathy")
        assert refused.value.status == 400
        assert client.nuke("DELETE ALL") and client.stats()["count"] == 0
        assert client.import_(archive)["imported"] == exported["count"]
        assert client.get(staging)["text"].endswith("Paris")

    def test_the_server_names_every_route_the_client_has(self, served):
        """A route the installed server does not know answers 404; one it knows
        answers anything else, an error about the empty request included."""
        unknown = []
        for name, route in ROUTES.items():
            method, path = route.split(" ")
            path = path.replace("{id}", "nobody").replace("{tag}", "nothing")
            try:
                served.request(method, path, body={} if method in ("POST", "PATCH") else None)
            except HoukaiError as exc:
                if exc.status == 404 and exc.message == "not found":
                    unknown.append(route)
        assert unknown == []

    def test_a_token_is_required(self, served):
        with pytest.raises(HoukaiError) as refused:
            HoukaiClient(served.base_url).stats()
        assert refused.value.status == 401

    def test_scopes_keep_owners_apart(self, served):
        alice = HoukaiClient(served.base_url, token=TOKEN, owner_id="alice")
        bob = HoukaiClient(served.base_url, token=TOKEN, owner_id="bob")
        note = alice.remember("Alice keeps the harbour ledger")["id"]
        assert alice.recall("harbour ledger", k=1)["results"][0]["id"] == note
        assert bob.recall("harbour ledger", k=1)["results"] == [] and bob.get(note) is None


class TestMcp:
    """``ai-houkai-mcp`` over stdio, as a client application starts it."""

    def run(self, env, steps, **client_options):
        async def go():
            server = StdioServerParameters(command="ai-houkai-mcp", args=[], env=env)
            async with Client(server, **client_options) as client:
                return await steps(client)
        return asyncio.run(go())

    def test_the_surface_and_a_round_trip(self, env):
        async def steps(client):
            tools = [t.name for t in (await client.list_tools()).tools]
            resources = [str(r.uri) for r in (await client.list_resources()).resources]
            prompts = [p.name for p in (await client.list_prompts()).prompts]
            stored = await client.call_tool("remember", {
                "text": "The staging cluster runs in Frankfurt", "pinned": True})
            mid = stored.structured_content["id"]
            found = await client.call_tool("recall", {"query": "staging cluster", "k": 1})
            [pinned] = (await client.read_resource("houkai://pinned")).contents
            [one] = (await client.read_resource(f"houkai://memory/{mid}")).contents
            [message] = (await client.get_prompt("recall-first", {"task": "move staging"})).messages
            refused = await client.call_tool("recall", {"query": "x", "mode": "telepathy"})
            return (tools, resources, prompts, mid, found, pinned.text, json.loads(one.text),
                    message.content.text, refused, client.protocol_version)
        (tools, resources, prompts, mid, found, pinned, one, prompt, refused,
         version) = self.run(env, steps)
        manifest = json.loads((Path(ai_houkai.__file__).parent / "data"
                               / "tool_capabilities.json").read_text())
        assert sorted(tools) == sorted(manifest) and len(tools) > 50
        assert len(resources) == 4 and len(prompts) == 6
        assert found.structured_content["result"][0]["id"] == mid
        assert "Frankfurt" in pinned and one["id"] == mid and "move staging" in prompt
        assert refused.is_error and "mode must be one of" in refused.content[0].text
        assert version >= "2026"

    def test_a_subscriber_hears_of_a_change(self, env):
        async def steps(client):
            await client.call_tool("stats", {})
            async with client.listen(resource_subscriptions=["houkai://recent"]) as sub:
                await anyio.sleep(0.5)
                await client.call_tool("remember", {"text": "Something new happened"})
                with anyio.fail_after(20):
                    async for event in sub:
                        return event.uri
        assert self.run(env, steps) == "houkai://recent"

    def test_a_client_of_the_older_protocol(self, env):
        async def steps(client):
            stored = await client.call_tool("remember", {"text": "Spoken in the 2025 protocol"})
            return client.protocol_version, stored.structured_content["stored"]
        version, stored = self.run(env, steps, mode="legacy")
        assert version < "2026" and stored is True

    def test_both_servers_share_one_store(self, env, served):
        async def steps(client):
            stored = await client.call_tool("remember", {"text": "Written over MCP for HTTP"})
            return stored.structured_content["id"]
        mid = self.run(env, steps)
        assert served.get(mid)["text"] == "Written over MCP for HTTP"
