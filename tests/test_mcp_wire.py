"""Every MCP tool, resource and prompt, used by a client over the protocol.

The other tests call the tool functions, which says nothing about whether what
they return can be sent: `wakeup` returned a method, and failed for every
client while its tests passed. Here an SDK client talks to the server in
JSON-RPC, as the 2025 protocol frames it and as the 2026 one does.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from mcp.client import Client
from mcp.shared.exceptions import MCPError

import ai_houkai.mcp_server.server as srv
from ai_houkai.data import load

PARITY = json.loads(Path(__file__).parents[1].joinpath("parity.json").read_text())
TOOLS = PARITY["mcp_tools"]
# "legacy" is the 2025 handshake and framing; "auto" settles on the newest.
MODES = ("legacy", "auto")


@pytest.fixture()
def call(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "wire")
    monkeypatch.setattr(srv, "_store", None)
    called: set[str] = set()

    async def over_the_wire(tool: str, arguments: dict):
        async with Client(srv.mcp, mode="legacy") as client:
            return await client.call_tool(tool, arguments)

    def run(tool: str, **arguments):
        called.add(tool)
        result = asyncio.run(over_the_wire(tool, arguments))
        assert not result.is_error, result.content
        structured = result.structured_content
        if structured is not None:
            json.dumps(structured)
            return structured.get("result", structured)
        text = [json.loads(c.text) for c in result.content]
        return text[0] if len(text) == 1 else text
    run.called = called
    yield run
    if srv._store is not None:
        srv._store.client.close()
        srv._store = None


def test_every_tool_answers_over_the_wire(call, tmp_path, monkeypatch):
    a = call("remember", text="The staging cluster runs in Frankfurt", tags=["infra"])["id"]
    b = call("remember", text="Backups go to the Dublin bucket", type="feedback", pinned=True)["id"]
    c, d, e = call("remember_many", items=[{"text": f"Ticket {i}: fix search"}
                                           for i in range(3)])["ids"]
    assert call("get", memory_id=a)["id"] == a
    call("edit", memory_id=a, importance=0.9)
    for tool, query in (("recall", "staging"), ("recall_pack", "backups")):
        call(tool, query=query)
    call("auto_context", task="Move the staging cluster")
    for tool in ("list_recent", "stats", "metrics", "ready", "find_conflicts", "list_tags",
                 "trash_list", "list_sources", "spool_status", "journal_tail",
                 "maintenance_tick", "purge_expired"):
        call(tool)
    call("feedback", ids=[a], signal="helpful")
    gap = call("gap_open", question="Who owns the billing service?")["id"]
    assert call("gap_list")["open"] == 1
    assert call("gap_resolve", gap_id=gap, answer_id=a)["answered_by"] == a
    call("link", src_id=a, dst_id=b)
    assert call("neighbors", memory_id=b, direction="in")
    call("subgraph", memory_ids=[a])
    call("find_path", from_id=b, to_id=a)
    call("unlink", src_id=a, dst_id=b)
    call("supersede", old_id=c, new_id=d)
    call("restore", memory_id=c)
    call("merge", target_id=d, other_id=e)
    call("rename_tag", old="infra", new="ops")
    call("merge_tags", sources=["ops"], into="infra")
    call("delete_tag", tag="infra")
    call("trash", memory_id=c)
    call("trash_restore", memory_id=c)
    call("trash_purge", older_than_days=1)
    call("ingest", text="# A\n\nA paragraph long enough to be kept as a chunk.", source="text:doc")
    call("forget_source", source="text:doc", dry_run=False)
    call("checkpoint", items=[{"text": "Chose Terraform"}], diary={"agent": "x", "entry": "day"})
    call("diary_write", agent="x", entry="more")
    assert len(call("diary_read", agent="x")) == 2
    woken = call("wakeup")
    assert b in woken["ids"]
    plan = call("suggest_links")
    call("apply_links", plan=plan.get("plan", plan))
    call("fact_assert", subject="staging", predicate="located_in", object="Paris")
    call("fact_query", subject="staging")
    call("fact_timeline", subject="staging")
    call("fact_retract", subject="staging", predicate="located_in")
    call("history", memory_id=a)
    call("versions", memory_id=a)
    now = str(time.time())
    call("state_at", ts=now)
    call("get_at", memory_id=a, ts=now)
    call("changes", since=0)
    call("undo", memory_id=call("remember", text="to be undone")["id"])
    call("eval_recall", cases=[{"query": "backups", "relevant_ids": [b]}])
    archive = str(tmp_path / "x.ahkai")
    call("export", path=archive)
    call("import", path=archive)
    call("backup", path=str(tmp_path) + "/")
    call("forget", memory_id=a)
    call("pii_scan")
    call("verify_code")
    call("reanchor")
    monkeypatch.setenv("AI_HOUKAI_SYNC_DIR", str(tmp_path))
    assert call("sync")["published"]
    call("compact_journal", keep_days=30)
    call("erase_scope", owner_id="nobody")
    call("nuke", confirm="DELETE ALL")
    assert sorted(set(TOOLS) - call.called) == []


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "wire")
    monkeypatch.setattr(srv, "_store", None)
    store = srv.get_store()
    mem = store.remember("The staging cluster runs in Frankfurt", pinned=True)
    store.diary_write("scribe", "Moved the staging cluster today")
    store.fact_assert("staging", "located_in", "Frankfurt")
    yield mem.id
    store.client.close()
    srv._store = None


@pytest.mark.parametrize("mode", MODES)
def test_the_surface_a_client_is_shown(seeded, mode):
    async def go():
        async with Client(srv.mcp, mode=mode) as client:
            assert (client.protocol_version >= "2026") == (mode == "auto")
            assert client.server_capabilities.resources.subscribe is True
            assert client.server_info.name == "AI-Houkai" and client.server_info.version
            return (sorted(t.name for t in (await client.list_tools()).tools),
                    sorted(str(r.uri) for r in (await client.list_resources()).resources),
                    sorted(t.uri_template for t in
                           (await client.list_resource_templates()).resource_templates),
                    sorted(p.name for p in (await client.list_prompts()).prompts))
    tools, resources, templates, prompts = asyncio.run(go())
    assert tools == sorted(TOOLS)
    assert resources == sorted(PARITY["mcp_resources"])
    assert templates == sorted(PARITY["mcp_resource_templates"])
    assert prompts == sorted(PARITY["mcp_prompts"])


@pytest.mark.parametrize("mode", MODES)
def test_every_resource_is_read_over_the_wire(seeded, mode):
    addresses = [*PARITY["mcp_resources"], f"houkai://memory/{seeded}",
                 "houkai://diary/scribe", "houkai://facts/staging"]
    assert len(addresses) == len(PARITY["mcp_resources"]) + len(PARITY["mcp_resource_templates"])

    async def go():
        async with Client(srv.mcp, mode=mode) as client:
            read = {}
            for address in addresses:
                [content] = (await client.read_resource(address)).contents
                assert content.mime_type in ("text/markdown", "application/json")
                read[address] = content.text
            with pytest.raises(MCPError) as missing:
                await client.read_resource("houkai://memory/nobody")
            return read, missing.value
    read, missing = asyncio.run(go())
    assert all(text.strip() for text in read.values())
    assert "Frankfurt" in read["houkai://pinned"] and "Frankfurt" in read["houkai://facts/staging"]
    assert json.loads(read[f"houkai://memory/{seeded}"])["id"] == seeded
    assert "nobody" in missing.message


@pytest.mark.parametrize("mode", MODES)
def test_every_prompt_is_rendered_over_the_wire(seeded, mode):
    specs = load("mcp_prompts")
    assert sorted(specs) == sorted(PARITY["mcp_prompts"])

    async def go():
        async with Client(srv.mcp, mode=mode) as client:
            texts = {}
            for name, spec in specs.items():
                arguments = {a["name"]: "the staging move" for a in spec["arguments"]}
                [message] = (await client.get_prompt(name, arguments)).messages
                assert message.role == "user"
                texts[name] = message.content.text
            with pytest.raises(MCPError):
                await client.get_prompt("recall-first", {"task": "x", "tsk": "y"})
            return texts
    texts = asyncio.run(go())
    assert all("the staging move" in text for name, text in texts.items()
               if specs[name]["arguments"])


@pytest.mark.parametrize("mode", MODES)
def test_a_refused_value_is_said_to_the_model(seeded, mode):
    async def go():
        async with Client(srv.mcp, mode=mode) as client:
            bad = await client.call_tool("recall", {"query": "staging", "mode": "telepathy"})
            good = await client.call_tool("recall", {"query": "staging", "k": 5})
            return bad, good
    bad, good = asyncio.run(go())
    assert bad.is_error and "mode must be one of: semantic, hybrid" in bad.content[0].text
    assert not good.is_error
    assert seeded in [hit["id"] for hit in good.structured_content["result"]]
