"""Every MCP tool called through the protocol layer.

The other tests call the tool functions, which says nothing about whether what
they return can be sent: `wakeup` returned a method, and failed for every
client while its tests passed.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

import ai_houkai.mcp_server.server as srv

TOOLS = json.loads(Path(__file__).parents[1].joinpath("parity.json").read_text())["mcp_tools"]


@pytest.fixture()
def call(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("AI_HOUKAI_COLLECTION", "wire")
    monkeypatch.setattr(srv, "_store", None)
    called: set[str] = set()

    def run(tool: str, **arguments):
        called.add(tool)
        result = asyncio.run(srv.mcp.call_tool(tool, arguments))
        if isinstance(result, tuple):       # (content, structured)
            json.dumps(result[1])
            return result[1].get("result", result[1])
        text = [json.loads(c.text) for c in result]
        return text[0] if len(text) == 1 else text
    run.called = called
    yield run
    if srv._store is not None:
        srv._store.client.close()
        srv._store = None


def test_every_tool_answers_over_the_wire(call, tmp_path):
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
    call("nuke", confirm="DELETE ALL")
    assert sorted(set(TOOLS) - call.called) == []
