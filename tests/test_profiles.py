"""Tool profiles: what each offers, and how much context it costs."""

from __future__ import annotations

import asyncio
import json

import pytest

from ai_houkai.capabilities import PROFILE_ENV, registry
from ai_houkai.mcp_server import server
from ai_houkai.mcp_server.gated import _without


def tools(monkeypatch, profile):
    monkeypatch.setenv(PROFILE_ENV, profile)
    return {t.name: t for t in asyncio.run(server.mcp.list_tools())}


def size(offered):
    return len(json.dumps([t.model_dump(mode="json", exclude_none=True)
                           for t in offered.values()]))


def test_core_is_what_the_design_lists(monkeypatch):
    assert set(tools(monkeypatch, "core")) == {
        "recall", "recall_pack", "auto_context", "remember", "edit", "supersede", "forget",
        "get", "list_recent", "checkpoint", "wakeup", "fact_assert", "fact_query"}


def test_profiles_nest(monkeypatch):
    core, standard, full = (set(tools(monkeypatch, p)) for p in ("core", "standard", "full"))
    assert core < standard < full == set(registry())


def test_core_costs_about_a_third(monkeypatch):
    share = size(tools(monkeypatch, "core")) / size(tools(monkeypatch, "full"))
    assert share <= 0.35, f"core is {share:.0%} of full"


def test_core_parameters_exist(monkeypatch):
    full = tools(monkeypatch, "full")
    for name, cap in registry().items():
        schema = full[name].input_schema
        assert set(cap.core_params) <= set(schema.get("properties", {})), name
        if cap.core_params:
            assert "core" in cap.profiles, name
            assert set(schema.get("required", ())) <= set(cap.core_params), name


def test_core_does_not_describe_what_it_leaves_out(monkeypatch):
    full, core = tools(monkeypatch, "full"), tools(monkeypatch, "core")
    for name, tool in core.items():
        hidden = set(full[name].input_schema["properties"]) - set(tool.input_schema["properties"])
        for param in hidden:
            assert f"{param}:" not in tool.description, (name, param)
        assert tool.description.split("\n")[0] == full[name].description.split("\n")[0]
        for param in ("trust", "context"):
            if param in tool.input_schema["properties"] and f"{param}:" in full[name].description:
                assert f"{param}:" in tool.description, (name, param)


def test_other_profiles_are_shown_whole(monkeypatch):
    full, standard = tools(monkeypatch, "full"), tools(monkeypatch, "standard")
    assert standard["recall"] == full["recall"]


def test_a_parameter_left_out_still_works(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "db" / "chroma"))
    seen = {}

    class Store:
        def recall(self, query, **kw):
            seen.update(kw)
            return []

        def note_recall(self, query, ids, **how):
            pass
    monkeypatch.setattr(server, "get_store", Store)
    monkeypatch.setenv(PROFILE_ENV, "core")
    asyncio.run(server.mcp.call_tool("recall", {"query": "x", "diversity": 0.5}))
    assert seen["diversity"] == 0.5


def test_dropping_entries():
    text = ("Search.\n  k: how many.\n  fusion: weighted\n    or rrf.\n  mode: a.\n\n"
            "  a / b: two things.\n\n  Set fusion to taste.\n\n  Last words.")
    assert _without(text, {"fusion", "a"}) == "Search.\n  k: how many.\n\n  Last words."
