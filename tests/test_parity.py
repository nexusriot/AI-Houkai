"""The remote surface must match parity.json (C).

parity.json is the single source of truth for the MCP tool list, the HTTP
routes and the recall knobs, so a surface added without updating it fails the
build.

This is the guard for the A1 class of bug: the MCP `recall` had silently
lacked five ranking knobs, and nothing noticed because nothing compared it
against a declared surface.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from pathlib import Path

import pytest

import ai_houkai.http_server.server as http_srv
import ai_houkai.mcp_server.server as mcp_srv
from ai_houkai.capabilities import CLASSES, PROFILES, Capability
from ai_houkai.data import load

PARITY_PATH = Path(__file__).resolve().parents[1] / "parity.json"


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(PARITY_PATH.read_text())


def _python_mcp_tools() -> list[str]:
    tools = asyncio.new_event_loop().run_until_complete(mcp_srv.mcp.list_tools())
    return sorted(t.name for t in tools)


def _python_http_routes() -> list[str]:
    """Render the regex routing table in the manifest's `METHOD /path` form."""
    out = []
    for method, pattern, *_ in http_srv._ROUTES:
        path = pattern.pattern.lstrip("^").rstrip("$")
        # Any named group renders as {name}, so a new path parameter does not
        # need this helper updated alongside it.
        path = re.sub(r"\(\?P<(\w+)>[^)]*\)", r"{\1}", path)
        out.append(f"{method} {path}")
    return sorted(out)


class TestManifestItself:
    def test_lists_are_sorted_and_unique(self, manifest):
        """Sorted + unique keeps diffs readable and makes duplicates impossible."""
        for key in ("mcp_tools", "mcp_resources", "mcp_resource_templates", "mcp_prompts",
                    "http_routes", "recall_knobs",
                    "recall_expand_knobs"):
            values = manifest[key]
            assert values == sorted(values), f"{key} is not sorted"
            assert len(values) == len(set(values)), f"{key} has duplicates"


class TestCapabilityRegistry:
    """Every tool declares what it may do."""

    def test_the_packaged_copy_matches_the_manifest(self, manifest):
        assert load("tool_capabilities") == manifest["tool_capabilities"]

    def test_every_tool_is_declared_exactly_once(self, manifest):
        text = PARITY_PATH.read_text()
        block = text[text.index('"tool_capabilities"'):]
        names = re.findall(r'^    "(\w+)": \{', block, re.M)
        assert sorted(names) == manifest["mcp_tools"]

    def test_entries_are_well_formed(self, manifest):
        for name, raw in manifest["tool_capabilities"].items():
            cap = Capability.from_dict(name, raw)
            assert cap.klass in CLASSES, name
            assert set(raw) <= {"class", "profile", "routes", "additive",
                                "destructive", "filesystem", "idempotent",
                                "core_params"}, name
            # A larger profile always contains the smaller one.
            assert list(cap.profiles) == list(PROFILES[-len(cap.profiles):]), name
            assert not (cap.additive and cap.destructive), name
            if cap.klass == "read":
                assert not (cap.additive or cap.destructive or cap.filesystem), name

    def test_every_route_belongs_to_one_tool(self, manifest):
        claimed = [r for raw in manifest["tool_capabilities"].values()
                   for r in raw["routes"]]
        assert len(claimed) == len(set(claimed))
        assert sorted([*claimed, "GET /health"]) == manifest["http_routes"]

    def test_annotations_follow_the_registry(self):
        tools = asyncio.new_event_loop().run_until_complete(mcp_srv.mcp.list_tools())
        hints = {t.name: t.annotations for t in tools}
        assert hints["recall"].read_only_hint is True
        assert hints["remember"].read_only_hint is False
        assert hints["remember"].destructive_hint is False
        assert hints["nuke"].destructive_hint is True
        assert hints["edit"].idempotent_hint is True
        assert all(h.open_world_hint is False for h in hints.values())


class TestMcpToolParity:
    def test_tool_names_match_the_manifest(self, manifest):
        assert _python_mcp_tools() == sorted(manifest["mcp_tools"])

    def test_no_tool_is_undocumented(self):
        """Every tool appears in the module docstring's inventory."""
        doc = mcp_srv.__doc__ or ""
        missing = [n for n in _python_mcp_tools() if f"\n    {n}(" not in doc]
        assert not missing, f"tools missing from the module docstring: {missing}"

    def test_docstring_count_matches(self):
        doc = mcp_srv.__doc__ or ""
        assert f"Tools exposed ({len(_python_mcp_tools())})" in doc


class TestMcpSurfaceParity:
    def test_resources_and_prompts_match_the_manifest(self, manifest):
        async def offered():
            return ([str(r.uri) for r in await mcp_srv.mcp.list_resources()],
                    [t.uri_template for t in await mcp_srv.mcp.list_resource_templates()],
                    [p.name for p in await mcp_srv.mcp.list_prompts()])
        got = asyncio.new_event_loop().run_until_complete(offered())
        assert [sorted(names) for names in got] == [
            manifest[k] for k in ("mcp_resources", "mcp_resource_templates", "mcp_prompts")]

    def test_each_is_declared_and_documented(self, manifest):
        declared = load("mcp_surface")
        resources = declared["resources"]
        assert sorted(resources) == sorted(
            manifest["mcp_resources"] + manifest["mcp_resource_templates"])
        assert [u for u, d in resources.items() if d.get("template")] == \
            manifest["mcp_resource_templates"]
        assert sorted(declared["prompts"]) == manifest["mcp_prompts"] == sorted(load("mcp_prompts"))
        for raw in (*resources.values(), *declared["prompts"].values()):
            assert raw["profile"] == list(PROFILES[-len(raw["profile"]):])
        doc = mcp_srv.__doc__ or ""
        assert not [n for n in (*resources, *declared["prompts"]) if n not in doc]
        assert f"Resources ({len(resources)})" in doc
        assert f"Prompts ({len(declared['prompts'])})" in doc


class TestHttpRouteParity:
    def test_routes_match_the_manifest(self, manifest):
        assert _python_http_routes() == sorted(manifest["http_routes"])

    def test_every_route_is_documented(self):
        doc = http_srv.__doc__ or ""
        missing = [
            entry for entry in _python_http_routes()
            # The docstring lists paths in the same {id} form but may append a
            # query string, so match the path prefix rather than the whole line.
            if entry.split(" ", 1)[1] not in doc
        ]
        assert not missing, f"routes missing from the module docstring: {missing}"


class TestRecallKnobParity:
    """The A1 regression, pinned: MCP recall must expose every ranking knob."""

    def test_recall_signature_matches_the_manifest(self, manifest):
        params = set(inspect.signature(mcp_srv.recall).parameters)
        expected = set(manifest["recall_knobs"]) | set(manifest["recall_expand_knobs"])
        assert expected <= params, f"recall is missing {sorted(expected - params)}"

    def test_recall_pack_carries_the_same_ranking_knobs(self, manifest):
        params = set(inspect.signature(mcp_srv.recall_pack).parameters)
        # recall_pack packs rather than paginates, so `k`/`overfetch`/`explain`
        # do not apply; everything that shapes *ranking* must be there.
        ranking = set(manifest["recall_knobs"]) - {"k", "overfetch", "explain",
                                                   "include_expired", "confidence"}
        expected = ranking | set(manifest["recall_expand_knobs"])
        assert expected <= params, \
            f"recall_pack is missing {sorted(expected - params)}"

    def test_auto_context_carries_the_provenance_and_lexical_knobs(self):
        """auto_context is the fan-out an agent calls WITHOUT choosing a query.

        It cannot take the full ranking set — `fusion` is meaningless across a
        fan-out (RRF scores are rank-relative to each query's own pool), and the
        filters that scope a single query do not generalise. But the two knobs
        that decide *what may enter the context block at all* must be here, or
        the safest-by-default entry point is the one with no trust floor.
        """
        params = set(inspect.signature(mcp_srv.auto_context).parameters)
        assert {"min_trust", "lexical_index"} <= params, \
            f"auto_context is missing {sorted({'min_trust', 'lexical_index'} - params)}"
