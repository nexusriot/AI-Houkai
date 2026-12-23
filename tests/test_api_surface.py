"""The importable surface of the memory layer, held against a committed list.

``store.py`` is an import façade: its public classes, and a number of private
helpers that tests and sibling modules use, may live in other modules but must
stay reachable from it. A refactoring that loses one, or changes a signature,
fails here instead of in somebody else's code.

Names starting with an underscore may be *added* freely. Everything else that
differs from ``fixtures/api_surface.json`` is a change to review; accept one
with::

    pytest tests/test_api_surface.py --update-api-surface
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

import ai_houkai
from ai_houkai import memory_system
from ai_houkai.memory_system import store as store_module

FIXTURE = Path(__file__).parent / "fixtures" / "api_surface.json"

# Names other modules and tests import from memory_system.store by hand.
STORE_NAMES = (
    "CARD_EXPANSION", "Conflict", "ConflictError", "DIRECTIONS", "EXPORT_FORMAT",
    "EXPORT_VERSION", "ExpandSpec", "FUSIONS", "HybridWeights", "IMPORT_MAX_LINE_CHARS",
    "ImportConflictError", "Link", "Memory", "MemoryStore", "PackResult", "ReadOnlyError",
    "RememberItem", "TRUST_LEVELS", "VectorIndexError", "_LEXICAL_MAX_TOKENS",
    "_PREFILTER_SLACK", "_QUERY_EMB_MAX", "_bm25_score_pool", "_build_where",
    "_cosine_sim", "_cosine_with_norms", "_get_embed_fn", "_negation_diff", "_norm",
    "_np", "_similar_pair_candidates", "_tokenize", "content_hash", "local_embedder",
)


def _describe(value: Any) -> str:
    if isinstance(value, property):
        return "property"
    if not callable(value):
        return "value"
    try:
        # A sentinel default prints its address, which differs on every run.
        return re.sub(r" at 0x[0-9a-fA-F]+", "", str(inspect.signature(value)))
    except (TypeError, ValueError):
        return "callable"


def _members(cls: type) -> dict[str, str]:
    return {name: _describe(inspect.getattr_static(cls, name)
                            if isinstance(inspect.getattr_static(cls, name), property)
                            else getattr(cls, name))
            for name in dir(cls) if not name.startswith("__")}


def _surface() -> dict[str, Any]:
    return {
        "ai_houkai": sorted(ai_houkai.__all__),
        "ai_houkai.memory_system": sorted(memory_system.__all__),
        "memory_system.store": [n for n in STORE_NAMES if hasattr(store_module, n)],
        "MemoryStore": _members(memory_system.MemoryStore),
        "AsyncMemoryStore": _members(memory_system.AsyncMemoryStore),
    }


def _differences(recorded: Any, actual: Any) -> list[str]:
    if isinstance(recorded, list):
        recorded, actual = dict.fromkeys(recorded, ""), dict.fromkeys(actual, "")
    gone = [f"removed: {n}" for n in recorded if n not in actual]
    changed = [f"changed: {n}{recorded[n]} -> {actual[n]}" for n in recorded
               if n in actual and actual[n] != recorded[n]]
    added = [f"added: {n}" for n in actual if n not in recorded and not n.startswith("_")]
    return gone + changed + added


def test_the_surface_matches_the_recorded_one(request):
    actual = _surface()
    if request.config.getoption("--update-api-surface"):
        FIXTURE.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n",
                           encoding="utf-8")
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert recorded.keys() == actual.keys()
    found = {part: diff for part in recorded
             if (diff := _differences(recorded[part], actual[part]))}
    assert not found, f"accept with --update-api-surface: {found}"


def test_differences_are_noticed():
    assert _differences({"a": "(x)"}, {"a": "(y)"}) == ["changed: a(x) -> (y)"]
    assert _differences(["a"], []) == ["removed: a"]
    assert _differences({}, {"b": "()", "_c": "()"}) == ["added: b"]
