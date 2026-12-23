"""The MCP prompts: what they render to and who is offered them."""

from __future__ import annotations

import asyncio

import pytest
from mcp.shared.exceptions import McpError

from ai_houkai.capabilities import PROFILE_ENV, READ_ONLY_ENV, registry
from ai_houkai.data import load
from ai_houkai.mcp_server.server import mcp

PROMPTS = load("mcp_prompts")
REQUIRES = {name: raw["requires"] for name, raw in load("mcp_surface")["prompts"].items()}
AWKWARD = 'a {brace}, a "quote", {0} and %s\nand a second line'


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def render(name, **arguments):
    [message] = _run(mcp.get_prompt(name, arguments)).messages
    assert message.role == "user"
    return message.content.text


def listed():
    return {p.name for p in _run(mcp.list_prompts())}


@pytest.mark.parametrize("name", sorted(PROMPTS))
def test_renders_with_the_arguments_it_needs(name):
    spec = PROMPTS[name]
    text = render(name, **{a["name"]: AWKWARD for a in spec["arguments"] if a["required"]})
    assert (AWKWARD in text) == any(a["required"] for a in spec["arguments"])
    everything = render(name, **{a["name"]: AWKWARD for a in spec["arguments"]})
    assert everything.count(AWKWARD) == len(spec["arguments"])
    for tool in REQUIRES[name]:
        assert f"`{tool}`" in everything


@pytest.mark.parametrize("name", sorted(
    n for n, s in PROMPTS.items() if any(a["required"] for a in s["arguments"])))
def test_a_missing_argument_is_refused(name):
    with pytest.raises(ValueError, match="Missing required"):
        render(name)


def test_an_unknown_argument_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        render("recall-first", task="x", tsk="y")


def test_the_tools_they_name_exist():
    assert {t for tools in REQUIRES.values() for t in tools} <= set(registry())


def test_profiles(monkeypatch):
    monkeypatch.setenv(PROFILE_ENV, "core")
    assert listed() == {"recall-first", "checkpoint-session"}
    with pytest.raises(McpError) as exc:
        render("curate-topic", topic="x")
    assert exc.value.error.data["code"] == "not_in_profile"
    for profile in ("standard", "full"):
        monkeypatch.setenv(PROFILE_ENV, profile)
        assert listed() == set(PROMPTS)


def test_read_only_offers_what_needs_no_write(monkeypatch):
    monkeypatch.setenv(READ_ONLY_ENV, "1")
    assert listed() == {"recall-first", "what-do-you-know"}
    with pytest.raises(McpError) as exc:
        render("checkpoint-session")
    assert exc.value.error.data["code"] == "read_only"
