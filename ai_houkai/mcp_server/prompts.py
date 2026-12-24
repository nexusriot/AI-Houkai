"""Ready-made requests a user can pick, as slash commands in many clients.

A prompt says which tools to call; it does no work and quotes no memory. The
texts are in ``ai_houkai/data/mcp_prompts.json``, and which mode offers which
is declared in ``mcp_surface.json``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from mcp.server.mcpserver.prompts.base import Prompt, PromptArgument
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS

from ai_houkai.data import load

from .gated import GatedMCP


def _renderer(spec: Mapping[str, Any]) -> Callable[..., str]:
    def render(**given: Any) -> str:
        unknown = set(given) - {a["name"] for a in spec["arguments"]}
        if unknown:
            # Anything but a protocol error reaches the client as "error
            # rendering prompt", without saying what was wrong.
            raise MCPError(INVALID_PARAMS, f"unknown arguments: {sorted(unknown)}")
        # An optional argument brings the words around it along.
        parts = {a["name"]: "" if not given.get(a["name"])
                 else a.get("text", "{%s}" % a["name"]).format_map(
                     {a["name"]: str(given[a["name"]])})
                 for a in spec["arguments"]}
        return spec["template"].format_map(parts)
    return render


def register(mcp: GatedMCP) -> None:
    for name, spec in load("mcp_prompts").items():
        mcp.add_prompt(Prompt(
            name=name, title=None, description=spec["description"], fn=_renderer(spec),
            context_kwarg=None,
            arguments=[PromptArgument(name=a["name"], description=a["description"],
                                      required=a["required"]) for a in spec["arguments"]]))
