"""A FastMCP server that offers only what the active mode allows."""

from __future__ import annotations

import functools
import json
import re
import threading
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations

from ai_houkai.capabilities import (
    Capability,
    profile_from_env,
    read_only_from_env,
    refusal,
    registry,
)


def annotations_for(cap: Capability) -> ToolAnnotations:
    """Hints a client uses to decide what it may approve on its own."""
    read = cap.klass == "read"
    # destructiveHint defaults to true for a tool that writes, so "adds only"
    # has to be said explicitly; the rest keep the cautious default.
    destructive = True if cap.destructive else (
        False if cap.additive or read else None)
    return ToolAnnotations(
        readOnlyHint=read, destructiveHint=destructive,
        idempotentHint=read or cap.idempotent, openWorldHint=False)


# A docstring entry on one or more parameters: "name:", "a / b:", "a, b and c:".
_ENTRY = re.compile(r"\s*((?:\w+)(?:(?:\s*[/,]\s*|\s+and\s+)\w+)*):(?:\s|$)")


def _without(description: str, hidden: set[str]) -> str:
    """*description* less the lines about parameters in *hidden*.

    An entry runs from its "name:" line to the next entry or blank line. A
    paragraph elsewhere that names a hidden parameter goes as a whole.
    """
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", description):
        entries: list[list[str]] = [[]]
        for line in paragraph.split("\n"):
            if _ENTRY.match(line):
                entries.append([])
            entries[-1].append(line)
        kept = [line for entry in entries
                if not hidden.intersection(re.findall(r"\w+", " ".join(entry)))
                for line in entry]
        if kept:
            paragraphs.append("\n".join(kept))
    return "\n\n".join(paragraphs).rstrip()


def core_view(tool: Tool, cap: Capability) -> Tool:
    """*tool* as the core profile shows it: everyday parameters only."""
    properties = tool.inputSchema.get("properties", {})
    if not cap.core_params:
        return tool
    hidden = set(properties) - set(cap.core_params)
    schema = {**tool.inputSchema,
              "properties": {k: v for k, v in properties.items() if k not in hidden}}
    return tool.model_copy(update={
        "inputSchema": schema, "description": _without(tool.description or "", hidden)})


class GatedMCP(FastMCP):
    """Derives annotations, visibility and refusals from the registry.

    Mode and profile are read per request, like every other server setting:
    importing the server module must not freeze its configuration.

    A client's tool call holds ``store_lock`` while it runs, which is what lets
    a background thread use the same store, and is followed by ``after_call``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.store_lock = threading.RLock()
        self.after_call: Callable[[], None] | None = None
        super().__init__(*args, **kwargs)

    def _locked(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            with self.store_lock:
                result = fn(*args, **kwargs)
                if self.after_call is not None:
                    self.after_call()
                return result
        return call

    def tool(self, name: str | None = None, **kwargs: Any) -> Callable:
        register = super().tool

        def decorator(fn: Callable) -> Callable:
            cap = registry().get(name or fn.__name__)
            if cap is not None:
                kwargs.setdefault("annotations", annotations_for(cap))
            register(name, **kwargs)(self._locked(fn))
            return fn

        return decorator

    @staticmethod
    def _refusal(name: str) -> dict[str, str] | None:
        cap = registry().get(name)
        if cap is None:
            return None  # an unknown tool is reported as such by FastMCP
        return refusal(cap, read_only=read_only_from_env(),
                       profile=profile_from_env())

    async def list_tools(self) -> list:
        tools = [t for t in await super().list_tools() if self._refusal(t.name) is None]
        if profile_from_env() != "core":
            return tools
        return [core_view(t, registry()[t.name]) if t.name in registry() else t
                for t in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        refused = self._refusal(name)
        if refused is not None:
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(refused))],
                structuredContent=refused, isError=True)
        return await super().call_tool(name, arguments)
