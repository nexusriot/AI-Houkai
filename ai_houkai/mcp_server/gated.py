"""A FastMCP server that offers only what the active mode allows."""

from __future__ import annotations

import functools
import json
import re
import threading
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP
from mcp.shared.exceptions import McpError
from mcp.types import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    CallToolResult,
    ErrorData,
    TextContent,
    Tool,
    ToolAnnotations,
)

from ai_houkai.capabilities import (
    Capability,
    profile_from_env,
    read_only_from_env,
    refusal,
    registry,
    surface_refusal,
)
from ai_houkai.memory_system.quota import QuotaExceededError


# The code the protocol gives a resource that does not exist.
RESOURCE_NOT_FOUND = -32002


class ResourceNotFound(LookupError):
    """There is nothing at this resource's address."""


def _origin(exc: BaseException) -> BaseException:
    """The exception the SDK wrapped in its own."""
    while (inner := exc.__cause__ or exc.__context__) is not None:
        exc = inner
    return exc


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

    def resource(self, uri: str, **kwargs: Any) -> Callable:
        register = super().resource

        def decorator(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def read(*args: Any, **kw: Any) -> Any:
                with self.store_lock:
                    return fn(*args, **kw)
            register(uri, **kwargs)(read)
            return fn

        return decorator

    def _locked(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            with self.store_lock:
                try:
                    result = fn(*args, **kwargs)
                except QuotaExceededError as exc:
                    return {"stored": False, **exc.to_dict()}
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

    @staticmethod
    def _surface_refusal(name: str) -> dict[str, str] | None:
        return surface_refusal(name, read_only=read_only_from_env(), profile=profile_from_env())

    def _check_surface(self, name: str) -> None:
        refused = self._surface_refusal(name)
        if refused is not None:
            raise McpError(ErrorData(code=INVALID_REQUEST, message=refused["error"], data=refused))

    async def list_resources(self) -> list:
        return [r for r in await super().list_resources()
                if self._surface_refusal(str(r.uri)) is None]

    async def list_resource_templates(self) -> list:
        return [t for t in await super().list_resource_templates()
                if self._surface_refusal(t.uriTemplate) is None]

    async def read_resource(self, uri: Any) -> Any:
        address = str(uri)
        declared = address
        if address not in {str(r.uri) for r in await super().list_resources()}:
            declared = next((t.uri_template for t in self._resource_manager.list_templates()
                             if t.matches(address)), "")
            if not declared:
                raise McpError(ErrorData(code=RESOURCE_NOT_FOUND,
                                         message=f"no such resource: {address}"))
        self._check_surface(declared)
        try:
            return await super().read_resource(uri)
        except Exception as exc:
            origin = _origin(exc)
            if isinstance(origin, ResourceNotFound):
                raise McpError(ErrorData(code=RESOURCE_NOT_FOUND, message=str(origin))) from exc
            if isinstance(origin, ValueError):
                raise McpError(ErrorData(code=INVALID_PARAMS, message=str(origin))) from exc
            raise

    async def list_prompts(self) -> list:
        return [p for p in await super().list_prompts() if self._surface_refusal(p.name) is None]

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        self._check_surface(name)
        return await super().get_prompt(name, arguments)
