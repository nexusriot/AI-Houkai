"""What each remote tool may do, and which mode lets it run.

One declaration per tool (``data/tool_capabilities.json``, mirrored in the
repository's ``parity.json``) decides which tools a read-only server or a slim
profile hides, which annotations an MCP client sees, and which refusal a gated
call receives.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any, Mapping

from ai_houkai.data import load

CLASSES = ("read", "write", "maintenance")
PROFILES = ("core", "standard", "full")

READ_ONLY_ENV = "AI_HOUKAI_READ_ONLY"
PROFILE_ENV = "AI_HOUKAI_MCP_PROFILE"


@dataclass(frozen=True)
class Capability:
    name: str
    klass: str
    profiles: tuple[str, ...]
    routes: tuple[str, ...] = ()  # the HTTP routes offering the same operation
    additive: bool = False        # creates, never overwrites
    destructive: bool = False
    filesystem: bool = False      # reaches paths outside the store
    idempotent: bool = False
    # What the core profile describes to a client; empty = everything. The
    # other parameters are accepted all the same.
    core_params: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, name: str, raw: Mapping[str, Any]) -> "Capability":
        return cls(name=name, klass=raw["class"], profiles=tuple(raw["profile"]),
                   routes=tuple(raw.get("routes", ())),
                   core_params=tuple(raw.get("core_params", ())),
                   **{flag: bool(raw.get(flag)) for flag in (
                       "additive", "destructive", "filesystem", "idempotent")})


@functools.lru_cache(maxsize=1)
def registry() -> dict[str, Capability]:
    return {name: Capability.from_dict(name, raw)
            for name, raw in load("tool_capabilities").items()}


@functools.lru_cache(maxsize=1)
def surface() -> dict[str, Mapping[str, Any]]:
    """The declarations of the MCP resources (by URI) and prompts (by name)."""
    declared = load("mcp_surface")
    return {**declared["resources"], **declared["prompts"]}


def surface_refusal(name: str, *, read_only: bool = False,
                    profile: str = "full") -> dict[str, str] | None:
    """Like :func:`refusal`, for a resource or a prompt. A prompt goes with the
    tools it asks for: without one of them it is not offered either."""
    declared = surface().get(name)
    if declared is None:
        return None
    for tool in declared.get("requires", ()):
        refused = refusal(registry()[tool], read_only=read_only, profile=profile)
        if refused is not None:
            return {**refused, "error": f"{name} needs a tool this server does not offer: "
                                        f"{refused['error']}"}
    return refusal(Capability(name=name, klass="read", profiles=tuple(declared["profile"])),
                   read_only=read_only, profile=profile)


def capability_for_route(route: str) -> Capability | None:
    """The tool behind ``METHOD /path/{param}``; ``None`` for plain liveness."""
    return _by_route().get(route)


@functools.lru_cache(maxsize=1)
def _by_route() -> dict[str, Capability]:
    return {route: cap for cap in registry().values() for route in cap.routes}


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def read_only_from_env() -> bool:
    return env_flag(READ_ONLY_ENV)


def profile_from_env() -> str:
    """The configured tool profile; ValueError on one that does not exist, so
    a typo cannot silently widen what a client is offered."""
    value = os.environ.get(PROFILE_ENV, "").strip().lower() or "full"
    if value not in PROFILES:
        raise ValueError(f"{PROFILE_ENV}={value!r} — must be one of "
                         f"{', '.join(PROFILES)}")
    return value


def refusal(cap: Capability, *, read_only: bool = False,
            profile: str = "full") -> dict[str, str] | None:
    """Why this server will not run *cap*, or ``None`` when it will.

    ``code`` is stable: clients branch on it.
    """
    if read_only and cap.klass != "read":
        return {
            "error": f"{cap.name} is not available: this server is read-only",
            "code": "read_only",
            "hint": f"restart it without --read-only (or {READ_ONLY_ENV}) "
                    f"to allow changes",
        }
    if profile not in cap.profiles:
        return {
            "error": f"{cap.name} is not in the {profile!r} tool profile",
            "code": "not_in_profile",
            "hint": f"set {PROFILE_ENV}={cap.profiles[0]} to offer it",
        }
    return None
