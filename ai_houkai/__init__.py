"""AI-Houkai — long-term memory system for AI agents.

The names below are loaded on first use: importing the package must stay cheap,
because the client hook and the transcript parser do it in a process that has
milliseconds to start and never opens a store.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ai_houkai.memory_system import (
        AsyncMemoryStore,
        DecayEngine,
        Memory,
        MemoryStore,
        MemoryType,
        ReflectionEngine,
        Reranker,
    )

__all__ = [
    "AsyncMemoryStore",
    "DecayEngine",
    "Memory",
    "MemoryStore",
    "MemoryType",
    "ReflectionEngine",
    "Reranker",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        value = getattr(importlib.import_module("ai_houkai.memory_system"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
