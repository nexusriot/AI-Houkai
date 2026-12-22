"""Heuristic tables and registries, kept as JSON so they can be reviewed and
extended without touching code. Read them through :func:`load`."""

from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Any


@functools.lru_cache(maxsize=None)
def load(name: str) -> Any:
    """The parsed ``<name>.json`` table, read once per process.

    Callers share the returned object and must not modify it.
    """
    text = resources.files(__name__).joinpath(f"{name}.json").read_text("utf-8")
    return json.loads(text)
