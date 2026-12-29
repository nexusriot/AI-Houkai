"""Hook settings: environment first, then ``[hooks]`` in ``config.toml``.

Reads the file itself instead of using ``ai_houkai.cli.config``, which would
load the vector store.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from ai_houkai.privacy import PRIVACY_ENV, PRIVACY_MODES

if sys.version_info >= (3, 11):
    import tomllib
else:  # 3.10 predates the stdlib parser; tomli is its published backport.
    import tomli as tomllib


DISTILL_MODES = ("off", "plan", "apply")


@dataclass(frozen=True)
class HooksConfig:
    enabled: bool = True
    save_interval: int = 15           # user messages between checkpoints
    checkpoint: bool = True
    ingest_transcript: bool = False   # stores conversation text, so opt-in
    distill: str = "off"              # a model reads each finished session, so opt-in
    wakeup: bool = True
    wakeup_token_budget: int = 400
    wakeup_max_age_days: float = 7.0
    toast: bool = False
    agent: str = ""                   # diary owner; "" → the harness name
    spool_interval: float = 30.0      # seconds between a server's drain passes


def home_dir() -> Path:
    return Path.home() / ".ai_houkai"


def _file_config() -> dict[str, Any]:
    path = Path.home() / ".config" / "ai_houkai" / "config.toml"
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}


def _coerce(name: str, value: Any, default: Any) -> Any:
    kind = type(default)
    if isinstance(value, bool) != (kind is bool) or not isinstance(
            value, (int, float) if kind is float else kind):
        raise ValueError(f"[hooks] {name} must be a {kind.__name__} — got {value!r}")
    if kind in (int, float) and value <= 0:
        raise ValueError(f"[hooks] {name} must be positive — got {value!r}")
    if name == "distill" and value not in DISTILL_MODES:
        raise ValueError(f"[hooks] distill must be one of: {', '.join(DISTILL_MODES)} "
                         f"— got {value!r}")
    return kind(value)


def load_hooks(file_cfg: dict[str, Any] | None = None) -> HooksConfig:
    """The ``[hooks]`` table over its defaults; ValueError on a bad value."""
    table = (_file_config() if file_cfg is None else file_cfg).get("hooks", {})
    defaults = HooksConfig()
    known = {f.name for f in fields(HooksConfig)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown [hooks] setting(s): {', '.join(sorted(unknown))}")
    return HooksConfig(**{k: _coerce(k, v, getattr(defaults, k)) for k, v in table.items()})


def load_target(file_cfg: dict[str, Any] | None = None) -> tuple[str, str]:
    """(store path, collection) this hook reports to."""
    cfg = _file_config() if file_cfg is None else file_cfg
    path = os.environ.get("AI_HOUKAI_PATH") or cfg.get("store_path") \
        or str(home_dir() / ".chroma")
    name = os.environ.get("AI_HOUKAI_COLLECTION") or cfg.get("collection") or "ai_houkai"
    return os.path.expanduser(path), name


def load_privacy_mode(file_cfg: dict[str, Any] | None = None) -> str:
    """The store's privacy tier, as far as a hook needs it: whether what it
    queues is to be redacted first. An unusable value counts as ``redact``."""
    cfg = _file_config() if file_cfg is None else file_cfg
    mode = str(os.environ.get(PRIVACY_ENV) or cfg.get("privacy") or "off").strip().lower()
    return mode if mode in PRIVACY_MODES else "redact"


def load_all() -> tuple[HooksConfig, str, str]:
    cfg = _file_config()
    return (load_hooks(cfg), *load_target(cfg))
