"""Resolve store path and collection from env, config file, or defaults."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # 3.10 predates the stdlib parser; tomli is its published backport.
    import tomli as tomllib

from ai_houkai.maintenance.durations import parse_duration

_DEFAULT_PATH = os.path.expanduser("~/.ai_houkai/.chroma")
_DEFAULT_COLLECTION = "ai_houkai"
_CONFIG_FILE = Path.home() / ".config" / "ai_houkai" / "config.toml"
_HOUKAI_DIR = Path.home() / ".ai_houkai"


@dataclass
class Config:
    store_path: str
    collection: str
    default_type: str
    default_importance: float | str   # a float, or "auto" → heuristic scorer
    editor: str
    auto_entities: bool = False       # record the names each memory mentions


@dataclass
class LLMConfig:
    model: str | None                 # "provider:model"
    allow_external: bool              # may memory text leave this machine


@dataclass
class MaintenanceConfig:
    enabled: bool
    decay_every: int | None         # seconds; None = disabled
    reflect_every: int | None       # seconds; None = disabled
    purge_every: int | None         # seconds; None = disabled (TTL reclamation)
    tick_interval: int              # seconds between loop wakes
    log_path: str
    state_path: str
    pid_path: str
    # DecayEngine params
    decay_rate: float
    min_score: float
    protect_types: tuple[str, ...]
    frequency_weight: float         # recall-reinforcement strength (0 = off)
    # ReflectionEngine params
    min_cluster_size: int
    reflect_apply: bool             # False → reflect in dry-run (observe only)
    summarizer: str | None          # e.g. "ollama:llama3.1"; None → extractive
    # ReflectionEngine.reflect(consolidate=…) value: False (none) leaves the
    # source episodics untouched, True (soft) supersedes them under the new
    # summary, "hard" deletes them. Default soft — without consolidation a
    # scheduled apply-mode reflection re-summarises the same clusters forever.
    reflect_consolidate: bool | str = True
    # Retention for trashed memories, swept on the same tick as the TTL purge.
    # 0 keeps them forever. Defaulted so an existing constructor keeps working —
    # a new config field must not break callers.
    trash_ttl_days: float = 30.0
    # Link memories that share names on the reflect schedule, without review.
    autolink_apply: bool = False
    # Index incoming links once, on the first tick that finds them unindexed.
    links_reindex: bool = True
    # Back up the whole store on a schedule. Off unless asked for.
    backup_every: int | None = None
    backup_keep: int = 7
    backup_dir: str = "~/.ai_houkai/backups"
    utility_weight: float = 0.0     # how much feedback counts in decay (0 = off)


def _resolve_importance(value: object) -> float | str:
    """A default_importance is a float, or the literal string "auto"."""
    if value == "auto":
        return "auto"
    return float(value)  # type: ignore[arg-type]


def _resolve_interval(value: object) -> int | None:
    """Parse a duration string/number/None/'off' to seconds."""
    if value is None or value == "off":
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return parse_duration(str(value))


def _resolve_consolidate(value: object) -> bool | str:
    """Map the [maintenance.reflect] consolidate knob to the engine's value."""
    if value in ("none", "off", False, None):
        return False
    if value in ("soft", True):
        return True
    if value == "hard":
        return "hard"
    raise ValueError(
        f"[maintenance.reflect] consolidate must be one of: none, soft, hard "
        f"— got {value!r}"
    )


def load() -> Config:
    file_cfg: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            file_cfg = tomllib.load(f)

    return Config(
        # expanduser so `AI_HOUKAI_PATH=~/mem` / store_path = "~/mem" don't
        # create a literal ./~ directory (the shell only expands unquoted ~).
        store_path=os.path.expanduser(
            os.environ.get("AI_HOUKAI_PATH")
            or file_cfg.get("store_path", _DEFAULT_PATH)
        ),
        collection=os.environ.get("AI_HOUKAI_COLLECTION")
            or file_cfg.get("collection", _DEFAULT_COLLECTION),
        default_type=file_cfg.get("default_type", "semantic"),
        default_importance=_resolve_importance(
            file_cfg.get("default_importance", 0.5)
        ),
        editor=file_cfg.get("editor") or os.environ.get("EDITOR", "nano"),
        auto_entities=bool(file_cfg.get("auto_entities", False)),
    )


def load_llm() -> LLMConfig:
    table: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            table = tomllib.load(f).get("llm", {})
    return LLMConfig(
        model=os.environ.get("AI_HOUKAI_LLM") or table.get("model") or None,
        # Only a real true counts: agreeing by typo is not agreeing.
        allow_external=table.get("allow_external") is True,
    )


def load_quota() -> dict[str, Any]:
    """The cap on a collection, as arguments for ``MemoryStore``."""
    table: dict = {}
    decay: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            raw = tomllib.load(f)
        table = raw.get("quota", {})
        decay = raw.get("maintenance", {}).get("decay", {})
    return {
        "max_memories": os.environ.get("AI_HOUKAI_MAX_MEMORIES") or table.get("max_memories", 0),
        "quota_policy": os.environ.get("AI_HOUKAI_QUOTA_POLICY") or table.get("policy", "reject"),
        "quota_headroom": float(table.get("headroom", 0.9)),
        "quota_protect_types": tuple(table.get("protect_types", ["procedural"])),
        # Ranked as the scheduled decay would rank them.
        "quota_decay": {k: float(decay[k])
                        for k in ("decay_rate", "frequency_weight", "utility_weight")
                        if k in decay},
    }


def load_feedback() -> dict[str, bool]:
    """Whether the questions feedback is about are kept, as an argument for
    ``MemoryStore``."""
    env = os.environ.get("AI_HOUKAI_FEEDBACK_LOG_QUERIES")
    if env:
        return {"feedback_log_queries": env.lower() in ("1", "true", "yes", "on")}
    raw: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            raw = tomllib.load(f)
    # Only a real true counts: agreeing by typo is not agreeing.
    return {"feedback_log_queries": raw.get("feedback_log_queries") is True}


def load_maintenance() -> MaintenanceConfig:
    file_cfg: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            file_cfg = tomllib.load(f)

    m = file_cfg.get("maintenance", {})
    decay_cfg = m.get("decay", {})
    reflect_cfg = m.get("reflect", {})

    return MaintenanceConfig(
        # Opt-out master switch: enabled = false disables every scheduled
        # maintenance surface (tick/run/start and the MCP maintenance_tick).
        enabled=bool(m.get("enabled", True)),
        decay_every=_resolve_interval(m.get("decay_every", "24h")),
        reflect_every=_resolve_interval(m.get("reflect_every", "7d")),
        purge_every=_resolve_interval(m.get("purge_every", "24h")),
        trash_ttl_days=float(m.get("trash_ttl_days", 30.0)),
        tick_interval=_resolve_interval(m.get("tick_interval", "5m")) or 300,
        log_path=os.path.expanduser(
            str(m.get("log_path", str(_HOUKAI_DIR / "maintenance.log")))
        ),
        state_path=os.path.expanduser(
            str(m.get("state_path", str(_HOUKAI_DIR / "maintenance.state.json")))
        ),
        pid_path=os.path.expanduser(
            str(m.get("pid_path", str(_HOUKAI_DIR / "maintenance.pid")))
        ),
        decay_rate=float(decay_cfg.get("decay_rate", 0.1)),
        min_score=float(decay_cfg.get("min_score", 0.05)),
        protect_types=tuple(decay_cfg.get("protect_types", ["procedural"])),
        frequency_weight=float(decay_cfg.get("frequency_weight", 0.0)),
        utility_weight=float(decay_cfg.get("utility_weight", 0.0)),
        min_cluster_size=int(reflect_cfg.get("min_cluster_size", 3)),
        reflect_apply=bool(reflect_cfg.get("apply", False)),
        summarizer=os.environ.get("AI_HOUKAI_SUMMARIZER")
            or reflect_cfg.get("summarizer") or None,
        reflect_consolidate=_resolve_consolidate(
            reflect_cfg.get("consolidate", "soft")
        ),
        autolink_apply=m.get("autolink", {}).get("apply") is True,
        links_reindex=bool(m.get("links_reindex", True)),
        backup_every=_resolve_interval(m.get("backup_every")),
        backup_keep=int(m.get("backup_keep", 7)),
        backup_dir=os.path.expanduser(str(m.get("backup_dir", _HOUKAI_DIR / "backups"))),
    )
