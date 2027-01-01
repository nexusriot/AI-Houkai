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

from ai_houkai.crypto import read_key
from ai_houkai.maintenance.durations import parse_duration
from ai_houkai.privacy import PRIVACY_ENV, check_kinds, check_mode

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


def load_corecall() -> dict[str, bool]:
    """Whether recalls count which memories appear together, as an argument
    for ``MemoryStore``. Off unless asked for: it writes on a read."""
    env = os.environ.get("AI_HOUKAI_CORECALL")
    if env:
        return {"corecall": env.lower() in ("1", "true", "yes", "on")}
    raw: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            raw = tomllib.load(f)
    return {"corecall": raw.get("corecall") is True}


# What `gap_resolve = true` means; the store's own default (gaps.GAP_THRESHOLD),
# repeated here so that reading the configuration loads no store.
GAP_RESOLVE_DEFAULT = 0.65
GAP_MISS_DEFAULT = 0.3


def load_experimental() -> dict[str, Any]:
    """The experimental switches, as arguments for ``MemoryStore``: whether a
    gap is closed by itself when its answer is stored, whether one is opened
    by itself when a recall finds nothing close, and whether the store learns
    from what an agent does with a result. All off unless asked for.

    ``gap_resolve`` and ``gap_on_miss`` are ``true`` (the default similarity)
    or the similarity itself; ``AI_HOUKAI_GAP_RESOLVE``,
    ``AI_HOUKAI_GAP_ON_MISS`` and ``AI_HOUKAI_IMPLICIT_FEEDBACK`` override the
    config file."""
    raw: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            raw = tomllib.load(f)
    truthy = ("1", "true", "yes", "on")
    gap: Any = raw.get("gap_resolve")
    env = os.environ.get("AI_HOUKAI_GAP_RESOLVE")
    if env:
        try:
            gap = env.lower() in truthy or float(env)
        except ValueError:
            gap = False     # "off", "no": not a way to agree
    if gap is True:
        threshold: float | None = GAP_RESOLVE_DEFAULT
    elif isinstance(gap, (int, float)) and not isinstance(gap, bool) and gap != 0:
        # Said here, where the setting has a name: the store would refuse it
        # at every start, in words about an argument nobody wrote.
        if not 0 < gap <= 1:
            raise ValueError("gap_resolve (AI_HOUKAI_GAP_RESOLVE) must be true, or a similarity "
                             f"above 0 and at most 1, got {gap!r}")
        threshold = float(gap)
    else:
        threshold = None
    miss: Any = raw.get("gap_on_miss")
    env = os.environ.get("AI_HOUKAI_GAP_ON_MISS")
    if env:
        try:
            miss = env.lower() in truthy or float(env)
        except ValueError:
            miss = False
    if miss is True:
        floor: float | None = GAP_MISS_DEFAULT
    elif isinstance(miss, (int, float)) and not isinstance(miss, bool) and miss != 0:
        if not 0 < miss <= 1:
            raise ValueError("gap_on_miss (AI_HOUKAI_GAP_ON_MISS) must be true, or a similarity "
                             f"above 0 and at most 1, got {miss!r}")
        floor = float(miss)
    else:
        floor = None
    env = os.environ.get("AI_HOUKAI_IMPLICIT_FEEDBACK")
    implicit = env.lower() in truthy if env else raw.get("implicit_feedback") is True
    return {"gap_threshold": threshold, "gap_on_miss": floor, "implicit_feedback": implicit}


def load_answer() -> dict[str, float | None]:
    """The confidence from which a question counts as answered, as an argument
    for ``MemoryStore``; None leaves it to what is known of the embedder."""
    value: Any = os.environ.get("AI_HOUKAI_ANSWER_THRESHOLD") or None
    if value is None and _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            value = tomllib.load(f).get("answer_threshold")
    if value is None:
        return {"answer_threshold": None}
    try:
        number = -1.0 if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        number = -1.0
    if not 0 <= number <= 1:
        raise ValueError("answer_threshold (AI_HOUKAI_ANSWER_THRESHOLD) must be a number "
                         f"from 0 to 1, got {value!r}")
    return {"answer_threshold": number}


def load_privacy() -> dict[str, Any]:
    """The privacy tier and the encryption key, as arguments for
    ``MemoryStore``. ``AI_HOUKAI_PRIVACY`` and ``AI_HOUKAI_PII_KINDS`` (comma
    separated) override ``privacy`` and ``pii_kinds`` in the config file. The
    key is never read from the config file itself: ``AI_HOUKAI_KEY``,
    ``AI_HOUKAI_KEY_FILE``, or ``key_file`` naming a file that holds it."""
    raw: dict = {}
    if _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            raw = tomllib.load(f)
    mode = os.environ.get(PRIVACY_ENV) or raw.get("privacy") or "off"
    if not isinstance(mode, str):
        raise ValueError(f"privacy must be one of: off, tag, redact — got {mode!r}")
    kinds: Any = os.environ.get("AI_HOUKAI_PII_KINDS")
    if kinds:
        kinds = [k.strip() for k in kinds.split(",") if k.strip()]
    else:
        kinds = raw.get("pii_kinds")
        if kinds is not None and not (isinstance(kinds, list)
                                      and all(isinstance(k, str) for k in kinds)):
            raise ValueError("pii_kinds must be a list of kinds")
    key_file = raw.get("key_file")
    if key_file is not None and not isinstance(key_file, str):
        raise ValueError("key_file must be a path")
    return {"privacy": check_mode(mode.strip().lower()),
            "pii_kinds": None if kinds is None else list(check_kinds(kinds)),
            "encryption_key": read_key(key_file=key_file)}


def load_code() -> dict[str, str | None]:
    """The checkout memories are tied to, as an argument for ``MemoryStore``:
    ``AI_HOUKAI_CODE_ROOT``, or ``code_root`` in the config file."""
    root: Any = os.environ.get("AI_HOUKAI_CODE_ROOT")
    if not root and _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            root = tomllib.load(f).get("code_root")
    if root and not isinstance(root, str):
        raise ValueError("code_root must be a path")
    return {"code_root": os.path.expanduser(root) if root else None}


def load_sync() -> str | None:
    """The folder this store is synced through: ``AI_HOUKAI_SYNC_DIR``, or
    ``dir`` under ``[sync]`` in the config file. ``None`` for not at all."""
    folder: Any = os.environ.get("AI_HOUKAI_SYNC_DIR")
    if not folder and _CONFIG_FILE.exists():
        with open(_CONFIG_FILE, "rb") as f:
            folder = tomllib.load(f).get("sync", {}).get("dir")
    if folder and not isinstance(folder, str):
        raise ValueError("[sync] dir must be a path")
    return os.path.expanduser(folder) if folder else None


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
