"""Named sets of recall options, so a caller need not know the knobs.

A preset only fills in what the caller left out: anything passed beside it
wins. It holds options that were measured together on the eval fixture
(DESIGN.md §28) and nothing else, so each name stands for a known trade.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .models import ExpandSpec
from .validate import validate_choice

__all__ = ["RECALL_PRESETS", "RecallPreset", "apply_preset", "preset_expand"]


@dataclass(frozen=True)
class RecallPreset:
    """What one name stands for. Every preset ranks with ``mode``."""
    summary: str
    mode: str = "hybrid"
    expand: ExpandSpec | None = None
    confident: bool = False             # min_confidence at the store's answer_threshold


RECALL_PRESETS: dict[str, RecallPreset] = {
    "linked": RecallPreset(
        "also find answers one link away from what the question matches",
        expand=ExpandSpec(rels=("related", "derived_from", "refines", "example_of"),
                          rerank=True, lift=True)),
    "confident": RecallPreset(
        "return nothing unless the results are likely to answer the question",
        confident=True),
}


def _preset(name: str) -> RecallPreset:
    validate_choice(name, tuple(RECALL_PRESETS), "preset")
    return RECALL_PRESETS[name]


def preset_expand(name: str | None, fields: dict[str, Any]) -> ExpandSpec:
    """The expansion of a preset with single *fields* changed, so that asking
    for another ``cap`` does not lose the relations it follows."""
    base = _preset(name).expand if name is not None else None
    return replace(base or ExpandSpec(), **fields)


def apply_preset(
    name: str, *, mode: str | None, expand: ExpandSpec | None,
    min_confidence: float | None, answer_threshold: float | None,
) -> tuple[str, ExpandSpec | None, float | None]:
    """``(mode, expand, min_confidence)`` with the gaps filled in."""
    preset = _preset(name)
    if preset.confident and min_confidence is None:
        if answer_threshold is None:
            raise ValueError(
                f"preset {name!r} needs an answer_threshold, and none is known for this "
                "embedder: set one (`houkai eval confidence` finds it) or pass min_confidence")
        min_confidence = answer_threshold
    return mode or preset.mode, expand or preset.expand, min_confidence
