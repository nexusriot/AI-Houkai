"""Shared argument validation for the store and its mixins."""

from __future__ import annotations

import math


def validate_choice(value: object, allowed: tuple[str, ...], param: str) -> None:
    """Raise ValueError naming the parameter and the allowed vocabulary."""
    if value not in allowed:
        raise ValueError(
            f"{param} must be one of: {', '.join(allowed)} — got {value!r}"
        )


def encodable(value: str, param: str) -> str:
    """*value*, unless it holds half of a surrogate pair: what is left of an
    emoji that a client cut in two. Neither the database nor an embedder takes
    that, and each said so in its own words."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{param} has a broken character at position {exc.start} "
                         f"(half of a surrogate pair)") from None
    return value


def finite(value: float, param: str) -> float:
    """*value* as a float. NaN passes every range check, being neither below
    nor above anything, and JSON as Python reads it can carry one."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{param} must be a finite number — got {value!r}")
    return number


def unit(value: float, param: str = "importance") -> float:
    """*value* clamped to [0, 1]."""
    number = float(value)
    if math.isnan(number):
        raise ValueError(f"{param} must be a number — got {value!r}")
    return max(0.0, min(1.0, number))


def same_number(stored: float, written: float) -> bool:
    """Whether *stored* is *written*, read back. Chroma can return a float with
    its last digit changed."""
    return math.isclose(stored, written, rel_tol=1e-15)
