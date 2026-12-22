"""Shared argument validation for the store and its mixins."""

from __future__ import annotations


def validate_choice(value: object, allowed: tuple[str, ...], param: str) -> None:
    """Raise ValueError naming the parameter and the allowed vocabulary."""
    if value not in allowed:
        raise ValueError(
            f"{param} must be one of: {', '.join(allowed)} — got {value!r}"
        )
