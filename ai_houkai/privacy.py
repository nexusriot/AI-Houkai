"""Finding personal data in text about to be stored, and taking it out.

Pattern-based and best-effort, like :mod:`ai_houkai.redact`: it catches the
shapes in ``data/pii_patterns.json``, checked where a check exists (Luhn for
card numbers, mod 97 for IBANs), and nothing else. A name, an address or a
number written out in words passes through, and so does an address spelled
``name (at) host``. Standard library only, so a client
hook can use it without loading the store.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Callable, Collection, Iterable

from ai_houkai.data import load
from ai_houkai.redact import plain_view, redact_secrets

PRIVACY_MODES = ("off", "tag", "redact")
PRIVACY_ENV = "AI_HOUKAI_PRIVACY"
# Credentials are one kind here, whatever their shape; see redact.py.
SECRET = "secret"
PII_TAG = "pii:"


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def _mod97(value: str) -> bool:
    compact = value.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    moved = compact[4:] + compact[:4]
    return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1


def _phone(value: str) -> bool:
    return 8 <= sum(c.isdigit() for c in value) <= 15


_CHECKS: dict[str, Callable[[str], bool]] = {"luhn": _luhn, "mod97": _mod97, "phone": _phone}


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int


@functools.lru_cache(maxsize=1)
def _patterns() -> tuple[tuple[str, re.Pattern[str], Callable[[str], bool] | None, bool], ...]:
    return tuple((p["kind"], re.compile(p["pattern"]), _CHECKS.get(p.get("check", "")),
                  bool(p.get("optional"))) for p in load("pii_patterns"))


@functools.lru_cache(maxsize=1)
def all_kinds() -> tuple[str, ...]:
    """Every kind that can be asked for, credentials included."""
    return (*dict.fromkeys(kind for kind, *_ in _patterns()), SECRET)


@functools.lru_cache(maxsize=1)
def default_kinds() -> tuple[str, ...]:
    """What is looked for unless told otherwise. An IP address is left out:
    notes about machines are full of them."""
    return (*dict.fromkeys(k for k, _, _, optional in _patterns() if not optional), SECRET)


def check_kinds(kinds: Iterable[str] | None) -> tuple[str, ...]:
    """*kinds* as a tuple, the defaults for ``None``; ValueError on an unknown one."""
    if kinds is None:
        return default_kinds()
    if isinstance(kinds, str):
        raise ValueError("pii_kinds must be a list of kinds, not one string")
    chosen = tuple(dict.fromkeys(kinds))
    unknown = [k for k in chosen if k not in all_kinds()]
    if unknown:
        raise ValueError(f"unknown PII kind(s): {', '.join(map(repr, unknown))} "
                         f"(known: {', '.join(all_kinds())})")
    return chosen


def check_mode(mode: str) -> str:
    if mode not in PRIVACY_MODES:
        raise ValueError(f"privacy must be one of: {', '.join(PRIVACY_MODES)} — got {mode!r}")
    return mode


def find_pii(text: str, kinds: Collection[str] | None = None) -> list[Finding]:
    """Where personal data sits in *text*, left to right and never overlapping.
    Credentials are not located here; :func:`pii_kinds` and :func:`redact_pii`
    cover them."""
    wanted = default_kinds() if kinds is None else kinds
    plain, origin = plain_view(text)
    found: list[Finding] = []
    for kind, pattern, check, _ in _patterns():
        if kind not in wanted:
            continue
        for match in pattern.finditer(plain):
            if check is None or check(match[0]):
                start, end = match.span()
                if origin is not None:
                    start, end = origin[start], origin[end - 1] + 1
                found.append(Finding(kind, start, end))
    # The earliest wins, then the longest; a later one inside it is dropped.
    found.sort(key=lambda f: (f.start, f.start - f.end))
    kept: list[Finding] = []
    for finding in found:
        if not kept or finding.start >= kept[-1].end:
            kept.append(finding)
    return kept


def redact_pii(text: str, kinds: Collection[str] | None = None) -> tuple[str, list[str]]:
    """*text* with what was found replaced by ``[REDACTED:<kind>]``, and the
    kinds replaced, in order of first appearance. Redacting twice changes
    nothing more."""
    wanted = default_kinds() if kinds is None else kinds
    seen: list[str] = []
    if SECRET in wanted:
        text, had_secret = redact_secrets(text)
        if had_secret:
            seen.append(SECRET)
    parts: list[str] = []
    at = 0
    for finding in find_pii(text, wanted):
        parts += [text[at:finding.start], f"[REDACTED:{finding.kind}]"]
        at = finding.end
        if finding.kind not in seen:
            seen.append(finding.kind)
    return "".join(parts) + text[at:], seen


def pii_kinds(text: str, kinds: Collection[str] | None = None) -> list[str]:
    """The kinds of personal data *text* holds, without changing it."""
    return redact_pii(text, kinds)[1]

