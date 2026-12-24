"""Best-effort removal of credentials from text about to be stored.

Pattern-based labelling, not a guarantee: it catches the shapes in
``data/secret_patterns.json`` and nothing else. Standard library only, so a
client hook can use it without loading the store.
"""

from __future__ import annotations

import functools
import re
import unicodedata

from ai_houkai.data import load

# Part of every ingest recipe: bump it when a pattern changes, so sources
# filed under the old patterns are filed again.
REDACTION_VERSION = 2


@functools.lru_cache(maxsize=1)
def _patterns() -> list[tuple[re.Pattern[str], str]]:
    return [(re.compile(p["pattern"]), p.get("keep", "") + f"[REDACTED:{p['kind']}]")
            for p in load("secret_patterns")]


def plain_view(text: str) -> tuple[str, list[int] | None]:
    """*text* as a reader sees it, and for each character of that the place in
    *text* it came from (``None`` when nothing changed).

    Full-width and other compatibility forms become the plain ones, and
    characters that take no room (zero-width spaces and joiners, the soft
    hyphen) are left out: an address written with either reads the same to a
    person and has to read the same here.
    """
    if text.isascii():
        return text, None
    chars: list[str] = []
    origin: list[int] = []
    for at, char in enumerate(text):
        if char.isascii():
            chars.append(char)
            origin.append(at)
        elif unicodedata.category(char) != "Cf":
            plain = unicodedata.normalize("NFKC", char)
            chars.append(plain)
            origin.extend([at] * len(plain))
    return "".join(chars), origin


def redact_secrets(text: str) -> tuple[str, bool]:
    """*text* with recognised secrets replaced, and whether any were.

    A secret is looked for in the text as a reader sees it (see
    :func:`plain_view`), and replaced whole in the text as it was written."""
    out = text
    if not text.isascii() and not any(p.search(plain_view(text)[0]) for p, _ in _patterns()):
        return text, False
    for pattern, replacement in _patterns():
        plain, origin = plain_view(out)
        if origin is None:
            out = pattern.sub(replacement, out)
            continue
        parts: list[str] = []
        at = 0
        for match in pattern.finditer(plain):
            if match.end() > match.start():
                parts += [out[at:max(at, origin[match.start()])], match.expand(replacement)]
                at = origin[match.end() - 1] + 1
        out = "".join(parts) + out[at:]
    return out, out != text
