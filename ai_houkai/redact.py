"""Best-effort removal of credentials from text about to be stored.

Pattern-based labelling, not a guarantee: it catches the shapes in
``data/secret_patterns.json`` and nothing else. Standard library only, so a
client hook can use it without loading the store.
"""

from __future__ import annotations

import functools
import re

from ai_houkai.data import load

# Part of every ingest recipe: bump it when a pattern changes, so sources
# filed under the old patterns are filed again.
REDACTION_VERSION = 1


@functools.lru_cache(maxsize=1)
def _patterns() -> list[tuple[re.Pattern[str], str]]:
    return [(re.compile(p["pattern"]), p.get("keep", "") + f"[REDACTED:{p['kind']}]")
            for p in load("secret_patterns")]


def redact_secrets(text: str) -> tuple[str, bool]:
    """*text* with recognised secrets replaced, and whether any were."""
    out = text
    for pattern, replacement in _patterns():
        out = pattern.sub(replacement, out)
    return out, out != text
