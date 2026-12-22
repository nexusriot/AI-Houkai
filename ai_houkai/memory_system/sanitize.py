"""Reduce an over-long recall query to the question it contains.

Agents paste whole prompts into the query argument. The embedding of a
2 000-character prompt is dominated by its boilerplate, and retrieval
collapses. The last question, or failing that the last sentence, is almost
always what was meant.

Pure and dependency-free. A query of ``SAFE_QUERY_CHARS`` characters or fewer
is never touched.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from typing import Any

SAFE_QUERY_CHARS = 200  # at or below: passthrough
MAX_QUERY_CHARS = 250   # hard cap on what is embedded
MIN_QUERY_CHARS = 10    # an extracted piece shorter than this is rejected

# Latin terminators need a following space ("v1.2" is not a sentence end);
# the CJK ones are written without one.
_SEGMENT_RE = re.compile(r"\n+|(?<=[.!?])\s+|(?<=[。！？])")


@dataclass(frozen=True)
class SanitizedQuery:
    """A cleaned query and how it was derived."""

    clean: str
    method: str  # passthrough | question_extraction | tail_sentence | tail_truncation
    original_length: int
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def remote_default() -> bool:
    """Whether the remote surfaces clean queries unless told otherwise.

    On, because it only changes queries that were already failing; an operator
    turns it off with ``AI_HOUKAI_SANITIZE_QUERY=0``.
    """
    return os.environ.get("AI_HOUKAI_SANITIZE_QUERY", "").strip().lower() not in (
        "0", "false", "no", "off")


def _fits(text: str) -> bool:
    return MIN_QUERY_CHARS <= len(text) <= MAX_QUERY_CHARS


def _tail(text: str) -> str:
    """The last ``MAX_QUERY_CHARS`` characters, without a split first word."""
    if len(text) <= MAX_QUERY_CHARS:
        return text
    tail = text[-MAX_QUERY_CHARS:]
    if not text[-MAX_QUERY_CHARS - 1].isspace() and not tail[0].isspace():
        # The cut landed inside a word: drop the fragment, unless that is all
        # there is (an unbroken blob, or a script written without spaces).
        gap = re.search(r"\s", tail)
        if gap is not None and len(tail) - gap.end() >= MIN_QUERY_CHARS:
            tail = tail[gap.end():]
    return tail.strip()


def sanitize_query(raw: str) -> SanitizedQuery:
    """Return the part of *raw* worth embedding (see the module docstring)."""
    text = raw.strip()
    if len(text) <= SAFE_QUERY_CHARS:
        return SanitizedQuery(text, "passthrough", len(raw), False)

    segments = [s.strip() for s in _SEGMENT_RE.split(text)]
    for segment in reversed(segments):
        if segment.endswith(("?", "？")) and _fits(segment):
            return SanitizedQuery(segment, "question_extraction", len(raw), True)

    # "Last line with MIN <= len <= MAX", not merely the last one: a trailing
    # signature or a stray bracket must not force a blind cut.
    for line in reversed(text.splitlines()):
        line = line.strip()
        if _fits(line):
            return SanitizedQuery(line, "tail_sentence", len(raw), line != text)

    clean = _tail(text)
    return SanitizedQuery(clean, "tail_truncation", len(raw), clean != text)
