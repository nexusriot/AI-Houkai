"""Chunking for bulk ingestion (`houkai ingest`).

``chunk_text()`` splits free-form text (notes, markdown, transcripts)
into memory-sized chunks:

1. Split on blank lines into paragraphs.
2. A markdown heading is glued to the paragraph that follows it, so the
   stored memory keeps its context ("## Deploy\\nUse make release").
3. Paragraphs longer than ``max_chars`` are re-split on sentence
   boundaries and greedily re-packed up to ``max_chars``.
4. Blocks shorter than ``min_chars`` are dropped (separators, stray
   list bullets, noise). A short *fragment* of a split paragraph is folded
   into a neighbour instead, because it is content rather than noise.

``chunk_exchanges()`` splits a conversation instead: one chunk per question
and its answer, so a retrieved chunk always shows what was asked.

Deterministic and dependency-free; embedding and storage happen in
:mod:`ai_houkai.memory_system.sources`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from ai_houkai.redact import REDACTION_VERSION
from ai_houkai.transcripts import Turn, quoted_turns

# Part of every recipe: bump it when a chunker or parser change moves a chunk
# boundary, and every source is chunked again on its next ingest.
INGEST_VERSION = 1

CHUNKERS: tuple[str, ...] = ("markdown", "exchange")
DEFAULT_MAX_CHARS = {"markdown": 500, "exchange": 800}
# How much of the question a continuation chunk repeats.
CONTINUATION_CHARS = 80

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_HEADING = re.compile(r"^#{1,6}\s+\S")


# A "sentence" longer than this many times max_chars is not one a reader would
# recognise (a minified blob, a base64 dump, 100k chars with no full stop) and
# is broken at word boundaries instead of being kept whole.
RUNAWAY_FACTOR = 4


def _break_runaway(sent: str, max_chars: int) -> list[str]:
    """*sent* unchanged unless it is over RUNAWAY_FACTOR × max_chars; then
    pieces of at most max_chars, split at whitespace where possible (a single
    word longer than max_chars is sliced)."""
    if len(sent) <= max_chars * RUNAWAY_FACTOR:
        return [sent]
    pieces: list[str] = []
    current = ""
    for word in sent.split():
        while len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _split_long(paragraph: str, max_chars: int, min_chars: int) -> list[str]:
    """Greedily pack sentences into chunks of at most max_chars.

    Fragments below *min_chars* are folded into a neighbour rather than left for
    the caller's noise filter to delete. Greedy packing leaves a short fragment
    whenever the next sentence will not fit, and that fragment is the tail (or
    head) of a real paragraph — content, not a separator. ``max_chars`` is
    already a soft target, since a single over-long sentence is kept whole, so
    growing a chunk is the lesser evil against silently losing text.
    """
    sentences = [piece for sent in _SENTENCE_SPLIT.split(paragraph)
                 for piece in _break_runaway(sent.strip(), max_chars)]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            chunks.append(current)
            current = sent
    if current:
        chunks.append(current)

    # A single sentence longer than max_chars is kept whole — splitting
    # mid-sentence would destroy the embedding's meaning.
    if min_chars <= 0 or len(chunks) < 2:
        return chunks

    folded: list[str] = []
    for chunk in chunks:
        if folded and len(chunk) < min_chars:
            folded[-1] = f"{folded[-1]} {chunk}"
        else:
            folded.append(chunk)
    # A runt in first position has no predecessor to join, so fold it forward.
    if len(folded) > 1 and len(folded[0]) < min_chars:
        folded[1] = f"{folded[0]} {folded[1]}"
        folded.pop(0)
    return folded


def chunk_text(
    text: str,
    *,
    max_chars: int = 500,
    min_chars: int = 30,
) -> list[str]:
    """Split *text* into memory-sized chunks (see module docstring)."""
    normalized = text.replace("\r\n", "\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", normalized)]
    blocks = [b for b in blocks if b]

    # Glue headings onto the following block.
    merged: list[str] = []
    pending_heading: str | None = None
    for block in blocks:
        if _HEADING.match(block) and "\n" not in block:
            pending_heading = (
                f"{pending_heading}\n{block}" if pending_heading else block
            )
            continue
        if pending_heading:
            block = f"{pending_heading}\n{block}"
            pending_heading = None
        merged.append(block)
    if pending_heading:
        merged.append(pending_heading)

    chunks: list[str] = []
    for block in merged:
        if len(block) <= max_chars:
            chunks.append(block)
        else:
            chunks.extend(_split_long(block, max_chars, min_chars))

    return [c for c in chunks if len(c) >= min_chars]


@dataclass(frozen=True)
class ChunkSpec:
    """One chunk to file."""
    text: str
    created_at: float | None = None   # authored time; None → now
    user_text: str | None = None      # the user's own words in it; None → all of it


def chunk_hash(text: str) -> str:
    """Hash of the exact chunk text. Unlike ``content_hash`` it keeps case and
    whitespace, so an edit of only those is still seen as a change."""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:32]


def recipe_hash(**shape: Any) -> str:
    """Hash of everything that decides what a source's chunks look like."""
    shape.update(ingest=INGEST_VERSION, redaction=REDACTION_VERSION)
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()[:16]


def _split_window(text: str, first: int, rest: int) -> list[tuple[int, int]]:
    """(start, end) slices covering *text* exactly, cut after the last
    whitespace in the back half of each window."""
    spans, start, room = [], 0, first
    while len(text) - start > room:
        end = start + room
        cut = next((i + 1 for i in range(end - 1, start + room // 2 - 1, -1)
                    if text[i].isspace()), end)
        spans.append((start, cut))
        start, room = cut, rest
    spans.append((start, len(text)))
    return spans


def chunk_exchanges(
    turns: Sequence[Turn],
    *,
    max_chars: int = DEFAULT_MAX_CHARS["exchange"],
    min_chars: int = 30,
) -> tuple[list[ChunkSpec], bool]:
    """Chunk a conversation by exchange: a user turn and the replies to it.

    An exchange over *max_chars* is sliced without losing text, and each later
    slice opens with the start of the question. One under *min_chars* joins the
    chunk before it when it fits. Returns the chunks and whether any slice was
    given that repeated opening.
    """
    units: list[list[Turn]] = []
    for turn in turns:
        if turn.role == "user" or not units:
            units.append([])
        units[-1].append(turn)

    chunks: list[ChunkSpec] = []
    continued = False
    for unit in units:
        asked = unit[0].text if unit[0].role == "user" else ""
        quoted = "\n".join(f"> {line}" if line else ">" for line in asked.split("\n")) \
            if asked else ""
        replies = "\n\n".join(t.text for t in unit[1 if asked else 0:])
        body = "\n\n".join(p for p in (quoted, replies) if p)
        ts = unit[0].ts
        if len(body) < min_chars and chunks and \
                len(chunks[-1].text) + 2 + len(body) <= max_chars:
            last = chunks[-1]
            chunks[-1] = ChunkSpec(f"{last.text}\n\n{body}", last.created_at,
                                   f"{last.user_text}\n{quoted}")
            continue
        flat = " ".join(asked.split())
        lead = f"> {flat[:CONTINUATION_CHARS].rstrip()}… (cont.)\n\n" if asked else ""
        room = max(max_chars - len(lead), max_chars // 2, 1)
        for start, end in _split_window(body, max(max_chars, 1), room):
            text = body[start:end]
            if not text.strip():
                continue
            if start and lead:
                continued = True
                text = lead + text
            chunks.append(ChunkSpec(text, ts, body[start:min(end, len(quoted))]))
    return chunks, continued


def chunk_source(text: str, chunker: str, *, max_chars: int,
                 min_chars: int) -> list[ChunkSpec]:
    """Split plain *text* with the named chunker."""
    if chunker == "exchange":
        return chunk_exchanges(quoted_turns(text), max_chars=max_chars,
                               min_chars=min_chars)[0]
    return [ChunkSpec(c) for c in chunk_text(text, max_chars=max_chars,
                                             min_chars=min_chars)]
