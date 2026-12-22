"""Fold over an append-only file without reading it all each time.

A byte offset alone is not enough: a client may rewrite the end of a transcript
in place. The cursor therefore stores a hash of the bytes just before its
offset and checks it on every use; anything that does not match means starting
again from the beginning, so the answer is slow rather than wrong.

Standard library only.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable

from ai_houkai.sidecar import read_json, write_json

ANCHOR_BYTES = 4096

Fold = Callable[[dict[str, Any], bytes], None]


@dataclass
class Cursor:
    recipe: str                 # names the fold and its version
    offset: int = 0             # bytes consumed; always at a line boundary
    anchor_sha256: str = ""     # hash of the bytes ending at `offset`
    anchor_len: int = 0
    dev: int = 0
    ino: int = 0
    size: int = 0
    state: dict[str, Any] = field(default_factory=dict)


def _anchor(f: BinaryIO, offset: int) -> tuple[str, int]:
    length = min(offset, ANCHOR_BYTES)
    f.seek(offset - length)
    return hashlib.sha256(f.read(length)).hexdigest(), length


def _reason_to_rescan(f: BinaryIO, st: os.stat_result, cursor: Cursor,
                      recipe: str) -> str | None:
    if cursor.recipe != recipe:
        return "rescan_recipe"
    if (cursor.dev, cursor.ino) != (st.st_dev, st.st_ino):
        return "rescan_inode"
    if st.st_size < cursor.offset:
        return "rescan_shrunk"
    if _anchor(f, cursor.offset) != (cursor.anchor_sha256, cursor.anchor_len):
        return "rescan_anchor"
    return None


def advance(path: str | Path, cursor: Cursor | None, fold: Fold, *,
            recipe: str) -> tuple[Cursor, str]:
    """Feed *fold* the complete lines added since *cursor*.

    Returns the new cursor and ``ok``, or the reason everything was read again.
    An unfinished last line is left for the next call.
    """
    with open(path, "rb") as f:
        st = os.fstat(f.fileno())
        outcome = "ok"
        if cursor is not None:
            why = _reason_to_rescan(f, st, cursor, recipe)
            if why is not None:
                cursor, outcome = None, why
        offset = cursor.offset if cursor else 0
        state = dict(cursor.state) if cursor else {}
        f.seek(offset)
        for line in f:
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            fold(state, line)
        digest, length = _anchor(f, offset)
    return Cursor(recipe, offset, digest, length, st.st_dev, st.st_ino,
                  st.st_size, state), outcome


def load_cursor(path: Path) -> Cursor | None:
    raw = read_json(path)
    try:
        return None if raw is None else Cursor(**raw)
    except TypeError:
        return None


def save_cursor(path: Path, cursor: Cursor) -> None:
    write_json(path, asdict(cursor))
