"""Clearing the unused room in Chroma's vector index files.

A new index is written with room for a hundred vectors and none in it, and
that room is whatever the process had in memory when it was allocated: pieces
of database pages, of texts before they were redacted, of anything else the
process knows. Until there are enough vectors for a first real save, every
process that opens the store writes it anew, a read-only one too. So the room
is cleared after every write of these files, while the index is still locked
(see :mod:`.freshness`).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

Saves = frozenset[tuple[str, int]]   # index directories, and when each was last saved

_CHUNK = 1024 * 1024


def index_saves(directory: str | Path) -> Saves:
    """When each index under *directory* was last written. The header goes with
    every save, and clearing leaves it alone."""
    found = set()
    try:
        for entry in os.scandir(directory):
            try:
                found.add((entry.name, os.stat(
                    os.path.join(entry.path, "header.bin")).st_mtime_ns))
            except OSError:
                pass  # not an index
    except OSError:
        pass
    return frozenset(found)


def _clear(path: Path, start: int) -> bool:
    """Zero *path* from *start* on; whether there was anything to zero."""
    changed = False
    with open(path, "r+b") as f:
        f.seek(start)
        while chunk := f.read(_CHUNK):
            if chunk.strip(b"\0"):
                f.seek(-len(chunk), os.SEEK_CUR)
                f.write(bytes(len(chunk)))
                changed = True
    return changed


def scrub_index_slack(directory: Path) -> int:
    """Zero the unused space of the index files under *directory*; returns how
    many files were changed. The caller holds the index lock: a save meanwhile
    could fill the space that is being zeroed.

    Only a file whose header and size agree with the layout known here is
    touched.
    """
    cleaned = 0
    for header in directory.rglob("header.bin"):
        try:
            head = header.read_bytes()
            if len(head) < 36:
                continue
            version, _, room, used, each = struct.unpack_from("<IQQQQ", head)
            if version != 1 or not each or used > room:
                continue
            # The vectors, and beside them one 4-byte count per slot, which is
            # allocated the same way and holds the same leftovers.
            for name, width in (("data_level0.bin", each), ("length.bin", 4)):
                data = header.with_name(name)
                if data.is_file() and data.stat().st_size == room * width:
                    cleaned += _clear(data, used * width)
        except (OSError, struct.error):
            continue
    return cleaned
