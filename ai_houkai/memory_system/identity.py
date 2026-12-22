"""Which embedding model a collection's vectors came from.

Vectors from two models are not comparable, and nothing in ChromaDB records
which one wrote them: a store reopened under another model fails on a
dimension error deep inside the query path or, when the widths happen to
match, silently ranks by noise. The record lives in a sidecar beside the
store so it survives the collection being recreated by a rebuild and can be
inspected with a text editor.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from ai_houkai.sidecar import read_json, store_key, store_parent, write_json

log = logging.getLogger(__name__)

IDENTITY_VERSION = 1


class EmbedderMismatchError(RuntimeError):
    """The configured embedder is not the one that wrote this collection."""


@dataclass(frozen=True)
class EmbedderRecord:
    identity: str
    dimension: int
    # False when the identity is only a function or class name, which says
    # nothing about the vector space; such records compare by dimension.
    named: bool = True


def record_path(store_path: str | Path, collection: str) -> Path:
    key = store_key(store_path, collection)
    return store_parent(store_path) / f"embedder.{key}.json"


def _parse(data: dict | None) -> EmbedderRecord | None:
    if not data:
        return None
    identity, dim = data.get("identity"), data.get("dimension")
    if not isinstance(identity, str) or not isinstance(dim, int) or isinstance(dim, bool):
        return None
    return EmbedderRecord(identity, dim, bool(data.get("named", True)))


def load_record(store_path: str | Path, collection: str) -> EmbedderRecord | None:
    """The record for this exact store and collection, or ``None``."""
    return _parse(read_json(record_path(store_path, collection)))


def save_record(store_path: str | Path, collection: str,
                record: EmbedderRecord) -> None:
    """Write the record. Best effort: a read-only directory must not turn a
    successful memory write into a failure."""
    path = record_path(store_path, collection)
    try:
        write_json(path, {
            "version": IDENTITY_VERSION,
            "collection": collection,
            "store": os.path.realpath(os.path.expanduser(str(store_path))),
            "identity": record.identity,
            "named": record.named,
            "dimension": record.dimension,
            "recorded_at": time.time(),
        })
    except OSError as exc:
        log.warning("could not record the embedder identity in %s: %s", path, exc)


def find_moved_record(store_path: str | Path, collection: str) -> EmbedderRecord | None:
    """A record left by this store under its previous path, if unambiguous.

    The file name is keyed by the store's real path, so a store that was moved
    or restored from a backup arrives with a record nobody looks up. Exactly
    one candidate for the same collection may be adopted. A record whose own
    store still exists beside this one belongs to that sibling, not to us.
    """
    parent = store_parent(store_path)
    own = record_path(store_path, collection)
    found: list[EmbedderRecord] = []
    for path in sorted(parent.glob("embedder.*.json")):
        if path == own:
            continue
        data = read_json(path)
        if not data or data.get("collection") != collection:
            continue
        origin = data.get("store")
        if isinstance(origin, str) and origin:
            sibling = Path(origin)
            if sibling.parent == parent and sibling.exists():
                continue
        record = _parse(data)
        if record is not None:
            found.append(record)
    return found[0] if len(found) == 1 else None


def copy_record(store_path: str | Path, src: str, dst: str) -> None:
    """Carry the record along when a collection's vectors are copied."""
    record = load_record(store_path, src)
    if record is not None:
        save_record(store_path, dst, record)


def delete_record(store_path: str | Path, collection: str) -> None:
    record_path(store_path, collection).unlink(missing_ok=True)
