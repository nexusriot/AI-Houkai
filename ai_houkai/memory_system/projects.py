"""Which project a memory belongs to: its ``project:<name>`` tags.

A memory without such a tag belongs to every project. That is what makes this
different from a scope, which never shows a row that does not name it.
"""

from __future__ import annotations

from typing import Any, Iterable

PROJECT_PREFIX = "project:"
MAX_PAGE = 5000              # how far a search looks past other projects' memories


def project_key(name: str) -> str:
    """*name* as it is compared: case does not count, and a comma, which a tag
    cannot hold, is the underscore it was stored as."""
    return name.strip().replace(",", "_").casefold()


def projects_of(tags: Iterable[str]) -> frozenset[str]:
    """The projects named in *tags*; empty for a memory that fits them all."""
    return frozenset(project_key(t[len(PROJECT_PREFIX):]) for t in tags
                     if t.startswith(PROJECT_PREFIX))


def in_project(tags: Iterable[str], project: str | None) -> bool:
    """Whether a memory with *tags* may be shown to *project* (``None``: any)."""
    if project is None:
        return True
    named = projects_of(tags)
    return not named or project_key(project) in named


def wider_page(res: Any, asked: int, project: str | None,
               min_cosine: float | None) -> int | None:
    """How many rows to ask for when a page of *asked* gave too few hits.

    Tags cannot be filtered inside the vector search, so in a store shared by
    many projects the others can fill the whole page. ``None`` when they did
    not, or when any further row is too far from the query.
    """
    rows = (res.get("metadatas") or [[]])[0]
    if project is None or asked >= MAX_PAGE or len(rows) < asked:
        return None
    if min_cosine is not None and 1.0 - max(res["distances"][0]) < min_cosine:
        return None
    if all(in_project(str(meta.get("tags", "")).split(","), project) for meta in rows):
        return None
    return min(asked * 4, MAX_PAGE)
