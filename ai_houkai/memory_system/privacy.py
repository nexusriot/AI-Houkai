"""The privacy tier: what the store does about personal data in what it is
given. ``off`` (the default) does nothing, ``tag`` marks a memory with what it
holds, ``redact`` stores a placeholder in place of the value.

Redaction happens before anything is embedded, journaled or written, so the
value reaches nothing on disk. It is pattern-based and best-effort
(:mod:`ai_houkai.privacy`), and it reads a memory's text, a fact's object and a
question kept with feedback: not tags, sources, entity names or ids.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Collection, Iterable

from ai_houkai.privacy import (PII_TAG, check_kinds, check_mode, pii_kinds, redact_pii)

from .models import content_hash


class PrivacyMixin:
    """The privacy tier, mixed into :class:`MemoryStore`."""

    def _init_privacy(self, mode: str, kinds: Iterable[str] | None) -> None:
        self._privacy = check_mode(mode)
        self._pii_kinds: Collection[str] = check_kinds(kinds)

    @property
    def privacy(self) -> str:
        """``off``, ``tag`` or ``redact``."""
        return self._privacy

    def _as_stored(self, text: str) -> str:
        """*text* as this store would keep it."""
        if self._privacy != "redact":
            return text
        return redact_pii(text, self._pii_kinds)[0]

    def _private(self, text: str, tags: list[str]) -> tuple[str, list[str]]:
        """*text* and *tags* as they are to be stored."""
        if self._privacy == "off":
            return text, tags
        if self._privacy == "redact":
            text, kinds = redact_pii(text, self._pii_kinds)
        else:
            kinds = pii_kinds(text, self._pii_kinds)
        marks = [PII_TAG + kind for kind in kinds if PII_TAG + kind not in tags]
        return text, [*tags, *marks] if marks else tags

    def _private_row(self, row: dict[str, Any]) -> None:
        """The same for a row read from an archive, in place. A row whose text
        changes loses its vector, which was made from the text as it was."""
        text, meta = row.get("text"), row.get("meta")
        if self._privacy == "off" or not isinstance(text, str) or not isinstance(meta, dict):
            return
        tags = meta.get("tags")
        anchors = meta.get("anchors")
        if isinstance(anchors, list) and all(isinstance(a, dict) for a in anchors):
            meta["anchors"] = self._anchors_private(anchors)
        new, new_tags = self._private(text, list(tags) if isinstance(tags, list) else [])
        if new_tags and (isinstance(tags, list) or tags is None):
            meta["tags"] = new_tags
        if new != text:
            row["text"] = new
            if "text" in meta:
                meta["text"] = new
            meta["content_hash"] = content_hash(new.strip())
            row.pop("vector", None)

    def pii_scan(self, *, limit: int = 50, kinds: Iterable[str] | None = None) -> dict[str, Any]:
        """Which memories hold personal data, by the kinds this store looks
        for (or *kinds*). Reads only; a value is never returned, only where it
        is and of what kind.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        wanted = self._pii_kinds if kinds is None else check_kinds(kinds)
        counts: Counter[str] = Counter()
        found: list[dict[str, Any]] = []
        scanned = 0
        for mem in self._get_all_memories():
            scanned += 1
            held = pii_kinds(mem.text, wanted)
            if not held:
                continue
            counts.update(held)
            found.append({"id": mem.id, "kinds": held})
        return {"mode": self._privacy, "kinds": list(wanted), "scanned": scanned,
                "with_pii": len(found), "by_kind": dict(sorted(counts.items())),
                "memories": found[:limit], "truncated": len(found) > limit}
