"""Propose links between memories that mention the same names.

A name in two memories is weak evidence that they belong together, and most
of the work here is refusing it: names that are everywhere, single shared
names that are not rare, and a budget per memory so no node becomes a hub.

A link on a row carries no origin, so what was linked here is also recorded in
a sidecar. Losing that file loses only the distinction.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ai_houkai.sidecar import read_json, store_key, store_parent, write_json

from .cards import CARD_TAG
from .entities import entity_key

if TYPE_CHECKING:
    from .store import Memory

__all__ = ["AutolinkMixin", "StalePlanError"]

AUTOLINK_ACTOR = "autolink"
MAX_LINKS = 200
MAX_PER_MEMORY = 3
UBIQUITY_SHARE = 0.05
UBIQUITY_FLOOR = 8
STRONG_DF = 3            # one shared name is enough when at most this many mention it
PAIRING_LIMIT = 50       # memories per name whose pairs are considered
PREVIEW_CHARS = 100


class StalePlanError(ValueError):
    """The store changed after the plan was made."""


def autolinks_path(store_path: str | Path, collection: str) -> Path:
    return store_parent(store_path) / f"autolinks.{store_key(store_path, collection)}.json"


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _fingerprint(keys: Mapping[str, Mapping[str, str]]) -> str:
    rows = sorted((mid, sorted(names)) for mid, names in keys.items())
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


class AutolinkMixin:
    """Link proposals from shared entities, mixed into :class:`MemoryStore`."""

    def plan_autolinks(self, *, max_links: int = MAX_LINKS,
                       max_per_memory: int = MAX_PER_MEMORY) -> dict[str, Any]:
        """Propose ``related`` links; changes nothing.

        Memories need entities first: ``MemoryStore(entity_fn=…)`` or
        :meth:`backfill_entities`. *max_per_memory* counts the links applied
        from earlier plans, so repeating the cycle converges.
        """
        if max_links < 0 or max_per_memory < 0:
            raise ValueError("max_links and max_per_memory must be >= 0")
        mems, keys = self._autolink_nodes()
        weight, shared = self._shared_names(mems, keys)

        linked: set[tuple[str, str]] = set()
        connected: set[str] = set()
        for mem in mems.values():
            for lnk in mem.links:
                linked.add(_pair(mem.id, lnk.to))
                connected.update((mem.id, lnk.to))
        used: Counter[str] = Counter()
        for edge in self._live_autolinks(mems):
            used.update((edge["src"], edge["dst"]))

        ranked = sorted((p for p in weight if p not in linked),
                        key=lambda p: (-weight[p], p))
        chosen: list[tuple[str, str]] = []
        taken: set[tuple[str, str]] = set()
        # Coverage first: pairs of memories that both have no link, then pairs
        # where one has none, and only then anything else.
        for allowed in (0, 1, 2):
            for pair in ranked:
                if len(chosen) >= max_links:
                    break
                if pair in taken or any(used[m] >= max_per_memory for m in pair):
                    continue
                if len(connected.intersection(pair)) > allowed:
                    continue
                chosen.append(pair)
                taken.add(pair)
                used.update(pair)
                connected.update(pair)
        chosen.sort(key=lambda p: (-weight[p], p))
        texts = self._texts(sorted({mid for pair in chosen for mid in pair}))
        return {"v": 1, "kind": "autolinks", "fingerprint": _fingerprint(keys),
                "links": [self._proposal(mems, texts, p, weight[p], shared[p])
                          for p in chosen if texts.keys() >= set(p)]}

    def _autolink_nodes(self) -> "tuple[dict[str, Memory], dict[str, dict[str, str]]]":
        """Live memories with their names, keyed by :func:`entity_key`."""
        now = time.time()
        res = self.collection.get(include=["metadatas"])
        mems = {mid: self._record(mid, "", meta)
                for mid, meta in zip(res["ids"], res["metadatas"])}
        mems = {mid: m for mid, m in mems.items()
                if not m.superseded_by and not (m.expires_at and m.expires_at <= now)
                and CARD_TAG not in m.tags}     # a card only repeats its chunks
        return mems, {mid: {entity_key(n): n for n in m.entities} for mid, m in mems.items()}

    @staticmethod
    def _shared_names(
        mems: "Mapping[str, Memory]", keys: Mapping[str, Mapping[str, str]],
    ) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], list[str]]]:
        """Weight and shared names of every pair with enough evidence."""
        total = len(mems)
        mentions: dict[str, list[str]] = defaultdict(list)
        for mid in sorted(keys):
            for key in keys[mid]:
                mentions[key].append(mid)
        weight: dict[tuple[str, str], float] = defaultdict(float)
        shared: dict[tuple[str, str], list[str]] = defaultdict(list)
        rare: set[tuple[str, str]] = set()
        for key in sorted(mentions):
            ids = mentions[key]
            if not 2 <= len(ids) <= max(UBIQUITY_FLOOR, UBIQUITY_SHARE * total):
                continue
            idf = math.log(total / len(ids))
            if len(ids) > PAIRING_LIMIT:
                ids = sorted(ids, key=lambda i: (-mems[i].importance, i))[:PAIRING_LIMIT]
            for a, b in combinations(sorted(ids), 2):
                weight[a, b] += idf
                shared[a, b].append(key)
                if len(mentions[key]) <= STRONG_DF:
                    rare.add((a, b))
        return ({p: w for p, w in weight.items() if len(shared[p]) >= 2 or p in rare},
                shared)

    @staticmethod
    def _proposal(mems: "Mapping[str, Memory]", text: Mapping[str, str],
                  pair: tuple[str, str], weight: float, shared: list[str]) -> dict[str, Any]:
        # The later memory points back at the earlier one.
        src, dst = sorted(pair, key=lambda m: (mems[m].created_at, m), reverse=True)
        names = {entity_key(n): n for n in mems[src].entities}
        return {"src": src, "dst": dst, "weight": round(weight, 4),
                "shared_entities": [names[k] for k in shared],
                "preview_src": " ".join(text[src].split())[:PREVIEW_CHARS],
                "preview_dst": " ".join(text[dst].split())[:PREVIEW_CHARS]}

    def apply_autolinks(self, plan: Mapping[str, Any], *,
                        force: bool = False) -> dict[str, Any]:
        """Create the links of a plan from :meth:`plan_autolinks`.

        Entries may have been removed from it. Raises :class:`StalePlanError`
        when memories or their entities changed since, unless *force*; a link
        whose ends are no longer both live is then skipped.
        """
        links = plan.get("links") if isinstance(plan, Mapping) else None
        if not isinstance(links, list) or plan.get("kind") != "autolinks" or not all(
                isinstance(e, Mapping) and isinstance(e.get("src"), str)
                and isinstance(e.get("dst"), str) for e in links):
            raise ValueError("not a plan made by plan_autolinks()")
        mems, keys = self._autolink_nodes()
        if not force and plan.get("fingerprint") != _fingerprint(keys):
            raise StalePlanError("the store changed after this plan was made — "
                                 "make a new one, or force it")
        path = autolinks_path(self.path, self.collection_name)
        edges = self._live_autolinks(mems)
        skipped, chosen = 0, []
        joined = {_pair(mid, lnk.to) for mid, mem in mems.items() for lnk in mem.links}
        for entry in links:
            src, dst = entry["src"], entry["dst"]
            if src == dst or src not in mems or dst not in mems or _pair(src, dst) in joined:
                skipped += 1
                continue
            joined.add(_pair(src, dst))
            chosen.append((src, dst))
            edges.append({"src": src, "dst": dst, "at": time.time(),
                          "shared": sorted(keys[src].keys() & keys[dst].keys())})
        applied = len(chosen)
        with self.as_actor(AUTOLINK_ACTOR):
            self._add_links(chosen, "related")
        write_json(path, {"v": 1, "edges": edges})
        return {"applied": applied, "skipped": skipped}

    def _live_autolinks(self, mems: "Mapping[str, Memory]") -> list[dict[str, Any]]:
        """Recorded links that are still on their row."""
        raw = read_json(autolinks_path(self.path, self.collection_name)) or {}
        return [e for e in raw.get("edges", []) if e.get("src") in mems
                and any(lnk.to == e.get("dst") and lnk.rel == "related"
                        for lnk in mems[e["src"]].links)]

    def prune_autolinks(self, *, apply: bool = False,
                        corecall: bool = False) -> dict[str, Any]:
        """Find applied links whose shared names are gone from either end.

        Returns the stale links; with *apply* they are removed. A link made by
        hand is never touched. Links made from co-recall (corecall.py) rest on
        no names and are left alone, unless *corecall*: then they are what is
        listed, all of them, and nothing else.
        """
        mems, keys = self._autolink_nodes()
        edges = self._live_autolinks(mems)
        if corecall:
            stale = [e for e in edges if e.get("origin") == "corecall"]
        else:
            stale = [e for e in edges if e.get("origin") != "corecall"
                     and not keys[e["src"]].keys()
                     & keys.get(e["dst"], {}).keys() & set(e.get("shared", []))]
        if apply:
            with self.as_actor("corecall" if corecall else AUTOLINK_ACTOR):
                self._remove_links([(e["src"], e["dst"]) for e in stale], "related")
            write_json(autolinks_path(self.path, self.collection_name),
                       {"v": 1, "edges": [e for e in edges if e not in stale]})
        return {"stale": stale, "removed": len(stale) if apply else 0, "kept":
                len(edges) - len(stale)}
