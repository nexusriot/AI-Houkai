"""Links from use: memories that keep being recalled together.

Off by default. With ``MemoryStore(corecall=True)`` each recall notes which of
its best results appeared side by side, in a sidecar of counts. Nothing is
linked by that: :meth:`plan_corecall_links` proposes ``related`` links for the
pairs seen together often enough, and :meth:`apply_corecall_links` creates the
ones left in the plan.

A link on a row carries no origin, so these are recorded beside the links made
from shared names (see autolinks.py), marked as coming from here. That record
is their namespace: ``prune_autolinks(corecall=True)`` takes exactly these
links away again and never one made by hand. Tags are not touched at all.

The counts are an estimate. Two processes writing at once may lose a few, and
a crash loses the last seconds; neither matters to a threshold.
"""

from __future__ import annotations

import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

from ai_houkai.sidecar import read_json, store_key, store_parent, write_json

from .autolinks import MAX_LINKS, MAX_PER_MEMORY, PREVIEW_CHARS, autolinks_path
from .cards import CARD_TAG

__all__ = ["CorecallMixin", "corecall_path"]

CORECALL_ACTOR = "corecall"
ORIGIN = "corecall"
TOP = 5                 # results of one recall that count as seen together
MIN_COUNT = 3           # times together before a link is proposed
MAX_PAIRS = 5000        # pairs remembered; the least seen are forgotten first
FLUSH_SECONDS = 5.0     # a long-lived process writes the counts this often


def corecall_path(store_path: str | Path, collection: str) -> Path:
    return store_parent(store_path) / f"corecall.{store_key(store_path, collection)}.json"


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _key(pair: tuple[str, str]) -> str:
    return f"{pair[0]}|{pair[1]}"


class CorecallMixin:
    """Co-recall counts and the links proposed from them, mixed into
    :class:`MemoryStore`."""

    def _init_corecall(self, enabled: bool) -> None:
        self._corecall = bool(enabled)
        self._corecall_pending: Counter[tuple[str, str]] = Counter()
        self._corecall_seen: Counter[str] = Counter()
        self._corecall_recalls = 0
        self._corecall_flushed = 0.0

    def _note_corecall(self, results: Sequence[Any]) -> None:
        """Count the best results of one recall as seen together."""
        if not self._corecall or self.read_only:
            return
        ids = [m.id for m in results if CARD_TAG not in m.tags][:TOP]
        if len(ids) < 2:
            return
        self._corecall_recalls += 1
        self._corecall_seen.update(ids)
        self._corecall_pending.update(_pair(a, b) for a, b in combinations(ids, 2))
        if time.monotonic() - self._corecall_flushed >= FLUSH_SECONDS:
            self._flush_corecall()

    def _flush_corecall(self) -> dict[str, Any]:
        """Add what this process counted to the sidecar; returns its content."""
        path = corecall_path(self.path, self.collection_name)
        raw = read_json(path) or {}
        pairs = Counter({k: int(v) for k, v in (raw.get("pairs") or {}).items()
                         if isinstance(v, int) and not isinstance(v, bool)})
        seen = Counter({k: int(v) for k, v in (raw.get("seen") or {}).items()
                        if isinstance(v, int) and not isinstance(v, bool)})
        state = {"v": 1, "recalls": int(raw.get("recalls") or 0), "seen": seen, "pairs": pairs}
        if not self._corecall_recalls:
            return state
        pairs.update({_key(p): n for p, n in self._corecall_pending.items()})
        seen.update(self._corecall_seen)
        state["recalls"] += self._corecall_recalls
        if len(pairs) > MAX_PAIRS:
            kept = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_PAIRS]
            state["pairs"] = pairs = Counter(dict(kept))
            ends = {mid for key in pairs for mid in key.split("|")}
            state["seen"] = Counter({mid: n for mid, n in seen.items() if mid in ends})
        self._corecall_pending.clear()
        self._corecall_seen.clear()
        self._corecall_recalls = 0
        self._corecall_flushed = time.monotonic()
        write_json(path, {**state, "seen": dict(state["seen"]), "pairs": dict(state["pairs"])})
        return state

    def corecall_stats(self) -> dict[str, Any]:
        """Whether co-recall is being counted, and how much has been."""
        state = self._flush_corecall() if not self.read_only else {
            "recalls": 0, "pairs": {}, **(read_json(
                corecall_path(self.path, self.collection_name)) or {})}
        mems, _ = self._autolink_nodes()
        linked = [e for e in self._live_autolinks(mems) if e.get("origin") == ORIGIN]
        return {"enabled": self._corecall, "recalls": int(state.get("recalls") or 0),
                "pairs": len(state.get("pairs") or {}), "links": len(linked)}

    def plan_corecall_links(self, *, min_count: int = MIN_COUNT, max_links: int = MAX_LINKS,
                            max_per_memory: int = MAX_PER_MEMORY) -> dict[str, Any]:
        """Propose ``related`` links between memories recalled together at
        least *min_count* times; changes nothing.

        Strongest first: by how often, then by how much of the two memories'
        recalls were shared. Pairs already linked either way, by anyone, are
        left out, and *max_per_memory* counts the links applied from earlier
        plans. Empty until recalls have been counted (``corecall=True``).
        """
        if min_count < 1 or max_links < 0 or max_per_memory < 0:
            raise ValueError("min_count must be >= 1; max_links and max_per_memory >= 0")
        state = self._flush_corecall() if not self.read_only else (
            read_json(corecall_path(self.path, self.collection_name)) or {})
        seen = state.get("seen") or {}
        mems, _ = self._autolink_nodes()
        linked = {_pair(mid, lnk.to) for mid, mem in mems.items() for lnk in mem.links}
        used: Counter[str] = Counter()
        for edge in self._live_autolinks(mems):
            if edge.get("origin") == ORIGIN:
                used.update((edge["src"], edge["dst"]))
        ranked = []
        for key, count in (state.get("pairs") or {}).items():
            a, _, b = key.partition("|")
            if count < min_count or a not in mems or b not in mems or (a, b) in linked:
                continue
            together = count / max(seen.get(a, count) + seen.get(b, count) - count, count)
            ranked.append((-count, -together, a, b))
        chosen: list[tuple[str, str, int, float]] = []
        for neg_count, neg_share, a, b in sorted(ranked):
            if len(chosen) >= max_links:
                break
            if used[a] >= max_per_memory or used[b] >= max_per_memory:
                continue
            used.update((a, b))
            chosen.append((a, b, -neg_count, -neg_share))
        texts = self._texts(sorted({mid for a, b, _, _ in chosen for mid in (a, b)}))
        links = []
        for a, b, count, share in chosen:
            if a not in texts or b not in texts:
                continue
            # The later memory points back at the earlier one.
            src, dst = sorted((a, b), key=lambda m: (mems[m].created_at, m), reverse=True)
            links.append({"src": src, "dst": dst, "count": count, "weight": round(share, 4),
                          "preview_src": " ".join(texts[src].split())[:PREVIEW_CHARS],
                          "preview_dst": " ".join(texts[dst].split())[:PREVIEW_CHARS]})
        return {"v": 1, "kind": "corecall", "recalls": int(state.get("recalls") or 0),
                "links": links}

    def apply_corecall_links(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        """Create the links of a plan from :meth:`plan_corecall_links`.

        Entries may have been removed from it. A link whose ends are no longer
        both live, or that someone has made since, is skipped, so applying a
        plan twice adds nothing.
        """
        links = plan.get("links") if isinstance(plan, Mapping) else None
        if not isinstance(links, list) or plan.get("kind") != "corecall" or not all(
                isinstance(e, Mapping) and isinstance(e.get("src"), str)
                and isinstance(e.get("dst"), str) for e in links):
            raise ValueError("not a plan made by plan_corecall_links()")
        mems, _ = self._autolink_nodes()
        edges = self._live_autolinks(mems)
        joined = {_pair(mid, lnk.to) for mid, mem in mems.items() for lnk in mem.links}
        skipped, chosen = 0, []
        for entry in links:
            src, dst = entry["src"], entry["dst"]
            if src == dst or src not in mems or dst not in mems or _pair(src, dst) in joined:
                skipped += 1
                continue
            joined.add(_pair(src, dst))
            chosen.append((src, dst))
            count = entry.get("count")
            edges.append({"src": src, "dst": dst, "at": time.time(), "origin": ORIGIN,
                          "count": count if type(count) is int else 0})
        with self.as_actor(CORECALL_ACTOR):
            self._add_links(chosen, "related")
        write_json(autolinks_path(self.path, self.collection_name), {"v": 1, "edges": edges})
        return {"applied": len(chosen), "skipped": skipped}
