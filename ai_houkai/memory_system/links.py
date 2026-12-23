"""The link graph: typed edges, supersession and the walks over them."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Iterable, Literal

from .gateway import whole
from .models import DIRECTIONS, Graph, LINK_RELS, Link, Memory
from .validate import validate_choice as _validate_choice


class LinksMixin:
    """Link and supersede operations, mixed into :class:`MemoryStore`."""

    def supersede(self, old_id: str, new_id: str) -> None:
        """Mark *old_id* as superseded by *new_id* and add a 'supersedes' link."""
        self._supersede_many([old_id], new_id)

    def _supersede_many(self, old_ids: Iterable[str], new_id: str, *,
                        derived: bool = False) -> None:
        """:meth:`supersede` for several rows and one successor, which with
        *derived* also gets a ``derived_from`` link to each."""
        self._supersede_pairs([(old_id, new_id) for old_id in old_ids], derived=derived)

    @whole
    def _supersede_pairs(self, pairs: Iterable[tuple[str, str]], *,
                         derived: bool = False) -> None:
        """:meth:`supersede` for ``(old, new)`` pairs, in one read and one
        write. Everything is checked before anything is written."""
        by_new: dict[str, list[str]] = {}
        for old_id, new_id in dict.fromkeys(pairs):
            by_new.setdefault(new_id, []).append(old_id)
        rows = self.get_many(i for new_id, old_ids in by_new.items() for i in (*old_ids, new_id))
        changed: dict[str, Memory] = {}
        entries: list[tuple[str, str, dict[str, Any]]] = []
        for new_id, old_ids in by_new.items():
            self._plan_supersede(rows, old_ids, new_id, derived, changed, entries)
        self._write_metadata(list(changed.values()))
        for op, _, _ in entries:
            if op != "edit":
                self._metric_calls[op] += 1
        self._journal_many(entries)

    def _plan_supersede(self, rows: Mapping[str, Memory], old_ids: Sequence[str], new_id: str,
                        derived: bool, changed: dict[str, Memory],
                        entries: list[tuple[str, str, dict[str, Any]]]) -> None:
        """Change *rows* as superseding asks, noting which to write and what to
        journal."""
        if new_id in old_ids:
            raise ValueError("Cannot supersede a memory with itself")
        for old_id in old_ids:
            if old_id not in rows:
                raise KeyError(f"old_id {old_id!r} not found")
        new = rows.get(new_id)
        if new is None:
            raise KeyError(f"new_id {new_id!r} not found")
        # Everything above *new*: superseding one of those by it would close a
        # cycle (A→B→C→A), which hides every member from the live view. Only a
        # direct 2-cycle used to be caught.
        above: set[str] = set()
        cur: Memory | None = new
        while cur is not None and cur.superseded_by and cur.superseded_by not in above:
            above.add(cur.superseded_by)
            cur = rows.get(cur.superseded_by) or self.get(cur.superseded_by)
        todo = []
        for old in (rows[i] for i in old_ids):
            if old.superseded_by == new_id:
                continue  # idempotent
            if old.superseded_by:
                # Re-pointing would leave the first head's `supersedes` edge (and
                # a copied pin) behind: two live heads claiming one memory.
                raise ValueError(
                    f"{old.id!r} is already superseded by {old.superseded_by!r} — "
                    f"restore it first")
            if old.id in above:
                raise ValueError(
                    f"Cycle: superseding {old.id!r} by {new_id!r} would close a "
                    f"supersede chain")
            todo.append(old)

        links = {(lnk.to, lnk.rel) for lnk in new.links}
        linked = len(links)
        pinned = new.pinned
        for old in todo:
            before = old.to_dict()
            old.superseded_by = new_id
            old.superseded_at = time.time()
            # The pin follows the live head of the chain. Superseding a standing
            # instruction is how you correct one, and a superseded memory is out
            # of the working set — so without this the pinned slot silently
            # emptied and the agent stopped seeing the rule until somebody
            # re-pinned by hand. `trust` is deliberately not inherited: both rows
            # survive, each with its own provenance (unlike merge, which folds
            # two into one).
            if old.pinned and not new.pinned:
                new_before = new.to_dict()
                new.pinned = True
                entries.append(("edit", new_id, {
                    "before": new_before, "after": new.to_dict(),
                    "meta": {"pinned_from": old.id}}))
            if (old.id, "supersedes") not in links:
                links.add((old.id, "supersedes"))
                new.links.append(Link(to=old.id, rel="supersedes"))
            entries.append(("supersede", old.id, {
                "before": before, "after": old.to_dict(),
                "meta": {"old_id": old.id, "new_id": new_id}}))
        for old_id in old_ids if derived else ():
            if (old_id, "derived_from") not in links:
                links.add((old_id, "derived_from"))
                new.links.append(Link(to=old_id, rel="derived_from"))
                entries.append(("link", new_id, {"meta": {
                    "src_id": new_id, "dst_id": old_id, "rel": "derived_from"}}))
        changed.update((old.id, old) for old in todo)
        if len(links) != linked or new.pinned != pinned:
            changed[new_id] = new

    @whole
    def restore(self, memory_id: str) -> bool:
        """Clear the superseded_by marker on a memory (undo a supersede)."""
        mem = self.get(memory_id)
        if mem is None or not mem.superseded_by:
            return False
        before = mem.to_dict()
        superseder_id = mem.superseded_by
        mem.superseded_by = ""
        mem.superseded_at = 0.0
        self._rows_update([mem])
        # Hand the pin back: supersede moved it to the superseder, so leaving it
        # there would put two rows of the same chain in the working set.
        superseder = self.get(superseder_id)
        if (mem.pinned and superseder is not None and superseder.pinned
                and self._pin_was_moved(memory_id, superseder_id)):
            sup_before = superseder.to_dict()
            superseder.pinned = False
            self._rows_update([superseder])
            self._journal("edit", superseder_id, before=sup_before,
                          after=superseder.to_dict(),
                          meta={"pinned_back_to": memory_id})
        self._unlink_raw(superseder_id, memory_id, "supersedes")
        self._journal(
            "restore", memory_id,
            before=before, after=mem.to_dict(),
            meta={"superseder_id": superseder_id},
        )
        self._metric_calls["restore"] += 1
        return True

    def _pin_was_moved(self, old_id: str, superseder_id: str) -> bool:
        """Whether supersede() moved *old_id*'s pin onto *superseder_id* (as
        opposed to the superseder having been pinned in its own right).
        Without a journal there is no record, so keep the historical
        behaviour of handing the pin back."""
        if not self._journal_enabled:
            return True
        moved = False
        for e in self.journal.read(op="edit", memory_id=superseder_id,
                                   include_archives=True):
            meta = e.meta or {}
            if meta.get("pinned_from") == old_id:
                moved = True
            elif meta.get("pinned_back_to") == old_id:
                moved = False
        return moved

    @whole
    def link(self, src_id: str, dst_id: str, rel: str = "related") -> None:
        """Add a directed link src → dst with the given relation (idempotent)."""
        added = self._link_raw(src_id, dst_id, rel)
        if added:
            self._metric_calls["link"] += 1
            self._journal(
                "link", src_id,
                meta={"src_id": src_id, "dst_id": dst_id, "rel": rel},
            )

    def _link_raw(self, src_id: str, dst_id: str, rel: str) -> bool:
        """Add link without journaling. Returns True iff a new edge was inserted."""
        _validate_choice(rel, LINK_RELS, "rel")
        if src_id == dst_id:
            raise ValueError("Cannot link a memory to itself")
        rows = self.get_many([src_id, dst_id])
        src = rows.get(src_id)
        if src is None:
            raise KeyError(f"src_id {src_id!r} not found")
        if dst_id not in rows:
            # Refuse dangling edges — graph walkers skip targets that don't
            # resolve, so the link would be stored but unreachable.
            raise KeyError(f"dst_id {dst_id!r} not found")
        for existing in src.links:
            if existing.to == dst_id and existing.rel == rel:
                return False
        src.links.append(Link(to=dst_id, rel=rel))
        self._rows_update([src])
        return True

    @whole
    def unlink(self, src_id: str, dst_id: str, rel: str | None = None) -> int:
        """Remove link(s) from src to dst. *rel=None* removes all rels.
        Returns number of links removed."""
        removed_rels = self._unlink_raw(src_id, dst_id, rel)
        if removed_rels:
            self._metric_calls["unlink"] += 1
            # removed_rels is what makes the entry undoable: a rel=None
            # unlink may drop several differently-typed edges at once.
            self._journal(
                "unlink", src_id,
                meta={"src_id": src_id, "dst_id": dst_id, "rel": rel,
                      "removed": len(removed_rels),
                      "removed_rels": removed_rels},
            )
        return len(removed_rels)

    def _unlink_raw(self, src_id: str, dst_id: str, rel: str | None) -> list[str]:
        """Remove matching links without journaling. Returns the removed rels."""
        if rel is not None:
            _validate_choice(rel, LINK_RELS, "rel")
        src = self.get(src_id)
        if src is None:
            return []
        removed = [l.rel for l in src.links
                   if l.to == dst_id and (rel is None or l.rel == rel)]
        if removed:
            src.links = [l for l in src.links
                         if not (l.to == dst_id and (rel is None or l.rel == rel))]
            self._rows_update([src])
        return removed

    @whole
    def _add_links(self, pairs: Sequence[tuple[str, str]], rel: str) -> None:
        """:meth:`link` for many pairs at once; pairs whose ends are gone are
        left out."""
        rows = self.get_many(i for pair in pairs for i in pair)
        added = []
        for src, dst in pairs:
            if src in rows and dst in rows and not any(
                    lnk.to == dst and lnk.rel == rel for lnk in rows[src].links):
                rows[src].links.append(Link(to=dst, rel=rel))
                added.append((src, dst))
        self._write_metadata([rows[i] for i in dict.fromkeys(src for src, _ in added)])
        self._metric_calls["link"] += len(added)
        self._journal_many(("link", src, {"meta": {"src_id": src, "dst_id": dst, "rel": rel}})
                           for src, dst in added)

    @whole
    def _remove_links(self, pairs: Sequence[tuple[str, str]], rel: str) -> None:
        """:meth:`unlink` for many pairs of one relation at once."""
        rows = self.get_many(src for src, _ in pairs)
        removed = []
        for src, dst in pairs:
            if src not in rows:
                continue
            kept = [lnk for lnk in rows[src].links if (lnk.to, lnk.rel) != (dst, rel)]
            count = len(rows[src].links) - len(kept)
            if count:
                rows[src].links = kept
                removed.append((src, dst, count))
        self._write_metadata([rows[i] for i in dict.fromkeys(r[0] for r in removed)])
        self._metric_calls["unlink"] += len(removed)
        self._journal_many(("unlink", src, {"meta": {
            "src_id": src, "dst_id": dst, "rel": rel, "removed": count,
            "removed_rels": [rel] * count}}) for src, dst, count in removed)

    def neighbors(
        self,
        memory_id: str,
        *,
        rel: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
        depth: int = 1,
    ) -> list[tuple[Memory, str]]:
        """Return (memory, rel) pairs reachable from *memory_id* via links.

        One read per hop. Incoming links of a collection that has no index of
        them yet add one pass over its metadata — see :meth:`links_reindex`.
        """
        _validate_choice(direction, DIRECTIONS, "direction")
        if rel is not None:
            _validate_choice(rel, LINK_RELS, "rel")
        visited: set[str] = {memory_id}
        frontier: list[str] = [memory_id]
        result:   list[tuple[Memory, str]] = []
        known: dict[str, Memory] = {}
        incoming = self._incoming() if direction != "out" and depth > 0 else None

        def pointing_at(mid: str) -> Sequence[tuple[str, str]]:
            return incoming.of(mid, known.get(mid)) if incoming is not None else ()

        def load(ids: Iterable[str]) -> None:
            known.update(self.get_many(i for i in ids if i not in known))

        for _ in range(depth):
            load(frontier)
            load([
                *(lnk.to for mid in frontier if direction != "in" and mid in known
                  for lnk in known[mid].links if rel is None or lnk.rel == rel),
                *(src for mid in frontier for src, r in pointing_at(mid)
                   if rel is None or r == rel)])
            next_frontier: list[str] = []
            for mid in frontier:
                # Two memories may be joined by several differently-typed
                # edges — report each rel, but visit/expand the node only once.
                joined: dict[str, list[str]] = {}
                if direction != "in" and mid in known:
                    for lnk in known[mid].links:
                        if (rel is None or lnk.rel == rel) and lnk.to not in visited:
                            joined.setdefault(lnk.to, []).append(lnk.rel)
                reached = [joined]
                joined = {}
                for src, r in pointing_at(mid):
                    if (rel is None or r == rel) and src not in visited \
                            and src not in reached[0]:
                        joined.setdefault(src, []).append(r)
                reached.append(joined)
                for side in reached:
                    for other, rels in side.items():
                        if other in known:
                            result += [(known[other], r) for r in rels]
                            visited.add(other)
                            next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break

        return result

    def subgraph(
        self,
        memory_ids: Iterable[str],
        *,
        depth: int = 1,
        direction: Literal["out", "in", "both"] = "out",
    ) -> Graph:
        """Return a Graph of memories reachable from *memory_ids* within *depth*
        hops, following links as drawn, against their direction, or both ways.
        Edges are always given as drawn."""
        _validate_choice(direction, DIRECTIONS, "direction")
        memory_ids = list(memory_ids)
        incoming = self._incoming() if direction != "out" and depth > 0 else None

        def edges_at(mem: Memory) -> list[tuple[tuple[str, str, str], str]]:
            """Each edge to follow from *mem*, and what is at its other end."""
            out = [((mem.id, lnk.to, lnk.rel), lnk.to) for lnk in mem.links
                   if direction != "in"]
            if incoming is not None:
                out += [((src, mem.id, r), src) for src, r in incoming.of(mem.id, mem)]
            return out

        # Everything within reach, one read per hop; the walk below only
        # decides what of it belongs to the graph.
        known: dict[str, Memory] = {}
        frontier = list(memory_ids)
        for _ in range(depth + 1):
            fresh = self.get_many(i for i in frontier if i not in known)
            known.update(fresh)
            frontier = [other for mem in fresh.values() for _, other in edges_at(mem)]
            if not frontier:
                break
        nodes: dict[str, Memory] = {}
        edges: list[tuple[str, str, str]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        # Best remaining budget seen per node — a plain visited set would
        # truncate diamonds: a node first reached with 0 remaining hops was
        # never expanded again when a shorter path reached it with budget
        # to spare (e.g. a→b→c, a→c, c→d at depth 2 lost c→d and d).
        best_remaining: dict[str, int] = {}

        def _visit(mid: str, remaining: int) -> None:
            prev = best_remaining.get(mid)
            if prev is not None and prev >= remaining:
                return
            best_remaining[mid] = remaining
            mem = nodes.get(mid)
            if mem is None:
                fetched = known.get(mid)
                if fetched is None:
                    return
                nodes[mid] = mem = fetched
            if remaining > 0:
                for edge, other in edges_at(mem):
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        edges.append(edge)
                    _visit(other, remaining - 1)

        for mid in memory_ids:
            _visit(mid, depth)

        return Graph(nodes=nodes, edges=edges)

    def _set_links(self, mem: Memory, targets: Iterable[str]) -> None:
        mem.links = [Link(to=t, rel="derived_from") for t in targets]

    @whole
    def _refresh_links(self, memory_id: str, targets: Iterable[str]) -> None:
        """Make *targets* the memory's ``derived_from`` links; others stay."""
        mem = self.get(memory_id)
        before = mem.to_dict()
        others = [lnk for lnk in mem.links if lnk.rel != "derived_from"]
        self._set_links(mem, targets)
        mem.links += others
        if mem.to_dict() != before:
            self._rows_update([mem])
            self._journal("edit", mem.id, before=before, after=mem.to_dict())
