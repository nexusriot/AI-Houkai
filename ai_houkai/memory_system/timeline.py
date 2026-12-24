"""Reading the journal back: history, past states, and undo."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pathlib import Path

from ai_houkai.crypto import (KEYCHECK, EncryptionError, EncryptionKeyError, keycheck_path,
                              open_store_cipher)

from .gateway import whole
from .journal import CompactSummary, Journal, JournalEntry, has_sealed_lines, journal_scope
from .models import Memory, Scope
from .validate import same_number

ChangeKind = Literal["upsert", "delete", "link", "signal", "reset"]
ChangeInclude = Literal["ids", "after", "full"]
CHANGE_INCLUDES = ("ids", "after", "full")

# What a consumer does about each op. Ops with their own row in the journal
# only because they are worth auditing map to None and are not reported.
_KINDS: dict[str, ChangeKind | None] = {
    "remember": "upsert", "import": "upsert", "edit": "upsert",
    "restore": "upsert", "supersede": "upsert",
    "forget": "delete",
    "link": "link", "unlink": "link",
    "feedback": "signal",
    "nuke": "reset", "rebuild_vectors": "reset", "restore_backup": "reset",
    "export": None, "backup": None,
    # A compaction's stand-in for older entries, and what took its number
    # before: whoever was reading there has to start over.
    "snapshot": "reset", "compact": None,
    # An erasure removes rows without saying which; the lines it blanked say
    # nothing at all.
    "erase": "reset", "erased": None,
}


@dataclass(frozen=True)
class Change:
    """One change to the store, as :meth:`TimelineMixin.changes` reports it."""

    seq: int
    ts: float
    kind: ChangeKind
    op: str
    actor: str
    id: str
    meta: dict[str, Any]
    after: dict[str, Any] | None = None
    before: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """The change as JSON; states that were not asked for are left out."""
        d = asdict(self)
        return {k: v for k, v in d.items() if k not in ("after", "before") or v is not None}


@dataclass(frozen=True)
class ChangePage:
    changes: list[Change]
    next: int    # pass as ``since`` on the next call
    head: int    # the journal's head when the page was cut
    reset: bool  # list everything again: this page cannot bring a copy up to date

    def to_dict(self) -> dict[str, Any]:
        return {"changes": [c.to_dict() for c in self.changes],
                "next": self.next, "head": self.head, "reset": self.reset}


def _same_state(stored: dict[str, Any], written: dict[str, Any]) -> bool:
    """Whether a memory still is what was written."""
    return stored.keys() == written.keys() and all(
        same_number(value, written[key])
        if isinstance(value, float) and isinstance(written[key], (int, float))
        else value == written[key]
        for key, value in stored.items())


def _change_kind(entry: JournalEntry) -> ChangeKind | None:
    if entry.op == "undo":
        of = (entry.meta or {}).get("of_op")
        if of in ("remember", "link", "unlink"):
            return "delete" if of == "remember" else "link"
        if of == "feedback":
            return "signal"
        return "upsert"
    # An op this version does not know may have done anything.
    return _KINDS.get(entry.op, "reset")


def _replay_link(state: dict[str, dict], meta: dict, *, add: bool) -> None:
    src, dst = meta.get("src_id"), meta.get("dst_id")
    rel = meta.get("rel")
    if not src or src not in state:
        return
    links = state[src].setdefault("links", [])
    if add:
        if not any(l.get("to") == dst and l.get("rel") == rel for l in links):
            links.append({"to": dst, "rel": rel})
    else:
        # A rel=None unlink removes several rels, recorded in removed_rels.
        rels = meta.get("removed_rels") or ([rel] if rel else None)
        state[src]["links"] = [
            l for l in links
            if not (l.get("to") == dst and (rels is None or l.get("rel") in rels))
        ]


def replay(state: dict[str, dict], e: JournalEntry) -> None:
    """Apply one journal entry to *state*, the rows of one collection by id.

    What :meth:`TimelineMixin.state_at` and a compaction of the journal both
    go by, so a compacted journal answers as the whole one did.
    """
    if e.op in ("remember", "import", "edit", "supersede", "restore", "snapshot") and e.after:
        state[e.id] = dict(e.after)
    elif e.op == "forget":
        state.pop(e.id, None)
    elif e.op == "nuke":
        # One made within a scope removed that scope's rows only.
        within = Scope.of((e.meta or {}).get("memory_scope"))
        for mid in [m for m, row in state.items() if within.matches(row)]:
            del state[mid]
    elif e.op == "link":
        _replay_link(state, e.meta or {}, add=True)
    elif e.op == "unlink":
        _replay_link(state, e.meta or {}, add=False)
    elif e.op == "undo":
        # An undo either restores a snapshot (before/after captured) or,
        # for an undone remember, deletes the memory.
        if e.after:
            state[e.id] = dict(e.after)
        elif (e.meta or {}).get("of_op") == "remember":
            state.pop(e.id, None)


class TimelineMixin:
    """Journal-backed history and undo, mixed into :class:`MemoryStore`."""

    def _open_journal(self, journal_path: str | None, rotate_mb: int, keep_days: int,
                      key: str | None, read_only: bool = False) -> Journal:
        """This collection's journal. With *key* it is kept encrypted; one that
        already is cannot be opened without the key it was encrypted with."""
        path = Path(journal_path) if journal_path else Path(self.path).parent / "journal.log"
        if not keycheck_path(path.parent).exists() and has_sealed_lines(path):
            raise EncryptionError(
                f"the journal in {path.parent} is encrypted and its key record, "
                f"{KEYCHECK}, is missing: put that file back from a backup")
        opened = open_store_cipher(path.parent, key, create=not read_only)
        self._cipher = opened[0] if opened else None
        return Journal(path, rotate_mb=rotate_mb, keep_days=keep_days,
                       scope=journal_scope(self.path, self.collection_name),
                       cipher=opened[1] if opened else None)

    @whole
    def compact_journal(self, *, keep_days: float = 30.0,
                        before: float | None = None) -> CompactSummary:
        """Fold the journal's older part into one entry per memory.

        Everything written before *before* (default: more than *keep_days*
        ago) is replaced by a snapshot of each memory as it was at that
        moment. :meth:`state_at`, :meth:`get_at` and :meth:`history` answer as
        before for any time from then on; earlier than that, the journal no
        longer knows. Entries of that part can no longer be undone. The journal
        is shared by every collection of the store, and all of it is folded.
        """
        self._whole_store_only("compact_journal")
        self._refuse_if_read_only()
        if before is None:
            if not (isinstance(keep_days, (int, float)) and not isinstance(keep_days, bool)
                    and keep_days >= 0):
                raise ValueError("keep_days must be a number >= 0")
            before = time.time() - keep_days * 86_400
        summary = self.journal.compact(float(before), replay)
        if summary.folded:
            self._journal("compact", "", meta=summary.to_dict())
        return summary

    def encrypt_journal(self, *, decrypt: bool = False) -> int:
        """Write every journal line again with this store's key, so that what
        was written before the key was set is sealed too; returns how many
        changed. With *decrypt*, the reverse: plain lines, and the store no
        longer asks for a key."""
        self._whole_store_only("encrypt_journal")
        self._refuse_if_read_only()
        if self.journal.cipher is None:
            raise EncryptionKeyError("this store was opened without an encryption key")
        if not decrypt:
            return self.journal.recode(self.journal.cipher)
        changed = self.journal.recode(None)
        keycheck_path(self.journal.path.parent).unlink(missing_ok=True)
        self._cipher = None
        return changed

    @staticmethod
    def _entry_touches(entry: JournalEntry, memory_id: str) -> bool:
        """True if a journal entry concerns *memory_id*.

        The journal files each entry under one primary ``id`` (the op's
        subject), so a memory also appears as a link target (``dst_id``), the
        superseding memory (``new_id``), or a restore's superseder
        (``superseder_id``) — all recorded only in ``meta``. Catch those too so
        a memory's timeline isn't missing edges pointing at it.
        """
        if entry.id == memory_id:
            return True
        m = entry.meta or {}
        return memory_id in (m.get("dst_id"), m.get("new_id"),
                             m.get("superseder_id"))

    def history(self, memory_id: str, *,
                include_archives: bool = True) -> list[JournalEntry]:
        """Every journaled event touching *memory_id*, oldest first.

        Covers the memory as an op's subject and as a link/supersede
        counterpart (see :meth:`_entry_touches`). Store-wide ``nuke`` events
        are not per-memory and are omitted (use ``journal_tail`` for those).
        Bounded by journal retention (rotated archives past ``keep_days`` are
        gone).
        """
        return [e for e in self.journal.read(include_archives=include_archives)
                if self._entry_touches(e, memory_id)]

    def state_at(self, timestamp: float, *,
                 include_archives: bool = True) -> list[Memory]:
        """Reconstruct the live memories as of *timestamp* by replaying the journal.

        Best-effort audit tool, not a source of record: it can only see
        journaled snapshots, so it is accurate back to the oldest retained
        entry, a ``nuke`` in the window clears reconstructed state (its
        pre-nuke contents were never snapshotted), and memories written with
        journaling disabled are invisible. Reconstructed memories carry no
        embedding (the journal stores none).
        """
        state: dict[str, dict] = {}
        for e in self.journal.read(until=timestamp, include_archives=include_archives):
            replay(state, e)
        # A chunk's position is not journaled when it shifts, so a replayed one
        # could be wrong: report none.
        return [Memory.from_dict({**d, "chunk_index": -1}) for d in state.values()]

    def get_at(self, memory_id: str, timestamp: float, *,
               include_archives: bool = True) -> Memory | None:
        """Reconstruct a single memory as of *timestamp* (see :meth:`state_at`)."""
        for mem in self.state_at(timestamp, include_archives=include_archives):
            if mem.id == memory_id:
                return mem
        return None

    def changes(self, since: int = 0, *, limit: int = 500,
                include: ChangeInclude = "ids") -> ChangePage:
        """What happened to this collection after journal number *since*.

        Call it again with the page's ``next`` to follow the store. A page
        carries ids only unless *include* asks for the state after each change
        (``"after"``) or on both sides (``"full"``). ``upsert``: fetch the
        memory again; ``delete``: drop it; ``link``: its edges changed;
        ``signal``: informational; ``reset``: list everything again.

        ``reset`` on the page: list the memories first, then apply its changes
        and carry on from ``next``. That is the answer to a reset among the
        changes, and when the entries after *since* are no longer all on disk
        (or never were). A store that does not journal gives it every time.
        """
        if include not in CHANGE_INCLUDES:
            raise ValueError(f"include must be one of {', '.join(CHANGE_INCLUDES)}")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if since < 0:
            raise ValueError("since must not be negative")
        # Read first: what is written while the page is being cut is next time's.
        head = self.journal.head()
        if not self._journal_enabled or self._changes_lost(since, head):
            return ChangePage([], next=head, head=head, reset=True)
        changes: list[Change] = []
        after, before = include != "ids", include == "full"
        for e in self.journal.read_from(since):
            if e.seq > head:
                break
            if (kind := _change_kind(e)) is None:
                continue
            changes.append(Change(
                seq=e.seq, ts=e.ts, kind=kind, op=e.op, actor=e.actor, id=e.id,
                meta=e.meta, after=e.after if after else None,
                before=e.before if before else None))
            if len(changes) == limit:
                break
        following = changes[-1].seq if len(changes) == limit else head
        # What led up to a reset is moot, and applied on top of a fresh listing
        # it would bring back rows that are gone.
        resets = [i for i, c in enumerate(changes) if c.kind == "reset"]
        return ChangePage(changes[resets[-1]:] if resets else changes, head=head, next=following,
                          reset=bool(resets))

    def _changes_lost(self, since: int, head: int) -> bool:
        """Whether entries after *since* are missing from the journal."""
        if since > head:
            return True  # a number from another journal, or from before it was removed
        if since == head:
            return False
        if since == 0 and self.journal.has_unnumbered_start():
            return True
        return since < self.journal.oldest() - 1

    @whole
    def undo(self, entry: JournalEntry) -> bool:
        """Reverse a single journal entry where possible.

        Returns True on success, False if the entry is not undoable or the
        target state has already diverged in a way that makes undo unsafe.
        """
        if entry.scope != self.journal.scope:
            return False
        if self._scope and not self._journaled_in_scope(entry):
            return False
        if entry.op == "remember":
            ok = self.forget(entry.id)
            if ok:
                self._journal("undo", entry.id,
                              meta={"of": entry.ts, "of_op": entry.op})
            return ok

        if entry.op == "forget":
            if entry.before is None:
                return False
            if self.get(entry.id) is not None:
                return False  # id already exists, refuse to clobber
            mem = Memory.from_dict(entry.before)
            with self._quota_waived():
                self._rows_add([mem])
            self._links_restore([mem.id])
            # `trash` deletes through `forget`, so undoing that entry brings the
            # row back — and a trash entry for a live memory is a recovery point
            # that recovers nothing, while making `trash_restore` a silent no-op
            # on the newer row. Drop it. A plain forget has nothing to drop.
            self.trash_purge(mem.id)
            self._journal("undo", mem.id, after=mem.to_dict(),
                          meta={"of": entry.ts, "of_op": entry.op})
            return True

        if entry.op == "edit":
            if entry.before is None or entry.after is None:
                return False
            current = self.get(entry.id)
            if current is None:
                return False  # memory has since been forgotten
            # Refuse when the memory changed after this edit (a later edit,
            # supersede, link, …) — blindly restoring `before` would clobber
            # that newer state. Access tracking is volatile (any recall bumps
            # it) and is restored from `before` anyway, so ignore it here.
            volatile = ("last_accessed", "access_count", "chunk_index",
                        "fb_pos", "fb_neg", "fb_at")
            current_state = {k: v for k, v in current.to_dict().items()
                             if k not in volatile}
            after_state = {k: v for k, v in entry.after.items()
                           if k not in volatile}
            if not _same_state(current_state, after_state):
                return False
            restored = Memory.from_dict(entry.before)
            restored.chunk_index = current.chunk_index
            # What was said about the memory since was not part of the edit.
            restored.fb_pos, restored.fb_neg = current.fb_pos, current.fb_neg
            restored.fb_at = current.fb_at
            self._rows_update([restored], reembed=restored.text != current.text)
            self._journal("undo", entry.id,
                          before=current.to_dict(), after=restored.to_dict(),
                          meta={"of": entry.ts, "of_op": entry.op})
            return True

        if entry.op == "supersede":
            # Only reverse the supersession this entry made: a later
            # supersede by a different row is newer state, not ours to undo.
            current = self.get(entry.id)
            new_id = (entry.meta or {}).get("new_id")
            if current is None or (new_id and current.superseded_by != new_id):
                return False
            ok = self.restore(entry.id)
            if ok:
                self._journal("undo", entry.id,
                              meta={"of": entry.ts, "of_op": entry.op})
            return ok

        if entry.op == "restore":
            superseder = entry.meta.get("superseder_id")
            if not superseder or self.get(superseder) is None:
                return False
            if self.get(entry.id) is None:
                return False  # restored memory has since been forgotten
            self.supersede(old_id=entry.id, new_id=superseder)
            self._journal("undo", entry.id,
                          meta={"of": entry.ts, "of_op": entry.op})
            return True

        edge = {k: v for k, v in entry.meta.items() if k in ("src_id", "dst_id", "rel")}
        if entry.op == "link":
            removed = self._unlink_raw(
                entry.meta.get("src_id", entry.id),
                entry.meta.get("dst_id", ""),
                entry.meta.get("rel"),
            )
            if removed:
                self._journal("undo", entry.id,
                              meta={**edge, "of": entry.ts, "of_op": entry.op})
            return bool(removed)

        if entry.op == "unlink":
            src = entry.meta.get("src_id", entry.id)
            dst = entry.meta.get("dst_id", "")
            # A rel=None unlink may have removed several differently-typed
            # edges; meta["removed_rels"] records them. Entries written
            # before that field existed fall back to the single rel.
            rels = entry.meta.get("removed_rels") \
                or [entry.meta.get("rel") or "related"]
            added_any = False
            try:
                for r in rels:
                    if self._link_raw(src, dst, r):
                        added_any = True
            except KeyError:
                return False  # an endpoint has since been forgotten
            if added_any:
                self._journal("undo", entry.id,
                              meta={**edge, "of": entry.ts, "of_op": entry.op})
            return added_any

        if entry.op == "feedback":
            return self._undo_feedback(entry)

        # reflect / decay / import / export / undo themselves: not undoable
        return False
