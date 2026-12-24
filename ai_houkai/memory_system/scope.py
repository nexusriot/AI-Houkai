"""Working within a scope: one owner, agent or session of a shared collection.

The scope is ambient. A store in one stamps what it writes and is handed a
narrowed collection and journal, so no read path has to remember to filter.
:class:`~.models.Scope` holds the matching rules; this is the store's side.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Mapping

from .journal import FilteredJournal, Journal, JournalEntry
from .models import Scope, ScopeError


class ScopeMixin:
    @property
    def journal(self) -> Any:
        """The journal, showing a scope only what happened inside it."""
        if self._scope:
            return FilteredJournal(self._journal_log, self._journaled_in_scope)
        return self._journal_log

    @journal.setter
    def journal(self, value: Journal) -> None:
        self._journal_log = value

    def _journaled_in_scope(self, entry: JournalEntry) -> bool:
        """Whether a journal entry is about a memory of the scope in force.

        An entry written within a scope says so; one from before scopes, or
        written outside any, is judged by the rows it carries. A whole-store
        nuke concerns every scope.
        """
        meta = entry.meta or {}
        if "memory_scope" in meta:
            return self._scope.matches(meta["memory_scope"])
        if entry.op == "nuke":
            return True
        return any(row is not None and self._scope.matches(row)
                   for row in (entry.before, entry.after))

    def _scope_meta(self, meta: "Mapping[str, Any] | None") -> dict[str, Any]:
        """*meta* for a journal entry, naming the scope it was written in."""
        if not self._scope:
            return dict(meta or {})
        return {**(meta or {}), "memory_scope": self._scope.as_dict()}

    def _whole_store_only(self, what: str) -> None:
        """Refuse *what* within a scope: it works on every row or none."""
        if self._scope:
            raise ScopeError(f"{what} works on the whole collection; "
                             f"it cannot be run within a scope")

    @property
    def scope(self) -> Scope:
        """The scope in force: the store's own, narrowed by :meth:`scoped`."""
        return self._scope

    @contextmanager
    def scoped(self, scope: "Scope | Mapping[str, Any] | None" = None, *,
               owner_id: str = "", agent_id: str = "", session_id: str = "") -> Iterator[Scope]:
        """Work within a scope: only its memories are seen, and a memory
        written is stamped with it.

        Give a :class:`Scope` or the levels by name. Inside another scope this
        one can add levels but not change one already set
        (:class:`ScopeError`), so code handed a scoped store cannot leave it.
        An empty scope changes nothing. Like :meth:`as_actor`, it holds for
        this store object, not for one thread of it.
        """
        inner = Scope.of(scope).narrowed(Scope(owner_id, agent_id, session_id))
        previous = self._scope
        self._scope = previous.narrowed(inner)
        try:
            yield self._scope
        finally:
            self._scope = previous
