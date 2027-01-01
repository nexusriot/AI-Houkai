"""Scopes: one collection shared by several owners, agents and sessions.

The centre of this file is the leak test. It puts two owners' memories in one
store and, as one of them, goes through every way a store can be read or
changed; nothing of the other's may come back or be altered. Every public
method of the store has to be listed here as a read, a write or exempt, so a
method added later cannot go unexamined.
"""

from __future__ import annotations

import asyncio
import gzip
import inspect
import json
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as mcp_mod
from ai_houkai.cli.main import app
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import (
    AsyncMemoryStore, Memory, MemoryStore, QuotaExceededError, Scope, ScopeError)
from ai_houkai.testing import FakeEmbedder

ALICE, BOB = "ALICECANARY", "BOBCANARY"
FAR = 4_000_000_000.0   # a moment after everything in these tests


def _fill(store: MemoryStore, who: str, mark: str) -> dict[str, str]:
    """One owner's memories of every kind; returns their ids by role."""
    with store.scoped(owner_id=who):
        ids = {}
        ids["a"] = store.remember(f"{mark} the parcel depot opens at seven", tags=[f"{mark}-tag"],
                                  source=f"{mark}-source",
                                  anchors=[{"repo": "depot", "path": f"{mark}.py",
                                            "find": mark}]).id
        ids["b"] = store.remember(f"{mark} the night shift sorts parcels by region",
                                  type="procedural", pinned=True).id
        ids["c"] = store.remember(f"{mark} the scanner firmware was updated", type="episodic").id
        store.link(ids["a"], ids["b"], "related")
        store.link(ids["b"], ids["c"], "refines")
        store.edit(ids["c"], text=f"{mark} the scanner firmware was updated twice")
        old = store.remember(f"{mark} the depot opens at eight").id
        store.supersede(old, ids["a"])
        ids["old"] = old
        ids["trashed"] = store.remember(f"{mark} a note to throw away").id
        store.trash(ids["trashed"])
        ids["gone"] = store.remember(f"{mark} a note to forget").id
        store.forget(ids["gone"])
        store.fact_assert(f"{mark}-gateway", "status", f"{mark}-deprecated")
        store.diary_write("scout", f"{mark} checked the conveyor belts today")
        store.ingest(f"# {mark} handbook\n\n{mark} parcels over thirty kilos need two people.\n\n"
                     f"{mark} fragile parcels travel on the top shelf.\n", source=f"text:{mark}-handbook")
        store.feedback([ids["a"]], "helpful")
        ids["gap"] = store.gap_open(f"{mark} who sorts the parcels at night")[0].id
        ids["expired"] = store.remember(f"{mark} a note that has expired", expires_at=1.0).id
    return ids


@pytest.fixture()
def world(tmp_path):
    store = MemoryStore(path=str(tmp_path / "store"), collection="scopes",
                        embedding_function=FakeEmbedder())
    store.remember("GLOBALCANARY a note that belongs to nobody")
    alice, bob = _fill(store, "alice", ALICE), _fill(store, "bob", BOB)
    yield store, alice, bob
    store.client.close()


def _dump(value) -> str:
    """Everything a result says, as text."""
    if inspect.isgenerator(value):
        value = list(value)
    if isinstance(value, dict):
        return " ".join(_dump(k) + " " + _dump(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return " ".join(_dump(v) for v in value)
    for attr in ("to_dict", "to_line"):
        if hasattr(value, attr) and not isinstance(value, type):
            try:
                return repr(value) + " " + json.dumps(getattr(value, attr)(), default=repr)
            except TypeError:
                break
    return repr(value) + " " + " ".join(
        _dump(getattr(value, name)) for name in ("text", "memories", "packed", "changes",
                                                  "nodes", "edges", "memory")
        if hasattr(value, name) and not isinstance(value, (str, bytes)))


# What alice may do to look around: name -> call(store, alice ids, bob ids).
READS = {
    "recall": lambda s, a, b: [s.recall("parcel depot scanner", k=50),
                               s.recall("parcel", k=50, mode="hybrid", lexical_index="corpus",
                                        include_superseded=True, include_expired=True),
                               s.recall(BOB, k=50, mode="hybrid", explain=True)],
    "recall_pack": lambda s, a, b: [s.recall_pack("parcel depot", token_budget=4000,
                                                  include_pinned=True),
                                    s.recall_pack(BOB, token_budget=4000, compress=True)],
    "auto_context_pack": lambda s, a, b: s.auto_context_pack(
        "sort the parcels at the depot by region", token_budget=4000),
    "answer_confidence": lambda s, a, b: s.answer_confidence(
        f"{BOB} parcel depot", s.recall("parcel depot", k=50)),
    "wakeup_pack": lambda s, a, b: s.wakeup_pack(token_budget=4000),
    "list_recent": lambda s, a, b: s.list_recent(500, include_superseded=True,
                                                 include_expired=True),
    "get": lambda s, a, b: [s.get(i) for i in b.values()],
    "get_many": lambda s, a, b: s.get_many([*b.values(), *a.values()]),
    "get_at": lambda s, a, b: [s.get_at(i, FAR) for i in b.values()],
    "state_at": lambda s, a, b: s.state_at(FAR),
    "history": lambda s, a, b: [s.history(i) for i in b.values()],
    "versions": lambda s, a, b: [s.versions(i) for i in b.values()],
    "changes": lambda s, a, b: s.changes(include="full"),
    "journal": lambda s, a, b: [list(s.journal.read(include_archives=True)),
                                s.journal.tail(500), list(s.journal.read_from(0)),
                                [s.journal.find_by_seq(n) for n in range(1, 120)]],
    "neighbors": lambda s, a, b: [s.neighbors(i, direction=d) for i in [*a.values(), *b.values()]
                                  for d in ("out", "in", "both") if s.get(i)],
    "subgraph": lambda s, a, b: s.subgraph([*a.values(), *b.values()], depth=3, direction="both"),
    "find_path": lambda s, a, b: [s.find_path(a["a"], b["c"]), s.find_path(a["a"], a["c"])],
    "find_conflicts": lambda s, a, b: s.find_conflicts(threshold=0.0),
    "find_by_content_hash": lambda s, a, b: s.find_by_content_hash(
        f"{BOB} the parcel depot opens at seven"),
    "list_tags": lambda s, a, b: s.list_tags(include_superseded=True),
    "list_sources": lambda s, a, b: s.list_sources(),
    "source_status": lambda s, a, b: s.source_status(f"text:{BOB}-handbook"),
    "fact_query": lambda s, a, b: [s.fact_query(), s.fact_query(f"{BOB}-gateway")],
    "fact_timeline": lambda s, a, b: s.fact_timeline(f"{BOB}-gateway"),
    "diary_read": lambda s, a, b: s.diary_read("scout", last_n=50),
    "trash_list": lambda s, a, b: s.trash_list(),
    "eviction_plan": lambda s, a, b: s.eviction_plan(0),
    "quota_status": lambda s, a, b: s.quota_status(),
    "plan_autolinks": lambda s, a, b: s.plan_autolinks(),
    "prune_autolinks": lambda s, a, b: s.prune_autolinks(),
    "plan_corecall_links": lambda s, a, b: s.plan_corecall_links(min_count=1),
    "corecall_stats": lambda s, a, b: s.corecall_stats(),
    "backfill_entities": lambda s, a, b: s.backfill_entities(),
    "pii_scan": lambda s, a, b: s.pii_scan(),
    "verify_code": lambda s, a, b: [s.verify_code(root=".").to_dict(),
                                    s.verify_code([a["a"]], root=".").to_dict()],
    "gap_list": lambda s, a, b: s.gap_list("all"),
    "gap_matches": lambda s, a, b: s.gap_matches(f"{BOB} the parcel depot", threshold=0.01),
    "gap_status": lambda s, a, b: s.gap_status(),
    "gap_replay": lambda s, a, b: s.gap_replay(threshold=0.01),
    "purge_expired": lambda s, a, b: s.purge_expired(dry_run=True),
    "forget_source": lambda s, a, b: s.forget_source(f"text:{BOB}-handbook"),
    "count": lambda s, a, b: s.count(),
    "export": lambda s, a, b: _exported(s),
    "collection": lambda s, a, b: [s.collection.get(include=["documents", "metadatas"]),
                                   s.collection.get(ids=list(b.values())),
                                   s.collection.get(where={"type": "semantic"})],
}


def _exported(store: MemoryStore) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.ahkai"
        store.export(path, include_superseded=True)
        return gzip.decompress(path.read_bytes()).decode("utf-8")


def _raises(fn, *errors) -> bool:
    try:
        fn()
    except errors:
        return True
    return False


# What alice may try on bob's memories; each must leave them as they were.
WRITES = {
    "edit": lambda s, a, b: _raises(lambda: s.edit(b["a"], text="taken over"), KeyError, ValueError),
    "forget": lambda s, a, b: s.forget(b["a"]),
    "forget_many": lambda s, a, b: s.forget_many(b.values()),
    "trash": lambda s, a, b: s.trash(b["a"]),
    "trash_many": lambda s, a, b: s.trash_many(b.values()),
    "trash_restore": lambda s, a, b: s.trash_restore(b["trashed"]),
    "trash_purge": lambda s, a, b: s.trash_purge(b["trashed"]),
    "trash_purge_expired": lambda s, a, b: s.trash_purge_expired(1e-9, now=FAR),
    "link": lambda s, a, b: _raises(lambda: s.link(a["a"], b["a"]), KeyError, ValueError),
    "unlink": lambda s, a, b: _raises(lambda: s.unlink(b["a"], b["b"]), KeyError, ValueError),
    "supersede": lambda s, a, b: _raises(lambda: s.supersede(b["a"], a["a"]),
                                         KeyError, ValueError),
    "restore": lambda s, a, b: _raises(lambda: s.restore(b["old"]), KeyError, ValueError),
    "merge": lambda s, a, b: _raises(lambda: s.merge(a["a"], b["a"]), KeyError, ValueError),
    "feedback": lambda s, a, b: _raises(lambda: s.feedback([b["a"]], "wrong"),
                                        KeyError, ValueError),
    "gap_resolve": lambda s, a, b: _raises(lambda: s.gap_resolve(b["gap"], a["a"]),
                                           KeyError, ValueError),
    "reanchor": lambda s, a, b: _raises(lambda: s.reanchor([b["a"]], root="."), KeyError),
    "note_use": lambda s, a, b: s.note_use([b["a"]], "linked"),
    "note_write": lambda s, a, b: s.note_write([b["a"]]),
    "note_recall": lambda s, a, b: s.note_recall(f"{BOB} parcel depot", [b["a"]]),
    "touch": lambda s, a, b: None,   # given a row it could not have read: see the test
    "undo": lambda s, a, b: None,    # likewise
    "rename_tag": lambda s, a, b: s.rename_tag(f"{BOB}-tag", "stolen"),
    "merge_tags": lambda s, a, b: s.merge_tags([f"{BOB}-tag"], "stolen"),
    "delete_tag": lambda s, a, b: s.delete_tag(f"{BOB}-tag"),
    "fact_retract": lambda s, a, b: s.fact_retract(f"{BOB}-gateway", "status"),
    "evict": lambda s, a, b: s.evict(10_000),
    "apply_autolinks": lambda s, a, b: s.apply_autolinks(s.plan_autolinks()),
    "apply_corecall_links": lambda s, a, b: s.apply_corecall_links(
        s.plan_corecall_links(min_count=1)),
    # Writes of alice's own, which must land in her scope and nowhere else.
    "remember": lambda s, a, b: s.remember(f"{BOB} the parcel depot opens at seven",
                                           idempotent=True, on_conflict="supersede"),
    "remember_many": lambda s, a, b: s.remember_many(
        [f"{BOB} the night shift sorts parcels by region"], idempotent=True,
        on_conflict="supersede"),
    "checkpoint": lambda s, a, b: s.checkpoint([f"{ALICE} a checkpoint note"]),
    "gap_open": lambda s, a, b: s.gap_open(f"{BOB} who sorts the parcels at night"),
    "diary_write": lambda s, a, b: s.diary_write("scout", f"{ALICE} another day"),
    "fact_assert": lambda s, a, b: s.fact_assert(f"{BOB}-gateway", "status", "alive"),
    "ingest": lambda s, a, b: s.ingest(f"{ALICE} a different handbook entirely.\n",
                                       source=f"text:{BOB}-handbook"),
    "nuke": lambda s, a, b: s.nuke(),
}

# Refused within a scope: they work on every row or none.
WHOLE_STORE = {
    "backup": lambda s, tmp: s.backup(tmp / "backup"),
    "import_": lambda s, tmp: s.import_(tmp / "nothing.ahkai"),
    "rebuild_vectors": lambda s, tmp: s.rebuild_vectors(),
    "repair_vectors": lambda s, tmp: s.repair_vectors(),
    "unindexed": lambda s, tmp: s.unindexed(),
    "links_reindex": lambda s, tmp: s.links_reindex(),
    "erase_scope": lambda s, tmp: s.erase_scope({"owner_id": "anyone"}),
    "sync_with": lambda s, tmp: s.sync_with(tmp),
    "sync_status": lambda s, tmp: s.sync_status(tmp),
    "compact_journal": lambda s, tmp: s.compact_journal(),
    "encrypt_journal": lambda s, tmp: s.encrypt_journal(),
}

# Nothing of any memory comes back, or the caller already holds what is used.
EXEMPT = {
    "as_actor", "scoped", "scope", "enter_read_only", "entity_registry", "embedder_name",
    "embedder_status", "probe_embedding", "readiness", "metrics", "flush_touches",
    "pending_touches", "vector_index_ok", "links_status", "feedback_status", "quota_evicted",
    "trash_path", "privacy", "implicit_status", "answer_threshold",
    "code_root", "code_status", "anchor_info",
    # Take a plan or a parsed document built by the caller or by a scoped call above.
    "apply_fact_normalize", "plan_fact_normalize", "ingest_transcript",
    # Need a language model; tests/test_distill.py runs them within a scope.
    "distill_turns", "apply_distill",
}


def test_every_public_method_is_accounted_for():
    public = {name for name in dir(MemoryStore) if not name.startswith("_")}
    listed = set(READS) | set(WRITES) | set(WHOLE_STORE) | EXEMPT
    assert public - listed == set(), "say how each of these behaves within a scope"
    assert listed - public == set(), "these no longer exist"


class TestNoLeak:
    @pytest.mark.parametrize("name", sorted(READS))
    def test_a_read_returns_nothing_of_another_scope(self, world, name):
        store, alice, bob = world
        with store.scoped(owner_id="alice"):
            seen = _dump(READS[name](store, alice, bob))
        assert BOB not in seen
        assert "GLOBALCANARY" not in seen
        for mid in bob.values():
            assert mid not in seen

    def test_the_reads_do_return_ones_own(self, world):
        store, alice, bob = world
        with store.scoped(owner_id="alice"):
            for name in ("recall", "recall_pack", "auto_context_pack", "list_recent", "state_at",
                         "changes", "journal", "neighbors", "subgraph", "list_tags",
                         "list_sources", "fact_query", "diary_read", "trash_list", "export",
                         "wakeup_pack", "get_many"):
                assert ALICE in _dump(READS[name](store, alice, bob)), name
            assert store.find_path(alice["a"], alice["c"])
            assert store.count() == sum(1 for m in store.list_recent(
                500, include_superseded=True, include_expired=True))

    @pytest.mark.parametrize("name", sorted(WRITES))
    def test_a_write_changes_nothing_of_another_scope(self, world, name):
        store, alice, bob = world

        def others() -> dict:
            rows = {m.id: m.to_dict() for m in store.list_recent(
                500, include_superseded=True, include_expired=True)
                if m.owner_id != "alice"}
            for row in rows.values():
                row.pop("last_accessed"), row.pop("access_count")
            trash = sorted(e.memory_id for e in store.trash_list()
                           if e.memory.get("owner_id") != "alice")
            return {"rows": rows, "trash": trash,
                    "sources": [s.to_dict() for s in store.list_sources()]}

        before = others()
        with store.scoped(owner_id="alice"):
            WRITES[name](store, alice, bob)
        assert others() == before

    def test_an_entry_of_another_scope_is_not_undone(self, world):
        store, alice, bob = world
        entries = [e for e in store.journal.read() if e.id in bob.values()]
        assert {e.op for e in entries} >= {"remember", "edit", "forget", "supersede", "link"}
        before = {m.id: m.to_dict() for m in store.list_recent(500, include_superseded=True,
                                                               include_expired=True)}
        with store.scoped(owner_id="alice"):
            assert [store.undo(e) for e in entries] == [False] * len(entries)
        assert {m.id: m.to_dict() for m in store.list_recent(
            500, include_superseded=True, include_expired=True)} == before

    def test_touching_a_row_of_another_scope_is_harmless(self, world):
        store, alice, bob = world
        theirs = store.get(bob["a"])
        with store.scoped(owner_id="alice"):
            store.touch([theirs])
            assert store.get(bob["a"]) is None

    @pytest.mark.parametrize("name", sorted(WHOLE_STORE))
    def test_whole_store_work_is_refused_within_a_scope(self, world, name, tmp_path):
        store, _, _ = world
        with store.scoped(owner_id="alice"), pytest.raises(ScopeError, match="whole collection"):
            WHOLE_STORE[name](store, tmp_path)

    def test_a_scoped_nuke_removes_that_scope_only(self, world):
        store, alice, bob = world
        with store.scoped(owner_id="alice"):
            assert store.nuke() > 0
            assert store.count() == 0
            assert store.state_at(FAR) == []
            assert store.list_sources() == []
        left = store.list_recent(500, include_superseded=True, include_expired=True)
        assert {m.owner_id for m in left} == {"", "bob"}
        assert {m.owner_id for m in store.state_at(FAR)} == {"", "bob"}
        with store.scoped(owner_id="bob"):
            assert store.source_status(f"text:{BOB}-handbook") is not None

    def test_a_whole_store_nuke_empties_every_scope(self, world):
        store, _, _ = world
        store.nuke()
        with store.scoped(owner_id="bob"):
            assert store.state_at(FAR) == [] and store.count() == 0


class TestUnscopedIsUnchanged:
    def test_a_row_written_without_a_scope_carries_no_scope_keys(self, world):
        store, _, _ = world
        mem = store.remember("nobody's in particular")
        assert not set(mem.to_dict()) & {"owner_id", "agent_id", "session_id"}
        assert not set(mem.to_metadata()) & {"owner_id", "agent_id", "session_id"}
        stored = store.collection.get(ids=[mem.id], include=["metadatas"])["metadatas"][0]
        assert not set(stored) & {"owner_id", "agent_id", "session_id"}

    def test_an_unscoped_read_sees_every_scope(self, world):
        store, alice, bob = world
        seen = _dump(store.list_recent(500))
        assert ALICE in seen and BOB in seen and "GLOBALCANARY" in seen
        assert store.get(alice["a"]).owner_id == "alice"

    def test_a_scope_ranks_as_a_store_of_its_own_would(self, tmp_path):
        texts = [f"note {i} about parcels, depots and the {w} shift"
                 for i, w in enumerate(["night", "day", "late", "early", "swing"] * 4)]

        def ranked(path, shared: bool):
            store = MemoryStore(path=str(path), embedding_function=FakeEmbedder())
            try:
                if shared:
                    store.remember_many(f"somebody else's {t}" for t in texts)
                    with store.scoped(owner_id="bob"):
                        store.remember_many(f"bob's {t}" for t in texts)
                with store.scoped(owner_id="alice" if shared else ""):
                    store.remember_many(texts)
                    return store.recall("night shift parcels", k=5, mode="hybrid", touch=False)
            finally:
                store.client.close()

        alone, shared = ranked(tmp_path / "alone", False), ranked(tmp_path / "shared", True)
        assert [m.text for m, _ in shared] == [m.text for m, _ in alone]
        assert [s for _, s in shared] == pytest.approx([s for _, s in alone], abs=1e-4)

    def test_a_snapshot_without_scope_keys_reads_as_unscoped(self):
        row = Memory(id="x", text="old", type="semantic").to_dict()
        assert Memory.from_dict(row).scope == Scope()
        assert Memory.from_record("x", "old", {"type": "semantic"}).scope == Scope()
        assert not Scope().matches({"owner_id": "a"}) is False   # an empty scope matches all
        assert Scope(owner_id="a").matches(row) is False


class TestScope:
    def test_levels_narrow_and_cannot_be_left(self, world):
        store, _, _ = world
        with store.scoped(owner_id="alice") as outer:
            assert outer == Scope(owner_id="alice") == store.scope
            with store.scoped(agent_id="planner", session_id="s1") as inner:
                assert inner == Scope("alice", "planner", "s1")
                mem = store.remember("planned in session one")
                assert (mem.owner_id, mem.agent_id, mem.session_id) == ("alice", "planner", "s1")
                with store.scoped(owner_id="alice"):
                    assert store.scope == inner
                with pytest.raises(ScopeError, match="cannot be changed"):
                    with store.scoped(owner_id="bob"):
                        pass
                with pytest.raises(ScopeError, match="cannot be changed"):
                    with store.scoped(session_id="s2"):
                        pass
                assert store.scope == inner
            assert store.scope == outer
            # The owner sees what her agent's session wrote; another session does not.
            assert store.get(mem.id) is not None
            with store.scoped(session_id="s2"):
                assert store.get(mem.id) is None
        assert store.scope == Scope()

    def test_the_scope_is_restored_after_an_error(self, world):
        store, _, _ = world
        with pytest.raises(RuntimeError):
            with store.scoped(owner_id="alice"):
                raise RuntimeError("boom")
        assert store.scope == Scope()

    def test_a_store_can_be_opened_within_a_scope(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "s"), embedding_function=FakeEmbedder(),
                            scope={"owner_id": "alice"})
        try:
            mem = store.remember("hers from the start")
            assert mem.owner_id == "alice" and store.scope == Scope(owner_id="alice")
            with pytest.raises(ScopeError):
                with store.scoped(owner_id="bob"):
                    pass
        finally:
            store.client.close()

    @pytest.mark.parametrize("bad", [" padded", "tab\tinside", "x" * 257, "half \ud83d"])
    def test_an_unusable_value_is_refused(self, bad):
        with pytest.raises(ValueError):
            Scope(owner_id=bad)

    def test_what_a_scope_is_built_from(self):
        assert Scope.of(None) == Scope() and not Scope()
        assert Scope.of({"owner_id": "a", "agent_id": None}) == Scope(owner_id="a")
        with pytest.raises(ScopeError, match="unknown scope field"):
            Scope.of({"tenant": "a"})
        with pytest.raises(ScopeError):
            Scope(owner_id=7)
        env = {"AI_HOUKAI_OWNER_ID": " a ", "AI_HOUKAI_SESSION_ID": "s"}
        assert Scope.from_env(env) == Scope(owner_id="a", session_id="s")
        assert Scope.from_env({}) == Scope()
        assert Scope("a", "b").where({"type": "x"}) == {
            "$and": [{"type": "x"}, {"owner_id": "a"}, {"agent_id": "b"}]}
        assert Scope("a").where() == {"owner_id": "a"} and Scope().where() is None

    def test_the_same_text_is_kept_once_in_each_scope(self, world):
        store, _, _ = world
        with store.scoped(owner_id="alice"):
            first = store.remember("the same sentence for everyone", idempotent=True)
            assert store.remember("the same sentence for everyone", idempotent=True).id == first.id
        with store.scoped(owner_id="bob"):
            other = store.remember("the same sentence for everyone", idempotent=True)
        assert other.id != first.id and other.owner_id == "bob"

    def test_a_conflict_is_settled_within_the_scope(self, world):
        store, _, bob = world
        with store.scoped(owner_id="alice"):
            store.remember(f"{BOB} the parcel depot opens at seven", on_conflict="supersede")
        assert store.get(bob["a"]).superseded_by == ""

    def test_the_same_source_is_filed_in_each_scope(self, world):
        store, _, _ = world
        text = "# Shared\n\nOne paragraph that both of them file.\n"
        with store.scoped(owner_id="alice"):
            store.ingest(text, source="text:shared")
        with store.scoped(owner_id="bob"):
            store.ingest(text, source="text:shared")
            assert store.source_status("text:shared").live == 1
            assert [m.owner_id for m in store.list_recent(500) if m.source == "text:shared"] == ["bob"]
        assert len([m for m in store.list_recent(500) if m.source == "text:shared"]) == 2

    def test_journal_entries_name_their_scope(self, world):
        store, alice, _ = world
        links = [e for e in store.journal.read(op="link") if e.id == alice["a"]]
        assert links and links[0].meta["memory_scope"] == {"owner_id": "alice"}
        plain = store.remember("outside any scope")
        entry = next(e for e in store.journal.read() if e.id == plain.id)
        assert "memory_scope" not in entry.meta


class TestQuotaAndCounts:
    def test_the_cap_is_counted_within_the_scope(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "s"), embedding_function=FakeEmbedder(),
                            max_memories=2, quota_policy="reject")
        try:
            for who in ("alice", "bob"):
                with store.scoped(owner_id=who):
                    store.remember(f"{who} one"), store.remember(f"{who} two")
                    status = store.quota_status()
                    assert (status["used"], status["max"]) == (2, 2)
                    assert status["scope"] == {"owner_id": who}
                    with pytest.raises(QuotaExceededError):
                        store.remember(f"{who} three")
            assert store.count() == 4
            assert "scope" not in store.quota_status()
        finally:
            store.client.close()

    def test_eviction_takes_only_from_the_scope(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "s"), embedding_function=FakeEmbedder(),
                            max_memories=3, quota_policy="lru", quota_protect_types=())
        try:
            with store.scoped(owner_id="bob"):
                kept = [store.remember(f"bob {i}", type="episodic").id for i in range(3)]
            with store.scoped(owner_id="alice"):
                for i in range(6):
                    store.remember(f"alice {i}", type="episodic")
                assert store.count() <= 3
            assert set(store.get_many(kept)) == set(kept)
        finally:
            store.client.close()


class TestAsync:
    def test_an_async_store_is_opened_within_a_scope(self, tmp_path):

        async def run():
            async with AsyncMemoryStore(path=str(tmp_path / "s"),
                                        embedding_function=FakeEmbedder(),
                                        scope=Scope(owner_id="alice")) as store:
                mem = await store.remember("written through the async store")
                return mem.owner_id
        assert asyncio.run(run()) == "alice"


@pytest.fixture()
def server(world):
    store, alice, bob = world
    httpd = make_server(port=0, store=store)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def call(method, path, body=None, **headers):
        data = None if body is None else json.dumps(body).encode()
        req = Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}", data=data,
                      method=method, headers={"Content-Type": "application/json", **headers})
        try:
            with urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except HTTPError as exc:
            return exc.code, json.loads(exc.read())

    yield call, store, alice, bob
    httpd.shutdown()
    httpd.server_close()
    thread.join(5)


class TestHttp:
    AS_ALICE = {"X-Houkai-Owner": "alice"}

    def test_a_request_is_served_within_its_scope(self, server):
        call, store, alice, bob = server
        status, body = call("POST", "/recall", {"query": "parcel depot", "k": 50}, **self.AS_ALICE)
        assert status == 200
        text = json.dumps(body)
        assert ALICE in text and BOB not in text and "GLOBALCANARY" not in text
        assert call("GET", f"/memories/{bob['a']}", **self.AS_ALICE)[0] == 404
        assert call("GET", f"/memories/{alice['a']}", **self.AS_ALICE)[1]["owner_id"] == "alice"
        assert call("DELETE", f"/memories/{bob['a']}", **self.AS_ALICE)[0] == 404
        assert store.get(bob["a"]) is not None
        assert store.scope == Scope()

    def test_a_write_is_stamped_with_the_request_scope(self, server):
        call, store, _, _ = server
        status, body = call("POST", "/memories", {"text": "over the wire"},
                            **{"X-Houkai-Owner": "carol", "X-Houkai-Session": "s9"})
        assert status in (200, 201)
        mem = store.get(body["id"])
        assert (mem.owner_id, mem.agent_id, mem.session_id) == ("carol", "", "s9")

    def test_the_change_feed_is_scoped_too(self, server):
        call, _, _, bob = server
        status, body = call("GET", "/changes?include=full", **self.AS_ALICE)
        assert status == 200
        text = json.dumps(body)
        assert ALICE in text and BOB not in text
        assert not any(mid in text for mid in bob.values())

    def test_a_request_without_headers_sees_everything(self, server):
        call, _, _, _ = server
        text = json.dumps(call("POST", "/recall", {"query": "parcel depot", "k": 50})[1])
        assert ALICE in text and BOB in text

    def test_an_unusable_scope_is_the_callers_mistake(self, server):
        call, _, _, _ = server
        status, body = call("GET", "/stats", **{"X-Houkai-Owner": "x" * 300})
        assert status == 400 and "owner_id" in body["error"]

    def test_a_request_cannot_leave_the_servers_scope(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "s"), embedding_function=FakeEmbedder(),
                            scope=Scope(owner_id="alice"))
        httpd = make_server(port=0, store=store)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            req = Request(f"http://127.0.0.1:{httpd.server_address[1]}/stats",
                          headers={"X-Houkai-Owner": "bob"})
            with pytest.raises(HTTPError) as caught:
                urlopen(req, timeout=30)
            assert caught.value.code == 400
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(5)
            store.client.close()


class TestCli:
    def _run(self, path, *args):
        result = CliRunner().invoke(app, ["--store", str(path), *args])
        assert result.exit_code == 0, result.output
        # An empty listing also says so on stderr, which the runner mixes in.
        start = result.output.find("[")
        return result.output[start:] if start >= 0 and "json" in args else result.output

    def test_flags_scope_every_command(self, tmp_path):
        path = tmp_path / "chroma"
        self._run(path, "--owner", "alice", "remember", f"{ALICE} hers")
        self._run(path, "--owner", "bob", "--session", "s1", "remember", f"{BOB} his")
        hers = json.loads(self._run(path, "--owner", "alice", "list", "--format", "json"))
        assert [m["owner_id"] for m in hers] == ["alice"] and ALICE in hers[0]["text"]
        his = json.loads(self._run(path, "--owner", "bob", "list", "--format", "json"))
        assert (his[0]["owner_id"], his[0]["session_id"]) == ("bob", "s1")
        assert json.loads(self._run(path, "--owner", "bob", "--session", "s2",
                                    "list", "--format", "json")) == []
        assert len(json.loads(self._run(path, "list", "--format", "json"))) == 2

    def test_the_environment_scopes_it_as_well(self, tmp_path, monkeypatch):
        path = tmp_path / "chroma"
        self._run(path, "--owner", "alice", "remember", f"{ALICE} hers")
        self._run(path, "remember", "nobody's")
        monkeypatch.setenv("AI_HOUKAI_OWNER_ID", "alice")
        assert len(json.loads(self._run(path, "list", "--format", "json"))) == 1

    def test_an_unusable_value_is_reported(self, tmp_path):
        result = CliRunner().invoke(app, ["--store", str(tmp_path / "c"),
                                          "--owner", "x" * 300, "list"])
        assert result.exit_code != 0 and "owner_id" in result.output


class TestMcp:
    def test_the_server_takes_its_scope_from_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "chroma"))
        monkeypatch.setenv("AI_HOUKAI_OWNER_ID", "alice")
        monkeypatch.setenv("AI_HOUKAI_AGENT_ID", "planner")
        monkeypatch.setattr(mcp_mod, "_store", None)
        try:
            store = mcp_mod.get_store()
            assert store.scope == Scope("alice", "planner")
            made = mcp_mod.remember(f"{ALICE} through a tool")
            mem = store.get(made["id"])
            assert (mem.owner_id, mem.agent_id) == ("alice", "planner")
            assert mcp_mod.get(made["id"])["owner_id"] == "alice"
            assert mcp_mod.stats()["scope"] == {"owner_id": "alice", "agent_id": "planner"}
        finally:
            if mcp_mod._store is not None:
                mcp_mod._store.client.close()
            monkeypatch.setattr(mcp_mod, "_store", None)
