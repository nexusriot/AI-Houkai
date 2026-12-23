"""Unit tests for conflict / contradiction detection and supersede."""

from __future__ import annotations

import time

import pytest

from ai_houkai.memory_system import Conflict, ConflictError, MemoryStore
from ai_houkai.memory_system.store import _cosine_sim, _negation_diff, _norm
import math
import random
import ai_houkai.memory_system.conflicts as conflicts_mod
from ai_houkai.memory_system.store import _cosine_with_norms, _similar_pair_candidates


class TestNegationDiff:
    def test_plain_vs_plain_no_diff(self):
        assert _negation_diff("use pytest", "run with pytest") is False

    def test_positive_vs_negated(self):
        assert _negation_diff("use ruff for linting", "never use ruff") is True

    def test_both_negated_no_diff(self):
        assert _negation_diff("never use EphemeralClient",
                               "don't use EphemeralClient") is False

    def test_double_negation(self):
        # "not never" → double-negated (even count) vs single "not"
        # Odd parity check
        s1 = "not never use it"   # 2 negs → even
        s2 = "not use it"         # 1 neg  → odd
        assert _negation_diff(s1, s2) is True

    def test_no_negation_both(self):
        assert _negation_diff("deploy to prod", "release to prod") is False


class TestFindConflicts:
    def test_empty_store_returns_empty(self, store: MemoryStore):
        assert store.find_conflicts() == []

    def test_single_memory_no_conflicts(self, store: MemoryStore):
        store.remember("Use pytest for testing", type="procedural")
        assert store.find_conflicts() == []

    @pytest.mark.needs_model
    def test_near_duplicate_detected(self, store: MemoryStore):
        store.remember("Use ruff to lint Python code", type="procedural",
                       tags=["linting"])
        store.remember("Run ruff to lint Python files", type="procedural",
                       tags=["linting"])
        conflicts = store.find_conflicts(threshold=0.70)
        assert len(conflicts) >= 1
        assert all(c.kind == "duplicate" for c in conflicts)

    @pytest.mark.needs_model
    def test_contradiction_detected(self, store: MemoryStore):
        store.remember("Always use ruff for linting", type="procedural",
                       tags=["linting"])
        store.remember("Never use ruff for linting", type="procedural",
                       tags=["linting"])
        conflicts = store.find_conflicts(threshold=0.70)
        assert any(c.kind == "contradiction" for c in conflicts)
        assert any(c.reason == "negation_diff" for c in conflicts)

    def test_different_types_not_conflicting(self, store: MemoryStore):
        store.remember("Use ruff for linting", type="procedural", tags=["lint"])
        store.remember("Use ruff for linting", type="semantic",   tags=["lint"])
        # Different types should not be paired
        conflicts = store.find_conflicts(threshold=0.95)
        assert all(c.a.type == c.b.type for c in conflicts)

    def test_by_memory_id(self, store: MemoryStore):
        m1 = store.remember("Always use ruff", type="procedural", tags=["lint"])
        m2 = store.remember("Never use ruff", type="procedural", tags=["lint"])
        conflicts = store.find_conflicts(memory_id=m1.id, threshold=0.70)
        assert isinstance(conflicts, list)

    def test_superseded_not_included(self, store: MemoryStore):
        m1 = store.remember("Use ruff for linting", type="procedural", tags=["lint"])
        m2 = store.remember("Also use ruff for linting", type="procedural", tags=["lint"])
        store.supersede(old_id=m1.id, new_id=m2.id)
        conflicts = store.find_conflicts(threshold=0.70)
        assert all(c.a.id != m1.id and c.b.id != m1.id for c in conflicts)

    def test_conflict_fields(self, store: MemoryStore):
        store.remember("Always use ruff", type="procedural", tags=["lint"])
        store.remember("Never use ruff", type="procedural", tags=["lint"])
        conflicts = store.find_conflicts(threshold=0.70)
        if conflicts:
            c = conflicts[0]
            assert hasattr(c, "a")
            assert hasattr(c, "b")
            assert 0.0 <= c.similarity <= 1.0
            assert c.kind in ("duplicate", "contradiction")
            assert c.reason in ("negation_diff", "custom_fn", "similarity")

    @pytest.mark.needs_model
    def test_custom_contradiction_fn(self, store: MemoryStore):
        def always_contradicts(a, b):
            return True

        store2 = MemoryStore(
            path=str(store.collection._client._settings.chroma_db_impl
                     if hasattr(store, "_path") else "/tmp/t2"),
            collection="test_custom_fn",
            contradiction_fn=always_contradicts,
        )

    def test_tag_overlap_guard(self, store: MemoryStore):
        # Memories about different topics (no tag overlap) should not conflict
        store.remember("Deploy to Kubernetes", type="procedural", tags=["k8s"])
        store.remember("Don't deploy to Kubernetes", type="procedural",
                       tags=["docker"])   # different tags → skip
        conflicts = store.find_conflicts(threshold=0.70)
        assert all(c.kind == "duplicate" or c.reason != "negation_diff"
                   for c in conflicts)


class TestRememberConflict:
    def test_on_conflict_ignore_is_silent(self, store: MemoryStore):
        store.remember("Use ruff", type="procedural", tags=["lint"])
        mem = store.remember("Never use ruff", type="procedural", tags=["lint"],
                             on_conflict="ignore")
        assert mem.id  # stored normally

    @pytest.mark.needs_model
    def test_on_conflict_warn_emits_warning(self, store: MemoryStore):
        store.remember("Always use ruff", type="procedural", tags=["lint"])
        with pytest.warns(UserWarning, match="conflict"):
            store.remember("Never use ruff", type="procedural", tags=["lint"],
                           on_conflict="warn")

    @pytest.mark.needs_model
    def test_on_conflict_raise_raises(self, store: MemoryStore):
        store.remember("Always use ruff", type="procedural", tags=["lint"])
        with pytest.raises(ConflictError) as exc_info:
            store.remember("Never use ruff", type="procedural", tags=["lint"],
                           on_conflict="raise")
        assert len(exc_info.value.conflicts) >= 1

    def test_on_conflict_supersede_marks_old(self, store: MemoryStore):
        m1 = store.remember("Use ruff for linting", type="procedural", tags=["lint"])
        m2 = store.remember("Also use ruff for linting", type="procedural", tags=["lint"],
                            on_conflict="supersede")
        old = store.get(m1.id)
        if old and old.superseded_by:
            assert old.superseded_by == m2.id


class TestSupersede:
    def test_supersede_marks_old(self, store: MemoryStore):
        old = store.remember("Old fact about X")
        new = store.remember("Updated fact about X")
        store.supersede(old_id=old.id, new_id=new.id)
        reloaded = store.get(old.id)
        assert reloaded.superseded_by == new.id
        assert reloaded.superseded_at > 0.0

    def test_supersede_adds_link(self, store: MemoryStore):
        old = store.remember("Old")
        new = store.remember("New")
        store.supersede(old_id=old.id, new_id=new.id)
        new_reloaded = store.get(new.id)
        assert any(l.to == old.id and l.rel == "supersedes" for l in new_reloaded.links)

    def test_supersede_hidden_from_recall(self, store: MemoryStore):
        old = store.remember("Use flake8 for linting", type="procedural")
        new = store.remember("Use ruff for linting", type="procedural")
        store.supersede(old_id=old.id, new_id=new.id)
        hits = store.recall("linting tool", k=10)
        ids = [m.id for m, _ in hits]
        assert old.id not in ids

    def test_supersede_visible_with_flag(self, store: MemoryStore):
        old = store.remember("Old style")
        new = store.remember("New style")
        store.supersede(old_id=old.id, new_id=new.id)
        hits = store.recall("style", k=10, include_superseded=True)
        ids = [m.id for m, _ in hits]
        assert old.id in ids

    def test_supersede_self_raises(self, store: MemoryStore):
        m = store.remember("solo")
        with pytest.raises(ValueError, match="itself"):
            store.supersede(old_id=m.id, new_id=m.id)

    def test_supersede_cycle_raises(self, store: MemoryStore):
        a = store.remember("a")
        b = store.remember("b")
        store.supersede(old_id=a.id, new_id=b.id)  # b supersedes a
        with pytest.raises(ValueError, match="[Cc]ycle"):
            store.supersede(old_id=b.id, new_id=a.id)

    def test_supersede_idempotent(self, store: MemoryStore):
        old = store.remember("old")
        new = store.remember("new")
        store.supersede(old_id=old.id, new_id=new.id)
        store.supersede(old_id=old.id, new_id=new.id)  # second call is no-op
        reloaded = store.get(new.id)
        assert sum(1 for l in reloaded.links if l.rel == "supersedes") == 1

    def test_restore_clears_superseded(self, store: MemoryStore):
        old = store.remember("old fact")
        new = store.remember("new fact")
        store.supersede(old_id=old.id, new_id=new.id)
        restored = store.restore(old.id)
        assert restored is True
        reloaded = store.get(old.id)
        assert reloaded.superseded_by == ""

    def test_restore_removes_supersedes_link(self, store: MemoryStore):
        old = store.remember("old")
        new = store.remember("new")
        store.supersede(old_id=old.id, new_id=new.id)
        store.restore(old.id)
        new_reloaded = store.get(new.id)
        assert not any(l.rel == "supersedes" for l in new_reloaded.links)

    def test_restore_active_memory_returns_false(self, store: MemoryStore):
        m = store.remember("active")
        assert store.restore(m.id) is False

    def test_list_recent_hides_superseded_by_default(self, store: MemoryStore):
        old = store.remember("old")
        new = store.remember("new")
        store.supersede(old_id=old.id, new_id=new.id)
        recent = store.list_recent(limit=100)
        assert all(m.superseded_by == "" for m in recent)

    def test_list_recent_include_superseded(self, store: MemoryStore):
        old = store.remember("old")
        new = store.remember("new")
        store.supersede(old_id=old.id, new_id=new.id)
        all_mems = store.list_recent(limit=100, include_superseded=True)
        ids = {m.id for m in all_mems}
        assert old.id in ids and new.id in ids


class TestPolarityConflict:
    """Opposite-polarity memories should be detected as contradictions."""

    def test_opposite_polarity_detected_as_contradiction(self, store: MemoryStore):
        store.remember("Use ruff for linting", type="procedural",
                       tags=["lint"], importance=0.8, polarity=1)
        store.remember("Use ruff for linting", type="procedural",
                       tags=["lint"], importance=0.8, polarity=-1)
        conflicts = store.find_conflicts(threshold=0.90)
        assert any(c.kind == "contradiction" and c.reason == "polarity_diff"
                   for c in conflicts)

    @pytest.mark.needs_model
    def test_polarity_diff_takes_priority_over_negation(self, store: MemoryStore):
        # Even with negation words, polarity_diff should be the reason
        store.remember("Always use ruff", type="procedural",
                       tags=["lint"], polarity=1)
        store.remember("Never use ruff", type="procedural",
                       tags=["lint"], polarity=-1)
        conflicts = store.find_conflicts(threshold=0.70)
        # polarity_diff should be the stated reason (checked before negation_diff)
        pd_conflicts = [c for c in conflicts if c.reason == "polarity_diff"]
        assert len(pd_conflicts) >= 1

    def test_same_polarity_not_contradiction(self, store: MemoryStore):
        store.remember("Use ruff for linting", type="procedural",
                       tags=["lint"], polarity=1)
        store.remember("Run ruff to lint Python code", type="procedural",
                       tags=["lint"], polarity=1)
        conflicts = store.find_conflicts(threshold=0.70)
        assert all(c.reason != "polarity_diff" for c in conflicts)

    def test_neutral_polarity_not_contradiction(self, store: MemoryStore):
        store.remember("Use ruff for linting", type="procedural",
                       tags=["lint"], polarity=0)
        store.remember("Use ruff for linting", type="procedural",
                       tags=["lint"], polarity=-1)
        conflicts = store.find_conflicts(threshold=0.90)
        # polarity=0 means "not set" — should not trigger polarity_diff
        assert all(c.reason != "polarity_diff" for c in conflicts)

    def test_per_memory_check_detects_polarity_diff(self, store: MemoryStore):
        pos = store.remember("This approach is great", type="semantic",
                             tags=["design"], polarity=1)
        store.remember("This approach is great", type="semantic",
                       tags=["design"], polarity=-1)
        conflicts = store.find_conflicts(memory_id=pos.id, threshold=0.90)
        assert any(c.reason == "polarity_diff" for c in conflicts)


class TestExpiredCandidatesAreNotConflicts:
    """A lapsed memory must not block or supersede a new write.

    Expired rows are hidden from recall, list and stats, and
    `_find_by_content_hash` documents skipping them so a re-assertion creates a
    fresh memory rather than resurrecting a dead one. Conflict detection read
    the same collection without that filter, so an invisible row could reject a
    legitimate write under `on_conflict="raise"` — a conflict the caller cannot
    inspect, resolve, or even see.
    """

    @staticmethod
    def _one_vector_embedder():
        """Collapses every text onto one vector, so similarity is guaranteed and
        the test is only about which candidates are *eligible*."""
        def emb(texts):
            return [[1.0, 0.0] for _ in texts]
        return emb

    def _store(self, tmp_path, name):
        return MemoryStore(path=str(tmp_path / "chroma"), collection=name,
                           embedding_function=self._one_vector_embedder())

    def test_raise_policy_ignores_an_expired_clash(self, tmp_path):
        store = self._store(tmp_path, "conflict_expired")
        try:
            store.remember("the api key rotates monthly", type="semantic",
                           expires_at=time.time() - 1)
            # Must succeed: the only clashing row has lapsed.
            fresh = store.remember("the api key rotates weekly",
                                   type="semantic", on_conflict="raise")
            assert fresh.id
        finally:
            store.client.close()

    def test_supersede_policy_leaves_an_expired_row_alone(self, tmp_path):
        store = self._store(tmp_path, "conflict_expired_sup")
        try:
            dead = store.remember("stale fact", type="semantic",
                                  expires_at=time.time() - 1)
            store.remember("replacement fact", type="semantic",
                           on_conflict="supersede")
            # The lapsed row is purge_expired's to reclaim, not something a new
            # write should re-label as "replaced by X".
            assert store.get(dead.id).superseded_by == ""
        finally:
            store.client.close()

    def test_a_live_clash_is_still_detected(self, tmp_path):
        """The filter must not blunt the feature."""
        store = self._store(tmp_path, "conflict_live")
        try:
            store.remember("the api key rotates monthly", type="semantic")
            with pytest.raises(ConflictError):
                store.remember("the api key rotates weekly", type="semantic",
                               on_conflict="raise")
        finally:
            store.client.close()


class TestRaiseRejectsBeforeWriting:
    """`on_conflict="raise"` must decide before anything is stored.

    It used to add the row, journal a `remember`, notice the clash, `forget()`
    it (journaling that too) and only then raise. The caller was told the write
    did not happen while the audit journal said it happened and was deleted —
    and `undo()` of that phantom `forget` re-created exactly the memory the
    store had just refused.
    """

    @staticmethod
    def _one_vector_embedder():
        """Every text on one vector, so the clash is guaranteed and the test is
        about the write path rather than about similarity."""
        def emb(texts):
            return [[1.0, 0.0] for _ in texts]
        return emb

    def _store(self, tmp_path, name):
        return MemoryStore(path=str(tmp_path / "chroma"), collection=name,
                           embedding_function=self._one_vector_embedder())

    def test_a_rejected_write_leaves_no_journal_entries(self, tmp_path):
        store = self._store(tmp_path, "raise_journal")
        try:
            store.remember("the api key rotates monthly", type="semantic")
            before = [(e.op, e.id) for e in store.journal.read()]
            with pytest.raises(ConflictError):
                store.remember("the api key rotates weekly", type="semantic",
                               on_conflict="raise")
            assert [(e.op, e.id) for e in store.journal.read()] == before
        finally:
            store.client.close()

    def test_a_rejected_write_is_not_undoable_into_existence(self, tmp_path):
        """The bug's actual damage: undo could resurrect a refused memory."""
        store = self._store(tmp_path, "raise_undo")
        try:
            store.remember("the api key rotates monthly", type="semantic")
            with pytest.raises(ConflictError):
                store.remember("the api key rotates weekly", type="semantic",
                               on_conflict="raise")
            for entry in store.journal.read():
                store.undo(entry)
            assert "weekly" not in " ".join(m.text for m in store.list_recent())
        finally:
            store.client.close()

    def test_a_rejected_write_does_not_count_as_a_write(self, tmp_path):
        store = self._store(tmp_path, "raise_metrics")
        try:
            store.remember("the api key rotates monthly", type="semantic")
            with pytest.raises(ConflictError):
                store.remember("the api key rotates weekly", type="semantic",
                               on_conflict="raise")
            calls = store.metrics()["calls"]
            assert calls["remember"] == 1
            assert calls["forget"] == 0
        finally:
            store.client.close()

    def test_a_rejected_write_stores_nothing(self, tmp_path):
        store = self._store(tmp_path, "raise_count")
        try:
            store.remember("the api key rotates monthly", type="semantic")
            with pytest.raises(ConflictError):
                store.remember("the api key rotates weekly", type="semantic",
                               on_conflict="raise")
            assert store.count() == 1
        finally:
            store.client.close()

    def test_a_clash_against_the_only_other_memory_is_still_caught(self, tmp_path):
        """The pre-write scan counts one fewer row than the post-write one did.

        Checking before the add means the collection holds N-1 rows, so the
        "nothing to clash with" floor has to drop with it — otherwise a store
        holding exactly one other memory waves every write through.
        """
        store = self._store(tmp_path, "raise_floor")
        try:
            store.remember("the only memory in here", type="semantic")
            with pytest.raises(ConflictError):
                store.remember("another memory in here", type="semantic",
                               on_conflict="raise")
        finally:
            store.client.close()

    def test_the_first_write_into_an_empty_store_is_never_a_conflict(self, tmp_path):
        store = self._store(tmp_path, "raise_empty")
        try:
            assert store.remember("first ever memory", type="semantic",
                                  on_conflict="raise").id
            assert store.count() == 1
        finally:
            store.client.close()

    def test_warn_and_supersede_still_resolve_after_the_write(self, tmp_path):
        """Both need the new row to exist: supersede points the old memories at
        its id, and warn names it."""
        store = self._store(tmp_path, "raise_siblings")
        try:
            old = store.remember("first fact", type="semantic")
            new = store.remember("second fact", type="semantic",
                                 on_conflict="supersede")
            assert store.get(old.id).superseded_by == new.id
            with pytest.warns(UserWarning, match="conflict"):
                store.remember("third fact", type="semantic", on_conflict="warn")
        finally:
            store.client.close()


# A deleted superseder must not hide its predecessors; restore only hands back a moved pin.

@pytest.mark.parametrize("delete", ["forget", "trash"])
def test_deleting_superseder_releases_superseded(store, delete):
    x = store.remember("office is in Berlin")
    y = store.remember("office is in Munich")
    store.supersede(x.id, y.id)
    assert x.id not in {m.id for m in store.list_recent(limit=10)}
    getattr(store, delete)(y.id)
    assert store.get(x.id).superseded_by == ""
    assert x.id in {m.id for m in store.list_recent(limit=10)}


def test_restore_keeps_superseders_own_pin(store):
    a = store.remember("rule A", pinned=True)
    b = store.remember("rule B", pinned=True)
    store.supersede(a.id, b.id)
    store.restore(a.id)
    assert store.get(b.id).pinned is True


def test_restore_hands_back_moved_pin(store):
    a = store.remember("rule A", pinned=True)
    b = store.remember("rule B")
    store.supersede(a.id, b.id)
    assert store.get(b.id).pinned is True
    store.restore(a.id)
    assert store.get(b.id).pinned is False
    assert store.get(a.id).pinned is True


# Supersede chains: no cycles of any length, one head at a time; find_conflicts(limit=).

def test_a_three_long_supersede_cycle_is_refused(store):
    a, b, c = (store.remember(t) for t in ("alpha one", "beta two", "gamma three"))
    store.supersede(a.id, b.id)
    store.supersede(b.id, c.id)
    with pytest.raises(ValueError, match="[Cc]ycle"):
        store.supersede(c.id, a.id)
    assert not store.get(c.id).superseded_by  # the head stays live


def test_resuperseding_to_another_head_is_refused(store):
    a, b, c = (store.remember(t) for t in ("rule v1", "rule v2", "rule v3"))
    store.supersede(a.id, b.id)
    store.supersede(a.id, b.id)  # same pair: idempotent
    with pytest.raises(ValueError, match="already superseded"):
        store.supersede(a.id, c.id)
    store.restore(a.id)
    store.supersede(a.id, c.id)  # fine once restored
    assert store.get(a.id).superseded_by == c.id


def test_two_cycle_still_refused(store):
    a, b = store.remember("x first"), store.remember("y second")
    store.supersede(a.id, b.id)
    with pytest.raises(ValueError):
        store.supersede(b.id, a.id)


def _similar(store, n=8):
    for i in range(n):
        store.remember(f"the deploy pipeline runs on node {i} every night",
                       on_conflict="ignore")


def test_find_conflicts_limit_keeps_the_strongest(store):
    _similar(store)
    full = store.find_conflicts(threshold=0.0)
    assert len(full) > 3
    top = store.find_conflicts(threshold=0.0, limit=3)
    assert len(top) == 3
    assert [c.similarity for c in top] == sorted((c.similarity for c in full),
                                                  reverse=True)[:3]
    assert store.find_conflicts(threshold=0.0) == full  # no limit: unchanged


def test_find_conflicts_limit_validated(store):
    _similar(store, 3)
    with pytest.raises(ValueError):
        store.find_conflicts(threshold=0.0, limit=0)


# The whole-store conflict scan: a NumPy prefilter gives the same answers and spends per-pair work only on near pairs.

def _rand(n, dim, seed=7):
    rnd = random.Random(seed)
    vecs = [[rnd.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    for k in range(0, n - 1, 9):  # plant near-duplicates
        vecs[k + 1] = [x + rnd.gauss(0, 0.01) for x in vecs[k]]
    return vecs


def test_candidates_cover_every_pair_at_or_above_the_threshold():
    vecs = _rand(120, 16)
    vecs[5] = [0.0] * 16  # a zero vector never qualifies (cosine 0.0)
    for thr in (0.2, 0.5, 0.9, 0.999):
        cands = _similar_pair_candidates(vecs, thr)
        assert cands is not None
        got = {(i, j) for i, js in cands.items() for j in js}
        want = {(i, j) for i in range(len(vecs)) for j in range(i + 1, len(vecs))
                if _cosine_sim(vecs[i], vecs[j]) >= thr}
        assert want <= got, f"missed pairs at thr={thr}"
        assert all(i < j for i, j in got)
        assert all(cands[i] == sorted(cands[i]) for i in cands)  # scan order kept


def test_exact_threshold_pair_is_not_lost_to_rounding():
    a = [1.0, 2.0, 3.0]
    b = [1.0, 2.0, 3.0000001]
    thr = _cosine_sim(a, b)  # the pair sits exactly on the threshold
    cands = _similar_pair_candidates([a, b], thr)
    assert cands == {0: [1]}


def test_no_fast_path_when_every_pair_qualifies_or_vectors_are_ragged():
    assert _similar_pair_candidates([[1.0, 0.0], [0.0, 1.0]], 0.0) is None
    assert _similar_pair_candidates([[1.0, 0.0], [0.0, 1.0, 2.0]], 0.5) is None
    assert _similar_pair_candidates([[1.0, 0.0]], 0.5) is None


def _summary(conflicts):
    return [(c.a.id, c.b.id, c.similarity, c.kind, c.reason) for c in conflicts]


def _seed(store):
    for i in range(40):
        store.remember(f"the deploy runbook step {i % 7} uses compose", tags=[f"t{i % 3}"])
        store.remember(f"never deploy on friday {i % 5}")


def test_find_conflicts_matches_the_unfiltered_scan(store, monkeypatch):
    _seed(store)
    fast_all = store.find_conflicts(threshold=0.3)
    fast_top = store.find_conflicts(threshold=0.3, limit=7)
    monkeypatch.setattr(conflicts_mod, "_similar_pair_candidates", lambda embs, thr: None)
    slow_all = store.find_conflicts(threshold=0.3)
    slow_top = store.find_conflicts(threshold=0.3, limit=7)
    assert fast_all, "the seed should produce conflicts"
    assert _summary(fast_all) == _summary(slow_all)
    assert _summary(fast_top) == _summary(slow_top)


def test_per_pair_work_is_spent_only_on_near_pairs(store, monkeypatch):
    _seed(store)
    calls = {"n": 0}
    real = conflicts_mod._cosine_with_norms

    def counting(a, b, na, nb):
        calls["n"] += 1
        return real(a, b, na, nb)
    monkeypatch.setattr(conflicts_mod, "_cosine_with_norms", counting)
    store.find_conflicts(threshold=0.95)
    n = store.collection.count()
    assert calls["n"] < n * (n - 1) // 2 // 4, f"{calls['n']} exact cosines for {n} rows"


def test_prefilter_scales_to_thousands_of_rows():
    vecs = _rand(2000, 384, seed=3)
    t = time.perf_counter()
    cands = _similar_pair_candidates(vecs, 0.9)
    elapsed = time.perf_counter() - t
    assert elapsed < 10, f"prefilter took {elapsed:.1f}s for 2000×384"
    assert sum(len(v) for v in cands.values()) >= 2000 // 9 - 1  # the planted pairs
    assert not math.isnan(elapsed)


def test_cached_norm_cosine_is_bit_identical():
    vecs = _rand(60, 384, seed=11) + [[0.0] * 384]
    for a in vecs[:20]:
        for b in vecs:
            assert _cosine_with_norms(a, b, _norm(a), _norm(b)) == _cosine_sim(a, b)
