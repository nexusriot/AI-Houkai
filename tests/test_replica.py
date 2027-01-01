"""Merging copies of a collection: every order gives the same."""

from __future__ import annotations

import random

import pytest

from ai_houkai.memory_system.models import Memory
from ai_houkai.memory_system.replica import (
    CONFLICT_TAG, COUNTED, PARTS, Replica, covered, pack_versions, part_digest, row_digest,
    unpack_versions,
)

A, B, C = (c * 16 for c in "abc")


def _row(mid: str, text: str, **fields) -> dict:
    return Memory(id=mid, text=text, type="semantic", created_at=1.0, last_accessed=1.0,
                  **fields).to_dict()


def _pair(**fields) -> tuple[Replica, Replica]:
    """Two replicas that both have the memory m."""
    a, b = Replica(A), Replica(B)
    a.write("m", _row("m", "start", **fields), PARTS, 1.0, 1)
    b.merge(a)
    return a, b


def _change(r: Replica, part: str, ts: float, number: int, **fields) -> None:
    r.write("m", {**r.rows["m"], **fields}, [part], ts, number)


def _both(a: Replica, b: Replica) -> dict:
    a.merge(b)
    b.merge(a)
    assert {m: row_digest(r) for m, r in a.rows.items()} == {
        m: row_digest(r) for m, r in b.rows.items()}
    return a.rows


def test_every_field_of_a_memory_belongs_to_a_part():
    fields = set(Memory(id="m", text="x", type="semantic", anchors=[{"path": "a"}], owner_id="o",
                        agent_id="a", session_id="s").to_dict())
    named = [f for names in PARTS.values() for f in names]
    assert len(named) == len(set(named))
    assert fields - set(named) - {"id", *COUNTED} == set(), "say how these are merged"


class TestTwo:
    def test_a_change_known_to_the_other_is_replaced(self):
        a, b = _pair()
        _change(b, "body", 0.5, 1, text="newer")     # by a clock that is behind
        assert _both(a, b)["m"]["text"] == "newer" and len(a.rows) == 1

    def test_changes_to_different_parts_both_hold(self):
        a, b = _pair()
        _change(a, "body", 5.0, 2, text="corrected")
        _change(b, "standing", 6.0, 1, pinned=True)
        row = _both(a, b)["m"]
        assert row["text"] == "corrected" and row["pinned"]

    def test_tags_are_united(self):
        a, b = _pair(tags=["x"])
        _change(a, "tags", 5.0, 2, tags=["x", "y"])
        _change(b, "tags", 6.0, 1, tags=["x", "z"])
        assert _both(a, b)["m"]["tags"] == ["x", "y", "z"]

    def test_a_tag_taken_away_stays_away(self):
        a, b = _pair(tags=["x", "y"])
        _change(a, "tags", 5.0, 2, tags=["x"])
        assert _both(a, b)["m"]["tags"] == ["x"]

    def test_of_two_texts_the_later_holds_and_the_other_is_kept(self):
        a, b = _pair()
        _change(a, "body", 5.0, 2, text="from a")
        _change(b, "body", 6.0, 1, text="from b", trust="untrusted")
        rows = _both(a, b)
        assert rows["m"]["text"] == "from b" and rows["m"]["trust"] == "untrusted"
        (kept,) = [r for r in rows.values() if r["id"] != "m"]
        assert kept["text"] == "from a" and kept["superseded_by"] == "m"
        assert kept["tags"] == [CONFLICT_TAG]
        # Thrown away on one of them, it does not come back from the other.
        a.delete(kept["id"], 7.0)
        assert list(_both(a, b)) == ["m"] and list(_both(b, a)) == ["m"]

    def test_the_same_change_on_both_is_no_conflict(self):
        a, b = _pair()
        _change(a, "body", 5.0, 2, text="same")
        _change(b, "body", 6.0, 1, text="same")
        assert list(_both(a, b)) == ["m"]

    def test_a_deletion_arrives(self):
        a, b = _pair()
        _change(b, "tags", 5.0, 1, tags=["late"])
        a.delete("m", 4.0)
        assert _both(a, b) == {} and "m" in b.gone

    def test_a_text_written_meanwhile_outlives_a_deletion(self):
        a, b = _pair()
        a.delete("m", 9.0)
        _change(b, "body", 5.0, 1, text="still needed")
        assert _both(a, b)["m"]["text"] == "still needed" and not a.gone

    def test_a_row_never_compared_goes_by_when_it_was_written(self):
        for written, left in ((3.0, 0), (5.0, 1)):
            a, _ = _pair()
            a.delete("m", 4.0)
            old = Replica(C)
            old.write("m", _row("m", "start"), PARTS, written, 1)
            old.merge(a, fresh=["m"])
            assert len(old.rows) == left

    def test_counts_take_the_higher(self):
        a, b = _pair()
        a.rows["m"].update(access_count=7, last_accessed=3.0)
        b.rows["m"].update(access_count=2, last_accessed=9.0)
        row = _both(a, b)["m"]
        assert (row["access_count"], row["last_accessed"]) == (7, 9.0)


class TestSettling:
    def test_two_that_supersede_each_other(self):
        a = Replica(A)
        for mid, by in (("m", "n"), ("n", "m"), ("o", "m")):
            a.write(mid, _row(mid, mid, superseded_by=by, superseded_at=2.0), PARTS, 1.0, 1)
        assert a.settle(2, 3.0) == ["m"]
        assert a.rows["m"]["superseded_by"] == "" and a.rows["n"]["superseded_by"] == "m"
        assert a.settle(3, 4.0) == []

    def test_one_whose_superseder_was_deleted_elsewhere(self):
        a = Replica(A)
        a.write("m", _row("m", "m", superseded_by="n", superseded_at=2.0), PARTS, 1.0, 1)
        assert a.settle(2, 3.0) == [], "one that is merely not here yet may come"
        a.gone["n"] = {"ts": 1.0, "seen": {}}
        assert a.settle(2, 3.0) == ["m"]


class TestWritingDown:
    def test_versions_come_back(self):
        a, b = _pair()
        _change(a, "tags", 5.0, 2, tags=["x"])
        packed = pack_versions(a.versions["m"])
        assert set(packed) == {"*", "tags"} and unpack_versions(packed) == a.versions["m"]

    @pytest.mark.parametrize("raw", [
        None, {}, {"*": [1.0, A]}, {"*": [float("nan"), A, {A: 1}]}, {"*": [1.0, A, {A: -1}]},
        {"*": [1.0, A, {"../x": 1}]}, {"*": [1.0, A, {A: True}]}])
    def test_what_is_not_a_version_is_refused(self, raw):
        with pytest.raises(ValueError):
            unpack_versions(raw)

    def test_the_last_digit_of_a_number_is_no_change(self):
        row = _row("m", "x", importance=0.1 + 0.2)
        assert part_digest(row, "standing") == part_digest({**row, "importance": 0.3}, "standing")


@pytest.mark.parametrize("seed", range(150))
def test_any_history_ends_the_same_everywhere(seed):
    """Two to four replicas change, delete and merge at random; once each has
    merged every other, all are the same and stay so."""
    g = random.Random(seed)
    replicas = [Replica(f"{i:016x}") for i in range(g.choice([2, 3, 4]))]
    numbers, t, made = [0] * len(replicas), 10.0, 0

    def settle(i: int) -> None:
        numbers[i] += 1
        replicas[i].settle(numbers[i], t)

    for _ in range(g.randint(5, 60)):
        t += 1
        made += 1
        i = g.randrange(len(replicas))
        r, op, ids = replicas[i], g.random(), sorted(replicas[i].rows)
        numbers[i] += 1
        at = t + g.uniform(-5, 5)       # no two clocks agree
        if op < .2 or not ids:
            # Sometimes an id that exists elsewhere, as after an import.
            mid = f"m{g.randint(0, 5)}" if seed % 3 == 0 else f"m{made}"
            if mid not in r.rows:
                r.write(mid, _row(mid, f"text {made}"), PARTS, at, numbers[i])
        elif op < .6:
            mid = g.choice(ids)
            part, change = g.choice([
                ("body", {"text": f"text {made}"}),
                ("tags", {"tags": g.sample("abcd", g.randint(0, 3))}),
                ("standing", {"importance": round(g.random(), 2)}),
                ("superseded", {"superseded_by": g.choice([m for m in ids if m != mid] or [""])})])
            r.write(mid, {**r.rows[mid], **change}, [part], at, numbers[i])
        elif op < .68:
            r.delete(g.choice(ids), t)
        else:
            r.merge(g.choice([x for x in replicas if x is not r]))
            settle(i)

    def everyone() -> list[dict]:
        for i, r in enumerate(replicas):
            for other in replicas:
                if other is not r:
                    r.merge(other)
            settle(i)
        return [{m: row_digest(row) for m, row in r.rows.items()} for r in replicas]

    for _ in range(4):
        t += 1
        states = everyone()
    assert all(state == states[0] for state in states)
    assert everyone() == states
    for r in replicas:
        assert all(covered(v[2], r.seen) for vs in r.versions.values() for v in vs.values())
        for row in r.rows.values():
            assert row["superseded_by"] not in r.gone
