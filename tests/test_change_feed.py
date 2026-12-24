"""Journal numbering and the change feed built on it."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import random
import shutil
import statistics
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.http_server.server as http_mod
import ai_houkai.mcp_server.server as mcp_srv
import ai_houkai.memory_system.journal as journal_mod
from ai_houkai import sidecar
from ai_houkai.cli.main import app
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import AsyncMemoryStore, MemoryStore
from ai_houkai.memory_system.journal import Journal, JournalEntry

LEGACY = Path(__file__).parent / "fixtures" / "journal_0_40_1.jsonl"


def _entry(i: int, op: str = "remember") -> JournalEntry:
    return JournalEntry(ts=1000.0 + i, op=op, actor="t", id=f"id-{i}",
                        before=None, after={"text": f"text {i}"}, meta={})


def _fill(journal: Journal, count: int, start: int = 0) -> None:
    for i in range(start, start + count):
        journal.append(_entry(i))


def _seqs(journal: Journal, since: int = 0, **kw) -> list[int]:
    return [e.seq for e in journal.read_from(since, **kw)]


def _append_many(path: str, count: int, who: str) -> None:
    journal = Journal(path)
    for i in range(count):
        journal.append(JournalEntry(ts=float(i), op="remember", actor=who, id=f"{who}-{i}",
                                    before=None, after=None, meta={}))


# Numbering

def test_numbers_are_contiguous_across_stores_sharing_a_journal(tmp_path):
    path = tmp_path / "j.log"
    journals = [Journal(path, scope=s) for s in ("a", "b", "")]
    rng = random.Random(7)
    for i in range(1000):
        rng.choice(journals).append(_entry(i))
    assert [e.seq for e in Journal(path).read()] == list(range(1, 1001))
    assert Journal(path).verify().ok
    assert journals[0].head() == 1000


@pytest.mark.skipif(sidecar.fcntl is None, reason="needs flock")
def test_two_processes_never_share_a_number(tmp_path):
    path = tmp_path / "j.log"
    context = multiprocessing.get_context("spawn")
    writers = [context.Process(target=_append_many, args=(str(path), 500, who))
               for who in ("a", "b")]
    for w in writers:
        w.start()
    for w in writers:
        w.join(60)
        assert w.exitcode == 0
    entries = list(Journal(path).read())
    assert [e.seq for e in entries] == list(range(1, 1001))
    assert {e.actor for e in entries} == {"a", "b"}


@pytest.mark.parametrize("keep_sidecar", [True, False])
def test_numbers_continue_across_a_rotation(tmp_path, keep_sidecar):
    journal = Journal(tmp_path / "j.log")
    _fill(journal, 5)
    journal._rotate()
    _fill(journal, 2, 5)
    journal._rotate()  # within the same second as the first
    if not keep_sidecar:
        (tmp_path / "j.seq").unlink()
    other = Journal(tmp_path / "j.log")
    _fill(other, 5, 7)
    assert _seqs(other) == list(range(1, 13))
    assert _seqs(other, 3) == list(range(4, 13))
    assert _seqs(other, 6) == list(range(7, 13))
    assert _seqs(other, 9) == [10, 11, 12]
    assert _seqs(other, 0, include_archives=False) == [8, 9, 10, 11, 12]
    assert (other.oldest(), other.head()) == (1, 12)
    assert other.verify().ok


def test_a_legacy_journal_reads_and_new_entries_start_at_one(tmp_path):
    path = tmp_path / "j.log"
    shutil.copy(LEGACY, path)
    journal = Journal(path)
    assert journal.head() == journal.oldest() == 0
    assert [e.seq for e in journal.read()] == [0] * 5
    _fill(journal, 3, 10)
    assert [e.seq for e in Journal(path).read()] == [0] * 5 + [1, 2, 3]
    assert _seqs(Journal(path)) == [1, 2, 3]
    report = journal.verify()
    assert report.ok and report.files[0].unnumbered == 5


def test_an_old_writer_in_between_does_not_restart_the_numbers(tmp_path):
    journal = Journal(tmp_path / "j.log")
    _fill(journal, 3)
    with open(journal.path, "ab") as f:
        f.write(LEGACY.read_bytes())
    _fill(journal, 1, 3)
    assert _seqs(journal) == [1, 2, 3, 4]


def test_an_unnumbered_entry_is_written_as_before(tmp_path):
    """What 0.40.1 wrote, byte for byte."""
    line = LEGACY.read_text().splitlines(keepends=True)[0]
    assert JournalEntry.from_dict(json.loads(line)).to_line() == line


def test_a_lock_that_fails_does_not_lose_the_entry(tmp_path, monkeypatch):
    journal = Journal(tmp_path / "j.log")
    _fill(journal, 1)

    def refuse(*args, **kwargs):
        raise OSError("no locks available")
    with monkeypatch.context() as m:
        m.setattr(journal_mod, "exclusive_lock", refuse)
        _fill(journal, 1, 1)
    _fill(journal, 1, 2)
    assert [(e.id, e.seq) for e in journal.read()] == [("id-0", 1), ("id-1", 0), ("id-2", 2)]


def test_a_torn_last_line_is_reported_and_not_written_onto(tmp_path):
    journal = Journal(tmp_path / "j.log")
    _fill(journal, 3)
    raw = journal.path.read_bytes()
    journal.path.write_bytes(raw[:-20])
    _fill(journal, 2, 3)
    report = journal.verify()
    assert not report.ok and report.files[0].unreadable == 1
    assert report.gaps == [] and report.files[0].duplicates == []
    assert _seqs(journal) == [1, 2, 4, 5]


def test_an_altered_line_and_a_missing_one_are_reported(tmp_path):
    journal = Journal(tmp_path / "j.log")
    _fill(journal, 6)
    lines = journal.path.read_text().splitlines(keepends=True)
    lines[1] = lines[1].replace("text 1", "TEXT 1")
    del lines[3]
    journal.path.write_text("".join(lines) + lines[-1])
    report = journal.verify()
    assert report.files[0].bad_crc == [2]
    assert report.files[0].duplicates == [6]
    assert report.gaps == [(4, 4)]
    assert _seqs(journal) == [1, 2, 3, 5, 6]


def test_catching_up_reads_the_end_of_the_file_only(tmp_path, monkeypatch):
    journal = Journal(tmp_path / "j.log")
    _fill(journal, 2000)
    parsed = []
    real = journal_mod._parse
    monkeypatch.setattr(journal_mod, "_parse", lambda line: parsed.append(1) or real(line))
    assert _seqs(journal, 1995) == [1996, 1997, 1998, 1999, 2000]
    assert len(parsed) == 5


def test_find_by_seq_is_exact_and_scoped(tmp_path):
    a, b = (Journal(tmp_path / "j.log", scope=s) for s in "ab")
    a.append(_entry(1))
    b.append(_entry(2))
    assert a.find_by_seq(1).id == "id-1"
    assert a.find_by_seq(2) is None and b.find_by_seq(2).id == "id-2"
    assert a.find_by_seq(0) is None and a.find_by_seq(99) is None


def test_numbering_adds_little_to_an_append(tmp_path):
    journal = Journal(tmp_path / "j.log")
    took = []
    for i in range(500):
        started = time.perf_counter()
        journal.append(_entry(i))
        took.append(time.perf_counter() - started)
    # The target is 150 µs over the old append; a loaded CI machine gets room.
    assert statistics.median(took) < 0.002


# The feed

def test_pages_are_disjoint_and_complete(store):
    for i in range(23):
        store.remember(f"memory {i}")
    seen, since = [], 0
    while True:
        page = store.changes(since, limit=5)
        assert not page.reset and page.head == 23
        seen += [c.seq for c in page.changes]
        since = page.next
        if since == page.head:
            break
    assert seen == list(range(1, 24))
    assert store.changes(since).changes == []


def test_other_collections_are_left_out_but_passed_over(tmp_path):
    path = str(tmp_path / "chroma")
    a, b = (MemoryStore(path=path, collection=c) for c in ("feed-a", "feed-b"))
    try:
        a.remember("mine")
        for i in range(3):
            b.remember(f"theirs {i}")
        page = a.changes()
        assert [c.seq for c in page.changes] == [1]
        assert page.next == page.head == 4
    finally:
        a.client.close()
        b.client.close()


def test_kinds(store):
    a, b = store.remember("first"), store.remember("second")
    store.edit(a.id, text="first, edited")
    store.link(a.id, b.id)
    store.undo(store.journal.tail(1)[0])
    store.supersede(a.id, b.id)
    store.forget(b.id)
    kinds = [(c.op, c.kind) for c in store.changes().changes]
    assert kinds == [
        ("remember", "upsert"), ("remember", "upsert"), ("edit", "upsert"),
        ("link", "link"), ("undo", "link"), ("supersede", "upsert"),
        ("forget", "delete"), ("restore", "upsert")]
    undone = store.changes().changes[4]
    assert (undone.meta["src_id"], undone.meta["dst_id"]) == (a.id, b.id)


def test_include_decides_how_much_text_is_sent(store):
    mem = store.remember("the text")
    store.edit(mem.id, text="the new text")
    ids = store.changes().changes[-1]
    assert ids.after is None and ids.before is None
    assert "text" not in json.dumps([c.to_dict() for c in store.changes().changes])
    after = store.changes(include="after").changes[-1]
    assert after.after["text"] == "the new text" and after.before is None
    full = store.changes(include="full").changes[-1]
    assert full.before["text"] == "the text"


@pytest.mark.parametrize("bad", [{"include": "all"}, {"limit": 0}, {"since": -1}])
def test_bad_arguments_are_refused(store, bad):
    with pytest.raises(ValueError):
        store.changes(**bad)


def test_reset_on_nuke(store):
    store.remember("gone soon")
    store.nuke()
    page = store.changes()
    assert page.reset and [c.kind for c in page.changes] == ["reset"]


def test_an_import_is_reported_row_by_row(store, tmp_path):
    store.remember("one")
    store.remember("two")
    store.export(str(tmp_path / "a.ahkai"))
    store.nuke()
    since = store.changes().head
    store.import_(str(tmp_path / "a.ahkai"))
    page = store.changes(since)
    assert not page.reset
    assert [(c.op, c.kind) for c in page.changes] == [("import", "upsert")] * 2


def test_reset_when_the_journal_no_longer_reaches_back(store):
    for i in range(4):
        store.remember(f"early {i}")
    store.journal._rotate()
    store.remember("late")
    for archive in store.journal._archives():
        archive.unlink()
    for since in (0, 3):
        page = store.changes(since)
        assert page.reset and page.changes == [] and page.next == 5
    assert not store.changes(4).reset
    assert store.changes(99).reset  # a number this journal never gave out


def test_a_store_older_than_the_numbers_asks_for_a_listing_first(store):
    store.journal.path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(LEGACY, store.journal.path)
    store.remember("numbered")
    first = store.changes()
    assert first.reset and first.next == 1
    assert not store.changes(first.next).reset


def test_a_store_without_a_journal_always_asks_for_a_listing(tmp_path):
    store = MemoryStore(path=str(tmp_path / "chroma"), journal_enabled=False)
    try:
        store.remember("unseen")
        assert store.changes().reset
    finally:
        store.client.close()


def _mutate(store: MemoryStore, rng: random.Random, i: int) -> None:
    ids = store.collection.get(include=[])["ids"]
    op = rng.choice(["remember", "remember", "remember_many", "edit", "forget", "supersede",
                     "restore", "merge", "trash", "trash_restore", "undo", "link", "nuke"])
    if op == "remember" or len(ids) < 3:
        store.remember(f"memory number {i}")
    elif op == "remember_many":
        store.remember_many([f"batch {i} item {n}" for n in range(3)])
    elif op == "edit":
        store.edit(rng.choice(ids), text=f"edited {i}")
    elif op == "forget":
        store.forget(rng.choice(ids))
    elif op == "restore":
        store.restore(rng.choice(ids))
    elif op == "trash":
        store.trash(rng.choice(ids))
    elif op == "trash_restore":
        for entry in store.trash_list()[:1]:
            store.trash_restore(entry.memory_id)
    elif op == "undo":
        store.undo(rng.choice(store.journal.tail(5)))
    elif op == "nuke":
        if rng.random() < 0.2:
            store.nuke()
    else:
        a, b = rng.sample(ids, 2)
        try:
            getattr(store, op)(a, b)
        except ValueError:
            pass  # a cycle of supersedes


@pytest.mark.parametrize("seed", range(6))
def test_following_the_feed_reproduces_the_store(store, seed):
    rng = random.Random(seed)
    copy: dict[str, str] = {}
    since = 0

    def listing() -> dict[str, str]:
        return {m.id: m.text for m in store.list_recent(
            limit=10_000, include_superseded=True, include_expired=True)}

    for i in range(60):
        _mutate(store, rng, i)
        if rng.random() < 0.4 and i < 59:
            continue  # fall behind by a few
        while True:
            page = store.changes(since, limit=rng.choice([1, 4, 500]), include="after")
            if page.reset:
                copy = listing()
            for c in page.changes:
                if c.kind == "delete":
                    copy.pop(c.id, None)
                elif c.kind == "upsert":
                    if c.after is not None:
                        copy[c.id] = c.after["text"]
                    elif (mem := store.get(c.id)) is not None:
                        copy[c.id] = mem.text
            since = page.next
            if since == page.head:
                break
        assert copy == listing(), [(e.seq, e.op, e.id[:4], e.meta) for e in store.journal.tail(8)]


def test_undo_by_number_reverses_one_row_of_a_batch(store):
    mems = store.remember_many([f"row {i}" for i in range(5)])
    entry = store.journal.find_by_seq(3)
    assert store.undo(entry)
    assert [store.get(m.id) is not None for m in mems] == [True, True, False, True, True]


def test_async_mirror(tmp_path):
    async def run():
        async with AsyncMemoryStore(path=str(tmp_path / "chroma")) as store:
            await store.remember("async")
            return await store.changes(0, include="after")
    page = asyncio.run(run())
    assert [c.after["text"] for c in page.changes] == ["async"]


# Surfaces

@pytest.fixture()
def server(store):
    httpd = make_server(host="127.0.0.1", port=0, store=store)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = "http://%s:%s" % httpd.server_address
    yield base
    httpd.shutdown()
    httpd.server_close()


def _call(url: str, body=None):
    request = Request(url, data=json.dumps(body).encode() if body is not None else None)
    try:
        with urlopen(request, timeout=40) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def test_http_feed_and_undo_by_number(server, store):
    store.remember("over http")
    status, page, _ = _call(f"{server}/changes?since=0&include=after")
    assert status == 200 and page["next"] == page["head"] == 1 and page["reset"] is False
    assert page["changes"][0]["after"]["text"] == "over http"
    assert _call(f"{server}/journal")[1]["entries"][0]["seq"] == 1
    assert _call(f"{server}/changes?include=everything")[0] == 400
    assert _call(f"{server}/undo", {"seq": 1})[1]["ok"] is True
    assert _call(f"{server}/undo", {"seq": 77})[0] == 404


def test_waiting_ends_with_a_write_and_blocks_nobody(server, store):
    store.remember("before")
    result: dict = {}

    def wait():
        result["page"] = _call(f"{server}/changes?since=1&wait=20")[1]
        result["at"] = time.monotonic()
    waiter = threading.Thread(target=wait)
    waiter.start()
    time.sleep(0.4)
    assert waiter.is_alive()
    status, _, _ = _call(f"{server}/memories", {"text": "written while someone waits"})
    written = time.monotonic()
    assert status == 201
    waiter.join(10)
    assert [c["seq"] for c in result["page"]["changes"]] == [2]
    # One poll interval, and room for a loaded machine.
    assert result["at"] - written < http_mod.WAIT_POLL_SECONDS + 1.0


def _scoped_call(url: str, owner: str, body=None):
    request = Request(url, data=json.dumps(body).encode() if body is not None else None,
                      headers={"X-Houkai-Owner": owner})
    with urlopen(request, timeout=40) as r:
        return r.status, json.loads(r.read())


def test_a_scoped_wait_blocks_nobody_either(server, store):
    """It used to wait with the store lock held: the write that would end the
    wait could not start, and neither could anything else."""
    store.remember("before")
    result: dict = {}

    def wait():
        result["page"] = _scoped_call(f"{server}/changes?since=1&wait=20", "alice")[1]
        result["at"] = time.monotonic()
    waiter = threading.Thread(target=wait)
    waiter.start()
    time.sleep(0.4)
    started = time.monotonic()
    assert _call(f"{server}/stats")[0] == 200
    status, _ = _scoped_call(f"{server}/memories", "alice", {"text": "alice writes"})
    written = time.monotonic()
    assert status == 201 and written - started < 5.0
    waiter.join(10)
    assert not waiter.is_alive()
    assert [c["seq"] for c in result["page"]["changes"]] == [2]
    assert result["at"] - written < http_mod.WAIT_POLL_SECONDS + 1.0


def test_the_store_scope_is_only_entered_under_the_lock(store, monkeypatch):
    """Every request shares one store object, and its scope with it. A request
    that entered a scope beside another, even the empty one, put back a stale
    scope when it ended: the other request went on unscoped, or the server
    stayed in somebody's scope."""
    httpd = make_server(host="127.0.0.1", port=0, store=store)
    lock = httpd.store_lock
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = "http://%s:%s" % httpd.server_address
    entered = []
    real = store.scoped

    def watched(*args, **kwargs):
        entered.append(lock.locked())
        return real(*args, **kwargs)
    monkeypatch.setattr(store, "scoped", watched)
    try:
        store.remember("before")
        assert _call(f"{base}/changes?since=0")[0] == 200
        assert _call(f"{base}/changes?since=1&wait=0.3")[0] == 200
        assert _scoped_call(f"{base}/changes?since=0", "alice")[0] == 200
        assert _call(f"{base}/stats")[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert entered == [True] * 4


def test_a_wait_beside_scoped_requests_leaves_every_scope_as_it_was(server, store):
    with store.scoped(owner_id="bob"):
        store.remember("bob's note")
    head = store.journal.head()
    pages: list = []
    waiters = [threading.Thread(target=lambda: pages.append(
        _call(f"{server}/changes?since={head}&wait=3")[1])) for _ in range(4)]
    for waiter in waiters:
        waiter.start()
    time.sleep(0.3)
    seen = []
    for n in range(12):
        _scoped_call(f"{server}/memories", "alice", {"text": f"alice's note {n}"})
        seen += [m["text"] for m in _scoped_call(f"{server}/memories?limit=50", "alice")[1][
            "memories"]]
    for waiter in waiters:
        waiter.join(10)
    assert seen and not [text for text in seen if "bob" in text]
    assert not store.scope, "nothing is left of any request's scope"
    assert len(_call(f"{server}/memories?limit=50")[1]["memories"]) == 13
    assert all(page["changes"] for page in pages)


def test_waiting_gives_up_at_the_deadline(server, store):
    store.remember("quiet")
    started = time.monotonic()
    page = _call(f"{server}/changes?since=1&wait=0.5")[1]
    assert page["changes"] == [] and page["next"] == 1
    assert 0.4 < time.monotonic() - started < 5


def test_too_many_waiting_clients_are_turned_away(server, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    slots.acquire()
    monkeypatch.setattr(http_mod, "_waiters", slots)
    status, _, headers = _call(f"{server}/changes?wait=5")
    assert status == 429 and headers["Retry-After"] == "1"
    assert _call(f"{server}/changes")[0] == 200


def test_mcp_feed_and_undo_by_number(store, monkeypatch):
    monkeypatch.setattr(mcp_srv, "_store", store)
    mem = store.remember("over mcp")
    page = mcp_srv.changes()
    assert page["changes"][0]["id"] == mem.id and "after" not in page["changes"][0]
    assert mcp_srv.journal_tail()[0]["seq"] == 1
    assert mcp_srv.undo(seq=1)["ok"] is True
    assert mcp_srv.undo(seq=50)["ok"] is False


def test_cli(tmp_path):
    base = ["--store", str(tmp_path / "chroma"), "--collection", "feed"]

    def run(*args):
        return CliRunner().invoke(app, [*base, *args])
    assert run("remember", "from the shell").exit_code == 0
    assert run("remember", "again").exit_code == 0
    rows = [json.loads(line) for line in run("changes", "--since", "1").stdout.splitlines()]
    assert [r["seq"] for r in rows] == [2]
    assert len(run("changes").stdout.splitlines()) == 2
    assert run("journal", "undo", "--seq", "2", "--yes").exit_code == 0
    assert run("journal", "undo", "--yes").exit_code == 2
    verified = run("journal", "verify")
    assert verified.exit_code == 0 and "ok" in verified.stdout
    journal = tmp_path / "journal.log"
    journal.write_text(journal.read_text().replace("from the shell", "from a sheel!"))
    damaged = run("journal", "verify", "-f", "json")
    assert damaged.exit_code == 1 and json.loads(damaged.stdout)["files"][0]["bad_crc"] == [1]


def test_entries_appended_together_are_numbered_in_order(tmp_path):
    a, b = Journal(tmp_path / "journal.jsonl"), Journal(tmp_path / "journal.jsonl")
    a.append(_entry(0))
    b.append_many([_entry(i) for i in range(1, 6)])
    a.append_many([])
    a.append(_entry(6))
    assert [(e.seq, e.id) for e in a.read()] == [(i + 1, _entry(i).id) for i in range(7)]
    assert a.verify().ok


def test_a_big_batch_still_rotates(tmp_path):
    journal = Journal(tmp_path / "journal.jsonl", rotate_mb=1)
    text = "x" * 4000
    journal.append_many([JournalEntry(ts=float(i), op="remember", actor="lib", id=str(i),
                                      before=None, after={"text": text}, meta={})
                         for i in range(400)])
    assert list(tmp_path.glob("journal*.gz"))
    journal.append(_entry(400))
    assert journal.head() == 401
