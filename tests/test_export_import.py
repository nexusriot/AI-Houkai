"""Tests for portable export / import (.ahkai format)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import EXPORT_FORMAT, EXPORT_VERSION, MemoryStore
from ai_houkai.memory_system import ImportConflictError
from ai_houkai.testing import FakeEmbedder, make_store
import ai_houkai.memory_system.portable as portable_mod
import ai_houkai.memory_system.store as store_mod

def _new_store(tmp_path: Path, name: str = "t") -> MemoryStore:
    return MemoryStore(path=str(tmp_path / name), collection=f"col_{name}")


def test_export_roundtrip(store: MemoryStore, tmp_path: Path) -> None:
    a = store.remember(text="first thing", tags=["x"], importance=0.7)
    b = store.remember(text="second thing", tags=["y"], importance=0.3)
    out = tmp_path / "dump.ahkai"
    summary = store.export(out)
    assert summary.count == 2
    assert summary.path == out
    assert out.exists()

    target = _new_store(tmp_path, "t2")
    try:
        res = target.import_(out)
        assert res.imported == 2
        assert res.skipped == 0
        assert target.count() == 2
        # Verify text and tags survived
        mems = {m.id: m for m in target.list_recent(limit=10)}
        assert mems[a.id].text == "first thing"
        assert "x" in mems[a.id].tags
    finally:
        target.client.close()


def test_export_filters(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="episodic one", type="episodic")
    store.remember(text="semantic one", type="semantic", tags=["keep"])
    store.remember(text="semantic two", type="semantic", tags=["drop"])
    out = tmp_path / "filtered.ahkai"
    summary = store.export(out, types=["semantic"], tags=["keep"])
    assert summary.count == 1


def test_export_omits_superseded_by_default(store: MemoryStore, tmp_path: Path) -> None:
    a = store.remember(text="old")
    b = store.remember(text="new")
    store.supersede(old_id=a.id, new_id=b.id)
    out = tmp_path / "x.ahkai"
    summary = store.export(out)
    assert summary.count == 1
    out2 = tmp_path / "y.ahkai"
    s2 = store.export(out2, include_superseded=True)
    assert s2.count == 2


def test_header_present_and_valid(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="hi")
    out = tmp_path / "h.ahkai"
    store.export(out)
    with gzip.open(out, "rt") as f:
        header = json.loads(f.readline())
    assert header["format"] == "ai-houkai/export"
    assert header["version"] == 1
    assert header["source"]["embedding_model"] == store.embedding_model
    assert header["source"]["embedding_dim"] > 0
    assert header["source"]["count"] == 1


def test_import_skip_existing(store: MemoryStore, tmp_path: Path) -> None:
    mem = store.remember(text="dupe")
    out = tmp_path / "d.ahkai"
    store.export(out)
    res = store.import_(out, on_conflict="skip")
    assert res.imported == 0
    assert res.skipped == 1
    assert store.count() == 1


def test_import_overwrite(store: MemoryStore, tmp_path: Path) -> None:
    mem = store.remember(text="original", importance=0.2)
    out = tmp_path / "ov.ahkai"
    store.export(out)
    # Tamper with the stored version
    mem2 = store.get(mem.id)
    mem2.text = "modified locally"
    store.collection.update(ids=[mem.id], documents=["modified locally"],
                            metadatas=[mem2.to_metadata()])
    res = store.import_(out, on_conflict="overwrite")
    assert res.overwritten == 1
    assert store.get(mem.id).text == "original"


@pytest.mark.parametrize("failure", ["vector", "provider"])
def test_failed_overwrite_preserves_original(tmp_path: Path, failure: str) -> None:
    unavailable = False
    fake = FakeEmbedder()

    def embed(texts):
        if unavailable:
            raise RuntimeError("embedding provider unavailable")
        return fake(texts)

    target = MemoryStore(path=str(tmp_path / "db"), collection="overwrite",
                         embedding_function=embed)
    try:
        original = target.remember("original text", tags=["keep"], pinned=True)
        target.link(original.id, target.remember("linked target").id)
        before = target.get(original.id).to_dict()
        path = tmp_path / "overwrite.ahkai"
        target.export(path, include_vectors=failure == "vector")
        with gzip.open(path, "rt") as f:
            rows = [json.loads(line) for line in f]
        for row in rows[1:]:
            row["text"] = "replacement text"
            if failure == "vector":
                row["vector"] = [1.0, 0.0]
        with gzip.open(path, "wt") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        unavailable = failure == "provider"
        journal_before = list(target.journal.read())
        result = target.import_(path, on_conflict="overwrite")
        assert result.errors
        assert result.overwritten == 0
        assert target.get(original.id).to_dict() == before
        assert list(target.journal.read()) == journal_before
    finally:
        target.client.close()


def test_import_rename(store: MemoryStore, tmp_path: Path) -> None:
    mem = store.remember(text="copy me")
    out = tmp_path / "r.ahkai"
    store.export(out)
    res = store.import_(out, on_conflict="rename")
    assert res.renamed == 1
    assert store.count() == 2


def test_import_error_policy(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="collide")
    out = tmp_path / "e.ahkai"
    store.export(out)
    with pytest.raises(ImportConflictError):
        store.import_(out, on_conflict="error")


def test_import_idempotent(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="a")
    store.remember(text="b")
    out = tmp_path / "i.ahkai"
    store.export(out)
    target = _new_store(tmp_path, "tt")
    try:
        r1 = target.import_(out)
        assert r1.imported == 2
        r2 = target.import_(out)
        assert r2.imported == 0
        assert r2.skipped == 2
        assert target.count() == 2
    finally:
        target.client.close()


def test_import_rejects_model_mismatch(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="hello")
    out = tmp_path / "m.ahkai"
    store.export(out)
    # Forge a header with a different model
    with gzip.open(out, "rt") as f:
        lines = f.readlines()
    header = json.loads(lines[0])
    header["source"]["embedding_model"] = "some-other-model"
    lines[0] = json.dumps(header) + "\n"
    with gzip.open(out, "wt") as f:
        f.writelines(lines)
    target = _new_store(tmp_path, "x")
    try:
        with pytest.raises(ImportError):
            target.import_(out)
        # With regenerate_vectors, succeeds
        res = target.import_(out, regenerate_vectors=True)
        assert res.imported == 1
        assert res.vectors_regenerated
    finally:
        target.client.close()


def test_import_dry_run(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="dry one")
    store.remember(text="dry two")
    out = tmp_path / "dr.ahkai"
    store.export(out)
    target = _new_store(tmp_path, "dr")
    try:
        res = target.import_(out, dry_run=True)
        assert res.imported == 2
        assert target.count() == 0
    finally:
        target.client.close()


def test_export_journal_entry(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="x")
    out = tmp_path / "j.ahkai"
    store.export(out)
    exports = [e for e in store.journal.read() if e.op == "export"]
    assert len(exports) == 1
    assert exports[0].meta["count"] == 1


def test_import_journals_each_row(store: MemoryStore, tmp_path: Path) -> None:
    store.remember(text="row a")
    store.remember(text="row b")
    out = tmp_path / "ji.ahkai"
    store.export(out)
    target = _new_store(tmp_path, "ji")
    try:
        target.import_(out)
        imports = [e for e in target.journal.read() if e.op == "import"]
        assert len(imports) == 2
        for e in imports:
            assert e.actor == "import"
    finally:
        target.client.close()


def test_import_error_policy_is_atomic(store: MemoryStore, tmp_path: Path) -> None:
    """on_conflict="error" must pre-scan: a raised conflict leaves the target
    store completely untouched (no partial import of the non-colliding rows)."""
    kept = store.remember(text="already here")
    out = tmp_path / "atomic.ahkai"
    store.export(out)
    store.remember(text="brand new row")
    out2 = tmp_path / "atomic2.ahkai"
    store.export(out2)  # colliding row (kept) + one new row

    target = _new_store(tmp_path, "atomic")
    try:
        # Seed the collision, then snapshot the state.
        target.import_(out)
        assert target.count() == 1
        with pytest.raises(ImportConflictError):
            target.import_(out2, on_conflict="error")
        assert target.count() == 1              # the new row was NOT written
        assert target.get(kept.id) is not None
        imports = [e for e in target.journal.read() if e.op == "import"]
        assert len(imports) == 1                # only the seeding import
    finally:
        target.client.close()


def test_import_error_policy_detects_duplicate_ids_within_file(
    store: MemoryStore, tmp_path: Path
) -> None:
    mem = store.remember(text="dup me")
    out = tmp_path / "dup.ahkai"
    store.export(out)
    # Append a second row with the same id.
    with gzip.open(out, "rt") as f:
        lines = f.readlines()
    lines.append(lines[1])
    with gzip.open(out, "wt") as f:
        f.writelines(lines)

    target = _new_store(tmp_path, "dup")
    try:
        with pytest.raises(ImportConflictError):
            target.import_(out, on_conflict="error")
        assert target.count() == 0              # nothing written at all
    finally:
        target.client.close()
    assert mem.id  # silence unused warning


def test_vectorless_export_importable_across_models(
    store: MemoryStore, tmp_path: Path
) -> None:
    """A vectorless file re-embeds on import anyway, so a model mismatch must
    not require regenerate_vectors."""
    store.remember(text="portable fact")
    out = tmp_path / "nv.ahkai"
    store.export(out, include_vectors=False)
    # Forge a different source model, as if exported elsewhere.
    with gzip.open(out, "rt") as f:
        lines = f.readlines()
    header = json.loads(lines[0])
    header["source"]["embedding_model"] = "some-other-model"
    lines[0] = json.dumps(header) + "\n"
    with gzip.open(out, "wt") as f:
        f.writelines(lines)

    target = _new_store(tmp_path, "nv")
    try:
        res = target.import_(out)               # no regenerate_vectors needed
        assert res.imported == 1
        assert res.vectors_regenerated is True
        assert target.count() == 1
        hits = target.recall("portable", k=1)
        assert hits and hits[0][0].text == "portable fact"
    finally:
        target.client.close()


def test_vectorless_import_same_model_reports_regenerated(
    store: MemoryStore, tmp_path: Path
) -> None:
    store.remember(text="no vectors here")
    out = tmp_path / "nv2.ahkai"
    store.export(out, include_vectors=False)
    target = _new_store(tmp_path, "nv2")
    try:
        res = target.import_(out)
        assert res.imported == 1
        assert res.vectors_regenerated is True  # rows carried no vectors
    finally:
        target.client.close()


class _BrokenVectorSegment:
    """Wraps a Chroma collection so any get() asking for embeddings raises the
    way a missing/corrupt HNSW segment does in production."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def get(self, *args, **kwargs):
        if "embeddings" in (kwargs.get("include") or []):
            raise RuntimeError(
                "Error executing plan: Internal error: Error creating hnsw "
                "segment reader: Nothing found on disk")
        return self._inner.get(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_export_degrades_to_vectorless_on_broken_vector_segment(
    store: MemoryStore, tmp_path: Path
) -> None:
    """Chroma's HNSW files can go missing on disk, making every embeddings
    read raise. Export must fall back to an honest include_vectors=False
    archive (which import_ re-embeds) instead of failing the whole backup."""
    store.remember(text="survives a broken vector segment")
    orig = store.collection
    store.collection = _BrokenVectorSegment(orig)
    out = tmp_path / "broken.ahkai"
    try:
        with pytest.warns(UserWarning, match="exporting without vectors"):
            summary = store.export(out, include_superseded=True)
    finally:
        store.collection = orig
    assert summary.count == 1
    assert summary.vectors_included is False

    with gzip.open(out, "rt") as f:
        header = json.loads(f.readline())
        row = json.loads(f.readline())
    assert header["options"]["include_vectors"] is False
    assert header["source"]["embedding_dim"] == 0
    assert "vector" not in row

    target = _new_store(tmp_path, "brk")
    try:
        res = target.import_(out)               # no regenerate_vectors needed
        assert res.imported == 1
        assert res.vectors_regenerated is True
        hits = target.recall("broken vector segment", k=1)
        assert hits and hits[0][0].text == "survives a broken vector segment"
    finally:
        target.client.close()


def test_export_vectorless_request_still_raises_on_get_failure(
    store: MemoryStore, tmp_path: Path
) -> None:
    """The fallback only covers the embeddings read: a store whose metadata
    segment is broken too must surface the error, not write an empty file."""
    store.remember(text="anything")
    orig = store.collection

    class _AllBroken(_BrokenVectorSegment):
        def get(self, *args, **kwargs):
            raise RuntimeError("Nothing found on disk")

    store.collection = _AllBroken(orig)
    try:
        with pytest.raises(RuntimeError):
            store.export(tmp_path / "nope.ahkai", include_vectors=False)
    finally:
        store.collection = orig


def test_rename_repoints_links_between_imported_rows(
        store: MemoryStore, tmp_path: Path) -> None:
    """on_conflict="rename" gives a colliding row a fresh id — but the rest
    of the file still references the old one, which now resolves to the
    unrelated pre-existing memory. Those references must follow the rename."""
    src = _new_store(tmp_path, "src")
    tgt = _new_store(tmp_path, "tgt")

    hub = src.remember(text="the hub")
    spoke = src.remember(text="the spoke")
    src.link(spoke.id, hub.id, rel="refines")
    out = tmp_path / "linked.ahkai"
    src.export(out)

    # Squat the hub's id in the target with an unrelated memory.
    squatter = tgt.remember(text="unrelated squatter")
    tgt.collection.delete(ids=[squatter.id])
    tgt.collection.add(ids=[hub.id], documents=["unrelated squatter"],
                       metadatas=[{**squatter.to_metadata()}])

    summary = tgt.import_(out, on_conflict="rename")
    assert summary.renamed == 1 and summary.imported == 1

    imported_spoke = tgt.get(spoke.id)
    (link,) = imported_spoke.links
    assert link.to != hub.id, "link must not point at the squatter"
    renamed_hub = tgt.get(link.to)
    assert renamed_hub is not None and renamed_hub.text == "the hub"
    src.client.close()
    tgt.client.close()


def test_rename_repoints_superseded_by(store: MemoryStore,
                                       tmp_path: Path) -> None:
    src = _new_store(tmp_path, "src2")
    tgt = _new_store(tmp_path, "tgt2")

    old = src.remember(text="old belief")
    new = src.remember(text="new belief")
    src.supersede(old.id, new.id)
    out = tmp_path / "superseded.ahkai"
    src.export(out, include_superseded=True)

    squatter = tgt.remember(text="squats the new id")
    tgt.collection.delete(ids=[squatter.id])
    tgt.collection.add(ids=[new.id], documents=["squats the new id"],
                       metadatas=[{**squatter.to_metadata()}])

    tgt.import_(out, on_conflict="rename")
    imported_old = tgt.get(old.id)
    assert imported_old.superseded_by != new.id
    assert tgt.get(imported_old.superseded_by).text == "new belief"
    src.client.close()
    tgt.client.close()


class TestCorruptArchive:
    """Every way an .ahkai file can be unusable must read as one error class.

    `import_` already reported an empty file, a non-JSON header, a foreign
    `format` and a too-new `version` as ImportError. Decompression failures
    did not go through that door: gzip raises OSError (BadGzipFile) or
    EOFError, so pointing the CLI at a plain .json printed a raw traceback
    where every sibling case printed one clean line — and the HTTP route,
    which maps ValueError/ImportError to 4xx, answered 500.
    """

    @staticmethod
    def _write(path: Path, *lines: str) -> Path:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        return path

    def test_not_gzipped_at_all(self, store: MemoryStore, tmp_path: Path) -> None:
        bad = tmp_path / "plain.ahkai"
        bad.write_text('{"format": "ai-houkai/export", "version": 1}\n')
        with pytest.raises(ImportError, match="not a gzipped"):
            store.import_(bad)

    def test_truncated_mid_stream(self, store: MemoryStore, tmp_path: Path) -> None:
        """A half-copied archive: valid gzip magic, no end-of-stream marker."""
        whole = gzip.compress(
            b'{"format": "ai-houkai/export", "version": 1}\n'
            b'{"id": "a", "text": "t", "meta": {}}\n')
        bad = tmp_path / "half.ahkai"
        bad.write_bytes(whole[: len(whole) // 2])
        with pytest.raises(ImportError):
            store.import_(bad)

    def test_truncated_after_a_valid_header(
        self, store: MemoryStore, tmp_path: Path
    ) -> None:
        """The header reads, the body does not: still one clean ImportError."""
        header = gzip.compress(
            b'{"format": "ai-houkai/export", "version": 1}\n')
        body = gzip.compress(b'{"id": "a", "text": "t", "meta": {}}\n')
        bad = tmp_path / "cut.ahkai"
        bad.write_bytes(header + body[: len(body) // 2])
        with pytest.raises(ImportError):
            store.import_(bad)

    def test_empty_file(self, store: MemoryStore, tmp_path: Path) -> None:
        bad = tmp_path / "empty.ahkai"
        with gzip.open(bad, "wt", encoding="utf-8"):
            pass
        with pytest.raises(ImportError, match="empty file"):
            store.import_(bad)

    def test_header_is_not_json(self, store: MemoryStore, tmp_path: Path) -> None:
        bad = self._write(tmp_path / "nonjson.ahkai", "this is not json")
        with pytest.raises(ImportError, match="not an ai-houkai export"):
            store.import_(bad)

    def test_foreign_format_marker(self, store: MemoryStore, tmp_path: Path) -> None:
        bad = self._write(tmp_path / "foreign.ahkai",
                          '{"format": "someone-elses/export", "version": 1}')
        with pytest.raises(ImportError, match="format header"):
            store.import_(bad)

    def test_version_from_the_future(self, store: MemoryStore, tmp_path: Path) -> None:
        bad = self._write(tmp_path / "future.ahkai",
                          '{"format": "ai-houkai/export", "version": 99}')
        with pytest.raises(ImportError, match="version 99"):
            store.import_(bad)

    def test_a_bad_row_is_reported_not_raised(
        self, store: MemoryStore, tmp_path: Path
    ) -> None:
        """One unparseable line must not abandon the rest of the archive."""
        good = json.dumps({"id": "keepme", "text": "survivor",
                           "meta": {"id": "keepme", "text": "survivor",
                                    "type": "semantic", "tags": [],
                                    "importance": 0.5}})
        archive = self._write(tmp_path / "mixed.ahkai",
                              '{"format": "ai-houkai/export", "version": 1}',
                              "{not json}", good)
        summary = store.import_(archive)
        assert summary.imported == 1
        assert [where for where, _ in summary.errors] == ["line:2"]

    def test_nothing_is_written_when_the_header_is_rejected(
        self, store: MemoryStore, tmp_path: Path
    ) -> None:
        before = store.count()
        bad = tmp_path / "plain.ahkai"
        bad.write_text("not gzip")
        with pytest.raises(ImportError):
            store.import_(bad)
        assert store.count() == before


def test_export_stamps_the_shared_format_constants(
    store: MemoryStore, tmp_path: Path
) -> None:
    """The writer's header and the reader's check come from one definition.

    They were three separate literals — a writer and a reader can only
    disagree about the format they exchange if the marker is written twice.
    """
    store.remember(text="anything at all")
    out = tmp_path / "dump.ahkai"
    store.export(out)
    with gzip.open(out, "rt", encoding="utf-8") as f:
        header = json.loads(f.readline())
    assert header["format"] == EXPORT_FORMAT
    assert header["version"] == EXPORT_VERSION


# Import must notice vectors from a different embedder.

def test_import_refuses_vectors_from_a_different_embedder(tmp_path):
    src = MemoryStore(path=str(tmp_path / "a"), collection="src_a",
                      embedding_function=FakeEmbedder(dim=32))
    src.remember("thirty-two dims")
    arc = tmp_path / "x.ahkai"
    src.export(arc)
    dst = MemoryStore(path=str(tmp_path / "b"), collection="dst_b",
                      embedding_function=FakeEmbedder(dim=64))
    with pytest.raises(ImportError, match="mismatch"):
        dst.import_(arc)
    # Re-embedding on the way in is the documented escape hatch.
    assert dst.import_(arc, regenerate_vectors=True).imported == 1
    assert dst.recall("thirty-two dims", k=1)


def test_import_same_embedder_still_keeps_vectors(tmp_path):
    src = MemoryStore(path=str(tmp_path / "a"), collection="src_a",
                      embedding_function=FakeEmbedder(dim=32))
    src.remember("same space")
    arc = tmp_path / "x.ahkai"
    src.export(arc)
    dst = MemoryStore(path=str(tmp_path / "b"), collection="dst_b",
                      embedding_function=FakeEmbedder(dim=32))
    assert dst.import_(arc).imported == 1
    assert dst.recall("same space", k=1)


# Hostile archive rows: oversized lines, wrong-dimension vectors, malformed fields.

def _archive(path, store, rows, *, with_vectors=True):
    out = path / "src.ahkai"
    store.export(str(out), include_vectors=with_vectors)
    with gzip.open(out, "rt", encoding="utf-8") as f:
        header = json.loads(f.readline())
        exported = [json.loads(line) for line in f if line.strip()]
    with gzip.open(out, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for r in rows(exported):
            f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
    return out


def test_an_oversized_line_is_refused_before_parsing(store, tmp_path, monkeypatch):
    store.remember("one row")
    monkeypatch.setattr(portable_mod, "IMPORT_MAX_LINE_CHARS", 1000)
    arc = _archive(tmp_path, store, lambda rows: rows + [" " * 5000])
    with pytest.raises(ImportError, match="longer than"):
        store.import_(arc, on_conflict="skip")


def test_a_wrong_dimension_vector_is_refused(store, tmp_path):
    store.remember("platypuses lay eggs")

    def mutate(rows):
        rows[0]["id"] = "fresh-id-1"
        rows[0]["meta"]["id"] = "fresh-id-1"
        rows[0]["vector"] = [0.1] * 10
        return rows
    arc = _archive(tmp_path, store, mutate)
    summary = store.import_(arc, on_conflict="skip")
    assert summary.imported == 0
    assert any("dimension" in why for _id, why in summary.errors), summary.errors
    assert store.get("fresh-id-1") is None
    assert store.recall("platypuses", k=5)  # the collection still answers


def test_a_wrong_dimension_vector_cannot_poison_an_empty_store(store, tmp_path):
    """Into an EMPTY collection the first vector used to fix the dimension."""
    src = store_mod.MemoryStore(path=str(tmp_path / "src"), collection="src")
    src.remember("platypuses lay eggs")

    def mutate(rows):
        rows[0]["vector"] = [0.1] * 10
        return rows
    arc = _archive(tmp_path, src, mutate)
    summary = store.import_(arc, on_conflict="skip")
    assert summary.imported == 0
    store.remember("a fresh memory")
    assert store.recall("fresh", k=1)


@pytest.mark.parametrize("bad, why", [
    ({"text": "   "}, "text"),
    ({"meta_tags": "abc"}, "tags"),
    ({"id": "../../etc/passwd"}, "slashes"),
    ({"meta_importance": float("inf")}, "importance"),
    ({"meta_created_at": -1e308}, "created_at"),
])
def test_malformed_rows_are_reported_not_stored(store, tmp_path, bad, why):
    store.remember("template row")

    def mutate(rows):
        r = rows[0]
        r["id"] = r["meta"]["id"] = "row-under-test"
        for k, v in bad.items():
            if k.startswith("meta_"):
                r["meta"][k[5:]] = v
            elif k == "id":
                r["id"] = r["meta"]["id"] = v
            else:
                r[k] = v
                r["meta"][k] = v
        return rows
    arc = _archive(tmp_path, store, mutate, with_vectors=False)
    before = store.count()
    summary = store.import_(arc, on_conflict="skip")
    assert summary.imported == 0
    assert any(why in reason for _id, reason in summary.errors), summary.errors
    assert store.count() == before


# Import batches its reads and writes without changing row-at-a-time outcomes.

class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def __call__(self, input):  # noqa: A002 — Chroma's parameter name
        self.texts.extend(input)
        return super().__call__(input)


def _export_rows(store, path, n=12, prefix="fact"):
    for i in range(n):
        store.remember(f"{prefix} {i} about the import path", tags=["imp"])
    store.export(str(path), include_superseded=True)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header, *rows = [json.loads(line) for line in f if line.strip()]
    return header, rows


def _write_archive(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for obj in (header, *rows):
            f.write(json.dumps(obj) + "\n")


def _count_collection_calls(store, monkeypatch, names=("get", "add", "upsert", "update")):
    calls = {n: 0 for n in names}
    col = store.collection
    for name in names:
        real = getattr(col, name)

        def wrapped(*a, _real=real, _name=name, **k):
            calls[_name] += 1
            return _real(*a, **k)
        monkeypatch.setattr(col, name, wrapped)
    return calls


def test_import_batches_reads_and_writes(tmp_path, monkeypatch):
    src = MemoryStore(path=str(tmp_path / "a"), collection="src", embedding_function=FakeEmbedder())
    _export_rows(src, tmp_path / "x.ahkai", n=40)
    dst = MemoryStore(path=str(tmp_path / "b"), collection="dst", embedding_function=FakeEmbedder())
    dst.remember("seed so the store has a vector to read its dimension from")
    calls = _count_collection_calls(dst, monkeypatch)
    out = dst.import_(str(tmp_path / "x.ahkai"))
    assert out.imported == 40 and not out.errors
    # dimension read + one existence read for the chunk + one pass to index
    # incoming links; one add for all rows
    assert calls["get"] <= 3 and calls["add"] == 1 and calls["upsert"] == 0
    assert dst.count() == 41


def test_import_overwrite_restore_is_two_calls_per_chunk(tmp_path, monkeypatch):
    s = MemoryStore(path=str(tmp_path / "a"), collection="col", embedding_function=FakeEmbedder())
    _export_rows(s, tmp_path / "x.ahkai", n=30)
    monkeypatch.setattr(MemoryStore, "_IMPORT_BATCH", 8)  # 4 chunks
    calls = _count_collection_calls(s, monkeypatch)
    out = s.import_(str(tmp_path / "x.ahkai"), on_conflict="overwrite")
    assert out.overwritten == 30 and out.imported == 0 and not out.errors
    assert calls["upsert"] == 4 and calls["get"] <= 6 and calls["add"] == 0


def test_import_into_an_empty_store_probes_the_embedder_once(tmp_path):
    src = MemoryStore(path=str(tmp_path / "a"), collection="src", embedding_function=FakeEmbedder())
    _export_rows(src, tmp_path / "x.ahkai", n=5)
    emb = CountingEmbedder()
    dst = MemoryStore(path=str(tmp_path / "b"), collection="dst", embedding_function=emb)
    dst.import_(str(tmp_path / "x.ahkai"), on_conflict="overwrite")
    dst.nuke()
    dst.import_(str(tmp_path / "x.ahkai"), on_conflict="overwrite")
    assert len(emb.texts) == 1  # one probe, remembered; the rows keep their vectors


def test_import_outcomes_match_row_at_a_time_semantics(tmp_path, monkeypatch):
    """Duplicate ids in one file, bad rows, renames with links and a chunk
    boundary between the duplicates: the batched path must count and store
    exactly what the per-row path did."""
    s = MemoryStore(path=str(tmp_path / "a"), collection="col", embedding_function=FakeEmbedder())
    header, rows = _export_rows(s, tmp_path / "x.ahkai", n=6)
    a, b = rows[0], rows[1]
    b["meta"]["links"] = [{"to": a["id"], "rel": "related"}]
    dup = json.loads(json.dumps(a)); dup["text"] = dup["meta"]["text"] = "second copy wins"
    bad = {"id": "bad-1", "meta": "not an object", "text": "x"}
    short = json.loads(json.dumps(rows[2])); short["id"] = short["meta"]["id"] = "short-vec"
    short["vector"] = short["vector"][:3]
    _write_archive(tmp_path / "y.ahkai", header, [a, b, bad, short, *rows[2:], dup])
    monkeypatch.setattr(MemoryStore, "_IMPORT_BATCH", 3)

    fresh = MemoryStore(path=str(tmp_path / "f"), collection="fresh", embedding_function=FakeEmbedder())
    out = fresh.import_(str(tmp_path / "y.ahkai"), on_conflict="overwrite")
    assert (out.imported, out.overwritten) == (6, 1)
    assert {e[0] for e in out.errors} == {"bad-1", "short-vec"}
    assert fresh.get(a["id"]).text == "second copy wins"  # later row landed last

    skip = MemoryStore(path=str(tmp_path / "g"), collection="skip", embedding_function=FakeEmbedder())
    out = skip.import_(str(tmp_path / "y.ahkai"), on_conflict="skip")
    assert (out.imported, out.skipped) == (6, 1)
    assert skip.get(a["id"]).text == a["text"]

    # rename into the store the rows came from: every id collides
    out = s.import_(str(tmp_path / "y.ahkai"), on_conflict="rename")
    assert out.renamed == 7 and out.imported == 0
    renamed_b = [m for m in s.list_recent(50) if m.text == b["text"] and m.id != b["id"]]
    assert len(renamed_b) == 1
    target = renamed_b[0].links[0].to
    assert target != a["id"] and s.get(target) is not None  # link remapped to a's new id

    dry = MemoryStore(path=str(tmp_path / "h"), collection="dry", embedding_function=FakeEmbedder())
    out = dry.import_(str(tmp_path / "y.ahkai"), dry_run=True)
    assert (out.imported, out.skipped) == (7, 0) and dry.count() == 0


def test_a_failing_batched_write_is_retried_row_by_row(tmp_path, monkeypatch):
    src = MemoryStore(path=str(tmp_path / "a"), collection="src", embedding_function=FakeEmbedder())
    _, rows = _export_rows(src, tmp_path / "x.ahkai", n=5)
    poison = rows[2]["id"]
    dst = MemoryStore(path=str(tmp_path / "b"), collection="dst", embedding_function=FakeEmbedder())
    real_add = dst.collection.add

    def add(**kw):
        if poison in kw["ids"]:
            raise ValueError("refused by the vector store")
        return real_add(**kw)
    monkeypatch.setattr(dst.collection, "add", add)
    out = dst.import_(str(tmp_path / "x.ahkai"))
    assert out.imported == 4 and out.errors == [(poison, "refused by the vector store")]
    assert dst.count() == 4 and dst.get(poison) is None
    journaled = [e.id for e in dst.journal.read() if e.op == "import"]
    assert sorted(journaled) == sorted(r["id"] for r in rows if r["id"] != poison)


@pytest.mark.parametrize("on_conflict", ["skip", "error", "rename", "overwrite"])
@pytest.mark.parametrize("row", ["5", "[]", "null", '"text"', '{"text": "x", "meta": [1]}'])
def test_a_row_of_the_wrong_shape_does_not_stop_the_others(tmp_path, on_conflict, row):
    source, target = make_store(tmp_path / "a"), make_store(tmp_path / "b")
    source.remember_many(["one", "two"])
    source.export(tmp_path / "x.ahkai")
    header, *rows = gzip.open(tmp_path / "x.ahkai", "rt").read().splitlines()
    with gzip.open(tmp_path / "y.ahkai", "wt") as f:
        f.write("\n".join([header, row, *rows]))
    result = target.import_(tmp_path / "y.ahkai", on_conflict=on_conflict)
    assert (result.imported, len(result.errors), target.count()) == (2, 1, 2)


@pytest.mark.parametrize("header", ["[]", "5", "null"])
def test_a_header_of_the_wrong_shape_is_not_an_export(tmp_path, header):
    with gzip.open(tmp_path / "x.ahkai", "wt") as f:
        f.write(header + "\n")
    with pytest.raises(ImportError):
        make_store(tmp_path / "a").import_(tmp_path / "x.ahkai")


def test_an_archive_changed_in_the_middle_is_refused_whole(tmp_path):
    source, target = make_store(tmp_path / "a"), make_store(tmp_path / "b")
    source.remember_many([f"row {i} {i * 7919}" for i in range(50)])
    source.export(tmp_path / "x.ahkai")
    raw = bytearray((tmp_path / "x.ahkai").read_bytes())
    raw[len(raw) // 2:len(raw) // 2 + 8] = b"\xff" * 8
    (tmp_path / "x.ahkai").write_bytes(raw)
    with pytest.raises(ImportError):
        target.import_(tmp_path / "x.ahkai")
    assert target.count() == 0


def test_cli_import_names_a_missing_file_before_asking(tmp_path):
    res = CliRunner().invoke(
        app, ["--store", str(tmp_path / "c"), "import", str(tmp_path / "absent.ahkai")])
    assert res.exit_code == 1 and "no such file" in res.output
    assert "Import from" not in res.output
