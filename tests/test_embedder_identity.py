"""A store refuses to mix vectors from two embedding models."""

from __future__ import annotations

import ast
import json
import logging
import shutil
import tarfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system import curation as curation_module
from ai_houkai.memory_system import store as store_module
from ai_houkai.memory_system.identity import (
    EmbedderMismatchError,
    load_record,
    record_path,
)
from ai_houkai.testing import FakeEmbedder

FIXTURES = Path(__file__).parent / "fixtures"


def _open(tmp_path, *, name: str | None = "model-a", dim: int = 32,
          directory: str = "chroma", **kwargs) -> MemoryStore:
    return MemoryStore(path=str(tmp_path / directory), collection="ident",
                       embedding_function=FakeEmbedder(dim), embedder_name=name,
                       **kwargs)


@pytest.fixture()
def path(tmp_path):
    return record_path(tmp_path / "chroma", "ident")


class TestRecording:
    def test_opening_a_store_writes_nothing(self, tmp_path, path):
        store = _open(tmp_path)
        store.recall("anything")
        store.embedder_status()
        store.client.close()
        assert not path.exists()

    def test_the_first_write_records_the_embedder(self, tmp_path, path):
        store = _open(tmp_path)
        store.remember("a fact")
        data = json.loads(path.read_text())
        assert data["identity"] == "model-a" and data["dimension"] == 32
        assert data["collection"] == "ident" and data["version"] == 1
        assert store.embedder_status()["state"] == "match"
        store.client.close()

    def test_nuke_keeps_the_record(self, tmp_path, path):
        store = _open(tmp_path)
        store.remember("a fact")
        store.nuke()
        assert path.exists()
        store.client.close()

    def test_a_matching_name_costs_no_probe(self, tmp_path):
        first = _open(tmp_path)
        first.remember("a fact")
        first.client.close()
        again = _open(tmp_path)
        texts: list[str] = []
        embed = again._embed_fn
        again._embed_fn = lambda batch: texts.extend(batch) or embed(batch)
        again._chroma_ef = again._embed_fn
        again.recall("a query nobody asked before")
        assert texts == ["a query nobody asked before"]
        again.client.close()


class TestMismatch:
    @pytest.fixture()
    def written(self, tmp_path):
        store = _open(tmp_path)
        self.id = store.remember("a fact").id
        store.forget(store.remember("a trashed fact").id)
        store.trash(store.remember("another trashed fact").id)
        store.client.close()
        return tmp_path

    @pytest.mark.parametrize("name,dim", [("model-b", 32), ("model-a", 48),
                                          (None, 48)])
    def test_every_embedding_operation_is_refused(self, written, name, dim):
        store = _open(written, name=name, dim=dim)
        trashed = store.trash_list()[0].memory_id
        forgotten = next(e for e in store.journal.read() if e.op == "forget")
        for call in (
            lambda: store.recall("a fact"),
            lambda: store.recall("a fact", mode="hybrid"),
            lambda: store.remember("another"),
            lambda: store.remember_many(["one", "two"]),
            lambda: store.edit(self.id, text="changed"),
            lambda: store.trash_restore(trashed),
            lambda: store.undo(forgotten),
        ):
            with pytest.raises(EmbedderMismatchError):
                call()
        assert store.count() == 1 and store.get(self.id).text == "a fact"
        store.client.close()

    def test_the_error_names_both_models_and_both_fixes(self, written):
        store = _open(written, name="model-b")
        with pytest.raises(EmbedderMismatchError) as err:
            store.recall("a fact")
        for part in ("model-a", "model-b", "rebuild-vectors", "recorded embedder"):
            assert part in str(err.value)
        store.client.close()

    def test_import_is_refused_as_a_whole(self, written, tmp_path):
        store = _open(written)
        store.export(tmp_path / "out.ahkai", include_vectors=False)
        store.client.close()
        other = _open(written, name="model-b")
        with pytest.raises(EmbedderMismatchError):
            other.import_(str(tmp_path / "out.ahkai"), on_conflict="rename")
        assert other.count() == 1
        other.client.close()

    def test_operations_that_embed_nothing_still_work(self, written):
        store = _open(written, name="model-b")
        store.edit(self.id, importance=0.9)
        assert store.list_recent()[0].importance == 0.9
        store.client.close()

    def test_an_unnamed_callable_is_compared_by_width_only(self, written):
        store = _open(written, name=None)
        assert [m.id for m, _ in store.recall("a fact")] == [self.id]
        store.client.close()

    def test_the_override_flag(self, written, caplog):
        store = _open(written, name="model-b", allow_embedder_mismatch=True)
        with caplog.at_level(logging.WARNING):
            assert store.recall("a fact")
        assert "not comparable" in caplog.text
        store.client.close()

    def test_the_override_variable(self, written, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_ALLOW_EMBEDDER_MISMATCH", "1")
        store = _open(written, name="model-b")
        assert store.recall("a fact")
        store.client.close()

    def test_a_rebuild_adopts_the_new_model(self, written, path):
        store = _open(written, name="model-b", dim=48)
        assert store.rebuild_vectors().count == 1
        assert json.loads(path.read_text())["identity"] == "model-b"
        assert store.recall("a fact")[0][0].id == self.id
        store.client.close()

    def test_readiness_and_doctor_report_it(self, written, monkeypatch):
        store = _open(written, name="model-b")
        check = store.readiness()["checks"]["embedder_identity"]
        assert check == {"ok": False, "state": "mismatch",
                         "configured": "model-b", "recorded": "model-a"}
        store.client.close()
        monkeypatch.setattr(store_module, "local_embedder",
                            lambda *_a, **_k: FakeEmbedder(32))
        res = CliRunner().invoke(app, [
            "--store", str(written / "chroma"), "--collection", "ident",
            "doctor", "--json"])
        assert res.exit_code == 1
        report = json.loads(res.stdout)
        found = next(c for c in report["checks"] if c["name"] == "embedder_identity")
        assert found["recorded"] == "model-a" and found["ok"] is False

    def test_the_model_behind_a_name_changed(self, written):
        store = _open(written, dim=48)
        with pytest.raises(EmbedderMismatchError, match="model-a"):
            store.remember("text of another width")
        store.client.close()


class TestAdoption:
    def _legacy(self, tmp_path, path, dim=32):
        store = _open(tmp_path, dim=dim)
        store.remember("written before the record existed")
        store.client.close()
        path.unlink()

    def test_a_store_without_a_record_adopts_the_current_model(
            self, tmp_path, path, caplog):
        self._legacy(tmp_path, path)
        store = _open(tmp_path, name="model-z")
        with caplog.at_level(logging.INFO):
            assert store.recall("anything")
        assert "adopted" in caplog.text
        assert json.loads(path.read_text())["identity"] == "model-z"
        store.client.close()

    def test_unless_the_width_disagrees(self, tmp_path, path):
        self._legacy(tmp_path, path, dim=48)
        store = _open(tmp_path)
        with pytest.raises(EmbedderMismatchError):
            store.recall("anything")
        assert not path.exists()
        store.client.close()

    def test_a_moved_store_keeps_its_identity(self, tmp_path):
        store = _open(tmp_path)
        store.remember("a fact")
        store.client.close()
        (tmp_path / "chroma").rename(tmp_path / "renamed")
        moved = _open(tmp_path, name="model-b", directory="renamed")
        with pytest.raises(EmbedderMismatchError, match="model-a"):
            moved.recall("a fact")
        moved.client.close()
        same = _open(tmp_path, directory="renamed")
        assert same.recall("a fact")
        assert load_record(tmp_path / "renamed", "ident").identity == "model-a"
        same.client.close()

    def test_a_siblings_record_is_not_adopted(self, tmp_path):
        first = _open(tmp_path)
        first.remember("a fact")
        first.client.close()
        second = _open(tmp_path, name="model-b", directory="second")
        second.remember("a fact of its own")
        second.client.close()
        record_path(tmp_path / "second", "ident").unlink()
        second = _open(tmp_path, name="model-b", directory="second")
        assert second.recall("a fact of its own")
        assert load_record(tmp_path / "second", "ident").identity == "model-b"
        second.client.close()

    def test_a_corrupt_record_is_set_aside(self, tmp_path, path):
        store = _open(tmp_path)
        store.remember("a fact")
        store.client.close()
        path.write_text("{not json")
        again = _open(tmp_path)
        assert again.recall("a fact")
        kept = list(tmp_path.glob("embedder.*.corrupt-*"))
        assert len(kept) == 1 and kept[0].read_text() == "{not json"
        assert json.loads(path.read_text())["identity"] == "model-a"
        again.client.close()


def test_a_store_written_by_0_25_0_is_unchanged(tmp_path):
    """Opens, adopts an identity, and recalls what it always recalled."""
    expected = json.loads((FIXTURES / "store_0_25_0.json").read_text())
    with tarfile.open(FIXTURES / "store_0_25_0.tgz") as tar:
        tar.extractall(tmp_path, filter="data")
    store = MemoryStore(path=str(tmp_path / "chroma"), collection="legacy",
                        embedding_function=FakeEmbedder())
    for query, want in expected["queries"].items():
        hits = store.recall(query, k=5, touch=False, include_superseded=True)
        assert [[m.id, round(s, 6)] for m, s in hits] == want
    rows = {m.id: m.to_dict() for m in store._get_all_memories()}
    assert set(rows) == set(expected["rows"])
    for mid, old in expected["rows"].items():
        assert {k: rows[mid][k] for k in old} == old
        extra = {k: v for k, v in rows[mid].items() if k not in old}
        assert all(v in ("", [], -1, 0) for v in extra.values()), extra
    assert load_record(tmp_path / "chroma", "legacy").dimension == 32
    store.client.close()


def test_collections_copy_and_delete_carry_the_record(tmp_path):
    def run(*args):
        res = CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"),
                                       "--collection", "src", *args])
        assert res.exit_code == 0, res.output

    run("remember", "a fact")
    run("collections", "copy", "src", "dst", "--yes")
    src, dst = (load_record(tmp_path / "chroma", c) for c in ("src", "dst"))
    assert src == dst is not None
    run("collections", "delete", "dst", "--yes")
    assert not record_path(tmp_path / "chroma", "dst").exists()


def _unguarded_calls(module) -> list[str]:
    """Vector-producing collection writes that are not inside `_embeds()`."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    found = []

    def visit(node, guarded, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name if not function else function
        if isinstance(node, ast.With):
            guarded = guarded or any(
                isinstance(i.context_expr, ast.Call)
                and getattr(i.context_expr.func, "attr", "") == "_embeds"
                for i in node.items)
        if isinstance(node, ast.Call):
            target = ast.unparse(node.func)
            embeds = target in ("self.collection.add", "self.collection.upsert",
                                "write") or (
                target == "self.collection.update"
                and any(k.arg == "documents" for k in node.keywords))
            if embeds and not guarded:
                found.append(f"{function}:{node.lineno}")
        for child in ast.iter_child_nodes(node):
            visit(child, guarded, function)

    visit(tree, False, "")
    return found


def test_every_embedding_write_is_guarded():
    # rebuild_vectors is the remedy for a mismatch, so it must run under one;
    # it rewrites the record itself.
    unguarded = [c for c in _unguarded_calls(store_module)
                 if not c.startswith("rebuild_vectors:")]
    assert unguarded == [] and _unguarded_calls(curation_module) == []


def test_a_copied_store_directory_is_checked(tmp_path):
    """A backup restored elsewhere brings its record along by collection name."""
    store = _open(tmp_path)
    store.remember("a fact")
    store.client.close()
    elsewhere = tmp_path / "backup"
    shutil.copytree(tmp_path, elsewhere, ignore=shutil.ignore_patterns("backup"))
    restored = _open(elsewhere, name="model-b")
    with pytest.raises(EmbedderMismatchError, match="model-a"):
        restored.recall("a fact")
    restored.client.close()
