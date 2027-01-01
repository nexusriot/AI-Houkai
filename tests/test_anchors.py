"""Memories tied to code: what an anchor records, and when it says so."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as srv
from ai_houkai.cli.main import app
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.anchors import MAX_ANCHORS, CodeRoot, check_anchors, repo_name
from ai_houkai.testing import FakeEmbedder

CODE = "import os\n\ndef first():\n    return 1\n\ndef second():\n    return 2\n"
SHA = "a" * 64


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    *args], check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path) -> Path:
    top = tmp_path / "work"
    (top / "pkg").mkdir(parents=True)
    (top / "pkg" / "a.py").write_text(CODE)
    _git(top, "init")
    _git(top, "remote", "add", "origin", "https://user:secret@GitHub.com/Org/App.git")
    _git(top, "add", ".")
    _git(top, "commit", "-m", "start")
    return top


@pytest.fixture()
def store(tmp_path, repo):
    made = MemoryStore(str(tmp_path / "s" / "c"), embedding_function=FakeEmbedder(),
                       code_root=repo)
    yield made
    made.client.close()


def _status(store: MemoryStore, mid: str) -> str:
    return store.verify_code([mid]).memories[0]["status"]


class TestAnchoring:
    def test_what_is_recorded(self, store):
        mem = store.remember("first returns one", anchors=["pkg/a.py:3-4"])
        (anchor,) = store.get(mem.id).anchors
        assert anchor["repo"] == "github.com/org/app" and anchor["path"] == "pkg/a.py"
        assert anchor["lines"] == [3, 4] and len(anchor["sha256"]) == 64 and anchor["commit"]
        assert "secret" not in json.dumps(store.get(mem.id).to_dict())

    @pytest.mark.parametrize("spec, kept", [
        ("pkg/a.py", {}), ("pkg/a.py:3", {"lines": [3, 3]}),
        ("pkg/a.py#L3-L4", {"lines": [3, 4]}), ("pkg/a.py#def first()", {"find": "def first()"}),
        ("./pkg/../pkg/a.py", {}),
    ])
    def test_the_ways_to_name_code(self, store, spec, kept):
        (anchor,) = store.remember("x", anchors=[spec]).anchors
        assert anchor["path"] == "pkg/a.py"
        assert {k: anchor[k] for k in ("lines", "find") if k in anchor} == kept

    @pytest.mark.parametrize("spec", [
        "nope.py", "pkg/a.py:90", "pkg/a.py:4-3", "pkg/a.py#not there", "../outside.txt",
        "/etc/hostname", "", "pkg", 7])
    def test_what_is_refused(self, store, tmp_path, spec):
        (tmp_path / "outside.txt").write_text("x")
        with pytest.raises(ValueError):
            store.remember("x", anchors=[spec])
        assert store.count() == 0

    def test_a_link_out_of_the_repository_is_not_followed(self, store, repo, tmp_path):
        (tmp_path / "secret.txt").write_text("token")
        (repo / "link.txt").symlink_to(tmp_path / "secret.txt")
        with pytest.raises(ValueError, match="no file"):
            store.remember("x", anchors=["link.txt#token"])

    def test_without_a_code_root_only_finished_anchors_are_taken(self, tmp_path):
        store = MemoryStore(str(tmp_path / "s2" / "c"), embedding_function=FakeEmbedder())
        with pytest.raises(ValueError, match="code root"):
            store.remember("x", anchors=["pkg/a.py"])
        mem = store.remember("x", anchors=[{"repo": "r", "path": "a.py", "sha256": SHA}])
        assert store.code_status(mem) is None
        with pytest.raises(ValueError, match="code root"):
            store.verify_code()

    def test_a_memory_without_anchors_is_stored_as_it_always_was(self, store):
        mem = store.remember("plain")
        meta = store.collection.get(ids=[mem.id])["metadatas"][0]
        assert "anchors" not in meta and "anchors" not in mem.to_dict()

    @pytest.mark.parametrize("remote, name", [
        ("git@github.com:Org/App.git", "github.com/org/app"),
        ("ssh://git@github.com:22/Org/App", "github.com/org/app"),
        ("https://tok@github.com/Org/App.git/", "github.com/org/app"),
        ("/srv/git/app.git", "app"), ("file:///srv/git/app.git", "app"), ("", "")])
    def test_a_repository_has_one_name_however_it_was_cloned(self, remote, name):
        assert repo_name(remote) == name

    def test_a_worktree_is_the_same_repository(self, repo, tmp_path):
        _git(repo, "remote", "remove", "origin")
        _git(repo, "worktree", "add", str(tmp_path / "other"))
        assert CodeRoot(tmp_path / "other").repo == CodeRoot(repo / "pkg").repo == "work"


class TestVerifying:
    def test_code_as_it_was(self, store, repo):
        store.remember("a", anchors=["pkg/a.py", "pkg/a.py:3-4", "pkg/a.py#def first()"])
        # What another checkout or an editor changes without changing the code.
        (repo / "pkg/a.py").write_bytes(CODE.replace("\n", "  \r\n").encode())
        report = store.verify_code()
        assert report.counts["ok"] == 1 and report.stale == 0 and report.memories == []

    def test_changed_moved_and_missing(self, store, repo):
        whole = store.remember("whole", anchors=["pkg/a.py"]).id
        lines = store.remember("lines", anchors=["pkg/a.py:3-4"]).id
        text = store.remember("text", anchors=["pkg/a.py#def  first()"]).id
        (repo / "pkg/a.py").write_text("# new\n\n" + CODE)
        assert [_status(store, i) for i in (whole, lines, text)] == ["changed", "moved", "ok"]
        assert store.verify_code([lines]).memories[0]["anchors"][0]["now"] == "pkg/a.py:5-6"
        (repo / "pkg/a.py").write_text(CODE.replace("first", "zeroth"))
        assert [_status(store, i) for i in (whole, lines, text)] == ["changed"] * 3
        (repo / "pkg/a.py").unlink()
        assert [_status(store, i) for i in (whole, lines, text)] == ["missing"] * 3

    def test_the_worst_anchor_decides_and_comes_first(self, store, repo):
        (repo / "b.py").write_text("b = 1\n")
        store.remember("one", anchors=["pkg/a.py:3-4"])
        both = store.remember("two", anchors=["pkg/a.py", "b.py"]).id
        (repo / "pkg/a.py").write_text("#\n" + CODE)
        (repo / "b.py").unlink()
        report = store.verify_code()
        assert [m["status"] for m in report.memories] == ["missing", "moved"]
        assert report.memories[0]["id"] == both

    def test_another_repository_is_not_judged(self, store):
        mem = store.remember("x", anchors=[{"repo": "github.com/org/else", "path": "pkg/a.py",
                                            "sha256": SHA}])
        assert store.verify_code().counts["unchecked"] == 1
        assert store.code_status(mem) is None and "code" not in store.anchor_info(mem)

    def test_a_retired_memory_is_left_out_unless_named(self, store, repo):
        old = store.remember("old", anchors=["pkg/a.py"]).id
        store.supersede(old, store.remember("new").id)
        (repo / "pkg/a.py").write_text("")
        assert store.verify_code().checked == 0
        assert _status(store, old) == "changed"
        with pytest.raises(KeyError):
            store.verify_code(["nobody"])

    def test_verifying_changes_nothing(self, store, repo):
        store.remember("x", anchors=["pkg/a.py"])
        (repo / "pkg/a.py").write_text("")
        before = store.journal.head()
        store.verify_code()
        assert store.journal.head() == before


class TestReanchoring:
    def test_only_moved_lines_are_followed_unasked(self, store, repo):
        moved = store.remember("moved", anchors=["pkg/a.py:3-4"]).id
        whole = store.remember("whole", anchors=["pkg/a.py"]).id
        (repo / "pkg/a.py").write_text("#\n" + CODE)
        report = store.reanchor()
        assert report.updated == [moved] and store.get(moved).anchors[0]["lines"] == [4, 5]
        assert _status(store, whole) == "changed"

    def test_naming_a_memory_confirms_it(self, store, repo):
        mid = store.remember("x", anchors=["pkg/a.py", "pkg/a.py#def first()"]).id
        (repo / "pkg/a.py").write_text("def first(): pass\n")
        assert store.reanchor([mid]).counts["ok"] == 1
        # A text that is gone cannot be confirmed.
        (repo / "pkg/a.py").write_text("nothing\n")
        report = store.reanchor([mid])
        assert report.stale == 1
        assert [a["status"] for a in report.memories[0]["anchors"]] == ["ok", "changed"]

    def test_edit_replaces_and_clears_and_undo_brings_back(self, store):
        mid = store.remember("x", anchors=["pkg/a.py"]).id
        store.edit(mid, anchors=["pkg/a.py:1"])
        was = store.get(mid).anchors
        store.edit(mid, anchors=[])
        assert store.get(mid).anchors == []
        assert store.undo(store.journal.tail(1)[0])
        assert store.get(mid).anchors == was


class TestTravelling:
    def test_export_import_and_merge(self, store, tmp_path):
        a = store.remember("one", anchors=["pkg/a.py"]).id
        b = store.remember("two", anchors=["pkg/a.py:3-4", "pkg/a.py"]).id
        store.export(tmp_path / "x.ahkai")
        other = MemoryStore(str(tmp_path / "o" / "c"), embedding_function=FakeEmbedder())
        other.import_(tmp_path / "x.ahkai")
        assert other.get(a).anchors == store.get(a).anchors
        store.merge(a, b)
        assert len(store.get(a).anchors) == 2

    @pytest.mark.parametrize("bad", [
        "pkg/a.py", [{"path": "a"}], [{"repo": "r", "path": "../a", "sha256": SHA}],
        [{"repo": "r", "path": "/a", "sha256": SHA}], [{"repo": "r", "path": "a"}],
        [{"repo": "r", "path": "a", "sha256": "zz"}], [{"repo": "r", "path": "a", "find": "x" * 201}],
        [{"repo": "r", "path": "a", "find": "x", "sha256": SHA}],
        [{"repo": "r", "path": "a", "sha256": SHA, "lines": [2, 1]}],
        [{"repo": "r", "path": "a", "sha256": SHA, "extra": 1}],
        [{"repo": "r", "path": str(i), "sha256": SHA} for i in range(MAX_ANCHORS + 1)]])
    def test_a_bad_anchor_in_an_archive_is_named(self, bad):
        with pytest.raises(ValueError):
            check_anchors(bad)

    def test_personal_data_in_an_anchor_is_refused_when_redacting(self, tmp_path, repo):
        (repo / "c.txt").write_text("mail bob@example.com\n")
        store = MemoryStore(str(tmp_path / "p" / "c"), embedding_function=FakeEmbedder(),
                            code_root=repo, privacy="redact")
        with pytest.raises(ValueError, match="personal data"):
            store.remember("x", anchors=["c.txt#bob@example.com"])


class TestSurfaces:
    def test_a_pack_marks_what_may_be_out_of_date(self, store, repo):
        store.remember("the first function", anchors=["pkg/a.py"])
        assert "code" not in store.recall_pack("first function").text
        (repo / "pkg/a.py").write_text("")
        assert "[code changed] the first function" in store.recall_pack("first function").text
        (repo / "pkg/a.py").unlink()
        assert "[code gone]" in store.recall_pack("first function").text

    def test_mcp(self, store, repo, monkeypatch):
        monkeypatch.setattr(srv, "_store", store)
        mid = srv.remember("the first function", anchors=["pkg/a.py:3-4"])["id"]
        assert srv.remember("x", anchors=["nope"])["stored"] is False
        assert srv.get(mid)["code"] == "ok"
        (repo / "pkg/a.py").write_text("")
        (hit,) = srv.recall("the first function")
        assert hit["code"] == "changed" and hit["anchors"][0]["at"] == "pkg/a.py:3-4"
        assert srv.verify_code()["stale"] == 1
        assert srv.verify_code(["nobody"])["ok"] is False
        assert "anchors" not in srv.edit(mid, anchors=[])

    def test_cli(self, tmp_path, repo, monkeypatch):
        monkeypatch.chdir(repo / "pkg")

        def run(*args: str):
            return CliRunner().invoke(app, ["--store", str(tmp_path / "cli" / "c"), *args])

        mid = run("remember", "first", "--anchor", "a.py:3-4", "-a", "a.py").output.strip()
        assert run("verify").exit_code == 0
        (repo / "pkg/a.py").write_text("#\n" + CODE)
        found = run("verify")
        assert found.exit_code == 1 and "pkg/a.py:3-4 → pkg/a.py:4-5" in found.output
        assert "pkg/a.py" in run("show", mid).output
        assert run("verify", "--accept").exit_code == 2
        assert run("verify", mid[:8], "--accept").exit_code == 0
        assert json.loads(run("verify", "-f", "json").output)["stale"] == 0
        assert run("edit", mid, "--no-anchors").exit_code == 0
        assert "0 memories tied to code" in run("verify").output
