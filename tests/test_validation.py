"""Tests for the shared validation layer: enum vocabularies validated in the
store, POST-body coercion + clean status codes in the HTTP server, and clean
CLI errors instead of tracebacks."""

from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import (
    CONFLICT_POLICIES,
    LEXICAL_INDEXES,
    LINK_RELS,
    MemoryStore,
    RECALL_MODES,
)


class TestStoreValidation:
    def test_recall_rejects_mode_typo(self, store: MemoryStore):
        store.remember("something")
        with pytest.raises(ValueError, match="mode must be one of"):
            store.recall("q", mode="hybird")

    def test_recall_rejects_lexical_index_typo(self, store: MemoryStore):
        """"corpus" replaced an earlier "fts" spelling. Unvalidated, that name is
        silently read as "pool", so a caller carrying it forward loses
        full-corpus recall without being told.
        """
        store.remember("something")
        with pytest.raises(ValueError, match="lexical_index must be one of"):
            store.recall("q", mode="hybrid", lexical_index="fts")

    def test_recall_pack_rejects_lexical_index_typo(self, store: MemoryStore):
        store.remember("something")
        with pytest.raises(ValueError, match="lexical_index must be one of"):
            store.recall_pack("q", mode="hybrid", lexical_index="fts")

    def test_recall_rejects_fusion_typo(self, store: MemoryStore):
        store.remember("something")
        with pytest.raises(ValueError, match="fusion must be one of"):
            store.recall("q", mode="hybrid", fusion="rff")

    def test_recall_rejects_bad_type_filter(self, store: MemoryStore):
        store.remember("something")
        with pytest.raises(ValueError, match="type must be one of"):
            store.recall("q", type="sematic")

    def test_remember_rejects_bad_type(self, store: MemoryStore):
        with pytest.raises(ValueError, match="type must be one of"):
            store.remember("x", type="text")

    def test_remember_rejects_bad_polarity(self, store: MemoryStore):
        with pytest.raises(ValueError, match="polarity"):
            store.remember("x", polarity=2)

    def test_remember_rejects_bad_on_conflict(self, store: MemoryStore):
        with pytest.raises(ValueError, match="on_conflict must be one of"):
            store.remember("x", on_conflict="bogus")

    def test_constructor_rejects_bad_conflict_policy(self, tmp_path):
        with pytest.raises(ValueError, match="conflict_policy must be one of"):
            MemoryStore(path=str(tmp_path / "c"), collection="colx",
                        conflict_policy="explode")

    def test_link_rejects_rel_typo(self, store: MemoryStore):
        a = store.remember("aaa")
        b = store.remember("bbb")
        with pytest.raises(ValueError, match="rel must be one of"):
            store.link(a.id, b.id, "supercedes")

    def test_link_rejects_dangling_dst(self, store: MemoryStore):
        a = store.remember("aaa")
        with pytest.raises(KeyError, match="dst_id"):
            store.link(a.id, "00000000-0000-4000-8000-000000000000")

    def test_unlink_rejects_rel_typo(self, store: MemoryStore):
        a = store.remember("aaa")
        b = store.remember("bbb")
        store.link(a.id, b.id, "refines")
        with pytest.raises(ValueError, match="rel must be one of"):
            store.unlink(a.id, b.id, rel="refnies")

    def test_neighbors_rejects_bad_direction(self, store: MemoryStore):
        a = store.remember("aaa")
        with pytest.raises(ValueError, match="direction must be one of"):
            store.neighbors(a.id, direction="up")

    def test_import_rejects_bad_policy(self, store: MemoryStore, tmp_path):
        out = tmp_path / "d.ahkai"
        store.remember("to export")
        store.export(out)
        with pytest.raises(ValueError, match="on_conflict must be one of"):
            store.import_(out, on_conflict="merge")

    def test_undo_unlink_with_forgotten_endpoint_returns_false(
        self, store: MemoryStore
    ):
        a = store.remember("aaa")
        b = store.remember("bbb")
        store.link(a.id, b.id, "refines")
        store.unlink(a.id, b.id, rel="refines")
        entry = list(store.journal.read(op="unlink"))[-1]
        store.forget(b.id)
        assert store.undo(entry) is False   # not a KeyError traceback

    def test_vocabularies_exported(self):
        assert "hybrid" in RECALL_MODES
        assert "supersedes" in LINK_RELS
        assert "raise" in CONFLICT_POLICIES
        assert "corpus" in LEXICAL_INDEXES and "pool" in LEXICAL_INDEXES
        assert "fts" not in LEXICAL_INDEXES


@pytest.fixture()
def server(store):
    httpd = make_server(host="127.0.0.1", port=0, store=store)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    yield f"http://{host}:{port}"
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _req(base, method, path, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(base + path, data=data, method=method, headers=headers or {})
    try:
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class TestHttpCoercion:
    def test_recall_null_k_falls_back_to_default(self, server, store):
        store.remember("something")
        status, body = _req(server, "POST", "/recall", {"query": "x", "k": None})
        # null k falls back to the default rather than a TypeError-500
        assert status == 200
        assert len(body["results"]) == 1

    def test_recall_garbage_k_is_400(self, server, store):
        store.remember("something")
        status, body = _req(server, "POST", "/recall", {"query": "x", "k": "lots"})
        assert status == 400
        assert "k" in body["error"]

    def test_recall_string_min_importance_coerced(self, server, store):
        store.remember("something", importance=0.9)
        status, _ = _req(server, "POST", "/recall",
                         {"query": "x", "min_importance": "0.5"})
        assert status == 200

    def test_recall_garbage_min_importance_is_400(self, server, store):
        store.remember("something")
        status, body = _req(server, "POST", "/recall",
                            {"query": "x", "min_importance": "high"})
        assert status == 400

    def test_recall_mode_typo_is_400(self, server, store):
        store.remember("something")
        status, body = _req(server, "POST", "/recall",
                            {"query": "x", "mode": "hybird"})
        assert status == 400
        assert "mode" in body["error"]

    def test_include_superseded_string_false_is_false(self, server, store):
        a = store.remember("old fact")
        b = store.remember("new fact")
        store.supersede(old_id=a.id, new_id=b.id)
        status, body = _req(server, "POST", "/recall",
                            {"query": "fact", "k": 10,
                             "include_superseded": "false"})
        assert status == 200
        ids = [r["id"] for r in body["results"]]
        assert a.id not in ids            # "false" must not be truthy

    def test_remember_null_polarity_defaults(self, server):
        status, _ = _req(server, "POST", "/memories",
                         {"text": "x", "polarity": None})
        assert status == 201

    def test_remember_bad_polarity_is_400(self, server):
        status, body = _req(server, "POST", "/memories",
                            {"text": "x", "polarity": 5})
        assert status == 400
        assert "polarity" in body["error"]

    def test_conflicts_string_threshold_is_400(self, server, store):
        store.remember("something")
        status, body = _req(server, "POST", "/conflicts", {"threshold": "high"})
        assert status == 400

    def test_link_bad_rel_is_400(self, server, store):
        a = store.remember("aaa")
        b = store.remember("bbb")
        status, body = _req(server, "POST", "/links",
                            {"src_id": a.id, "dst_id": b.id, "rel": "supercedes"})
        assert status == 400

    def test_link_unknown_id_is_404(self, server, store):
        a = store.remember("aaa")
        status, _ = _req(server, "POST", "/links",
                         {"src_id": a.id,
                          "dst_id": "00000000-0000-4000-8000-000000000000"})
        assert status == 404

    def test_head_health_is_200(self, server):
        req = Request(server + "/health", method="HEAD")
        with urlopen(req) as resp:
            assert resp.status == 200
            assert resp.read() == b""     # no body on HEAD


class TestHttpAuth:
    @pytest.fixture()
    def auth_server(self, store):
        httpd = make_server(host="127.0.0.1", port=0, store=store,
                            auth_token="sekrit")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        yield f"http://{host}:{port}"
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

    def test_non_ascii_auth_header_is_401_not_crash(self, auth_server):
        status, body = _req(auth_server, "GET", "/stats",
                            headers={"Authorization": "Bearer sécret"})
        assert status == 401              # was: thread crash, empty reply

    def test_correct_token_passes(self, auth_server):
        status, _ = _req(auth_server, "GET", "/stats",
                         headers={"Authorization": "Bearer sekrit"})
        assert status == 200


class TestCliValidation:
    """Drives the real Typer app; the store is built from --store/--collection
    exactly as in test_cli.py."""

    @pytest.fixture()
    def cli_store(self, tmp_path):
        s = MemoryStore(path=str(tmp_path / "chroma"), collection="cli_val")
        yield s, str(tmp_path / "chroma")
        s.client.close()

    def _run(self, store_path, args):
        runner = CliRunner()
        return runner.invoke(
            app, ["--store", store_path, "--collection", "cli_val"] + args)

    def test_link_rel_typo_clean_error(self, cli_store):
        store, path = cli_store
        a = store.remember("aaa")
        b = store.remember("bbb")
        res = self._run(path, ["link", a.id, b.id, "-r", "supercedes"])
        assert res.exit_code == 1
        assert "rel must be one of" in res.output
        assert "Traceback" not in res.output

    def test_link_self_clean_error(self, cli_store):
        store, path = cli_store
        a = store.remember("aaa")
        res = self._run(path, ["link", a.id, a.id])
        assert res.exit_code == 1
        assert "itself" in res.output
        assert "Traceback" not in res.output

    def test_link_dangling_dst_clean_error(self, cli_store):
        store, path = cli_store
        a = store.remember("aaa")
        res = self._run(path, ["link", a.id,
                               "00000000-0000-4000-8000-000000000000"])
        assert res.exit_code == 1
        assert "not found" in res.output
        assert "Traceback" not in res.output

    def test_recall_mode_typo_clean_error(self, cli_store):
        store, path = cli_store
        store.remember("something")
        res = self._run(path, ["recall", "x", "--mode", "hybird"])
        assert res.exit_code == 1
        assert "mode must be one of" in res.output
        assert "Traceback" not in res.output

    def test_remember_bad_on_conflict_clean_error(self, cli_store):
        _, path = cli_store
        res = self._run(path, ["remember", "hello world",
                               "--on-conflict", "bogus"])
        assert res.exit_code == 1
        assert "on_conflict must be one of" in res.output

    @pytest.mark.needs_model
    def test_remember_conflict_raise_is_clean_outcome(self, cli_store):
        store, path = cli_store
        store.remember("the sky is blue today", tags=["sky"])
        res = self._run(path, ["remember", "the sky is not blue today",
                               "-g", "sky", "--on-conflict", "raise"])
        assert res.exit_code == 1
        assert "Not stored" in res.output
        assert "Traceback" not in res.output

    def test_supersede_missing_id_clean_error(self, cli_store):
        store, path = cli_store
        a = store.remember("aaa")
        res = self._run(path, ["supersede", a.id,
                               "00000000-0000-4000-8000-000000000000"])
        assert res.exit_code == 1
        # positive assertion: the store's KeyError surfaced as a clean message
        # (CliRunner never shows tracebacks, so absence alone proves nothing)
        assert "not found" in res.output

    def test_list_since_epoch_accepted(self, cli_store):
        store, path = cli_store
        store.remember("recent memory")
        res = self._run(path, ["list", "--since", "1751443200",
                               "--format", "json"])
        assert res.exit_code == 0, res.output


class TestTagValidation:
    """Regression: tags are stored comma-joined, so ['a,b'] round-tripped
    as ['a', 'b'] — commas are now rejected at write time."""

    def test_remember_rejects_comma_tag(self, store: MemoryStore):
        with pytest.raises(ValueError, match="comma"):
            store.remember("tagged", tags=["a,b"])

    def test_edit_rejects_comma_tag(self, store: MemoryStore):
        m = store.remember("tagged ok", tags=["fine"])
        with pytest.raises(ValueError, match="comma"):
            store.edit(m.id, tags=["still,broken"])
        assert store.get(m.id).tags == ["fine"]

    def test_normal_tags_unaffected(self, store: MemoryStore):
        m = store.remember("tagged fine", tags=["a-b", "c_d", "e.f"])
        assert store.get(m.id).tags == ["a-b", "c_d", "e.f"]


class TestHttpPackCoercionAndFields:
    def test_recall_pack_body_coercion(self, server, store):
        store.remember("packable fact one")
        status, body = _req(server, "POST", "/recall_pack",
                            {"query": "packable", "token_budget": "500",
                             "max_items": None, "include_superseded": "false",
                             "mode": None})
        assert status == 200
        assert body["budget"] == 500

    def test_recall_pack_garbage_budget_is_400(self, server, store):
        store.remember("packable fact two")
        status, body = _req(server, "POST", "/recall_pack",
                            {"query": "x", "token_budget": "lots"})
        assert status == 400
        assert "token_budget" in body["error"]

    def test_mem_dict_includes_polarity_and_superseded_at(self, server, store):
        a = store.remember("polar fact", polarity=1)
        b = store.remember("newer polar fact")
        store.supersede(old_id=a.id, new_id=b.id)
        status, body = _req(server, "GET", f"/memories/{a.id}")
        assert status == 200
        assert body["polarity"] == 1
        assert body["superseded_by"] == b.id
        assert body["superseded_at"] is not None

    def test_self_link_is_400_not_404(self, server, store):
        a = store.remember("selfish")
        status, body = _req(server, "POST", "/links",
                            {"src_id": a.id, "dst_id": a.id})
        assert status == 400
        assert "itself" in body["error"]

    def test_self_supersede_is_400_not_404(self, server, store):
        a = store.remember("selfish two")
        status, body = _req(server, "POST", "/supersede",
                            {"old_id": a.id, "new_id": a.id})
        assert status == 400


class TestZeroMeansZero:
    """A numeric knob a caller supplies means what it says.

    These were emergent in Python (``for _ in range(depth)``, ``memories[:0]``)
    and therefore unasserted. Read as "unset", ``?limit=0`` would return the
    whole store, ``?depth=0`` would walk a hop and ``token_budget=0`` would pack
    a full context block. Pinning it keeps the contract from drifting.

    The zero worth defending is the computed one — ``limit = min(remaining,
    page)``, a depth budget walked down to nothing — where answering with
    everything is the worst available answer.
    """

    def test_list_recent_limit_zero_returns_nothing(self, store) -> None:
        for i in range(3):
            store.remember(text=f"zero limit subject {i}")
        assert store.list_recent(limit=0) == []
        assert len(store.list_recent(limit=2)) == 2

    def test_list_recent_rejects_a_negative_limit(self, store) -> None:
        store.remember(text="negative limit subject")
        with pytest.raises(ValueError, match="limit"):
            store.list_recent(limit=-1)

    def test_neighbors_depth_zero_reaches_nothing(self, store) -> None:
        a = store.remember(text="depth zero source")
        b = store.remember(text="depth zero target")
        store.link(a.id, b.id, "related")
        assert store.neighbors(a.id, depth=0) == []
        assert store.neighbors(a.id, depth=-1) == []
        assert len(store.neighbors(a.id, depth=1)) == 1

    def test_recall_pack_zero_budget_packs_nothing(self, store) -> None:
        store.remember(text="budget subject one")
        store.remember(text="budget subject two")
        packed = store.recall_pack("budget subject", token_budget=0)
        assert packed.items == []
        assert "budget subject" not in packed.text

    def test_auto_context_pack_zero_budget_packs_nothing(self, store) -> None:
        store.remember(text="auto budget subject")
        packed = store.auto_context_pack("auto budget subject", token_budget=0)
        assert packed.items == []

    def test_a_real_budget_still_packs(self, store) -> None:
        """The other half of the contract: a sane budget must still fill."""
        store.remember(text="packable subject with real content")
        assert store.recall_pack("packable subject", token_budget=800).items


class TestBlankTagRejected:
    """A tag of nothing but spaces is a write no reader can use: it renders as
    an empty cell in `houkai tags list` and cannot be typed back in to select
    anything. Only-whitespace is rejected; a tag that *contains* a space is
    ordinary and stays legal."""

    def test_remember_rejects_a_blank_tag(self, store) -> None:
        with pytest.raises(ValueError, match="empty"):
            store.remember(text="blank tag subject", tags=["   "])

    def test_rename_to_a_blank_tag_is_rejected(self, store) -> None:
        store.remember(text="rename blank subject", tags=["keepme"])
        with pytest.raises(ValueError, match="empty"):
            store.rename_tag("keepme", "  ")

    def test_merge_into_a_blank_tag_is_rejected(self, store) -> None:
        store.remember(text="merge blank subject", tags=["keepme"])
        with pytest.raises(ValueError, match="empty"):
            store.merge_tags(["keepme"], "\t")

    def test_a_tag_containing_a_space_is_still_fine(self, store) -> None:
        mem = store.remember(text="spacey tag subject", tags=["my tag"])
        assert store.get(mem.id).tags == ["my tag"]
        renamed = store.rename_tag("my tag", "your tag")
        assert renamed.changed == 1


# Blank text is refused by the write path.

@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_blank_text_is_rejected(store, text):
    with pytest.raises(ValueError, match="non-empty"):
        store.remember(text)
    with pytest.raises(ValueError):
        store.remember_many([text])
    assert store.count() == 0


@pytest.mark.parametrize("field", ["importance", "expires_at", "ttl_seconds", "valid_from",
                                   "valid_until"])
def test_nan_is_not_a_number_to_store(store, field):
    """It passes every range check, and JSON as Python reads it can carry it."""
    kept = store.remember("kept", importance=0.4)
    with pytest.raises(ValueError, match="number"):
        store.remember("refused", **{field: float("nan")})
    if field != "ttl_seconds":
        with pytest.raises(ValueError, match="number"):
            store.edit(kept.id, **{field: float("nan")})
    assert store.count() == 1 and store.get(kept.id).importance == 0.4
    assert store.edit(kept.id, importance=float("inf")).importance == 1.0
