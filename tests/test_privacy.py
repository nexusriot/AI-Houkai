"""The privacy tier: finding personal data, tagging it, and keeping it off disk."""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
import threading
from pathlib import Path
from urllib.request import urlopen

import pytest
from typer.testing import CliRunner

import ai_houkai.mcp_server.server as mcp_mod
import ai_houkai.privacy as pii_mod
from ai_houkai import spool
from ai_houkai.cli import config as cli_config
from ai_houkai.cli.config import load_privacy
from ai_houkai.cli.main import app
from ai_houkai.hooks import runner
from ai_houkai.hooks.config import load_privacy_mode
from ai_houkai.http_server import make_server
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.entities import auto_entities
from ai_houkai.memory_system.erasure import find_residue
from ai_houkai.privacy import (all_kinds, check_kinds, check_mode, default_kinds, find_pii,
                               pii_kinds, redact_pii)
from ai_houkai.testing import make_store

EMAIL = "zq.canary+77@example.org"
CARD = "4111 1111 1111 1111"
PHONE = "+44 20 7946 0958"
IBAN = "GB82 WEST 1234 5698 7654 32"
SSN = "219-09-9999"
SECRET = "sk-zqcanary0123456789abcdef"
CANARIES = (EMAIL, CARD, PHONE, IBAN, SSN, SECRET)


class TestScanner:
    @pytest.mark.parametrize("text, kind", [
        (f"write to {EMAIL} today", "email"),
        ("a.b@c.io.", "email"),
        (f"card {CARD}", "card"),
        ("card 4111-1111-1111-1111", "card"),
        ("card 4111111111111111", "card"),
        ("amex 378282246310005", "card"),
        (f"IBAN {IBAN}", "iban"),
        ("DE89370400440532013000", "iban"),
        (f"call {PHONE}", "phone"),
        ("call +1 (555) 123-4567 now", "phone"),
        ("call (555) 123-4567", "phone"),
        ("call 555-123-4567", "phone"),
        (f"ssn {SSN}", "ssn"),
        (f"token {SECRET}", "secret"),
    ])
    def test_found(self, text, kind):
        redacted, kinds = redact_pii(text)
        assert kinds == [kind]
        assert "[REDACTED:" in redacted
        assert pii_kinds(text) == [kind]

    @pytest.mark.parametrize("text", [
        "card 4111 1111 1111 1112",              # fails the Luhn check
        "GB82 WEST 1234 5698 7654 33",           # fails mod 97
        "order 12345678901234567890",            # too long for a card
        "0000 0000 0000 0000",                   # one digit repeated
        "pi is 3.14159265358979",
        "at 1798107292.4675386 seconds",
        "id 595c5dba-3927-41aa-a4c8-d40fd9e9fbe0",
        "on 2026-12-24 at 10:30",
        "version 1.2.3.4 of host 10.0.0.5",      # an address is not looked for by default
        "ssn 000-12-3456", "ssn 666-12-3456", "ssn 123-00-4567",
        "the ratio a@b",                         # no domain
        "+1 23",                                 # too short for a phone number
        "nothing personal here at all",
    ])
    def test_left_alone(self, text):
        assert redact_pii(text) == (text, [])

    def test_everything_in_one_text(self):
        text = " | ".join(CANARIES)
        redacted, kinds = redact_pii(text)
        assert set(kinds) == {"email", "card", "phone", "iban", "ssn", "secret"}
        assert not any(c in redacted for c in CANARIES)

    def test_redacting_twice_changes_nothing(self):
        once, _ = redact_pii(" | ".join(CANARIES))
        assert redact_pii(once) == (once, [])

    def test_what_surrounds_a_value_stays(self):
        assert redact_pii(f"Dear Sam, ({EMAIL}), thanks.")[0] == \
            "Dear Sam, ([REDACTED:email]), thanks."

    @pytest.mark.parametrize("text, redacted, kind", [
        ("\uff2a\uff2f\uff28\uff2e\uff20example.com", "[REDACTED:email]", "email"),
        ("j\u200bohn@example.com", "[REDACTED:email]", "email"),
        ("to jo\u00adhn@exam\u200dple.com, ok", "to [REDACTED:email], ok", "email"),
        ("card \uff14\uff11\uff11\uff11 1111 1111 1111 end", "card [REDACTED:card] end", "card"),
        ("ssn 078\u200b-05-1120", "ssn [REDACTED:ssn]", "ssn"),
        ("\u200bjohn@example.com\u200b", "\u200b[REDACTED:email]\u200b", "email"),
        ("Zo\u00eb, \u00bd done: zoe@example.com", "Zo\u00eb, \u00bd done: [REDACTED:email]", "email"),
    ])
    def test_found_however_it_is_written(self, text, redacted, kind):
        """Full-width letters and characters that take no room read the same
        to a person; they used to pass, or leave a part of the value behind."""
        assert redact_pii(text) == (redacted, [kind])
        assert redact_pii(redacted) == (redacted, [])

    def test_findings_in_such_a_text_say_where_in_it(self):
        text = "\u00e9 j\u200bohn@example.com \ufb01n"
        (found,) = find_pii(text)
        assert text[found.start:found.end] == "j\u200bohn@example.com"

    @pytest.mark.parametrize("text", ["h\u00e9llo w\u00f6rld \ufb01ne", "\u30e6\u30fc\u30b6\u30fc",
                                      "a\u200db", "\u200b", "\u00bd of \u2460"])
    def test_other_scripts_are_left_alone(self, text):
        assert redact_pii(text) == (text, [])

    def test_findings_say_where(self):
        text = f"a {EMAIL} b {CARD} c"
        found = find_pii(text)
        assert [(f.kind, text[f.start:f.end]) for f in found] == [("email", EMAIL),
                                                                  ("card", CARD)]

    def test_findings_never_overlap(self):
        text = f"{CARD} {IBAN} {PHONE} {SSN} {EMAIL} 555-123-4567"
        found = find_pii(text, all_kinds())
        assert all(a.end <= b.start for a, b in zip(found, found[1:]))

    def test_only_the_kinds_asked_for(self):
        text = f"{EMAIL} and {CARD}"
        assert redact_pii(text, ["card"]) == (f"{EMAIL} and [REDACTED:card]", ["card"])
        assert redact_pii(f"key {SECRET}", ["email"]) == (f"key {SECRET}", [])

    def test_an_address_when_asked(self):
        assert redact_pii("host 10.0.0.5 up", ["ip"]) == ("host [REDACTED:ip] up", ["ip"])
        assert redact_pii("host 999.0.0.5 up", ["ip"])[1] == []
        assert "ip" in all_kinds() and "ip" not in default_kinds()

    def test_kinds_are_checked(self):
        assert check_kinds(None) == default_kinds()
        assert check_kinds(["email", "email", "ip"]) == ("email", "ip")
        with pytest.raises(ValueError, match="unknown PII kind"):
            check_kinds(["emial"])
        with pytest.raises(ValueError, match="not one string"):
            check_kinds("email")
        with pytest.raises(ValueError, match="off, tag, redact"):
            check_mode("on")

    def test_a_timestamp_is_not_a_card(self):
        stamps = [str(n) for n in range(1_766_500_000_000, 1_766_500_000_400)]
        assert any(pii_mod._luhn(s) for s in stamps), "some pass the check digit"
        assert [s for s in stamps if find_pii(s)] == []

    def test_a_placeholder_is_not_taken_for_a_name(self):
        names = auto_entities(True)("Write to [REDACTED:email] about Packeta")
        assert names == ["Packeta"]

    def test_long_input_is_quick(self):
        redact_pii(("1234 " * 20000) + ("a@" * 5000) + ("+1 " * 5000))


@pytest.fixture()
def redacting(tmp_path):
    s = make_store(tmp_path / "db" / "chroma", privacy="redact", feedback_log_queries=True)
    yield s
    s.client.close()


class TestTier:
    def test_off_by_default(self, tmp_path):
        s = make_store(tmp_path / "chroma")
        mem = s.remember(f"write to {EMAIL}")
        assert s.privacy == "off" and mem.text == f"write to {EMAIL}" and mem.tags == []
        s.client.close()

    def test_tag_marks_and_keeps_the_text(self, tmp_path):
        s = make_store(tmp_path / "chroma", privacy="tag")
        mem = s.remember(f"write to {EMAIL} or {PHONE}", tags=["contact"])
        assert mem.text == f"write to {EMAIL} or {PHONE}"
        assert mem.tags == ["contact", "pii:email", "pii:phone"]
        assert s.get(mem.id).tags == mem.tags
        assert s.remember("nothing personal").tags == []
        edited = s.edit(mem.id, text=f"card {CARD}")
        assert "pii:card" in edited.tags and CARD in edited.text
        s.client.close()

    def test_redact_stores_a_placeholder(self, redacting):
        mem = redacting.remember(f"write to {EMAIL} about card {CARD}", tags=["x"])
        assert mem.text == "write to [REDACTED:email] about card [REDACTED:card]"
        assert mem.tags == ["x", "pii:email", "pii:card"]
        assert redacting.get(mem.id).text == mem.text

    def test_a_tag_is_not_added_twice(self, redacting):
        mem = redacting.remember(f"{EMAIL}", tags=["pii:email"])
        assert mem.tags == ["pii:email"]
        assert redacting.edit(mem.id, text=f"again {EMAIL}").tags == ["pii:email"]

    def test_saying_it_again_is_still_recognised(self, redacting):
        first = redacting.remember(f"write to {EMAIL}", idempotent=True)
        again = redacting.remember(f"write to {EMAIL}", idempotent=True)
        assert again.id == first.id and redacting.count() == 1
        assert redacting.find_by_content_hash(f"write to {EMAIL}").id == first.id
        many = redacting.remember_many([{"text": f"write to {EMAIL}"}], idempotent=True)
        assert many[0].id == first.id

    def test_a_fact_said_again_is_unchanged(self, redacting):
        assert redacting.fact_assert("Jane", "email", EMAIL).action == "created"
        again = redacting.fact_assert("Jane", "email", EMAIL)
        assert again.action == "unchanged"
        assert again.memory.fact_object == "[REDACTED:email]"

    def test_only_the_chosen_kinds(self, tmp_path):
        s = make_store(tmp_path / "chroma", privacy="redact", pii_kinds=["card"])
        assert s.remember(f"{EMAIL} {CARD}").text == f"{EMAIL} [REDACTED:card]"
        s.client.close()

    def test_bad_settings_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="privacy must be one of"):
            make_store(tmp_path / "a", privacy="strict")
        with pytest.raises(ValueError, match="unknown PII kind"):
            make_store(tmp_path / "b", privacy="redact", pii_kinds=["name"])

    def test_an_imported_row_is_redacted_and_embedded_again(self, tmp_path, redacting):
        plain = make_store(tmp_path / "src" / "chroma")
        plain.remember(f"write to {EMAIL}", tags=["a"])
        plain.remember("nothing personal")
        plain.export(tmp_path / "out.ahkai")
        plain.client.close()
        summary = redacting.import_(tmp_path / "out.ahkai")
        assert summary.imported == 2
        texts = {m.text: m for m in redacting.list_recent(limit=10)}
        assert set(texts) == {"write to [REDACTED:email]", "nothing personal"}
        assert texts["write to [REDACTED:email]"].tags == ["a", "pii:email"]
        assert redacting.find_by_content_hash(f"write to {EMAIL}") is not None
        assert redacting.recall("write to", k=2, mode="semantic")

    def test_scan_reports_kinds_and_no_values(self, tmp_path):
        s = make_store(tmp_path / "chroma")
        a = s.remember(f"write to {EMAIL} or {PHONE}")
        s.remember("nothing personal")
        b = s.remember(f"card {CARD}")
        report = s.pii_scan()
        assert report["scanned"] == 3 and report["with_pii"] == 2
        assert report["by_kind"] == {"card": 1, "email": 1, "phone": 1}
        assert {r["id"]: r["kinds"] for r in report["memories"]} == {
            a.id: ["email", "phone"], b.id: ["card"]}
        assert not any(c in json.dumps(report) for c in CANARIES)
        short = s.pii_scan(limit=1)
        assert len(short["memories"]) == 1 and short["truncated"]
        assert s.pii_scan(kinds=["card"])["with_pii"] == 1
        with pytest.raises(ValueError):
            s.pii_scan(limit=-1)
        with s.scoped(owner_id="nobody"):
            assert s.pii_scan()["scanned"] == 0
        s.client.close()

    def test_a_redacting_store_finds_nothing_left(self, redacting):
        redacting.remember(" | ".join(CANARIES))
        assert redacting.pii_scan()["with_pii"] == 0


def everything_under(root: Path) -> bytes:
    """Every byte below *root*, with gzip and tar files unpacked as well."""
    parts = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        data = path.read_bytes()
        parts.append(data)
        if path.suffix == ".gz" or path.suffix == ".ahkai":
            try:
                parts.append(gzip.decompress(data))
            except (OSError, EOFError):
                pass
        if tarfile.is_tarfile(path):
            with tarfile.open(path) as tar:
                for member in tar.getmembers():
                    if member.isfile():
                        inner = tar.extractfile(member).read()
                        parts.append(inner)
                        if member.name.endswith((".gz", ".ahkai")):
                            parts.append(gzip.decompress(inner))
    return b"\0".join(parts)


class TestCanary:
    """The tier's gate: with privacy = "redact", a value planted through every
    way in is nowhere under the store directory afterwards."""

    def test_no_canary_reaches_the_disk(self, tmp_path, redacting, monkeypatch):
        root = tmp_path / "db"
        s = redacting
        line = " | ".join(CANARIES)
        first = s.remember(f"remembered {line}", tags=["t"], source="note")
        s.remember_many([{"text": f"batched {line}"}, {"text": f"second {EMAIL}"}])
        s.edit(first.id, text=f"edited {line}")
        s.supersede(first.id, s.remember(f"superseding {line}").id)
        s.ingest(f"# Notes\n\nFirst paragraph with {line}.\n\nAnother with {EMAIL}.\n",
                 source="text:notes")
        s.fact_assert("Jane", "email", EMAIL)
        s.fact_assert("Jane", "phone", PHONE)
        s.diary_write("agent", f"spoke to {line}")
        s.checkpoint([{"text": f"checkpointed {line}"}], diary={"agent": "a",
                                                                "entry": f"entry {EMAIL}"})
        kept = s.remember(f"to be asked about {line}")
        s.feedback([kept.id], "helpful", query=f"who is {line}")
        s.recall(f"who is {EMAIL}")
        merged = s.remember(f"merge me {CARD}")
        s.merge(kept.id, merged.id)
        gone = s.remember(f"trashed {line}")
        s.trash(gone.id)
        s.forget(s.remember(f"forgotten {line}").id)
        s.undo(s.journal.tail(1)[0])
        s.export(root / "export.ahkai")
        s.backup(root / "backup")
        s.backup(root / "packed", tar=True)
        s.wakeup_pack()
        s.journal._rotate()
        s.compact_journal(keep_days=0)
        s.flush_touches()
        s.client.close()

        found = everything_under(root)
        assert b"REDACTED:email" in found, "the search does reach the stored text"
        for canary in CANARIES:
            for form in (canary, json.dumps(canary)[1:-1]):
                assert form.encode() not in found, canary
        assert find_residue(root, [c.encode() for c in CANARIES]) == []

    def test_the_same_writes_do_reach_the_disk_without_it(self, tmp_path):
        """Otherwise the test above proves nothing."""
        s = make_store(tmp_path / "db" / "chroma")
        s.remember(f"remembered {EMAIL}")
        s.client.close()
        assert EMAIL.encode() in everything_under(tmp_path / "db")


class TestHooks:
    @pytest.fixture()
    def hook(self, tmp_path, monkeypatch, capsys):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "db" / "chroma"))
        monkeypatch.setenv("AI_HOUKAI_COLLECTION", "docs")
        monkeypatch.setattr(runner, "spawn_drain", lambda *a, **k: None)
        transcript = tmp_path / "session.jsonl"

        def say(n, text):
            with open(transcript, "a") as f:
                for i in range(n):
                    f.write(json.dumps({"type": "user", "sessionId": "s1",
                                        "message": {"content": f"{text} {i}"}}) + "\n")

        def fire(event):
            payload = {"session_id": "s1", "transcript_path": str(transcript), "cwd": "/w"}
            monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(
                json.dumps(payload).encode())))
            assert runner.main(["--event", event]) == 0
            capsys.readouterr()
        return say, fire, home, tmp_path / "db" / "chroma"

    def test_a_queued_checkpoint_carries_placeholders(self, hook, monkeypatch):
        say, fire, home, db = hook
        monkeypatch.setenv("AI_HOUKAI_PRIVACY", "redact")
        say(15, f"mail {EMAIL} and charge {CARD} step")
        fire("stop")
        jobs = spool.pending(db, "docs")
        assert jobs and "[REDACTED:email]" in jobs[0].payload["entry"]
        kept = everything_under(spool.spool_root()) + everything_under(home)
        assert EMAIL.encode() not in kept and CARD.encode() not in kept

    def test_without_the_tier_the_prompt_is_kept_as_said(self, hook):
        say, fire, _, db = hook
        say(15, f"mail {EMAIL} step")
        fire("stop")
        assert EMAIL in spool.pending(db, "docs")[0].payload["entry"]

    def test_the_mode_a_hook_reads(self, monkeypatch):
        assert load_privacy_mode({}) == "off"
        assert load_privacy_mode({"privacy": "redact"}) == "redact"
        assert load_privacy_mode({"privacy": "nonsense"}) == "redact", "when unsure, redact"
        monkeypatch.setenv("AI_HOUKAI_PRIVACY", "tag")
        assert load_privacy_mode({"privacy": "redact"}) == "tag"


class TestConfig:
    @pytest.fixture(autouse=True)
    def _no_env(self, monkeypatch, tmp_path):
        for name in ("AI_HOUKAI_PRIVACY", "AI_HOUKAI_PII_KINDS", "AI_HOUKAI_KEY",
                     "AI_HOUKAI_KEY_FILE"):
            monkeypatch.delenv(name, raising=False)
        self.file = tmp_path / "config.toml"
        monkeypatch.setattr(cli_config, "_CONFIG_FILE", self.file)

    def test_defaults(self):
        assert load_privacy() == {"privacy": "off", "pii_kinds": None, "encryption_key": None}

    def test_from_the_file(self):
        self.file.write_text('privacy = "redact"\npii_kinds = ["email", "ip"]\n')
        assert load_privacy() == {"privacy": "redact", "pii_kinds": ["email", "ip"],
                                  "encryption_key": None}

    def test_the_environment_wins(self, monkeypatch):
        self.file.write_text('privacy = "redact"\n')
        monkeypatch.setenv("AI_HOUKAI_PRIVACY", "TAG")
        monkeypatch.setenv("AI_HOUKAI_PII_KINDS", "card, iban")
        loaded = load_privacy()
        assert loaded["privacy"] == "tag" and loaded["pii_kinds"] == ["card", "iban"]

    @pytest.mark.parametrize("body", ['privacy = "strict"', "privacy = true",
                                      'pii_kinds = "email"', 'pii_kinds = ["name"]',
                                      "key_file = 3"])
    def test_a_bad_value_is_refused(self, body):
        self.file.write_text(body + "\n")
        with pytest.raises(ValueError):
            load_privacy()


class TestSurfaces:
    def run(self, tmp_path, *args, env=None):
        return CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"), *args], env=env)

    def test_cli_check_touches_no_store(self, tmp_path):
        result = self.run(tmp_path, "privacy", "check", f"mail {EMAIL}", "--format", "json")
        assert json.loads(result.stdout) == {"text": "mail [REDACTED:email]",
                                             "kinds": ["email"]}
        assert not (tmp_path / "chroma").exists()
        assert self.run(tmp_path, "privacy", "check", "x", "--kind", "nope").exit_code != 0

    def test_cli_scan(self, tmp_path):
        self.run(tmp_path, "remember", f"mail {EMAIL}")
        report = json.loads(self.run(tmp_path, "privacy", "scan", "--format", "json").stdout)
        assert report["with_pii"] == 1 and report["by_kind"] == {"email": 1}
        text = self.run(tmp_path, "privacy", "scan").stdout
        assert "1 of 1 memories" in text and EMAIL not in text

    def test_cli_stores_redacted_when_configured(self, tmp_path):
        env = {"AI_HOUKAI_PRIVACY": "redact"}
        self.run(tmp_path, "remember", f"mail {EMAIL}", env=env)
        listed = self.run(tmp_path, "list", "--format", "json", env=env).stdout
        assert "[REDACTED:email]" in listed and EMAIL not in listed

    def test_cli_keygen(self, tmp_path):
        a = self.run(tmp_path, "privacy", "keygen").stdout.strip()
        b = self.run(tmp_path, "privacy", "keygen").stdout.strip()
        assert len(a) == 64 and a != b and int(a, 16) >= 0
        assert not (tmp_path / "chroma").exists()

    def test_mcp(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_PATH", str(tmp_path / "chroma"))
        monkeypatch.setenv("AI_HOUKAI_COLLECTION", "privacy")
        monkeypatch.setenv("AI_HOUKAI_PRIVACY", "redact")
        monkeypatch.setattr(mcp_mod, "_store", None)
        try:
            stored = mcp_mod.remember(f"mail {EMAIL}")
            assert EMAIL not in json.dumps(stored)
            assert mcp_mod.pii_scan()["with_pii"] == 0
        finally:
            if mcp_mod._store is not None:
                mcp_mod._store.client.close()
                mcp_mod._store = None

    def test_http(self, tmp_path):
        store = MemoryStore(path=str(tmp_path / "chroma"), collection="privacy_http")
        store.remember(f"mail {EMAIL}")
        from_route = _get(store, "/privacy/scan?limit=5")
        assert from_route["with_pii"] == 1 and EMAIL not in json.dumps(from_route)
        store.client.close()


def _get(store, path):
    server = make_server(port=0, store=store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}") as resp:
            return json.loads(resp.read())
    finally:
        server.shutdown()
        server.server_close()
