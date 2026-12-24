"""Optional encryption at rest: the journal and exported archives."""

from __future__ import annotations

import gzip
import io
import json
import os
import time

import pytest
from typer.testing import CliRunner

from ai_houkai import crypto
from ai_houkai.cli import config as cli_config
from ai_houkai.cli.config import load_privacy
from ai_houkai.cli.main import app
from ai_houkai.crypto import (ARCHIVE_MAGIC, KEYCHECK, Cipher, EncryptionError,
                              EncryptionKeyError, generate_key, is_encrypted_archive,
                              open_store_cipher, read_key)
from ai_houkai.memory_system.journal import Journal, JournalEntry, rescope
from ai_houkai.memory_system.models import ReadOnlyError, ScopeError
from ai_houkai.testing import make_store

SECRET_TEXT = "ZEBRAQUARTZ lives behind the sealed door"
KEY = generate_key()


def make(tmp_path, key=KEY, **kwargs):
    return make_store(tmp_path / "db" / "chroma", encryption_key=key, **kwargs)


def journal_bytes(tmp_path) -> bytes:
    out = b""
    for path in sorted((tmp_path / "db").glob("journal*")):
        data = path.read_bytes()
        out += gzip.decompress(data) if path.suffix == ".gz" else data
    return out


def snapshot(folder):
    return sorted((str(p.relative_to(folder)), p.read_bytes())
                  for p in folder.rglob("*") if p.is_file() and "chroma" not in p.parts)


class TestCipher:
    def test_a_key_is_64_hex_characters_and_new_each_time(self):
        assert len(KEY) == 64 and int(KEY, 16) >= 0 and generate_key() != generate_key()

    @pytest.mark.parametrize("size", [0, 1, 1000, (1 << 20) - 1, 1 << 20, (1 << 20) + 1,
                                      (2 << 20) + 17])
    def test_a_file_comes_back_as_it_was(self, size):
        data = os.urandom(size)
        sealed, back = io.BytesIO(), io.BytesIO()
        Cipher(KEY).encrypt_file(io.BytesIO(data), sealed)
        assert sealed.getvalue().startswith(ARCHIVE_MAGIC)
        assert size < 64 or data[:64] not in sealed.getvalue()
        sealed.seek(0)
        Cipher(KEY).decrypt_file(sealed, back)
        assert back.getvalue() == data

    def test_another_key_opens_nothing(self):
        sealed, back = io.BytesIO(), io.BytesIO()
        Cipher(KEY).encrypt_file(io.BytesIO(b"x" * 5000), sealed)
        sealed.seek(0)
        with pytest.raises(EncryptionKeyError, match="does not open"):
            Cipher(generate_key()).decrypt_file(sealed, back)
        assert back.getvalue() == b""

    @pytest.mark.parametrize("damage", ["cut", "flip", "extra", "swap", "drop_last"])
    def test_a_damaged_file_is_refused(self, damage):
        sealed = io.BytesIO()
        Cipher(KEY).encrypt_file(io.BytesIO(os.urandom((2 << 20) + 5)), sealed)
        raw = bytearray(sealed.getvalue())
        piece = (1 << 20) + 16 + 4
        head = len(ARCHIVE_MAGIC) + 16 + 7
        if damage == "cut":
            raw = raw[:-10]
        elif damage == "flip":
            raw[head + piece + 100] ^= 1
        elif damage == "extra":
            raw += b"more"
        elif damage == "swap":
            raw[head:head + piece], raw[head + piece:head + 2 * piece] = \
                raw[head + piece:head + 2 * piece], raw[head:head + piece]
        else:
            raw = raw[:head + 2 * piece]
        with pytest.raises(EncryptionError):
            Cipher(KEY).decrypt_file(io.BytesIO(bytes(raw)), io.BytesIO())

    def test_not_an_archive(self):
        with pytest.raises(EncryptionError, match="not an encrypted"):
            Cipher(KEY).decrypt_file(io.BytesIO(b"plain text"), io.BytesIO())

    def test_a_passphrase_works_as_a_key(self):
        sealed, back = io.BytesIO(), io.BytesIO()
        Cipher("correct horse battery staple").encrypt_file(io.BytesIO(b"hello"), sealed)
        sealed.seek(0)
        Cipher("correct horse battery staple").decrypt_file(sealed, back)
        assert back.getvalue() == b"hello"
        sealed.seek(0)
        with pytest.raises(EncryptionKeyError):
            Cipher("correct horse battery stapler").decrypt_file(sealed, io.BytesIO())

    def test_an_empty_key_is_refused(self):
        for bad in ("", "   ", None, 7):
            with pytest.raises(EncryptionKeyError):
                Cipher(bad)

    def test_small_values_are_bound_to_what_they_belong_to(self):
        bound = Cipher(KEY).bind(b"salt")
        token = bound.seal(b"value", b"j7")
        assert bound.open(token, b"j7") == b"value"
        assert bound.open(token, b"j8") is None
        assert bound.open(token[:-4] + "AAAA", b"j7") is None
        assert bound.open("not base64 !!", b"j7") is None
        assert Cipher(generate_key()).bind(b"salt").open(token, b"j7") is None
        assert bound.seal(b"value", b"j7") != token, "a fresh nonce every time"

    def test_without_the_package_it_says_what_to_install(self, monkeypatch):
        monkeypatch.setattr(crypto, "AESGCM", None)
        with pytest.raises(EncryptionError, match=r"ai-houkai\[crypto\]"):
            Cipher(KEY)

    def test_where_the_key_is_read_from(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AI_HOUKAI_KEY", raising=False)
        monkeypatch.delenv("AI_HOUKAI_KEY_FILE", raising=False)
        assert read_key() is None
        file = tmp_path / "key"
        file.write_text(f"  {KEY}  \nsecond line\n")
        assert read_key(key_file=str(file)) == KEY
        monkeypatch.setenv("AI_HOUKAI_KEY_FILE", str(file))
        assert read_key() == KEY
        monkeypatch.setenv("AI_HOUKAI_KEY", "from the environment")
        assert read_key() == "from the environment"
        assert read_key("given") == "given"
        monkeypatch.delenv("AI_HOUKAI_KEY")
        monkeypatch.setenv("AI_HOUKAI_KEY_FILE", str(tmp_path / "missing"))
        with pytest.raises(EncryptionKeyError, match="cannot be read"):
            read_key()
        (tmp_path / "empty").write_text("\n")
        with pytest.raises(EncryptionKeyError, match="empty"):
            read_key(key_file=str(tmp_path / "empty"))


class TestJournal:
    def test_what_is_written_cannot_be_read_off_the_disk(self, tmp_path):
        s = make(tmp_path)
        mem = s.remember(SECRET_TEXT, tags=["sealedtag"])
        s.edit(mem.id, text=SECRET_TEXT + ", twice")
        raw = journal_bytes(tmp_path)
        assert b"ZEBRAQUARTZ" not in raw and b"sealedtag" not in raw and mem.id.encode() not in raw
        assert b'"enc":"' in raw and b'"op"' not in raw
        s.client.close()

    def test_and_reads_back_as_usual(self, tmp_path):
        s = make(tmp_path)
        mem = s.remember(SECRET_TEXT)
        s.edit(mem.id, text="changed")
        entries = list(s.journal.read())
        assert [e.op for e in entries] == ["remember", "edit"]
        assert entries[0].after["text"] == SECRET_TEXT and entries[0].seq == 1
        assert s.journal.verify().ok
        assert [e.op for e in s.history(mem.id)] == ["remember", "edit"]
        assert s.get_at(mem.id, entries[0].ts).text == SECRET_TEXT
        assert s.changes(0).changes[0].id == mem.id
        assert s.undo(entries[1]) and s.get(mem.id).text == SECRET_TEXT
        assert s.journal.tail(1)[0].op == "undo"
        s.client.close()

    def test_rotated_archives_stay_sealed_and_readable(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.journal._rotate()
        s.remember("after the rotation")
        assert b"ZEBRAQUARTZ" not in journal_bytes(tmp_path)
        assert len(list(s.journal.read(include_archives=True))) == 2
        assert s.journal.verify().ok
        s.client.close()

    def test_the_next_opening_needs_the_same_key(self, tmp_path):
        make(tmp_path).client.close()
        again = make(tmp_path)
        again.remember("still the right key")
        again.client.close()

    @pytest.mark.parametrize("wrong", [None, "another key entirely"])
    def test_a_wrong_or_missing_key_fails_clearly_and_writes_nothing(self, tmp_path, wrong):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.client.close()
        before = snapshot(tmp_path / "db")
        with pytest.raises(EncryptionKeyError) as raised:
            make(tmp_path, key=wrong)
        assert ("no key was given" if wrong is None else "does not match") in str(raised.value)
        assert snapshot(tmp_path / "db") == before

    def test_the_key_record_holds_no_key(self, tmp_path):
        make(tmp_path).client.close()
        record = (tmp_path / "db" / KEYCHECK).read_text()
        assert KEY not in record and json.loads(record)["cipher"] == "AES-256-GCM"

    def test_a_damaged_key_record_is_an_error_not_a_guess(self, tmp_path):
        make(tmp_path).client.close()
        (tmp_path / "db" / KEYCHECK).write_text('{"v": 1}')
        with pytest.raises(EncryptionError, match="not a usable key record"):
            make(tmp_path)

    def test_a_lost_key_record_is_not_replaced(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.client.close()
        (tmp_path / "db" / KEYCHECK).unlink()
        before = snapshot(tmp_path / "db")
        for key in (KEY, None):
            with pytest.raises(EncryptionError, match="key record.*is missing"):
                make(tmp_path, key=key)
        assert snapshot(tmp_path / "db") == before

    def test_a_read_only_opening_does_not_start_encrypting(self, tmp_path):
        make_store(tmp_path / "db" / "chroma").client.close()
        ro = make(tmp_path, read_only=True)
        assert not (tmp_path / "db" / KEYCHECK).exists()
        ro.client.close()

    def test_no_key_no_change(self, tmp_path):
        s = make_store(tmp_path / "db" / "chroma")
        s.remember(SECRET_TEXT)
        assert b"ZEBRAQUARTZ" in journal_bytes(tmp_path)
        assert not (tmp_path / "db" / KEYCHECK).exists() and s.journal.cipher is None
        s.client.close()

    def test_lines_written_before_the_key_stay_readable(self, tmp_path):
        plain = make_store(tmp_path / "db" / "chroma")
        plain.remember(SECRET_TEXT)
        plain.client.close()
        s = make(tmp_path)
        s.remember("written with the key")
        assert [e.after["text"] for e in s.journal.read()] == [SECRET_TEXT,
                                                               "written with the key"]
        assert s.journal.verify().ok and b"ZEBRAQUARTZ" in journal_bytes(tmp_path)
        s.client.close()

    def test_encrypt_journal_seals_the_older_lines(self, tmp_path):
        plain = make_store(tmp_path / "db" / "chroma")
        old = plain.remember(SECRET_TEXT)
        plain.journal._rotate()
        plain.remember(SECRET_TEXT + " again")
        plain.client.close()
        s = make(tmp_path)
        assert s.encrypt_journal() == 2
        assert b"ZEBRAQUARTZ" not in journal_bytes(tmp_path)
        assert s.journal.verify().ok and s.encrypt_journal() == 0
        assert s.get_at(old.id, time.time()).text == SECRET_TEXT
        s.client.close()

    def test_decrypting_turns_it_off(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        assert s.encrypt_journal(decrypt=True) == 1
        s.remember("plain again")
        assert b"ZEBRAQUARTZ" in journal_bytes(tmp_path) and b'"enc"' not in journal_bytes(tmp_path)
        assert not (tmp_path / "db" / KEYCHECK).exists() and s.journal.verify().ok
        s.client.close()
        reopened = make_store(tmp_path / "db" / "chroma")
        assert len(list(reopened.journal.read())) == 2
        reopened.client.close()

    def test_encrypt_journal_needs_a_key_and_the_whole_store(self, tmp_path):
        s = make_store(tmp_path / "plain" / "chroma")
        with pytest.raises(EncryptionKeyError, match="without an encryption key"):
            s.encrypt_journal()
        s.client.close()
        keyed = make(tmp_path)
        with keyed.scoped(owner_id="alice"):
            with pytest.raises(ScopeError):
                keyed.encrypt_journal()
        keyed.client.close()
        ro = make(tmp_path, read_only=True)
        with pytest.raises(ReadOnlyError):
            ro.encrypt_journal()
        ro.client.close()

    def test_a_journal_read_without_its_key_says_so(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.client.close()
        bare = Journal(tmp_path / "db" / "journal.log")
        with pytest.raises(EncryptionKeyError, match="without its key"):
            list(bare.read())
        assert bare.head() == 1, "numbers are not sealed"

    def test_a_line_moved_to_another_number_does_not_open(self, tmp_path):
        opened = open_store_cipher(tmp_path, KEY)
        journal = Journal(tmp_path / "journal.log", cipher=opened[1])
        journal.append(JournalEntry(ts=1.0, op="remember", actor="t", id="a", before=None,
                                    after={"text": "one"}, meta={}))
        line = journal.path.read_bytes()
        journal.path.write_bytes(line.replace(b'{"seq":1,', b'{"seq":2,'))
        report = journal.verify()
        assert list(journal.read()) == [] and not report.ok

    def test_a_sealed_line_survives_a_move_of_the_store(self, tmp_path):
        opened = open_store_cipher(tmp_path, KEY)
        journal = Journal(tmp_path / "journal.log", cipher=opened[1], scope="a" * 64)
        journal.append(JournalEntry(ts=1.0, op="remember", actor="t", id="a", before=None,
                                    after={"text": "one"}, meta={}))
        moved = rescope(journal.path.read_bytes().strip(), {"a" * 64: "b" * 64})
        journal.path.write_bytes(moved + b"\n")
        there = Journal(journal.path, cipher=opened[1], scope="b" * 64)
        assert [e.after for e in there.read()] == [{"text": "one"}] and there.verify().ok

    def test_two_collections_share_the_key(self, tmp_path):
        a = make(tmp_path)
        b = make_store(tmp_path / "db" / "chroma", collection="other", encryption_key=KEY)
        a.remember("in the first")
        b.remember("in the second")
        assert [e.after["text"] for e in b.journal.read()] == ["in the second"]
        assert a.journal.verify().ok
        a.client.close()
        b.client.close()

    def test_the_key_record_goes_into_a_backup(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.backup(tmp_path / "backup")
        names = {p.name for p in (tmp_path / "backup").rglob("*")}
        assert KEYCHECK in names
        s.client.close()


class TestArchives:
    def test_an_export_from_a_keyed_store_is_sealed(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        summary = s.export(tmp_path / "out.ahkai")
        raw = (tmp_path / "out.ahkai").read_bytes()
        assert summary.encrypted and raw.startswith(ARCHIVE_MAGIC)
        assert is_encrypted_archive(tmp_path / "out.ahkai") and b"ZEBRAQUARTZ" not in raw
        with pytest.raises(OSError):
            gzip.decompress(raw)
        assert s.journal.tail(1)[0].meta["encrypted"] is True
        s.client.close()

    def test_it_imports_into_a_store_with_the_key(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT, tags=["t"])
        s.remember("a second memory")
        s.export(tmp_path / "out.ahkai")
        s.client.close()
        other = make_store(tmp_path / "other" / "chroma", encryption_key=KEY)
        summary = other.import_(tmp_path / "out.ahkai")
        assert summary.imported == 2 and not summary.errors
        assert {m.text for m in other.list_recent()} == {SECRET_TEXT, "a second memory"}
        other.client.close()

    @pytest.mark.parametrize("opened_with", [None, "another key"])
    def test_a_wrong_key_fails_clearly_and_writes_nothing(self, tmp_path, opened_with):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.export(tmp_path / "out.ahkai")
        s.client.close()
        other = make_store(tmp_path / "other" / "chroma", encryption_key=opened_with)
        other.remember("what was here before")
        before = snapshot(tmp_path / "other")
        with pytest.raises(ImportError) as raised:
            other.import_(tmp_path / "out.ahkai")
        message = str(raised.value)
        assert ("this archive is encrypted" if opened_with is None
                else "does not open this archive") in message
        assert other.count() == 1 and snapshot(tmp_path / "other") == before
        other.client.close()

    def test_a_key_can_be_given_for_one_import(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.export(tmp_path / "out.ahkai")
        s.client.close()
        plain = make_store(tmp_path / "other" / "chroma")
        assert plain.import_(tmp_path / "out.ahkai", key=KEY).imported == 1
        with pytest.raises(ImportError):
            plain.import_(tmp_path / "out.ahkai", key=generate_key(), on_conflict="overwrite")
        plain.client.close()

    def test_a_cut_archive_imports_nothing(self, tmp_path):
        s = make(tmp_path)
        s.remember_many([{"text": f"{SECRET_TEXT} {i}"} for i in range(20)])
        s.export(tmp_path / "out.ahkai")
        raw = (tmp_path / "out.ahkai").read_bytes()
        (tmp_path / "cut.ahkai").write_bytes(raw[:-20])
        s.nuke()
        with pytest.raises(ImportError, match="cut short|damaged"):
            s.import_(tmp_path / "cut.ahkai")
        assert s.count() == 0
        s.client.close()

    def test_plain_on_request(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        summary = s.export(tmp_path / "plain.ahkai", encrypt=False)
        assert not summary.encrypted
        assert b"ZEBRAQUARTZ" in gzip.decompress((tmp_path / "plain.ahkai").read_bytes())
        assert "encrypted" not in s.journal.tail(1)[0].meta
        s.nuke()
        assert s.import_(tmp_path / "plain.ahkai").imported == 1
        s.client.close()

    def test_sealing_needs_a_key(self, tmp_path):
        s = make_store(tmp_path / "db" / "chroma")
        s.remember(SECRET_TEXT)
        with pytest.raises(EncryptionKeyError, match="needs a store opened with"):
            s.export(tmp_path / "out.ahkai", encrypt=True)
        assert not (tmp_path / "out.ahkai").exists()
        assert not s.export(tmp_path / "out.ahkai").encrypted
        s.client.close()

    def test_a_dry_run_reads_a_sealed_archive(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        s.export(tmp_path / "out.ahkai")
        s.nuke()
        assert s.import_(tmp_path / "out.ahkai", dry_run=True).imported == 1
        assert s.count() == 0
        s.client.close()

    def test_a_rebuild_works_with_a_key(self, tmp_path):
        s = make(tmp_path)
        s.remember(SECRET_TEXT)
        assert s.rebuild_vectors().count == 1 and s.count() == 1
        s.client.close()


class TestConfigAndCli:
    @pytest.fixture(autouse=True)
    def _no_env(self, monkeypatch, tmp_path):
        for name in ("AI_HOUKAI_PRIVACY", "AI_HOUKAI_PII_KINDS", "AI_HOUKAI_KEY",
                     "AI_HOUKAI_KEY_FILE"):
            monkeypatch.delenv(name, raising=False)
        self.file = tmp_path / "config.toml"
        monkeypatch.setattr(cli_config, "_CONFIG_FILE", self.file)

    def run(self, tmp_path, *args, key=KEY):
        env = {"AI_HOUKAI_KEY": key} if key else {}
        return CliRunner().invoke(app, ["--store", str(tmp_path / "db" / "chroma"), *args],
                                  env=env)

    def test_the_key_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("AI_HOUKAI_KEY", KEY)
        assert load_privacy()["encryption_key"] == KEY

    def test_the_key_from_a_file_named_in_the_config(self, tmp_path):
        (tmp_path / "key").write_text(KEY + "\n")
        self.file.write_text(f'key_file = "{tmp_path / "key"}"\n')
        assert load_privacy()["encryption_key"] == KEY

    def test_cli_writes_a_sealed_journal(self, tmp_path):
        assert self.run(tmp_path, "remember", SECRET_TEXT).exit_code == 0
        assert b"ZEBRAQUARTZ" not in journal_bytes(tmp_path)
        assert "remember" in self.run(tmp_path, "journal", "tail").stdout

    def test_cli_without_the_key_says_why(self, tmp_path):
        self.run(tmp_path, "remember", SECRET_TEXT)
        result = self.run(tmp_path, "list", key=None)
        # The entry point prints an expected error as one line; see cli.main._main.
        assert result.exit_code != 0 and isinstance(result.exception, EncryptionKeyError)
        assert isinstance(result.exception, RuntimeError)
        assert "encrypted and no key was given" in str(result.exception)

    def test_cli_encrypt_and_decrypt(self, tmp_path):
        self.run(tmp_path, "remember", SECRET_TEXT, key=None)
        assert "Sealed 1 line" in self.run(tmp_path, "journal", "encrypt").stdout
        assert b"ZEBRAQUARTZ" not in journal_bytes(tmp_path)
        assert "Opened" in self.run(tmp_path, "journal", "decrypt").stdout
        assert self.run(tmp_path, "journal", "verify", key=None).exit_code == 0

    def test_cli_export_info_import(self, tmp_path):
        self.run(tmp_path, "remember", SECRET_TEXT)
        out = tmp_path / "out.ahkai"
        assert "encrypted" in self.run(tmp_path, "export", str(out)).stdout
        info = self.run(tmp_path, "info", str(out), key=None)
        assert info.exit_code == 0 and "encrypted ai-houkai archive" in info.stdout
        plain = tmp_path / "plain.ahkai"
        assert "encrypted" not in self.run(tmp_path, "export", str(plain), "--plain").stdout
        assert "1" in self.run(tmp_path, "info", str(plain)).stdout

        other = ["--store", str(tmp_path / "other" / "chroma")]
        refused = CliRunner().invoke(app, [*other, "import", str(out), "--yes"])
        assert refused.exit_code != 0 and "this archive is encrypted" in refused.output
        (tmp_path / "key").write_text(KEY)
        done = CliRunner().invoke(app, [*other, "import", str(out), "--yes", "--key-file",
                                        str(tmp_path / "key")])
        assert done.exit_code == 0, done.output
        assert SECRET_TEXT in CliRunner().invoke(app, [*other, "list"]).stdout
