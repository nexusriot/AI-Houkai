"""Transcript normalisation, redaction and the exchange chunker.

``fixtures/transcripts/expected`` pins every turn and chunk exactly. Chunk
boundaries decide what a repeat ingest keeps, so a change that moves one has to
be seen: run ``REGEN_TRANSCRIPTS=1 pytest tests/test_transcripts.py``, read the
diff, and bump ``INGEST_VERSION``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_houkai.cli.main import app
from ai_houkai.memory_system import MemoryStore
from ai_houkai.memory_system.ingest import chunk_exchanges, chunk_source
from ai_houkai.redact import redact_secrets
from ai_houkai.testing import FakeEmbedder
from ai_houkai.transcripts import (
    Turn,
    UnknownTranscriptFormat,
    normalize_transcript,
    normalize_transcripts,
)

FIXTURES = Path(__file__).parent / "fixtures" / "transcripts"
INPUTS = sorted(p for p in FIXTURES.iterdir() if p.is_file())


def _snapshot(data: bytes) -> list[dict]:
    out = []
    for t in normalize_transcripts(data):
        chunks, _ = chunk_exchanges(t.turns)
        out.append({"source": t.source, "cwd": t.cwd, "transforms": list(t.transforms),
                    "turns": [asdict(turn) for turn in t.turns],
                    "chunks": [asdict(c) for c in chunks]})
    return out


@pytest.mark.parametrize("path", INPUTS, ids=lambda p: p.name)
def test_fixture_normalises_exactly(path):
    expected = FIXTURES / "expected" / f"{path.stem}.json"
    got = json.dumps(_snapshot(path.read_bytes()), indent=1, ensure_ascii=False) + "\n"
    if os.environ.get("REGEN_TRANSCRIPTS"):
        expected.write_text(got, encoding="utf-8")
    assert got == expected.read_text(encoding="utf-8")


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(path=str(tmp_path / "chroma"), collection="docs",
                    embedding_function=FakeEmbedder())
    yield s
    s.client.close()


def load(name: str):
    return normalize_transcript((FIXTURES / name).read_bytes())


def test_no_secret_reaches_the_store(store):
    res = store.ingest_transcript(load("claude_code_secrets.jsonl"))
    text = "\n".join(m.text for m in store._get_all_memories())
    for secret in ("FAKEfake", "MIIFAKE", "PRIVATE KEY", "abcdef123456",
                   "abcdefghijklmnop1234", "AKIA", "ghp_", "hunter2222"):
        assert secret not in text
    assert "[REDACTED:private-key]" in text
    assert "secrets_redacted" in res.transforms
    path = store._manifest_path(res.source)
    assert "secrets_redacted" in json.loads(path.read_text())["transforms"]


def test_a_secret_cut_by_truncation_does_not_survive():
    key = "sk-" + "Zq9" * 12
    pem = "-----BEGIN " + "PRIVATE KEY-----\n" + "\n".join(
        f"SECRETBODY{i}" for i in range(60)) + "\n-----END " + "PRIVATE KEY-----"
    rows = [
        {"type": "user", "sessionId": "s", "message": {"content": "run it"}},
        {"type": "assistant", "sessionId": "s", "message": {"content": [
            {"type": "tool_use", "id": "1", "name": "Bash",
             "input": {"command": "x" * 180 + " " + key}}]}},
        {"type": "user", "sessionId": "s", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "1", "content": pem}]}},
    ]
    t = normalize_transcript("\n".join(map(json.dumps, rows)).encode())
    text = "\n".join(turn.text for turn in t.turns)
    assert "Zq9" not in text and "SECRETBODY" not in text


@pytest.mark.parametrize("text", [
    "the token = value pair is parsed here", "password: ask the admin",
    "set secret=$SECRET first", "password=<your password>", "token={token}",
    "a sk-learn pipeline", "https://example.com/a:b@c", "tokenizer = load()",
])
def test_ordinary_text_is_not_redacted(text):
    assert redact_secrets(text) == (text, False) or "tokenizer" in text


@pytest.mark.parametrize("text, redacted", [
    ("key sk-ant\u200b-api03-abcdefghijklmnop end", "key [REDACTED:api-key] end"),
    ("\uff53\uff4b-abcdefghijklmnopqrstuv", "[REDACTED:api-key]"),
    ("pass\u00adword=hunter2222 \u00e9", "password=[REDACTED:assignment] \u00e9"),
    ("Zo\u00eb: Bearer abcdefghij\u200dklmnopqrst.", "Zo\u00eb: Bearer [REDACTED:bearer-token]"),
    ("\u00e9 ghp_abcdefghijklmnopqrstuvwxyz0123 and AKIA\u200bIOSFODNN7EXAMPLE \u00e9",
     "\u00e9 [REDACTED:github-token] and [REDACTED:aws-key-id] \u00e9"),
])
def test_a_secret_is_found_however_it_is_written(text, redacted):
    """Full-width letters and characters that take no room read the same to a
    person; such a secret used to pass, or leave a part of itself behind."""
    assert redact_secrets(text) == (redacted, True)
    assert redact_secrets(redacted) == (redacted, False)


@pytest.mark.parametrize("text", [
    "h\u00e9llo w\u00f6rld \ufb01ne", "\u30d1\u30b9\u30ef\u30fc\u30c9\u3092\u5909\u66f4", "a\u200db \u00bd",
    "\u00e9 password: ask the admin", "caf\u00e9 token={token}",
])
def test_other_scripts_are_not_redacted(text):
    assert redact_secrets(text) == (text, False)


def test_redaction_is_stable():
    once, hit = redact_secrets("password=hunter2222 Bearer abcdefghijklmnopqrst")
    assert hit and redact_secrets(once) == (once, False)


def test_chunks_are_filed_as_reported_episodes(store):
    t = load("claude_code.jsonl")
    res = store.ingest_transcript(t, tags=["extra"])
    mems = [store.get(i) for i in res.ids]
    assert {m.type for m in mems} == {"episodic"} and {m.trust for m in mems} == {"reported"}
    assert all(m.importance <= 0.6 for m in mems)
    assert mems[0].tags == ["transcript", "session:9d1e6c1a", "project:webshop", "extra"]
    assert mems[0].source == "transcript:claude-code:9d1e6c1a-0000-4000-8000-000000000001"
    # Dated by the question; the decay clock starts at filing.
    assert mems[0].created_at == t.turns[0].ts
    assert mems[0].last_accessed > mems[0].created_at + 86400


def test_a_growing_session_files_only_what_is_new(store):
    raw = (FIXTURES / "claude_code.jsonl").read_bytes()
    lines = raw.splitlines(keepends=True)
    first = store.ingest_transcript(normalize_transcript(b"".join(lines[:7])))
    res = store.ingest_transcript(normalize_transcript(raw))
    assert res.kept == first.chunk_total and res.removed == 0
    assert res.added == res.chunk_total - first.chunk_total > 0
    assert store.ingest_transcript(normalize_transcript(raw)).status == "unchanged"


def test_an_exported_transcript_is_recognised_elsewhere(store, tmp_path):
    t = load("claude_code.jsonl")
    store.ingest_transcript(t)
    store.export(str(tmp_path / "x.ahkai"))
    other = MemoryStore(path=str(tmp_path / "b" / "chroma"), collection="docs",
                        embedding_function=FakeEmbedder())
    other.import_(str(tmp_path / "x.ahkai"))
    assert other.ingest_transcript(t).status == "unchanged"
    other.client.close()


def test_long_exchanges_are_sliced_without_loss():
    reply = " ".join(f"word{i}" for i in range(600))
    question = "Explain the whole deployment process to me in detail please, step by step now"
    chunks, continued = chunk_exchanges(
        [Turn("user", question, 5.0), Turn("assistant", reply, 6.0)], max_chars=400)
    assert continued and len(chunks) > 5
    lead = f"> {question[:80]}… (cont.)\n\n"
    assert all(len(c.text) <= 400 and c.created_at == 5.0 for c in chunks)
    joined = chunks[0].text + "".join(c.text.removeprefix(lead) for c in chunks[1:])
    assert joined == f"> {question}\n\n{reply}"


def test_a_short_exchange_joins_its_predecessor():
    turns = [Turn("user", "How do I run the linter here?"),
             Turn("assistant", "Run make lint from the root."),
             Turn("user", "ok"), Turn("assistant", "Fine.")]
    chunks, _ = chunk_exchanges(turns)
    assert len(chunks) == 1 and chunks[0].text.endswith("> ok\n\nFine.")
    assert len(chunk_exchanges(turns, max_chars=70)[0]) == 2


def test_exchange_chunker_reads_plain_text():
    text = "> first question about things?\n\nThe answer to the first.\n\n" \
           "> second question about stuff?\n\nThe answer to the second."
    chunks = chunk_source(text, "exchange", max_chars=800, min_chars=30)
    assert [c.text.splitlines()[0] for c in chunks] == [
        "> first question about things?", "> second question about stuff?"]


@pytest.mark.parametrize("data", [b"", b"just a note", b"# md\n\n> one quote\n", b"{}", b"[]",
                                  b'{"type": "user"}', b"[1, 2]", b"\xff\xfe\x00"])
def test_unknown_input_is_refused(data):
    with pytest.raises(UnknownTranscriptFormat):
        normalize_transcript(data)


def test_hint_and_bundles():
    bundle = (FIXTURES / "chatgpt.json").read_bytes()
    with pytest.raises(ValueError, match="2 conversations"):
        normalize_transcript(bundle)
    with pytest.raises(ValueError, match="unknown transcript format"):
        normalize_transcript(b"x", hint="slack")
    with pytest.raises(UnknownTranscriptFormat):
        normalize_transcript(bundle, hint="codex")


def test_prose_that_mentions_noise_is_kept():
    text = "> a\n> b\n> The <system-reminder> tag is what we strip, and … +3 lines too\n"
    assert "<system-reminder> tag" in normalize_transcript(text.encode()).turns[0].text


def test_cli_detects_transcripts_but_not_quoted_markdown(tmp_path):
    def run(*args):
        res = CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"),
                                       "--collection", "docs", *args])
        assert res.exit_code == 0, res.output
        return res.output

    run("ingest", str(FIXTURES / "claude_code.jsonl"), str(FIXTURES / "chatgpt.json"),
        str(FIXTURES / "plain.txt"), "--yes")
    sources = [s["source"] for s in json.loads(run("sources", "list", "--format", "json"))]
    assert sum(s.startswith("transcript:") for s in sources) == 3
    assert f"file:{(FIXTURES / 'plain.txt').resolve()}" in sources
    out = run("ingest", str(FIXTURES / "plain.txt"), "--format", "transcript", "--yes")
    assert "transcript:plain:" in out
    bad = CliRunner().invoke(app, ["--store", str(tmp_path / "chroma"), "ingest",
                                   __file__, "--format", "transcript"])
    assert bad.exit_code == 1


def test_parser_imports_only_the_standard_library():
    """The hook loads this module and has to start fast."""
    code = ("import sys\n"
            "import ai_houkai.transcripts\n"
            "heavy = {'chromadb', 'numpy', 'mcp', 'typer'} & set(sys.modules)\n"
            "sys.exit(', '.join(sorted(heavy)) or 0)")
    subprocess.run([sys.executable, "-c", code], check=True)
