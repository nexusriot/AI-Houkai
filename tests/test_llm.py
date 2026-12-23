"""The model transport: specs, replies, and consent to leave the machine."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from ai_houkai import llm
from ai_houkai.cli import config
from ai_houkai.cli.main import app
from ai_houkai.llm import build_llm, endpoint_is_local, parse_json_reply, require_consent


@pytest.mark.parametrize("url,local", [
    ("http://localhost:11434/v1", True), ("http://127.0.0.1", True), ("http://[::1]:1", True),
    ("http://192.168.1.4:11434", True), ("http://10.0.0.2", True),
    ("http://host.docker.internal:1", True), ("https://api.openai.com/v1", False),
    ("http://10.example.com", False), ("http://gpu-box:11434", False),
    ("http://evil.com\\@localhost", False), ("http://localhost@evil.com", False),
    ("http://0.0.0.0", False), ("", False), ("nonsense", False), ("http://8.8.8.8", False),
])
def test_which_endpoints_are_local(url, local):
    assert endpoint_is_local(url) is local


@pytest.mark.parametrize("text", [
    '{"a": 1}', 'Here you go:\n```json\n{"a": 1}\n```\nbye', 'x {"a": 1} y',
    'set {b} then {"a": 1}', '[1] then {"a": 1}',
])
def test_json_is_found_in_a_chatty_reply(text):
    assert parse_json_reply(text, dict) == {"a": 1}


def test_no_json_is_an_error():
    for text in ("", "none", "{broken", "[1]"):
        with pytest.raises(ValueError):
            parse_json_reply(text, dict)


@pytest.mark.parametrize("spec", ["gemini:x", "ollama", "ollama: "])
def test_bad_specs(spec):
    with pytest.raises(ValueError):
        build_llm(spec)
    assert build_llm("") is None and build_llm(None) is None


def test_ollama_request(monkeypatch):
    seen = {}

    def urlopen(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data))
        return io.BytesIO(b'{"choices": [{"message": {"content": "hi"}}]}')

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://box:1/")
    assert build_llm("ollama:m:8b").complete("sys", "user", json_mode=True) == "hi"
    assert seen["url"] == "http://box:1/v1/chat/completions"
    assert seen["body"]["model"] == "m:8b"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]
    assert seen["body"]["response_format"] == {"type": "json_object"}


def test_consent(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://models.example.com")
    model = build_llm("ollama:m")
    with pytest.raises(llm.ExternalEndpointError, match="models.example.com"):
        require_consent(model, False)
    require_consent(model, True)
    monkeypatch.delenv("OLLAMA_BASE_URL")
    require_consent(model, False)


def test_topics_ask_before_any_request(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://models.example.com")
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "none.toml")
    args = ["--store", str(tmp_path / "db" / "chroma"), "--collection", "docs", "topics",
            "propose", "--llm", "ollama:m", "--out", str(tmp_path / "p.json")]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 1 and "--accept-external-llm" in res.output
    assert not (tmp_path / "p.json").exists()


@pytest.mark.parametrize("value,agreed", [("true", True), ("false", False), ('"yes"', False)])
def test_consent_in_the_config_file(tmp_path, monkeypatch, value, agreed):
    path = tmp_path / "c.toml"
    path.write_text(f'[llm]\nmodel = "ollama:m"\nallow_external = {value}\n')
    monkeypatch.setattr(config, "_CONFIG_FILE", path)
    monkeypatch.delenv("AI_HOUKAI_LLM", raising=False)
    cfg = config.load_llm()
    assert (cfg.model, cfg.allow_external) == ("ollama:m", agreed)


def test_the_sdks_load_only_when_a_client_is_made(tmp_path):
    """They cost seconds and tens of megabytes; most stores never need one."""
    # Stand-ins, because the [test] extra installs neither SDK.
    (tmp_path / "openai.py").write_text("class OpenAI: pass\n")
    (tmp_path / "anthropic.py").write_text("class Anthropic: pass\n")
    code = ("import sys, ai_houkai.memory_system, ai_houkai.llm as llm\n"
            "loaded = lambda: sorted({'openai', 'anthropic'} & set(sys.modules))\n"
            "llm.build_llm('openai:m'); llm.build_llm('anthropic:m')\n"
            "print(loaded())\n"
            "llm.OpenAI(); llm.Anthropic()\n"
            "print(loaded())")
    path = os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": path})
    assert out.stdout.splitlines() == ["[]", "['anthropic', 'openai']"]
