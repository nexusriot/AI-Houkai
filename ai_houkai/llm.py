"""One small interface to the language models the library can use.

``build_llm("provider:model")`` understands ``ollama:``, ``openai:`` and
``anthropic:``. Clients are created when a call is made, not when the object
is, so a missing key surfaces where the caller can handle it.
"""

from __future__ import annotations

import importlib
import importlib.util
import ipaddress
import json
import os
import re
import urllib.request
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import urlparse


def _sdk_client(module: str, name: str) -> Callable[..., Any] | None:
    """The SDK's client class behind a function that imports it when called.

    ``None`` when the SDK is not installed. The two SDKs take seconds and tens
    of megabytes to import, and most stores never talk to a language model.
    """
    if importlib.util.find_spec(module) is None:
        return None

    def client(**kwargs: Any) -> Any:
        return getattr(importlib.import_module(module), name)(**kwargs)

    return client


OpenAI = _sdk_client("openai", "OpenAI")
Anthropic = _sdk_client("anthropic", "Anthropic")

__all__ = ["ExternalEndpointError", "LLM", "build_llm", "endpoint_is_local",
           "parse_json_reply", "require_consent"]

PROVIDERS = ("ollama", "openai", "anthropic")
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
MAX_TOKENS = 1024
_LOCAL_NAMES = {"localhost", "host.docker.internal"}


class ExternalEndpointError(RuntimeError):
    """Memory text would leave this machine without the user having agreed."""


class LLM(Protocol):
    endpoint: str       # where the text goes

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str: ...


def _messages(system: str, user: str) -> list[dict[str, str]]:
    head = [{"role": "system", "content": system}] if system else []
    return [*head, {"role": "user", "content": user}]


class _Ollama:
    """Ollama's OpenAI-compatible endpoint, with the standard library only."""

    def __init__(self, model: str) -> None:
        self.model = model

    @property
    def endpoint(self) -> str:
        base = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        return base if base.endswith("/v1") else base + "/v1"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body: dict[str, Any] = {"model": self.model, "messages": _messages(system, user)}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.endpoint}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"] or ""


class _OpenAI:
    def __init__(self, model: str, client: Callable[[], Any]) -> None:
        self.model, self._client = model, client

    @property
    def endpoint(self) -> str:
        return os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self._client().chat.completions.create(
            model=self.model, messages=_messages(system, user), **extra)
        return resp.choices[0].message.content or ""


class _Anthropic:
    def __init__(self, model: str, client: Callable[[], Any], max_tokens: int) -> None:
        self.model, self._client, self._max_tokens = model, client, max_tokens

    @property
    def endpoint(self) -> str:
        return os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        # No JSON switch here: the prompt asks for it and parse_json_reply copes.
        extra = {"system": system} if system else {}
        resp = self._client().messages.create(
            model=self.model, max_tokens=self._max_tokens,
            messages=_messages("", user), **extra)
        return "".join(block.text for block in resp.content
                       if getattr(block, "type", "") == "text")


def build_llm(spec: str | None, *, max_tokens: int = MAX_TOKENS,
              sdks: Mapping[str, Any] | None = None) -> LLM | None:
    """The model named by a ``provider:model`` spec; ``None`` for no spec.

    *sdks* replaces the client classes, keyed by provider. Raises ValueError on
    an unknown provider or a missing model, ImportError without its SDK.
    """
    if not spec:
        return None
    provider, _, model = spec.partition(":")
    provider, model = provider.strip().lower(), model.strip()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider {provider!r} in spec {spec!r} — "
                         f"expected one of {', '.join(PROVIDERS)}")
    if not model:
        raise ValueError(f"LLM spec {spec!r} is missing a model — "
                         f"expected e.g. '{provider}:MODEL'")
    if provider == "ollama":
        return _Ollama(model)
    sdk = (sdks or {"openai": OpenAI, "anthropic": Anthropic})[provider]
    if sdk is None:
        extra = "openai" if provider == "openai" else "claude"
        raise ImportError(f"{provider} SDK is required for an '{provider}:' model — "
                          f'pip install "ai-houkai[{extra}]"')
    return _OpenAI(model, sdk) if provider == "openai" else _Anthropic(model, sdk, max_tokens)


def endpoint_is_local(url: str) -> bool:
    """Whether *url* names this machine or an address on a private network.

    A host name other than ``localhost`` counts as external, since where it
    leads is for the resolver to decide.
    """
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    if "\\" in parsed.netloc or not host:
        return False
    if host in _LOCAL_NAMES or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not address.is_unspecified and (
        address.is_loopback or address.is_private or address.is_link_local)


def require_consent(llm: LLM, allow_external: bool) -> None:
    """Raise unless *llm* is local or the user agreed to send text elsewhere."""
    if not allow_external and not endpoint_is_local(llm.endpoint):
        raise ExternalEndpointError(
            f"this would send memory text to {urlparse(llm.endpoint).hostname}, which is not "
            "on this machine. Pass --accept-external-llm, or set allow_external = true "
            "under [llm] in the config file, to agree")


def parse_json_reply(text: str, expect: type) -> Any:
    """The JSON value of type *expect* in a model's reply.

    Tried in turn: the whole reply, each fenced block, then every place such a
    value could begin. Raises ValueError when there is none.
    """
    attempts = [text, *re.findall(r"```(?:\w+)?\s*\n(.*?)```", text, re.DOTALL)]
    for attempt in attempts:
        try:
            value = json.loads(attempt)
        except ValueError:
            continue
        if isinstance(value, expect):
            return value
    decoder = json.JSONDecoder()
    opener = {dict: "{", list: "["}.get(expect)
    start = text.find(opener) if opener else -1
    while start != -1:
        try:
            return decoder.raw_decode(text, start)[0]
        except ValueError:
            start = text.find(opener, start + 1)
    raise ValueError(f"the model's reply holds no JSON {expect.__name__}")
