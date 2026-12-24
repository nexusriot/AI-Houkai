"""Pluggable embedding backends.

The store's default embedder is a local sentence-transformers model, which
pulls torch (~2 GB installed). That is the right default for a local-first
memory system, but it makes the library unusable in a slim container, on a
small SBC, or against a hosted embedding service — and it forces every test to
load a real model.

This module supplies stdlib-only alternatives that speak the OpenAI
``/v1/embeddings`` protocol. They are plain
callables matching ChromaDB's embedding-function protocol
(``fn(list[str]) -> list[list[float]]``) and go straight into
``MemoryStore(embedding_function=...)``::

    from ai_houkai.embed import OpenAICompatibleEmbedder
    from ai_houkai.memory_system import MemoryStore

    store = MemoryStore(
        path="~/.ai_houkai/.chroma",
        embedding_function=OpenAICompatibleEmbedder(
            api_key=os.environ["OPENAI_API_KEY"],
            model="text-embedding-3-small",
        ),
    )

Or build one from a ``provider:model`` spec, the same grammar the reflection
summarizers use::

    build_embedder("ollama:nomic-embed-text")
    build_embedder("openai:text-embedding-3-small")
    build_embedder("digitalocean:gte-large-en-v1.5")
    build_embedder("local:all-MiniLM-L6-v2")      # sentence-transformers

**Changing the embedding model changes the vector space.** Vectors written by
one model are meaningless to another, so the store records which one it was
built with and refuses a different one (``memory_system/identity.py``).
Re-embed with ``houkai rebuild-vectors`` when switching.
"""

from __future__ import annotations

import functools
import http.client
import importlib.util
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from typing import Any, Sequence

from chromadb.api.types import EmbeddingFunction
from chromadb.utils import embedding_functions

__all__ = [
    "EmbeddingError",
    "EmbeddingRefused",
    "OpenAICompatibleEmbedder",
    "OllamaEmbedder",
    "PROVIDERS",
    "DIGITALOCEAN_BASE_URL",
    "as_chroma_embedding_function",
    "build_embedder",
    "local_embedder",
]

# Wire-compatible with OpenAI's /v1/embeddings.
DIGITALOCEAN_BASE_URL = "https://inference.do-ai.run"
_OPENAI_BASE_URL = "https://api.openai.com"
_OLLAMA_BASE_URL = "http://localhost:11434"

PROVIDERS = ("local", "openai", "ollama", "digitalocean")


class EmbeddingError(RuntimeError):
    """The embedding backend could not be reached or returned a bad payload."""


class EmbeddingRefused(EmbeddingError):
    """The backend works and refused this text, e.g. one that is too long. A
    class of its own because Chroma re-raises by type and drops attributes."""


class _LocalEmbedder(embedding_functions.SentenceTransformerEmbeddingFunction):
    """Chroma's sentence-transformers function, except that it loads the model
    with the first text rather than at once.

    Loading takes some ten seconds, nearly all of it importing torch, and most
    commands (``houkai list``, ``stats``, ``link``) never embed anything.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.device = "cpu"
        self.normalize_embeddings = False
        self.kwargs: dict[str, Any] = {}
        self._loading = threading.Lock()
        self._loaded: Any = None

    def load(self) -> Any:
        """The model, loaded now if it is not yet."""
        with self._loading:
            if self._loaded is None:
                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                for name in ("huggingface_hub", "huggingface_hub.utils",
                             "huggingface_hub.utils._http", "huggingface_hub.utils._headers"):
                    logging.getLogger(name).setLevel(logging.ERROR)
                self._loaded = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self.model_name)._model
            return self._loaded

    @property
    def _model(self) -> Any:
        return self.load()

    def is_legacy(self) -> bool:
        return False  # Chroma finds out by building another one, model and all

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_LocalEmbedder":
        return _LocalEmbedder(config["model_name"])


@functools.lru_cache(maxsize=None)
def local_embedder(model_name: str = "all-MiniLM-L6-v2"):
    """Return a cached local sentence-transformers embedding function.

    One per process and model name, so the model is read and held once. It is
    loaded when the first text is embedded, or by ``load()``. Progress bars and
    the warnings of huggingface_hub about unauthenticated requests are turned
    off then: the model lives in the local cache and no auth is needed.

    sentence-transformers is an optional dependency (it pulls torch, ~2 GB):
    installs that skip it must supply a different embedder instead, and are
    told so here.
    """
    if importlib.util.find_spec("sentence_transformers") is None:
        raise ImportError(
            "The default local embedder needs sentence-transformers, which is "
            "not installed. Either `pip install \"ai-houkai[local]\"`, or pass "
            "an embedding_function= (see ai_houkai.embed for stdlib OpenAI / "
            "Ollama backends) or set AI_HOUKAI_EMBEDDER=provider:model."
        )
    return _LocalEmbedder(model_name)


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        kind = EmbeddingRefused if exc.code in (400, 413, 422) else EmbeddingError
        raise kind(f"{url} returned HTTP {exc.code}: {body}") from exc
    except (OSError, http.client.HTTPException) as exc:
        # Not only URLError: a timeout while waiting for the answer and a
        # connection closed halfway are raised as they are.
        reason = getattr(exc, "reason", None) or exc or type(exc).__name__
        raise EmbeddingError(f"{url} unreachable: {reason}") from exc
    except json.JSONDecodeError as exc:
        raise EmbeddingError(f"{url} returned invalid JSON: {exc}") from exc


def _unreconstructable(_input):
    raise EmbeddingError(
        "This collection was written with an in-process embedding_function, "
        "which cannot be rebuilt from the persisted config. Pass the same "
        "embedding_function= when opening the store."
    )


class _CallableAdapter(EmbeddingFunction):
    """Adapt a plain ``fn(list[str]) -> list[list[float]]`` to ChromaDB.

    Chroma's collection API needs more than a callable: the query path calls
    ``embed_query`` and the collection config reads ``name()``/``is_legacy``.
    Rather than force every caller to subclass Chroma's Protocol, the store
    wraps whatever it is handed — so ``embedding_function=lambda texts: …``
    just works.
    """

    def __init__(self, fn) -> None:
        self._fn = fn

    def __call__(self, input):  # noqa: A002 — Chroma's parameter name
        return self._fn(input)

    @staticmethod
    def name() -> str:
        # Chroma calls this on the class, not the instance, so it cannot carry
        # per-instance detail. Use `.wrapped` for the underlying callable.
        return "ai_houkai_callable"

    @property
    def wrapped(self):
        """The callable this adapter delegates to."""
        return self._fn

    def default_space(self):
        return "cosine"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "_CallableAdapter":
        """Rebuild from a persisted collection config.

        An in-process callable cannot be serialised, so the reconstructed
        adapter is a tombstone: it satisfies Chroma's config round-trip (which
        would otherwise warn on every open) and fails loudly only if something
        actually tries to embed through it. In practice nothing does — the
        store always passes its live embedding_function to
        get_or_create_collection, which takes precedence.
        """
        return _CallableAdapter(_unreconstructable)

    def is_legacy(self) -> bool:
        return False


def as_chroma_embedding_function(fn):
    """Return *fn* as something ChromaDB's collection API fully supports.

    Already-conforming embedding functions (including this module's) pass
    through untouched; a bare callable is wrapped in :class:`_CallableAdapter`.
    """
    if fn is None:
        return None
    if not callable(fn):
        raise TypeError(
            f"embedding_function must be callable, got {type(fn).__name__}")
    # Wrap unless it already answers everything Chroma's collection API asks
    # of an embedding function (the query path and the config serialiser).
    if all(hasattr(fn, attr) for attr in ("embed_query", "get_config", "is_legacy")):
        return fn
    return _CallableAdapter(fn)


class OpenAICompatibleEmbedder:
    """Embedder for any service speaking OpenAI's ``/v1/embeddings`` protocol.

    Covers OpenAI itself, DigitalOcean Serverless Inference, vLLM, llama.cpp's
    OpenAI-compat server, Together, and Ollama's ``/v1`` shim. Uses ``urllib``
    rather than the ``openai`` SDK so the dependency stays optional.

    ``batch_size`` bounds how many texts go in one request — providers cap the
    input array, and a bulk ``remember_many`` can otherwise exceed it.
    """

    concurrent = True       # several threads may embed at once

    def __init__(
        self,
        api_key: str = "",
        model: str = "text-embedding-3-small",
        base_url: str = _OPENAI_BASE_URL,
        *,
        timeout: float = 30.0,
        batch_size: int = 256,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.batch_size = max(1, batch_size)

    def name(self) -> str:
        return f"ai_houkai.openai_compatible:{self.model}"

    def __call__(self, input: Sequence[str]) -> list[list[float]]:  # noqa: A002
        texts = list(input)
        if not texts:
            return []
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        # Most services give their address with the /v1 already in it.
        url = f"{self.base_url.removesuffix('/v1')}/v1/embeddings"
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start:start + self.batch_size]
            data = _post_json(url, {"model": self.model, "input": chunk},
                              headers, self.timeout)
            rows = data.get("data")
            if not isinstance(rows, list) or len(rows) != len(chunk):
                raise EmbeddingError(
                    f"{url} returned {len(rows) if isinstance(rows, list) else '?'} "
                    f"embeddings for {len(chunk)} inputs"
                )
            # The API documents index-ordered results, but does not guarantee
            # ordering — sort defensively so text[i] always maps to vector[i].
            rows = sorted(rows, key=lambda r: r.get("index", 0))
            out.extend([float(x) for x in r["embedding"]] for r in rows)
        return out


class OllamaEmbedder:
    """Embedder against Ollama's native ``/api/embed`` endpoint.

    Ollama also exposes an OpenAI-compatible ``/v1/embeddings``; this class
    targets the native route, which needs no API key and accepts a batch.
    """

    concurrent = True       # several threads may embed at once

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = _OLLAMA_BASE_URL,
        *,
        timeout: float = 60.0,
        batch_size: int = 64,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.batch_size = max(1, batch_size)

    def name(self) -> str:
        return f"ai_houkai.ollama:{self.model}"

    def __call__(self, input: Sequence[str]) -> list[list[float]]:  # noqa: A002
        texts = list(input)
        if not texts:
            return []
        url = f"{self.base_url}/api/embed"
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start:start + self.batch_size]
            data = _post_json(url, {"model": self.model, "input": chunk}, {},
                              self.timeout)
            rows = data.get("embeddings")
            if not isinstance(rows, list) or len(rows) != len(chunk):
                raise EmbeddingError(
                    f"{url} returned {len(rows) if isinstance(rows, list) else '?'} "
                    f"embeddings for {len(chunk)} inputs"
                )
            out.extend([float(x) for x in row] for row in rows)
        return out


@functools.lru_cache(maxsize=None)
def _shared_embedder(cls, *args: str):
    """One embedder per backend, model and key for the whole process, as
    :func:`local_embedder` does for the local models. The store's cache of query
    vectors goes by the embedder object: with one object per store, a search
    over N collections sent the same query to the paid endpoint N times."""
    return cls(*args)


def build_embedder(spec: str | None):
    """Build an embedding function from a ``provider:model`` spec.

    ``None`` / empty returns ``None`` so callers fall through to the store's
    default local model. Providers: ``local`` (sentence-transformers),
    ``openai``, ``ollama``, ``digitalocean``.

    Credentials come from the environment, never the spec, so a spec string is
    safe to put in a config file or a process listing:
    ``AI_HOUKAI_EMBED_API_KEY`` (falling back to ``OPENAI_API_KEY`` /
    ``DIGITALOCEAN_API_KEY``) and ``AI_HOUKAI_EMBED_BASE_URL``.

    Raises ValueError on an unknown provider or a missing model, and
    ImportError if a local model is requested without sentence-transformers.
    """
    if not spec:
        return None
    provider, _, model = spec.partition(":")
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown embedder provider {provider!r} in spec {spec!r} — "
            f"expected one of {', '.join(PROVIDERS)}"
        )
    if not model:
        raise ValueError(f"Missing model in embedder spec {spec!r} — "
                         f"expected e.g. '{provider}:MODEL'")

    base_override = os.environ.get("AI_HOUKAI_EMBED_BASE_URL", "")

    if provider == "local":
        return local_embedder(model)
    if provider == "ollama":
        return _shared_embedder(OllamaEmbedder, model, base_override or _OLLAMA_BASE_URL)

    key_env = "OPENAI_API_KEY" if provider == "openai" else "DIGITALOCEAN_API_KEY"
    api_key = (os.environ.get("AI_HOUKAI_EMBED_API_KEY")
               or os.environ.get(key_env, ""))
    default_base = (_OPENAI_BASE_URL if provider == "openai"
                    else DIGITALOCEAN_BASE_URL)
    return _shared_embedder(OpenAICompatibleEmbedder, api_key, model,
                            base_override or default_base)
