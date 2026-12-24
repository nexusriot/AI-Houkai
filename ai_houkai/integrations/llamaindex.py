"""LlamaIndex adapters: a retriever and a long-term memory block.

    pip install "ai-houkai[llamaindex]"

    from llama_index.core.memory import Memory
    from ai_houkai.integrations.llamaindex import HoukaiMemoryBlock, HoukaiRetriever

    nodes = HoukaiRetriever(store, k=4, mode="hybrid").retrieve("where does staging run?")
    memory = Memory.from_defaults(session_id="thread-17",
                                  memory_blocks=[HoukaiMemoryBlock(backend=store)])

*backend* is a :class:`MemoryStore` or a :class:`HoukaiClient`. Needs
``llama-index-core`` only.
"""

from __future__ import annotations

import asyncio
from typing import Any

try:
    from llama_index.core.base.llms.types import ChatMessage
    from llama_index.core.memory import BaseMemoryBlock
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
    from pydantic import Field, field_validator
except ImportError as exc:
    raise ImportError('the LlamaIndex adapters need llama-index-core: '
                      'pip install "ai-houkai[llamaindex]"') from exc

from . import _backend

__all__ = ["HoukaiMemoryBlock", "HoukaiRetriever", "to_node"]

_KEPT_ROLES = ("user", "assistant")


def to_node(hit: _backend.Hit) -> NodeWithScore:
    """A recalled memory as a scored text node; its id is the memory's."""
    node = TextNode(id_=hit.id, text=hit.text, metadata=dict(hit.metadata))
    # The model is shown the text; the rest is for the application.
    node.excluded_llm_metadata_keys = list(hit.metadata)
    node.excluded_embed_metadata_keys = list(hit.metadata)
    return NodeWithScore(node=node, score=hit.score)


def _text(message: ChatMessage) -> str:
    content = message.content
    return content.strip() if isinstance(content, str) else ""


class HoukaiRetriever(BaseRetriever):
    """Recalls memories as nodes. *search* is passed to ``recall`` as it is:
    ``mode``, ``type``, ``tags``, ``min_importance`` and its other options."""

    def __init__(self, backend: Any, k: int = 5, **search: Any) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 200:
            raise ValueError("k must be between 1 and 200")
        self.backend = _backend.check(backend)
        self.k = k
        self.search = search
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query = query_bundle.query_str
        if not query or not query.strip():
            return []
        knobs = {"k": self.k, **self.search}
        return [to_node(hit) for hit in _backend.recall(self.backend, query, **knobs)]


class HoukaiMemoryBlock(BaseMemoryBlock[str]):
    """Long-term memory for a LlamaIndex ``Memory``.

    When messages leave the short-term window they are stored as episodic
    memories; before a turn, what the store knows about the latest user
    message is put into the prompt as one block of at most *token_budget*
    tokens. The block is stored text: the store fences it as recorded data
    when *fence* is set.
    """

    name: str = Field(default="houkai")
    description: str | None = Field(default="What was remembered from earlier conversations")
    backend: Any = Field(exclude=True)
    token_budget: int = Field(default=400, ge=50, le=8000)
    fence: bool = Field(default=True)
    source: str = Field(default="llamaindex")
    search_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backend")
    @classmethod
    def _usable(cls, value: Any) -> Any:
        return _backend.check(value)

    async def _aget(self, messages: list[ChatMessage] | None = None, **block_kwargs: Any) -> str:
        query = next((_text(m) for m in reversed(messages or [])
                      if str(getattr(m.role, "value", m.role)) == "user" and _text(m)), "")
        if not query:
            return ""
        knobs = {"token_budget": self.token_budget, "fence": self.fence, **self.search_kwargs}
        return await asyncio.to_thread(_backend.pack, self.backend, query, **knobs)

    async def _aput(self, messages: list[ChatMessage]) -> None:
        for message in messages:
            role = str(getattr(message.role, "value", message.role))
            text = _text(message)
            if role not in _KEPT_ROLES or not text:
                continue
            await asyncio.to_thread(
                _backend.remember, self.backend, text, type="episodic",
                source=f"{self.source}:{self.name}", tags=[f"role:{role}"])
