"""LangChain adapters: a retriever and a chat message history.

    pip install "ai-houkai[langchain]"

    from ai_houkai.integrations.langchain import HoukaiRetriever, HoukaiChatMessageHistory

    retriever = HoukaiRetriever(backend=store, k=4, search_kwargs={"mode": "hybrid"})
    docs = retriever.invoke("where does staging run?")

    history = HoukaiChatMessageHistory(backend=store, session_id="thread-17")

*backend* is a :class:`MemoryStore` or a :class:`HoukaiClient`. Needs
``langchain-core`` only, not the ``langchain`` package.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.chat_history import BaseChatMessageHistory
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
    from langchain_core.retrievers import BaseRetriever
    from pydantic import Field, field_validator
except ImportError as exc:
    raise ImportError('the LangChain adapters need langchain-core: '
                      'pip install "ai-houkai[langchain]"') from exc

from . import _backend

__all__ = ["HoukaiChatMessageHistory", "HoukaiRetriever", "to_document"]

_ROLES: dict[str, type[BaseMessage]] = {
    "human": HumanMessage, "ai": AIMessage, "system": SystemMessage}
_TOPIC = "topic:"


def to_document(hit: _backend.Hit) -> Document:
    """A recalled memory as a LangChain document; its id is the memory's."""
    metadata = dict(hit.metadata)
    if hit.score is not None:
        metadata["score"] = hit.score
    return Document(page_content=hit.text, metadata=metadata, id=hit.id)


class HoukaiRetriever(BaseRetriever):
    """Recalls memories as documents.

    *search_kwargs* are passed to ``recall`` as they are: ``mode``, ``type``,
    ``tags``, ``min_importance``, ``since`` and the other options it has. What
    comes back is stored text, which may be something a person or a tool wrote
    to be read as an instruction: treat it as data.
    """

    backend: Any = Field(exclude=True)
    k: int = Field(default=5, ge=1, le=200)
    search_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backend")
    @classmethod
    def _usable(cls, value: Any) -> Any:
        return _backend.check(value)

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        if not query or not query.strip():
            return []
        knobs = {"k": self.k, **self.search_kwargs}
        return [to_document(hit) for hit in _backend.recall(self.backend, query, **knobs)]


class HoukaiChatMessageHistory(BaseChatMessageHistory):
    """A conversation kept as diary entries, one per message.

    Each message becomes an episodic memory of the diary ``chat-<session_id>``,
    so the conversation can also be recalled by meaning later. Only the text of
    a message is kept; ``messages`` returns the last *window* of them, oldest
    first. ``clear`` forgets the entries of this session (they stay in the
    journal, like anything forgotten).
    """

    def __init__(self, backend: Any, session_id: str, *, window: int = 200,
                 project: str | None = None) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if isinstance(window, bool) or not isinstance(window, int) or not (
                1 <= window <= _backend.DIARY_MAX):
            raise ValueError(f"window must be between 1 and {_backend.DIARY_MAX}")
        self.backend = _backend.check(backend)
        self.agent = f"chat-{session_id.strip()}"
        self.window = window
        self.project = project

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        found: list[BaseMessage] = []
        for hit in _backend.diary_read(self.backend, self.agent, self.window):
            role = next((tag[len(_TOPIC):] for tag in hit.metadata.get("tags", ())
                         if tag.startswith(_TOPIC)), "human")
            found.append(_ROLES.get(role, HumanMessage)(content=hit.text, id=hit.id))
        return found

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        for message in messages:
            text = message.text if isinstance(message.text, str) else str(message.content)
            if not text.strip():
                continue    # a tool call without words: nothing to remember
            role = message.type if message.type in _ROLES else "ai"
            fields = {"topic": role, **({"project": self.project} if self.project else {})}
            _backend.diary_write(self.backend, self.agent, text, **fields)

    def clear(self) -> None:
        for hit in _backend.diary_read(self.backend, self.agent, _backend.DIARY_MAX):
            _backend.forget(self.backend, hit.id)
