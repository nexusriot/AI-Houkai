"""The LangChain adapters. Skipped where langchain-core is not installed:
it is an optional extra, and the adapter module cannot be imported without it."""

from __future__ import annotations

import subprocess
import sys
import threading
from importlib import import_module
from importlib.util import find_spec

import pytest

from ai_houkai.client import HoukaiClient
from ai_houkai.http_server import make_server
from ai_houkai.testing import make_store

HAVE = find_spec("langchain_core") is not None
needs_langchain = pytest.mark.skipif(not HAVE, reason='needs pip install "ai-houkai[langchain]"')


@pytest.fixture()
def lc():
    return import_module("ai_houkai.integrations.langchain")


@pytest.fixture()
def messages():
    return import_module("langchain_core.messages")


@pytest.fixture()
def store(tmp_path):
    s = make_store(tmp_path / "db" / "chroma")
    s.remember("The staging cluster runs in Frankfurt", tags=["infra"], importance=0.8)
    s.remember("Backups go to the Dublin bucket", type="procedural")
    yield s
    s.client.close()


@pytest.fixture(params=["store", "client"])
def backend(request, store):
    """The same adapter over a store in this process and over a server."""
    if request.param == "store":
        yield store
        return
    server = make_server(port=0, store=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield HoukaiClient(f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()


@needs_langchain
class TestRetriever:
    def test_memories_come_back_as_documents(self, lc, backend, store):
        docs = lc.HoukaiRetriever(backend=backend, k=2).invoke("staging cluster frankfurt")
        assert len(docs) == 2
        by_text = {d.page_content: d for d in docs}
        doc = by_text["The staging cluster runs in Frankfurt"]
        assert store.get(doc.id).text == doc.page_content and doc.metadata["id"] == doc.id
        assert doc.metadata["tags"] == ["infra"] and doc.metadata["importance"] == 0.8
        assert doc.metadata["type"] == "semantic" and isinstance(doc.metadata["score"], float)

    def test_k_and_the_recall_options_are_passed_on(self, lc, backend):
        retriever = lc.HoukaiRetriever(backend=backend, k=5,
                                       search_kwargs={"type": "procedural"})
        assert [d.page_content for d in retriever.invoke("anything at all")] == [
            "Backups go to the Dublin bucket"]
        assert len(lc.HoukaiRetriever(backend=backend, k=1).invoke("cluster")) == 1

    def test_an_empty_question_finds_nothing(self, lc, backend):
        assert lc.HoukaiRetriever(backend=backend).invoke("   ") == []

    def test_it_is_a_langchain_retriever(self, lc, store):
        retriever = lc.HoukaiRetriever(backend=store)
        assert isinstance(retriever, import_module("langchain_core.retrievers").BaseRetriever)
        chain = retriever | (lambda docs: [d.page_content for d in docs])
        assert "The staging cluster runs in Frankfurt" in chain.invoke("staging")
        assert "backend" not in retriever.model_dump()

    def test_what_it_refuses(self, lc, store):
        for kwargs in ({"backend": object()}, {"backend": store, "k": 0},
                       {"backend": store, "k": 1000}):
            with pytest.raises((TypeError, ValueError)):
                lc.HoukaiRetriever(**kwargs)


@needs_langchain
class TestChatHistory:
    def test_a_conversation_is_kept_in_order(self, lc, messages, backend):
        history = lc.HoukaiChatMessageHistory(backend, "thread-17")
        history.add_messages([messages.SystemMessage("Answer briefly."),
                              messages.HumanMessage("Where does staging run?"),
                              messages.AIMessage("In Frankfurt.")])
        history.add_user_message("Thanks.")
        again = lc.HoukaiChatMessageHistory(backend, "thread-17")
        assert [(m.type, m.content) for m in again.messages] == [
            ("system", "Answer briefly."), ("human", "Where does staging run?"),
            ("ai", "In Frankfurt."), ("human", "Thanks.")]
        assert all(m.id for m in again.messages)

    def test_sessions_do_not_mix(self, lc, backend):
        one = lc.HoukaiChatMessageHistory(backend, "one")
        two = lc.HoukaiChatMessageHistory(backend, "two")
        one.add_user_message("said in one")
        two.add_ai_message("said in two")
        assert [m.content for m in one.messages] == ["said in one"]
        assert [m.type for m in two.messages] == ["ai"]

    def test_a_message_is_a_memory_that_can_be_recalled(self, lc, messages, backend, store):
        lc.HoukaiChatMessageHistory(backend, "thread-17", project="atlas").add_messages(
            [messages.HumanMessage("We deploy on Thursdays now")])
        [mem] = store.diary_read("chat-thread-17")
        assert mem.type == "episodic" and {"topic:human", "project:atlas"} <= set(mem.tags)
        assert mem.id in [m.id for m, _ in store.recall("deploy on Thursdays", k=5)]

    def test_the_window(self, lc, backend):
        history = lc.HoukaiChatMessageHistory(backend, "long", window=3)
        for i in range(5):
            history.add_user_message(f"message {i}")
        assert [m.content for m in history.messages] == ["message 2", "message 3", "message 4"]

    def test_clear_forgets_this_session_only(self, lc, backend, store):
        keep = lc.HoukaiChatMessageHistory(backend, "keep")
        drop = lc.HoukaiChatMessageHistory(backend, "drop")
        keep.add_user_message("stays")
        drop.add_user_message("goes")
        before = store.count()
        drop.clear()
        assert drop.messages == [] and [m.content for m in keep.messages] == ["stays"]
        assert store.count() == before - 1

    def test_a_message_without_words_is_not_stored(self, lc, messages, store):
        history = lc.HoukaiChatMessageHistory(store, "tools")
        history.add_messages([messages.AIMessage(content="", tool_calls=[
            {"name": "lookup", "args": {}, "id": "1"}]),
            messages.ToolMessage("42", tool_call_id="1")])
        assert [(m.type, m.content) for m in history.messages] == [("ai", "42")]

    def test_what_it_refuses(self, lc, store):
        for args, kwargs in (((store, ""), {}), ((store, "x"), {"window": 0}),
                             ((store, "x"), {"window": True}), ((object(), "x"), {})):
            with pytest.raises((TypeError, ValueError)):
                lc.HoukaiChatMessageHistory(*args, **kwargs)


class TestOptional:
    def test_the_core_does_not_import_it(self):
        code = ("import sys, ai_houkai, ai_houkai.memory_system, ai_houkai.client, "
                "ai_houkai.integrations\n"
                "print(sorted(m for m in sys.modules if m.split('.')[0] in "
                "('langchain_core', 'llama_index')))")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True).stdout.strip()
        assert out == "[]"

    @pytest.mark.skipif(HAVE, reason="langchain-core is installed")
    def test_without_the_extra_it_says_what_to_install(self):
        with pytest.raises(ImportError, match=r"ai-houkai\[langchain\]"):
            import_module("ai_houkai.integrations.langchain")
