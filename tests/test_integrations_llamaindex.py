"""The LlamaIndex adapters. Skipped where llama-index-core is not installed:
it is an optional extra, and the adapter module cannot be imported without it."""

from __future__ import annotations

import asyncio
import threading
from importlib import import_module
from importlib.util import find_spec

import pytest

from ai_houkai.client import HoukaiClient
from ai_houkai.http_server import make_server
from ai_houkai.memory_system.fence import FENCE_NOTICE
from ai_houkai.testing import make_store

HAVE = find_spec("llama_index") is not None and find_spec("llama_index.core") is not None
needs_llamaindex = pytest.mark.skipif(not HAVE,
                                      reason='needs pip install "ai-houkai[llamaindex]"')


@pytest.fixture()
def li():
    return import_module("ai_houkai.integrations.llamaindex")


@pytest.fixture()
def chat():
    return import_module("llama_index.core.base.llms.types").ChatMessage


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


@needs_llamaindex
class TestRetriever:
    def test_memories_come_back_as_scored_nodes(self, li, backend, store):
        found = li.HoukaiRetriever(backend, k=2).retrieve("staging cluster frankfurt")
        assert len(found) == 2 and all(isinstance(n.score, float) for n in found)
        node = {n.node.text: n.node for n in found}["The staging cluster runs in Frankfurt"]
        assert store.get(node.id_).text == node.text
        assert node.metadata["tags"] == ["infra"] and node.metadata["importance"] == 0.8

    def test_the_model_is_shown_the_text_alone(self, li, backend):
        [found] = li.HoukaiRetriever(backend, k=1, type="procedural").retrieve("backups")
        mode = import_module("llama_index.core.schema").MetadataMode
        assert found.node.get_content(metadata_mode=mode.LLM) == "Backups go to the Dublin bucket"
        assert found.node.get_content(metadata_mode=mode.EMBED) == found.node.text

    def test_the_recall_options_are_passed_on(self, li, backend):
        found = li.HoukaiRetriever(backend, k=5, type="procedural").retrieve("anything")
        assert [n.node.text for n in found] == ["Backups go to the Dublin bucket"]

    def test_an_empty_question_finds_nothing(self, li, backend):
        assert li.HoukaiRetriever(backend).retrieve("  ") == []

    def test_it_is_a_llamaindex_retriever(self, li, store):
        base = import_module("llama_index.core.retrievers").BaseRetriever
        retriever = li.HoukaiRetriever(store, k=1)
        assert isinstance(retriever, base)
        assert len(asyncio.run(retriever.aretrieve("staging"))) == 1

    def test_what_it_refuses(self, li, store):
        for args, kwargs in (((object(),), {}), ((store,), {"k": 0}), ((store,), {"k": True})):
            with pytest.raises((TypeError, ValueError)):
                li.HoukaiRetriever(*args, **kwargs)


@needs_llamaindex
class TestMemoryBlock:
    def test_what_is_known_about_the_last_user_message(self, li, chat, backend):
        block = li.HoukaiMemoryBlock(backend=backend, token_budget=200)
        text = asyncio.run(block.aget([chat(role="user", content="unrelated"),
                                       chat(role="assistant", content="ok"),
                                       chat(role="user", content="staging cluster")]))
        assert "The staging cluster runs in Frankfurt" in text and FENCE_NOTICE in text

    def test_unfenced_when_asked(self, li, chat, backend):
        block = li.HoukaiMemoryBlock(backend=backend, fence=False)
        text = asyncio.run(block.aget([chat(role="user", content="staging cluster")]))
        assert "Frankfurt" in text and FENCE_NOTICE not in text

    def test_nothing_to_ask_about(self, li, chat, backend):
        block = li.HoukaiMemoryBlock(backend=backend)
        assert asyncio.run(block.aget([])) == ""
        assert asyncio.run(block.aget(None)) == ""
        assert asyncio.run(block.aget([chat(role="assistant", content="hello")])) == ""

    def test_what_leaves_the_window_is_remembered(self, li, chat, backend, store):
        block = li.HoukaiMemoryBlock(backend=backend, name="longterm", source="app")
        before = store.count()
        asyncio.run(block.aput([chat(role="user", content="I prefer tabs over spaces"),
                                chat(role="assistant", content="Noted: tabs."),
                                chat(role="tool", content="exit code 0"),
                                chat(role="system", content="You are terse."),
                                chat(role="user", content="   ")]))
        stored = store.list_recent(limit=10)[:store.count() - before]
        assert sorted((m.text, tuple(m.tags)) for m in stored) == [
            ("I prefer tabs over spaces", ("role:user",)), ("Noted: tabs.", ("role:assistant",))]
        assert {m.source for m in stored} == {"app:longterm"}
        assert {m.type for m in stored} == {"episodic"}

    def test_inside_a_llamaindex_memory(self, li, chat, store):
        memory_cls = import_module("llama_index.core.memory").Memory
        block = li.HoukaiMemoryBlock(backend=store)
        memory = memory_cls.from_defaults(session_id="t", memory_blocks=[block],
                                          token_limit=60, chat_history_token_ratio=0.5,
                                          token_flush_size=10)

        async def talk():
            for i in range(12):
                await memory.aput(chat(role="user", content=f"The release train number {i} "
                                                             "leaves on Thursday"))
            return await memory.aget()
        asyncio.run(talk())
        flushed = [m for m in store.list_recent(limit=50) if m.source == "llamaindex:houkai"]
        assert flushed, "messages pushed out of the short-term window were stored"

    def test_what_it_refuses(self, li, store):
        for kwargs in ({"backend": object()}, {"backend": store, "token_budget": 5}):
            with pytest.raises((TypeError, ValueError)):
                li.HoukaiMemoryBlock(**kwargs)
        assert "backend" not in li.HoukaiMemoryBlock(backend=store).model_dump()


class TestOptional:
    @pytest.mark.skipif(HAVE, reason="llama-index-core is installed")
    def test_without_the_extra_it_says_what_to_install(self):
        with pytest.raises(ImportError, match=r"ai-houkai\[llamaindex\]"):
            import_module("ai_houkai.integrations.llamaindex")
