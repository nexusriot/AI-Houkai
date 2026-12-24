"""Adapters to other frameworks, each behind an optional extra.

    pip install "ai-houkai[langchain]"     ai_houkai.integrations.langchain
    pip install "ai-houkai[llamaindex]"    ai_houkai.integrations.llamaindex

Nothing here is imported by the rest of the package, so the core dependencies
stay what they are. An adapter works over a :class:`MemoryStore` in this
process or a :class:`HoukaiClient` talking to a server.
"""
