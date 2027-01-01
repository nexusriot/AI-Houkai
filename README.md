# AI-Houkai — Agent Memory System

A long-term memory system for AI agents backed by **ChromaDB** and
exposed over **MCP**. Agents can remember, recall, and forget information
across sessions — with automatic decay of stale memories and periodic
reflection that condenses experience into knowledge.

<p align="center" width="100%">
    <img width="70%" src="https://raw.githubusercontent.com/nexusriot/AI-Houkai/main/logo.png">
</p>

## Install

```bash
pipx install "ai-houkai[local,cli]"   # local embeddings (offline) + houkai CLI
```

`[local]` bundles the sentence-transformers model (pulls torch). Without it,
point the store at a hosted embedder, e.g.
`export AI_HOUKAI_EMBEDDER=ollama:nomic-embed-text`.

## Connect an agent (MCP)

```bash
claude mcp add ai-houkai -- ai-houkai-mcp      # Claude Code
ai-houkai-install-cursor --install             # Cursor
ai-houkai-install-opencode --install           # OpenCode
```

With `--hooks`, all three installers (`ai-houkai-install-claude-code` is the first)
also save a checkpoint as you work and open each session with what matters
([details](https://github.com/nexusriot/AI-Houkai/blob/main/docs/CONFIGURING.md#session-hooks)).

Optional environment for the server:

| Variable | Default |
|---|---|
| `AI_HOUKAI_PATH` | `./.chroma` |
| `AI_HOUKAI_COLLECTION` | `ai_houkai` |

## Use it

```bash
houkai remember "Never push directly to main" --type procedural
houkai recall "git workflow" -k 3
houkai ingest notes.md                            # repeat it: only changes are written
houkai fact assert gateway status deprecated      # ends the previous status
houkai backup                                     # every collection, checksummed
houkai remember "retries stop at 5" -a net.py:40  # tied to code: houkai verify says when it changed
houkai sync /mnt/nas/houkai                       # the same memories on every machine
```

```python
from ai_houkai.memory_system import MemoryStore

store = MemoryStore()                       # persists to ./.chroma (the CLI defaults to ~/.ai_houkai/.chroma)
store.remember("Python's GIL blocks CPU parallelism", type="semantic")
for mem, score in store.recall("parallel execution", k=3):
    print(f"{score:.3f}  {mem.text}")
```

## Documentation

- [docs/CONFIGURING.md](https://github.com/nexusriot/AI-Houkai/blob/main/docs/CONFIGURING.md) — install options, embedders,
  config file, MCP clients, HTTP server, maintenance, CLI and library reference
- [docs/DESIGN.md](https://github.com/nexusriot/AI-Houkai/blob/main/docs/DESIGN.md) — architecture, internals, feature matrix, tests

## License

See [LICENSE](https://github.com/nexusriot/AI-Houkai/blob/main/LICENSE).
