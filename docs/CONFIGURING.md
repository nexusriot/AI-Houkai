# Configuring AI-Houkai

The detailed guide: installation options, embedders, the config file and
environment variables, wiring up MCP clients, the HTTP server, decay,
reflection and scheduled maintenance, plus a full CLI and library reference.
For the minimal setup see the [README](../README.md); for internals see
[DESIGN.md](DESIGN.md).

## Contents

- [Install](#install)
- [Embedding backends](#embedding-backends)
- [Config file](#config-file)
- [Environment variables](#environment-variables)
- [MCP clients](#mcp-clients)
- [HTTP / REST server](#http--rest-server)
- [Session hooks](#session-hooks)
- [Read-only mode and tool profiles](#read-only-mode-and-tool-profiles)
- [A cap on the number of memories](#a-cap-on-the-number-of-memories)
- [Decay](#decay)
- [Reflection](#reflection)
- [Scheduled maintenance](#scheduled-maintenance)
- [From other programs](#from-other-programs)
- [Privacy and compliance](#privacy-and-compliance)
- [Backup and restore](#backup-and-restore)
- [Memories tied to code](#memories-tied-to-code)
- [Sync between machines](#sync-between-machines)
- [Library usage](#library-usage)
- [CLI reference — `houkai`](#cli-reference--houkai)
- [Retrieval evaluation](#retrieval-evaluation)
- [Full-corpus lexical recall](#full-corpus-lexical-recall)
- [Examples](#examples)

## Install

Modern Linux distros protect the system Python (PEP 668).  Pick whichever
approach fits your workflow — none requires `--break-system-packages`.

> **Pick an embedder.** The core install is deliberately light: it carries
> ChromaDB and the MCP SDK, but **not** the local sentence-transformers model,
> because that pulls torch (~2 GB installed). Add `[local]` for the batteries-
> included local model, or point the store at a hosted embedder — see
> [Embedding backends](#embedding-backends).
>
> ```bash
> pip install "ai-houkai[local]"    # local model, no API key, fully offline
> pip install ai-houkai             # bring your own embedder (see below)
> ```

### Virtual environment (recommended for development)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install "ai-houkai[local]"
```

### pipx (recommended for the MCP server / CLI tool)

`pipx` installs CLI tools into isolated venvs and puts the script on your
PATH automatically — no activation step needed.

```bash
sudo apt install pipx            # or: pip install --user pipx
pipx ensurepath                  # adds ~/.local/bin to PATH (one-time)

pipx install "ai-houkai[local]"
ai-houkai-mcp                    # available everywhere
```

### uv (fastest, modern)

```bash
curl -Lsf https://astral.sh/uv/install.sh | sh   # one-time install

uv venv && uv pip install "ai-houkai[local]"      # project venv
# or run a script without a persistent install:
uv run --with "ai-houkai[local]" python examples/pip_package_example.py
```

### Extras

```bash
pip install "ai-houkai[local]"    # + local sentence-transformers embeddings
pip install "ai-houkai[claude]"   # + Anthropic SDK (reflection summarizer)
pip install "ai-houkai[openai]"   # + OpenAI SDK (reflection summarizer)
pip install "ai-houkai[cli]"      # + houkai terminal CLI (typer + rich)
pip install "ai-houkai[tui]"      # + houkai tui memory browser (textual)
pip install "ai-houkai[crypto]"   # + optional encryption of the journal and exports
pip install "ai-houkai[langchain]"   # + LangChain retriever and chat history
pip install "ai-houkai[llamaindex]"  # + LlamaIndex retriever and memory block
pip install "ai-houkai[all]"      # local model + all providers + CLI + TUI
pip install "ai-houkai[dev]"      # everything above + pytest
pip install "ai-houkai[test]"     # pytest + CLI, no torch — the fast suite
```

> With `[local]`, the embedding model (`all-MiniLM-L6-v2`) downloads
> automatically on first use (~90 MB) and everything runs offline — no API key
> required for the memory layer itself. Note that `[openai]` is only needed for
> the OpenAI *summarizer*; the OpenAI-compatible **embedder** in
> `ai_houkai.embed` is stdlib-only and needs no SDK.

## Embedding backends

The store resolves its embedder in this order — most explicit first:

```python
from ai_houkai.embed import OpenAICompatibleEmbedder
from ai_houkai.memory_system import MemoryStore

# 1. an injected callable — anything fn(list[str]) -> list[list[float]]
store = MemoryStore(embedding_function=OpenAICompatibleEmbedder(
    api_key=os.environ["OPENAI_API_KEY"], model="text-embedding-3-small"))
```

```bash
# 2. AI_HOUKAI_EMBEDDER=provider:model — moves an existing deployment onto a
#    hosted embedder without touching any call site.
export AI_HOUKAI_EMBEDDER=ollama:nomic-embed-text
export AI_HOUKAI_EMBEDDER=openai:text-embedding-3-small
export AI_HOUKAI_EMBEDDER=digitalocean:gte-large-en-v1.5
export AI_HOUKAI_EMBEDDER=local:all-MiniLM-L6-v2     # 3. the default
```

Credentials come from the environment (`AI_HOUKAI_EMBED_API_KEY`, falling back
to `OPENAI_API_KEY` / `DIGITALOCEAN_API_KEY`), never from the spec string, so a
spec is safe to put in a config file or a process listing.
`AI_HOUKAI_EMBED_BASE_URL` overrides the endpoint — that is how you point at
vLLM, llama.cpp's OpenAI-compat server, or any other compatible service, with
or without a trailing `/v1`.

> **Changing the embedding model changes the vector space.** Vectors written by
> one model are meaningless to another. The store records which model wrote its
> vectors and refuses to recall or write under a different one, even one of the
> same width. Re-embed with `houkai rebuild-vectors` when switching, or set
> `AI_HOUKAI_ALLOW_EMBEDDER_MISMATCH=1` if you know the two are the same model
> under another name. `houkai doctor` reports the backend actually in use, not just the
> configured local model name.

## Config file

`~/.config/ai_houkai/config.toml` — every key is optional. The CLI, the
maintenance daemon and `houkai reflect` read it; command-line flags and
environment variables override it.

```toml
store_path          = "~/.ai_houkai/.chroma"
collection          = "ai_houkai"
default_type        = "semantic"
default_importance  = 0.5        # or "auto" — heuristic scoring per memory
editor              = "nvim"
auto_entities       = false      # record the names each new memory mentions
feedback_log_queries = false     # true: keep the question with each feedback
corecall            = false      # true: count which memories are recalled together
# answer_threshold  = 0.5        # confidence from which a question counts as answered; unset: known for the default model only
gap_resolve         = false      # experimental. true: close a known gap when its answer is stored (or the similarity: 0.65)
gap_on_miss         = false      # experimental. true: open a known gap when a recall shows nothing close (or the similarity: 0.3)
implicit_feedback   = false      # experimental. true: weak feedback from what an agent does with what it recalled
privacy             = "off"      # "tag": mark memories holding personal data; "redact": store placeholders
# pii_kinds         = ["email", "phone", "card", "iban", "ssn", "secret"]   # add "ip" if wanted
# key_file          = "~/.ai_houkai/key"   # encrypt the journal and exports with the key in this file
# code_root           = "~/src/app"   # the repository anchors are checked in; the CLI takes the current one

[sync]                           # see "Sync between machines" below
# dir = "/mnt/nas/houkai"        # unset = no sync on maintenance ticks

[quota]                          # see "A cap on the number of memories" below
max_memories  = 0                # 0 = no cap
policy        = "reject"         # or "decay" / "lru": make room instead
headroom      = 0.9              # make room down to this share of the cap
protect_types = ["procedural"]

[maintenance]                    # see "Scheduled maintenance" below
decay_every    = "24h"
reflect_every  = "7d"
trash_ttl_days = 30              # drop trash entries older than this (0 = keep)
# backup_every = "24h"           # unset = no scheduled backups
backup_keep    = 7               # scheduled backups to keep per store
backup_dir     = "~/.ai_houkai/backups"

[maintenance.reflect]
summarizer = "ollama:llama3.1"   # optional; default extractive (no LLM)

[maintenance.autolink]
apply = false                    # true: link memories sharing names, unreviewed

[hooks]                          # see "Session hooks" below
save_interval     = 15
ingest_transcript = false
distill           = "off"

[llm]                            # topics, cards, fact normalisation, distilling
model          = "ollama:llama3.1"
allow_external = false           # true: memory text may leave this machine
```

Two optional files extend the shipped tables:
`~/.config/ai_houkai/fact_predicates.json` adds or overrides fact predicates
(`{"reports_to": {"single_valued": true}}`), and `~/.ai_houkai/identity.md` is a
short text about you that opens every wake-up block.

## Environment variables

| Variable | Used by | Default / meaning |
|---|---|---|
| `AI_HOUKAI_PATH` | CLI, MCP, HTTP, examples | store directory. Unset: `./.chroma` for the MCP/HTTP servers and the library, `~/.ai_houkai/.chroma` (or `store_path` in config.toml) for the CLI |
| `AI_HOUKAI_COLLECTION` | CLI, MCP, HTTP | collection name (`ai_houkai`) |
| `AI_HOUKAI_EMBEDDER` | store | `provider:model` embedder spec (`local:all-MiniLM-L6-v2`) |
| `AI_HOUKAI_EMBED_API_KEY` | store | embedder API key (falls back to `OPENAI_API_KEY` / `DIGITALOCEAN_API_KEY`) |
| `AI_HOUKAI_EMBED_BASE_URL` | store | override the embedder endpoint (vLLM, llama.cpp, …) |
| `AI_HOUKAI_AUTO_IMPORTANCE` | MCP | `1` → heuristically score `remember` calls that omit `importance` |
| `AI_HOUKAI_AUTO_ENTITIES` | CLI, MCP, HTTP | `1` → record the names each new memory mentions |
| `AI_HOUKAI_MAX_MEMORIES` | CLI, MCP, HTTP | cap on the collection; `0` or unset = none |
| `AI_HOUKAI_QUOTA_POLICY` | CLI, MCP, HTTP | at the cap: `reject` (default), `decay` or `lru` |
| `AI_HOUKAI_PRIVACY` | CLI, MCP, HTTP, hooks | `off` (default), `tag` or `redact`: what to do about personal data in what is stored |
| `AI_HOUKAI_PII_KINDS` | CLI, MCP, HTTP | comma-separated kinds to look for instead of the defaults |
| `AI_HOUKAI_KEY` / `AI_HOUKAI_KEY_FILE` | CLI, MCP, HTTP | the encryption key, or a file whose first line is the key; needs the `crypto` extra |
| `AI_HOUKAI_CODE_ROOT` | CLI, MCP, HTTP | the repository that memories tied to code are checked in. Unset: the current directory for the CLI, the repository it was started in for MCP, none for HTTP |
| `AI_HOUKAI_SYNC_DIR` | CLI, MCP, HTTP, maintenance | the folder `sync` uses when none is named |
| `AI_HOUKAI_NOTIFY_INTERVAL` | MCP | seconds between looks at the change feed while a client is subscribed to a resource (default `1`); `0` switches the notifications off |
| `AI_HOUKAI_CORECALL` | CLI, MCP, HTTP | `1` → count which memories recalls return together, for `houkai links suggest --corecall` |
| `AI_HOUKAI_GAP_RESOLVE` | CLI, MCP, HTTP | experimental. `1` → close a known gap when a memory that close to its question is stored; a number sets the similarity (default `0.65`) |
| `AI_HOUKAI_ANSWER_THRESHOLD` | CLI, MCP, HTTP | confidence (0 to 1) from which a question counts as answered. Unset: `0.5` with the default model, none with another (see [Does the store know?](#does-the-store-know)) |
| `AI_HOUKAI_GAP_ON_MISS` | CLI, MCP, HTTP | experimental. `1` → open a known gap when a recall shows nothing that close to what was asked; a number sets the similarity (default `0.3`) |
| `AI_HOUKAI_IMPLICIT_FEEDBACK` | CLI, MCP, HTTP | experimental. `1` → draw weak feedback from what an agent does with recalled memories |
| `AI_HOUKAI_FEEDBACK_LOG_QUERIES` | CLI, MCP, HTTP | `1` → keep the question with each feedback, for `houkai eval harvest` |
| `AI_HOUKAI_ALLOW_EMBEDDER_MISMATCH` | store | `1` → use vectors recorded under another model name |
| `AI_HOUKAI_SANITIZE_QUERY` | MCP, HTTP | `0` → search for an over-long query as given instead of the question in it |
| `AI_HOUKAI_READ_ONLY` | MCP, HTTP | `1` → offer only operations that change nothing |
| `AI_HOUKAI_MCP_PROFILE` | MCP | `full` (default), `standard` or `core` |
| `AI_HOUKAI_LLM` | CLI | model for topics, cards and fact normalisation, e.g. `ollama:llama3.1` |
| `AI_HOUKAI_DEBUG` | CLI | `1` → show the traceback of a failure instead of one line |
| `AI_HOUKAI_SPOOL` | hooks, servers, CLI | directory of the hook queue (`~/.ai_houkai/spool`) |
| `AI_HOUKAI_SUMMARIZER` | MCP, maintenance | reflection summarizer spec, e.g. `ollama:llama3.1` |
| `AI_HOUKAI_HTTP_HOST` / `AI_HOUKAI_HTTP_PORT` | `ai-houkai-serve` | bind address (`127.0.0.1`) / port |
| `AI_HOUKAI_HTTP_TOKEN` | HTTP server | bearer token; required for `/export` / `/import` |
| `AI_HOUKAI_READY_TIMEOUT` | HTTP server | seconds `/ready` waits for the embedder before answering 503 (`5`) |
| `AI_HOUKAI_OWNER_ID` / `AI_HOUKAI_AGENT_ID` / `AI_HOUKAI_SESSION_ID` | CLI, MCP, HTTP | the scope the process works in: it stamps what it writes and sees only what matches (see *Scopes*) |
| `NO_COLOR` | CLI | `1` disables colour in rich output |

## MCP clients

The MCP server exposes the memory store to any MCP client.

```bash
ai-houkai-mcp
# or: python -m ai_houkai.mcp_server.server
```

Exposed tools (64):

- **Core** — `remember` · `remember_many` · `get` · `edit` · `recall` · `recall_pack` · `auto_context` · `forget` · `purge_expired` · `list_recent` · `stats` · `metrics`
- **Linking & graph** — `link` · `unlink` · `neighbors` · `subgraph` · `find_path`
- **Conflicts & lifecycle** — `find_conflicts` · `supersede` · `restore` · `merge` · `versions`
- **Tags** — `list_tags` · `rename_tag` · `merge_tags` · `delete_tag`
- **Trash** — `trash` · `trash_list` · `trash_restore` · `trash_purge`
- **History** — `history` · `state_at` · `get_at`
- **Maintenance & audit** — `maintenance_tick` · `journal_tail` · `changes` · `undo` · `nuke` · `export` · `import` · `backup` · `compact_journal`
- **Privacy** — `pii_scan` · `erase_scope`
- **Sources** — `ingest` · `list_sources` · `forget_source`
- **Sessions** — `checkpoint` · `diary_write` · `diary_read` · `wakeup` · `spool_status`
- **Automatic links** — `suggest_links` · `apply_links`
- **Facts** — `fact_assert` · `fact_retract` · `fact_query` · `fact_timeline`
- **Diagnostics** — `ready` · `eval_recall`
- **Feedback** — `feedback`
- **Known gaps** — `gap_open` · `gap_list` · `gap_resolve`

Clients that support them are also offered:

- **Resources (4)** — `houkai://wakeup` · `houkai://pinned` · `houkai://recent` ·
  `houkai://stats`
- **Resource templates (3)** — `houkai://memory/{id}` · `houkai://diary/{agent}` ·
  `houkai://facts/{subject}`
- **Prompts (6)** — `recall-first` · `checkpoint-session` · `remember-decision` ·
  `what-do-you-know` · `review-conflicts` · `curate-topic`

A resource is read without counting as a use of the memories in it. A prompt is
a ready-made request that tells the agent which tools to call.

`recall` and `recall_pack` expose the full ranking surface — `fusion`,
`diversity`, `dedup_threshold`, `min_cosine`, `graph`, `lexical_index`,
`min_confidence`, `min_trust`, `touch` and the flat `expand_*` graph-walk knobs, and
`preset` for a tested set of them by name (see *Presets*). (The knobs were
library- and HTTP-only until recently: an MCP client could not reach RRF, MMR,
dedup, the relevance gate or graph fusion at all, which is the drift
`parity.json` now guards against.)

`remember` accepts a TTL (`ttl_seconds`/`expires_at`) and `edit` accepts
`expires_at`. Both take `pinned`, `trust`, `valid_from` and `valid_until`;
`remember` also takes `idempotent`, and `recall`/`recall_pack` take `as_of`.
`history`/`state_at`/`get_at` replay the audit journal for point-in-time
queries; `metrics` reports op counters + recall latency percentiles;
`eval_recall` scores a gold set read-only; `nuke` is guarded behind
`confirm="DELETE ALL"`.

`auto_context` fans out recall over several angles extracted from a task
description, dedupes by id, and packs the result within a token budget.

`edit` updates a memory in place — same id, links, and access history;
the text is re-embedded only when it changed. The change is journaled and
reversible, so agents should `edit` to fix or refine a stored fact instead
of a `forget` + `remember` round-trip (which would discard the graph).
Omitted fields stay unchanged; pass `clear_source=true` to remove the
provenance string (a `source` of `null` means "leave unchanged").

### Claude Code

```bash
# Option A — one-liner (recommended)
claude mcp add ai-houkai -- ai-houkai-mcp

# Option B — installer console script (after `pip install ai-houkai`)
ai-houkai-install-claude-code --install
ai-houkai-install-claude-code --install --hooks          # + session hooks
ai-houkai-install-claude-code --install --profile core   # fewer, smaller tools
ai-houkai-install-claude-code --verify
ai-houkai-install-claude-code --claudemd

# Option C — auto-register via the example script
python examples/06_claude_code.py --install

# Option D — preview the config block
python examples/06_claude_code.py

# Smoke-test
python examples/06_claude_code.py --verify

# Simulated coding session
python examples/06_claude_code.py --demo

# Print a CLAUDE.md snippet that teaches Claude how to use memory
python examples/06_claude_code.py --claudemd
```

The installer registers through `claude mcp add --scope user` (Claude Code
reads MCP servers from `~/.claude.json` / a project's `.mcp.json`, **not**
`settings.json`); when the `claude` CLI is not on PATH it merges this block
into `~/.claude.json` directly:

```json
{
  "mcpServers": {
    "ai-houkai": {
      "type": "stdio",
      "command": "ai-houkai-mcp",
      "args": [],
      "env": {
        "AI_HOUKAI_PATH": "~/.ai_houkai/.chroma",
        "AI_HOUKAI_COLLECTION": "claude_code"
      }
    }
  }
}
```

The install logic lives in the reusable `ai_houkai.installers.claude_code`
module — drop it into your own scripts:

```python
from ai_houkai.installers import ClaudeCodeInstaller

ClaudeCodeInstaller(memory_path="~/.ai_houkai/.chroma").install()
```

Manual registration (`~/.claude.json` user scope, or a project `.mcp.json`):

```json
{
  "mcpServers": {
    "ai-houkai": {
      "type": "stdio",
      "command": "ai-houkai-mcp",
      "args": [],
      "env": { "AI_HOUKAI_PATH": "/your/memory/path" }
    }
  }
}
```

#### Recommended CLAUDE.md addition

Add the following to your project's `CLAUDE.md` so Claude Code knows when and
how to use memory tools (run `ai-houkai-install-claude-code --claudemd`
or `python examples/06_claude_code.py --claudemd` to generate it):

```markdown
## Memory (AI-Houkai MCP)

- **remember** — store conventions, decisions, preferences; tag `project:<directory name>` what holds only here
- **recall** — search before starting any task; pass `project="<directory name>"`
- **edit** — update a memory in place (keeps id, links, history)
- **forget** — remove outdated facts

| Situation | Action |
|---|---|
| User states a convention | `remember` with `type="procedural"` |
| A stored fact is outdated or has a typo | `edit` it in place |
| User corrects you | `remember` correction, `forget` old fact |
| Starting a new task | `recall` relevant context first |
```

### Claude Desktop

Auto-installs the MCP server into Claude Desktop's config.

```bash
python examples/03_claude_desktop.py            # preview config
python examples/03_claude_desktop.py --install  # write config
python examples/03_claude_desktop.py --demo     # simulated session
```

### Cursor

Config path: `~/.cursor/mcp.json`, or `--project` for `./.cursor/mcp.json`

```bash
ai-houkai-install-cursor --install      # patch ~/.cursor/mcp.json
ai-houkai-install-cursor --install --hooks   # + session hooks in ~/.cursor/hooks.json
ai-houkai-install-cursor --verify       # smoke-test the server + registration
ai-houkai-install-cursor --rule         # print a .cursor/rules/*.mdc snippet
ai-houkai-install-cursor                # preview the JSON block (no write)
```

Cursor uses the same `mcpServers` schema as Claude. The written block:

```json
{
  "mcpServers": {
    "ai-houkai": {
      "command": "ai-houkai-mcp",
      "env": {
        "AI_HOUKAI_PATH": "~/.ai_houkai/.chroma",
        "AI_HOUKAI_COLLECTION": "cursor"
      }
    }
  }
}
```

After installing, reload Cursor and confirm under **Settings → MCP**. Drop the
`--rule` output into `.cursor/rules/ai-houkai-memory.mdc` so the agent knows
when to call the memory tools.

### OpenCode

Config path: `~/.config/opencode/opencode.json`, or `--project` for
`./opencode.json`.

```bash
ai-houkai-install-opencode --install    # patch ~/.config/opencode/opencode.json
ai-houkai-install-opencode --install --hooks # + a plugin for session hooks
ai-houkai-install-opencode --verify     # smoke-test the server + registration
ai-houkai-install-opencode --agents     # print an AGENTS.md snippet
ai-houkai-install-opencode              # preview the JSON block (no write)
```

OpenCode uses its own `mcp` schema (note the `command` array and `environment`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "ai-houkai": {
      "type": "local",
      "command": ["ai-houkai-mcp"],
      "enabled": true,
      "environment": {
        "AI_HOUKAI_PATH": "~/.ai_houkai/.chroma",
        "AI_HOUKAI_COLLECTION": "opencode"
      }
    }
  }
}
```

Restart OpenCode after installing. Append the `--agents` output to your
project (or global `~/.config/opencode/`) `AGENTS.md` to teach the agent the
memory workflow.

Both installers are reusable library classes, mirroring `ClaudeCodeInstaller`:

```python
from ai_houkai.installers import CursorInstaller, OpenCodeInstaller

CursorInstaller(memory_path="~/.ai_houkai/.chroma").install()
OpenCodeInstaller(memory_path="~/.ai_houkai/.chroma", settings_path="opencode.json").install()
```

## HTTP / REST server

For web apps, shell scripts, n8n flows or any non-MCP agent, `houkai serve`
exposes the same store over a small JSON HTTP API. It is **standard-library
only** — no extra dependency beyond the core memory layer.

```bash
houkai serve --port 8077                 # uses the --store / --collection in effect
# or, dependency-free console script driven by env vars:
AI_HOUKAI_HTTP_PORT=8077 ai-houkai-serve
```

```bash
curl -s localhost:8077/health
curl -s localhost:8077/metrics
curl -s 'localhost:8077/metrics?format=prometheus'   # text format, for a scraper
curl -s localhost:8077/recall?query=auth -H 'X-Houkai-Owner: alice'   # one owner's memories
curl -s 'localhost:8077/recall?query=auth&k=3&since=7d&source=git&explain=true'
curl -s localhost:8077/memories -d '{"text":"session token","type":"semantic","ttl_seconds":3600}'
curl -s localhost:8077/recall_pack -d '{"query":"deploy","token_budget":500}'
curl -s "localhost:8077/state_at?ts=7d"          # store as it was a week ago
curl -s -X POST localhost:8077/purge_expired -d '{"dry_run":true}'
curl -s -X PATCH localhost:8077/memories/<id> -d '{"importance":0.9}'
curl -s localhost:8077/tags                       # tag usage counts
curl -s localhost:8077/trash                      # recoverable deletes
curl -s -X POST localhost:8077/undo -d '{}'       # reverse the last mutation
```

**Auth:** pass `--token <secret>` (or set `AI_HOUKAI_HTTP_TOKEN`) and every
request must carry `Authorization: Bearer <secret>`; `/health` and `/ready`
stay open for liveness/readiness probes. `/ready` answers 503 when the embedder
has not replied within `AI_HOUKAI_READY_TIMEOUT` seconds (default 5). The server binds `127.0.0.1` by default — set `--host 0.0.0.0`
(or `AI_HOUKAI_HTTP_HOST`) only behind a trusted network or reverse proxy.

**Scopes:** one collection can hold the memories of many users and agents. A
request with `X-Houkai-Owner`, `X-Houkai-Agent` or `X-Houkai-Session` works
inside that scope: what it stores is stamped, and it reads, edits and deletes
only rows carrying every value it named. Rows stored without a scope are seen
only by requests without one. A server started with `AI_HOUKAI_OWNER_ID` (or
the agent and session variables) is confined to that scope, and a header may
narrow it but not change it (400). The MCP server takes its scope from the
same variables and has no per-call form. On the CLI: `houkai --owner alice
--agent planner recall "…"`. In a scope, a quota cap counts that scope's rows,
the same source name is a separate source, and whole-store operations (backup,
import, rebuilding vectors) are refused. **A scope separates; it does not
authenticate**: whoever holds the token can name any owner, so let the service
in front of the server set these headers. Values are plain strings of up to 256
characters.

**Prometheus:** point a scrape job at `/metrics?format=prometheus` (send the
bearer token if one is set). It reports calls per operation, recall latency
quantiles over the last 1024 recalls, time per recall stage, and quota figures
when a cap is set; durations are in seconds. Nothing has to be installed.

**Browser protection:** requests that carry an `Origin` header (i.e. come
from a web page) are refused with 403, so a site you visit cannot drive a
local server with a no-preflight cross-origin POST. Without a token, the
`Host` header must also be an IP address or `localhost` (DNS-rebinding
protection); behind a reverse proxy that forwards a named `Host`, configure a
token. API clients (curl, SDKs, agents) are unaffected.

The full endpoint list, validation rules and hardening notes are in
[DESIGN.md §20](DESIGN.md#20-http--rest-api).

## Session hooks

Hooks save and offer memory without the agent having to remember to. They are
opt-in, for Claude Code, Cursor and OpenCode:

```bash
ai-houkai-install-claude-code --install --hooks
ai-houkai-install-cursor      --install --hooks
ai-houkai-install-opencode    --install --hooks
```

`--remove-hooks` takes them out again. Your other hooks and settings are kept.

| Client | Written to | With `--project` | Another file |
|---|---|---|---|
| Claude Code | `~/.claude/settings.json` | `.claude/settings.json` | `--settings PATH` |
| Cursor | `~/.cursor/hooks.json` | `.cursor/hooks.json` | `--hooks-path PATH` |
| OpenCode | `~/.config/opencode/plugins/ai-houkai.js` | `.opencode/plugins/ai-houkai.js` | `--hooks-path PATH` |

What differs between them:

- **Cursor** passes context to the agent only at session start, and only up to
  10,000 characters of it. Cloud agents and other modes that do not run local
  hooks save nothing; ask the agent to call `checkpoint` there.
- **OpenCode** has no hook commands, so the installer writes a small plugin
  (for OpenCode 1 and 2) that runs the same `ai-houkai-hook`. It leaves
  subagent sessions alone. The installer refuses to overwrite a file of that
  name it did not write.
- **`ingest_transcript`** and **`distill`** work with Claude Code only. The other
  two do not hand over a transcript file; the settings are ignored there and the
  log says so once.

| Moment | Effect |
|---|---|
| Every 15 of your messages, before compaction, at session end | A checkpoint in the diary: project, session, your latest requests |
| Session start | A short block with your identity, standing instructions, strongest knowledge and the last session of this project |

The project is the name of the directory the session runs in, in lower case
(`/work/My App` is `my-app`). Memories tagged `project:<name>` for other projects
only are left out; those tagged for none are shown everywhere.

For Cursor and OpenCode, your latest requests are kept, with known credential
shapes redacted, in `~/.ai_houkai/` until the next checkpoint.

The hook only drops a file into a queue. A running MCP or HTTP server, the
maintenance tick or `houkai spool drain` files it. Unattended filing needs
`flock`, so on Windows run `houkai spool drain --force` yourself. A failing hook
never interrupts the session; it writes to `~/.ai_houkai/hooks.log`.

```toml
[hooks]
enabled             = true
save_interval       = 15      # your messages between checkpoints
checkpoint          = true
ingest_transcript   = false   # true: also store the conversation itself
distill             = "off"   # "plan" or "apply": facts from each finished session
wakeup              = true
wakeup_token_budget = 400
wakeup_max_age_days = 7
toast               = false   # say when a checkpoint was saved, or plans wait
agent               = ""      # diary name; empty = the client's name
spool_interval      = 30      # seconds between a server's passes
```

> **`ingest_transcript = true` stores what you and the agent wrote.** Known
> credential shapes are redacted first, but that is pattern matching, not a
> guarantee.

```bash
houkai spool status          # waiting, failed, and who will file them
houkai spool drain
houkai spool retry-failed
houkai wakeup --project my-app   # what the next session there will be shown
houkai diary read claude-code -n 5
```

### Facts from each finished session

With `distill` on, a language model reads each session when it ends and picks
out the few facts worth keeping. It is off by default and needs a model:

```toml
[hooks]
distill = "plan"             # "apply" writes the facts without asking you

[llm]
model = "ollama:llama3.1"    # on this machine; see below for one elsewhere
```

`"plan"` writes nothing to the store. It leaves a plan per session for you to
look at, at your leisure:

```bash
houkai distill list              # what waits: session age, project, what it would do
houkai distill show 3f9a         # + add  ~ update  & merge  = known already
houkai distill apply 3f9a        # or --all, oldest first
houkai distill discard 3f9a
```

- The model runs in a background process after the session has closed. It holds
  up neither the client nor the server, however slow it is.
- A resumed session is read from where it was left. A session that teaches
  nothing new leaves no plan.
- If the model cannot be reached or none is set, sessions wait and are read when
  the next one ends, or on `houkai spool distill`. The reason is in
  `~/.ai_houkai/hooks.log`, and `houkai spool status` counts what waits.
  Sessions and plans are dropped after 30 days.
- A session is sent to a model on another machine only with
  `allow_external = true` under `[llm]`. Known credential shapes are always
  taken out first, and personal data too with `privacy = "redact"`.
- Plans are plain files under `~/.ai_houkai/spool/`, readable by you alone, and
  not encrypted even when the store is.

## Read-only mode and tool profiles

`AI_HOUKAI_READ_ONLY=1` (or `houkai serve --read-only`) hides and refuses
everything that changes the store; recall stops recording access too.

`AI_HOUKAI_MCP_PROFILE` limits what an MCP client is shown. `standard` leaves
out administration such as `nuke`, `undo`, export and import. `core` offers 13
everyday operations with their everyday parameters, at about a third of the
prompt size of `full`. The installers take `--profile`.

## A cap on the number of memories

```toml
[quota]
max_memories = 20000
policy       = "decay"
```

| Policy | At the cap |
|---|---|
| `reject` (default) | the write is refused: exit code 3, HTTP 507, an error over MCP |
| `decay` | the memories with the lowest decay score go to the trash |
| `lru` | the memories not recalled for longest go to the trash |

Expired memories go first and are deleted; superseded ones go next. Pinned
memories, `protect_types`, facts and source cards are never moved, so a write is
still refused when nothing else is left. Room is made down to `headroom` × the
cap, so not every write has to look for some.

```bash
houkai quota status
houkai quota plan               # what an eviction would remove; removes nothing
houkai quota evict --yes
houkai trash list               # what was evicted, until the trash is emptied
```

The cap is per collection. Two processes writing at once can pass it by one
batch; the next write corrects that.

## Decay

Memories fade over time based on age and importance, and — optionally — how
often they are recalled.

```
score = importance × exp(−λ × days_since_last_access) × (1 + frequency_weight × ln(1 + access_count))
                   × max(0.1, 1 + utility_weight × (2 × utility − 1))
```

Default `λ = 0.1` → half-life ≈ 7 days for a 0.5-importance memory.
`procedural` memories are protected and never pruned. `frequency_weight`
defaults to `0.0` (recency-only); raise it so frequently-recalled memories
resist decay.

```python
from ai_houkai.memory_system import MemoryStore, DecayEngine

store  = MemoryStore()
engine = DecayEngine(store, decay_rate=0.1, min_score=0.05,
                     frequency_weight=0.0)   # >0 → recall reinforcement

engine.prune(dry_run=True)   # preview
engine.prune()               # delete stale memories
```
## Reflection

Clusters of semantically similar episodic memories are condensed into a
single `semantic` summary (the Generative Agents pattern).

```python
from ai_houkai.memory_system import MemoryStore, ReflectionEngine

store  = MemoryStore()
engine = ReflectionEngine(store, similarity_threshold=0.75)

engine.clusters()                    # inspect clusters
engine.reflect(dry_run=True)         # preview
engine.reflect(consolidate=True)     # create summaries + supersede sources ("hard" deletes them)
```

By default an extractive summarizer is used (no LLM — most-important
text first, concatenated). To get real condensation, plug in an LLM
summarizer via a `provider:model` spec:

```python
from ai_houkai.memory_system import MemoryStore, ReflectionEngine, build_summarizer

store  = MemoryStore()
engine = ReflectionEngine(store, summarizer=build_summarizer("ollama:llama3.1"))
```

Supported specs:

| Spec | Backend | Requires |
|---|---|---|
| `extractive` (default) | built-in, no LLM | — |
| `ollama:llama3.1` | Ollama OpenAI-compat endpoint (stdlib HTTP, no SDK) | `OLLAMA_BASE_URL` (default `http://localhost:11434`) |
| `openai:gpt-4o-mini` | OpenAI SDK | `pip install "ai-houkai[openai]"`, `OPENAI_API_KEY` |
| `anthropic:claude-haiku-4-5` | Anthropic SDK | `pip install "ai-houkai[claude]"`, `ANTHROPIC_API_KEY` |

LLM summarizers **fall back to extractive** (with a logged warning) if
the call fails or returns empty — reflection degrades rather than
crashes when running unattended.

Configure once in `~/.config/ai_houkai/config.toml` and both
`houkai reflect` and the maintenance daemon will use it
(env override: `AI_HOUKAI_SUMMARIZER`):

```toml
[maintenance.reflect]
summarizer = "ollama:llama3.1"
```

Or pass it ad hoc on the CLI:

```bash
houkai reflect --summarizer ollama:llama3.1 --apply
```

A custom callable still works for anything else:

```python
def my_summarizer(memories):
    return call_llm("Summarise:\n" + "\n".join(m.text for m in memories))

engine = ReflectionEngine(store, summarizer=my_summarizer)
```
## Scheduled maintenance

Decay and reflection are powerful but only useful if they run regularly.
The maintenance daemon orchestrates both automatically so you never have to
think about it.

### Three usage modes

**Mode A — one-shot tick (recommended for cron)**

```bash
houkai maintenance tick
```

Run one tick synchronously: prune stale memories and (optionally) reflect.
Jobs only execute when their configured interval has elapsed since the last
run — safe to call as often as you like, and safe to call **concurrently**:
the tick cycle holds a cross-process file lock, so a cron tick racing the
daemon (or the MCP tool) serialises instead of double-running a job. This
also holds for **dry-run reflection**: a dry-run still pays for clustering
(and the LLM summarizer, if one is configured), so it advances the schedule
like a real run; only the persisted-summaries total is reserved for
`apply` runs.

Crontab example (daily at 03:00):

```cron
0 3 * * * houkai --store ~/.ai_houkai/.chroma maintenance tick
```

**Mode B — foreground loop**

```bash
houkai maintenance run
```

Runs the scheduler in the foreground.  Use this to observe what the daemon
would do before committing to `start`.  Press Ctrl-C (or send SIGTERM) to
stop cleanly.

**Mode C — background daemon**

```bash
houkai maintenance start    # detach into the background
houkai maintenance status   # show pid, last runs, next schedules
houkai maintenance stop     # send SIGTERM
```

Logs go to `~/.ai_houkai/maintenance.log` (configurable).

### Configuration

Add a `[maintenance]` section to `~/.config/ai_houkai/config.toml`:

```toml
[maintenance]
enabled       = true      # master switch (default). false → tick/run/start
                          # and the MCP maintenance_tick are no-ops
decay_every   = "24h"     # or "off" to disable decay
reflect_every = "7d"      # or "off" to disable reflection
tick_interval = "5m"      # how often the loop wakes to check schedules
purge_every   = "24h"     # TTL-expired purge + trash retention; "off" disables
trash_ttl_days = 30       # drop trash entries older than N days (0 = keep all)
log_path      = "~/.ai_houkai/maintenance.log"
state_path    = "~/.ai_houkai/maintenance.state.json"   # template, see below
links_reindex = true      # index incoming links of a store that has none yet
backup_every  = "off"     # or "24h": back up the whole store (see below)
backup_keep   = 7
backup_dir    = "~/.ai_houkai/backups"

[maintenance.decay]
decay_rate       = 0.1
min_score        = 0.05
protect_types    = ["procedural"]   # never pruned
frequency_weight = 0.0   # >0 → frequently-recalled memories resist decay
utility_weight   = 0.0   # >0 → memories marked helpful do too (experimental)

[maintenance.reflect]
min_cluster_size = 3
apply            = false   # set true to write reflection summaries
consolidate      = "soft"  # none | soft (default) | hard — what happens to the
                           # source episodics when a summary is written
summarizer       = "ollama:llama3.1"   # optional; default extractive (no LLM)
```

Supported duration units: `s` · `m` · `h` · `d` · `w`.
Default `decay_every = "24h"`, `reflect_every = "7d"`, `tick_interval = "5m"`.

> **Run history is per store.** `state_path` is a template: each store +
> collection ticks against its own file, `<stem>.<key><suffix>` (e.g.
> `maintenance.state.3b255b78e81f.json`, where the key hashes the resolved
> store path and collection name). So the daemon ticking `ai_houkai` never
> suppresses decay or purges for the per-client collections the installers
> create (`claude_code`, `cursor`, `opencode`). `houkai maintenance status`
> prints the file it read.

> **enabled = false** turns every scheduled-maintenance surface into a clear
> no-op: `houkai maintenance tick|run` print that maintenance is disabled,
> `houkai maintenance start` refuses to daemonize, and the MCP
> `maintenance_tick` tool returns `{"enabled": false, ...}` without running
> anything. `houkai prune` / `houkai reflect` stay available for manual runs.

> **reflect.apply = false** (default): reflection runs in observe-only mode —
> it logs how many summaries *would* be created but writes nothing.  Flip to
> `true` once you're happy with the clusters.

> **reflect.consolidate** controls the source episodics when `apply = true`:
> `soft` (default) supersedes them under the new summary — without this a
> scheduled reflection would re-create the same summaries every interval;
> `hard` deletes them permanently; `none` leaves them untouched (expect
> duplicate summaries on repeat runs).

### Programmatic usage

```python
import threading
from ai_houkai.memory_system import MemoryStore
from ai_houkai.maintenance import MaintenanceScheduler

store = MemoryStore()
sched = MaintenanceScheduler(
    store,
    decay_every=86_400,     # 24 h
    reflect_every=604_800,  # 7 d
    tick_interval=300,      # wake every 5 min
    reflect_apply=False,    # dry-run reflect
)

# One-shot (e.g. from cron or an agent):
result = sched.tick()
print(result.summary())   # "decay pruned 3 | reflect would create 2 (dry-run)"

# Blocking loop:
stop = threading.Event()
sched.run_forever(stop)   # blocks; call stop.set() to exit
```

### MCP tool

The `maintenance_tick` tool lets any MCP client trigger a tick without
running the CLI. `reflect_apply` defaults to the config's
`[maintenance.reflect] apply` setting; the result reports which mode ran:

```
maintenance_tick()
→ {"summary": "decay pruned 2 | reflect would create 1 (dry-run)",
   "decayed": 2, "reflected": 1, "reflect_applied": false, ...}
```

### systemd unit (optional)

If you prefer systemd over the built-in daemon:

```ini
# ~/.config/systemd/user/ai-houkai-maintenance.service
[Unit]
Description=AI-Houkai maintenance scheduler

[Service]
ExecStart=houkai --store %h/.ai_houkai/.chroma maintenance run
Restart=on-failure
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
```

```bash
systemctl --user enable --now ai-houkai-maintenance
journalctl --user -u ai-houkai-maintenance -f
```

## From other programs

**Over HTTP**, with nothing but the standard library on the calling side:

```python
from ai_houkai.client import HoukaiClient, HoukaiError

houkai = HoukaiClient("http://127.0.0.1:8077", token="…")       # owner_id= / agent_id= bind a scope
mem = houkai.remember("The staging cluster runs in Frankfurt", tags=["infra"])
for hit in houkai.recall("where is staging", k=3)["results"]:
    print(hit["score"], hit["text"])
page = houkai.changes(0)                  # then houkai.changes(page["next"], wait=30)
```

There is one method per route, named as the CLI command or MCP tool that does
the same; any other keyword is passed on to the server. An error status raises
`HoukaiError` (`.status`, `.message`, `.code`). Importing the client loads
neither ChromaDB nor a model.

**LangChain** (`pip install "ai-houkai[langchain]"`):

```python
from ai_houkai.integrations.langchain import HoukaiChatMessageHistory, HoukaiRetriever

retriever = HoukaiRetriever(backend=store, k=4, search_kwargs={"mode": "hybrid"})
history = HoukaiChatMessageHistory(store, session_id="thread-17")
```

**LlamaIndex** (`pip install "ai-houkai[llamaindex]"`):

```python
from llama_index.core.memory import Memory
from ai_houkai.integrations.llamaindex import HoukaiMemoryBlock, HoukaiRetriever

nodes = HoukaiRetriever(store, k=4).retrieve("where does staging run?")
memory = Memory.from_defaults(session_id="t", memory_blocks=[HoukaiMemoryBlock(backend=store)])
```

`backend` is a `MemoryStore` or a `HoukaiClient`, so an adapter works in the
process that holds the store or against a server.

**MCP resource updates.** A client that subscribes to a resource
(`houkai://pinned`, `houkai://memory/{id}`, …) is told when it changed, whoever
changed it. The server needs `mcp` 2.x, which the package requires; clients of
the 2025 and the 2026 protocol are both served.

## Privacy and compliance

Best-effort tools, not a compliance guarantee. [DESIGN.md](DESIGN.md) §38 says
what each one does not reach.

```bash
# Personal data: emails, phone and card numbers, IBANs, US SSNs, credentials.
houkai privacy check "mail jane@example.org, card 4111 1111 1111 1111"   # what would be stored
houkai privacy scan                      # which memories hold some (ids and kinds, no values)
# privacy = "tag" marks such memories with pii:<kind>; "redact" stores placeholders instead:
AI_HOUKAI_PRIVACY=redact houkai remember "mail jane@example.org"   # → mail [REDACTED:email]

# Erase everything written for one owner, agent or session (a scope; see the HTTP section):
houkai privacy erase --owner alice             # counts only
houkai privacy erase --owner alice --apply     # asks, erases, writes erasure-<time>-<id>.json
# Exit status 1 when a file under the store directory still holds one of the texts.

# Fold journal history older than 30 days into one entry per memory:
houkai journal compact
houkai journal compact --keep-days 7
houkai journal compact --before 2026-01-01

# Encrypt the journal and exported archives (pip install "ai-houkai[crypto]"):
houkai privacy keygen > ~/.ai_houkai/key && chmod 600 ~/.ai_houkai/key
export AI_HOUKAI_KEY_FILE=~/.ai_houkai/key     # or key_file = "…" in the config file
houkai journal encrypt                         # seal the lines written before the key
houkai export dump.ahkai                       # sealed; --plain to write it readable
houkai import dump.ahkai --key-file other.key  # an archive sealed with another key
houkai journal decrypt                         # back to a plain journal
```

- Redaction applies to what is written from then on. It reads a memory's text,
  a fact's object and the question kept with feedback; not tags, sources or
  names.
- An erasure cannot be undone and does not reach backups or archives made
  earlier. It must run unscoped, and on the servers it needs `confirm="ERASE"`.
- Encryption covers the journal and exports only. The vector store holds every
  text unencrypted: encrypt the disk for that. A lost key cannot be recovered.
- With a key set, a store whose journal is encrypted cannot be opened without
  it, or with another: the command stops with an error and writes nothing.

## Backup and restore

```bash
houkai backup                                  # → ~/.ai_houkai/backups/<name>.ahkbak
houkai backup create /mnt/nas --tar --keep 7   # one file; keep the 7 newest
houkai backup list
houkai backup verify <archive>                 # every file against its checksum
houkai backup restore <archive> --dry-run
houkai backup restore <archive> --force        # replace the store that is there
houkai backup restore <archive> --to ~/copy/.chroma --collection work
```

A backup holds every collection of the store with its vectors, plus the journal,
trash, ingest records, entity registry and embedder record. Writers wait while it
runs, so all of it shows one moment. If a writer does not finish within
`--timeout` seconds the backup gives up; `--no-lock` goes ahead without waiting,
and the result may then be inconsistent.

**Restoring** replaces the whole store. Stop its servers and other users first:

- The new store is built and tried beside the old one before anything moves.
- With `--force` the old store is moved to `<store>.pre-restore-<time>/`, never
  deleted. Remove it yourself when you no longer need it.
- Restore refuses when another store keeps its files in the same directory.
- Vectors are restored as they are, so the embedder must be the one that made
  them; `--regenerate-vectors` embeds the text again.
- `houkai restore <id>` is something else: it brings back one superseded memory.

**Scheduled**: set `backup_every` under `[maintenance]`. `backup_keep` then counts
only the scheduled ones; backups you make yourself are never pruned by it.

Things to know:

- **Older versions.** AI-Houkai before 0.45 does not wait for a backup. While one
  runs, no older process may write to the same store. The directories older
  versions made with `houkai backup` are listed as `legacy`; they are plain
  copies of Chroma's files and cannot be restored by this command.
- **Windows** has no `flock`: a backup keeps out writers in its own process only.
  Stop other writers first.
- A backup holds your memories in the clear. Its files are readable only by you.

## Memories tied to code

Say which code a memory is about, and AI-Houkai can tell you when that code has
changed:

```bash
houkai remember "retries are capped at 5" --anchor net/client.py:40-52
houkai remember "first() must stay pure" -a "pkg/a.py#def first()"
houkai verify                     # what is about code that changed; exit 1 if any
houkai verify --update            # follow lines that only moved
houkai verify 3f2a --accept       # read it, still true: tie it to the code as it is now
houkai edit 3f2a --no-anchors
```

An anchor is a file, lines of it, or a text in it. `houkai verify` finds lines that
moved within the file. In CI, its exit code can flag memories to read again.

Agents pass `anchors=["net/client.py:40-52"]` to `remember` or `edit`, and see
`[code changed]` or `[code gone]` before such a memory in `recall_pack`. The tools
are `verify_code` and `reanchor`. The HTTP server needs `code_root` set. In the
library it is `MemoryStore(code_root=".")`.

A mark means "read this again", not "this is wrong". A renamed file shows as
missing. Details: [DESIGN.md](DESIGN.md#41-memories-tied-to-code).

## Sync between machines

Point every machine at one folder they share (a network drive, Syncthing, a USB
stick):

```bash
houkai sync /mnt/nas/houkai --dry-run    # what would happen
houkai sync /mnt/nas/houkai
houkai sync --status                     # which stores take part, and how recent they are
```

With the folder in the config file, `houkai sync` needs no argument and every
maintenance tick syncs by itself; so can an agent, with the `sync` tool:

```toml
[sync]
dir = "/mnt/nas/houkai"
```

The folder must exist. Use the same collection name and embedder on each machine.
Changes arrive at the next sync of the other machine, not at once.

- **Edited on both:** the later text holds. The other is kept, superseded, with the
  tag `sync-conflict`; `houkai list --tag sync-conflict --include-superseded` shows them.
- **Deleted on one:** it goes to the trash on the others, unless its text was
  rewritten there meanwhile.
- **Most of a store deleted:** refused until you say `--allow-deletes`. If the
  store was emptied by accident, `--rejoin` fills it from the others.
- **Clocks** should be roughly right; they decide between two edits of one text.

Things to know:

- The folder holds your memories in the clear, unless an encryption key is set.
  Then every machine needs the same key.
- After `houkai privacy erase`, sync, and erase on the other machines too: their
  trash, journal and backups still hold the text.
- Do not put the store itself (`.chroma`) in a synced folder.
- Tracked sources and your entity registry are not synced. Ingest a file on one
  machine only.

Details: [DESIGN.md](DESIGN.md#42-sync-between-machines).

## Library usage

### Quick-start

```python
from ai_houkai.memory_system import MemoryStore

store = MemoryStore()                  # persists to ./.chroma

mem = store.remember("Python's GIL blocks CPU parallelism",
                     type="semantic", importance=0.85, tags=["python"])

# Fix or refine in place — same id, links, and history; re-embeds on text
# change; journaled and undoable (unlike forget()+remember()):
store.edit(mem.id, text="CPython's GIL blocks CPU-bound thread parallelism",
           importance=0.9)

for mem, score in store.recall("parallel execution", k=3):
    print(f"{score:.3f}  {mem.text}")

# Or assemble a token-budgeted block ready to drop into a prompt:
pack = store.recall_pack("parallel execution", token_budget=600)
print(pack.text)          # "## Relevant memory\n- (semantic) Python's GIL …"
print(pack.used_tokens, "/", pack.budget, "truncated:", pack.truncated)

# Multi-angle counterpart to recall_pack — fans out over the task plus
# extracted key phrases, dedupes by id, then packs (no fusion="rrf" here):
pack = store.auto_context_pack("deploy the API to production", token_budget=800)
```

### Tuning retrieval

```python
# Scale-free Reciprocal Rank Fusion instead of the weighted blend
hits = store.recall("deploy", k=5, mode="hybrid", fusion="rrf")
# Maximal Marginal Relevance re-rank + near-duplicate drop
hits = store.recall("deploy", k=5, diversity=0.7, dedup_threshold=0.92)
# Absolute relevance gate — return nothing rather than weak hits
hits = store.recall("off-topic", k=5, min_cosine=0.2)
# Nothing at all unless the results look like an answer (see below)
hits = store.recall("who waters the plants", k=5, min_confidence=0.5)
# Read-only recall (no access-count bump) + score breakdowns
for mem, score, why in store.recall("deploy", k=3, touch=False, explain=True):
    print(score, why)   # why: {'mode':'hybrid','fusion':'weighted','cosine':…,'weights':{…}}

# Second-stage rerank: a stronger model rescores the pool before the top-k cut.
# A reranker takes (query, [Memory]) and returns one score per memory.
def rerank(query, mems):
    return [cross_encoder.predict((query, m.text)) for m in mems]
hits = store.recall("deploy", k=5, overfetch=10, reranker=rerank)
# …or set it once on the store: MemoryStore(..., reranker=rerank)
```

`diversity`/`dedup_threshold` must be in `[0, 1]` and `min_cosine` in `[-1, 1]`
(else `ValueError`). `recall_pack(...)` accepts the same
`fusion`/`diversity`/`dedup_threshold`/`min_cosine`/`touch` and forwards them to
`recall`.

### Projects

When one store serves several projects, tag what holds for one of them only and
name the project when you ask:

```python
store.remember("run make lint before a commit", type="procedural", tags=["project:alpha"])
store.recall("before a commit", project="alpha")    # alpha's memories and untagged ones
```

Only memories tagged for *other* projects are left out. Case does not count. It is
`project` on `recall`, `recall_pack` and `auto_context` in the library, MCP and
HTTP, and `--project` on `houkai recall`, `pack` and `auto-context`. To keep
tenants apart, use scopes instead.

### Presets

A preset is a tested set of these options under one name:

```python
store.recall("who is on call for the gateway", preset="linked")
store.recall("who waters the plants", preset="confident")
```

| Preset | Use it for | What it costs |
|---|---|---|
| `linked` | Questions that join two memories: one matches, the answer is linked to it. Needs a store with links | Up to 5 places can go to linked memories |
| `confident` | When a wrong answer is worse than none: returns nothing unless the results are likely to answer | About 4% of answerable questions are declined too |

Both use hybrid ranking. Anything you pass yourself wins, so they combine with
other options: `preset="linked", min_confidence=0.5` does both. `confident` uses the
store's `answer_threshold`; with an embedder that has none it is an error until you
set one (see below).

| Surface | How |
|---|---|
| Library | `recall(…, preset="linked")`, `recall_pack(…, preset="linked")` |
| MCP | `preset` on `recall` and `recall_pack`, in the `core` profile too |
| HTTP | `preset` on `/recall` (GET and POST) and `/recall_pack` |
| CLI | `houkai recall … --preset linked`, also on `pack` and `eval` |

### Does the store know?

A search always returns the nearest memories, even when none of them answers the
question. `answer_confidence` says how likely it is that they do:

```python
hits = store.recall("who waters the plants", k=5)
found = store.answer_confidence("who waters the plants", hits)
found.confidence    # 0..1, from the closest match and the question's words in it
found.answerable    # True / False, or None when no threshold is known
```

| Surface | Ask for the verdict | Return nothing below a confidence |
|---|---|---|
| Library | `answer_confidence(query, hits)` | `recall(min_confidence=0.5)`, `recall_pack(min_confidence=0.5)` |
| MCP | `recall(confidence=true)`: `confidence` and `answerable` on every hit | `min_confidence` on `recall` and `recall_pack` |
| HTTP | `"confidence": true` on `/recall`: a `confidence` object beside `results` | `min_confidence` on `/recall` and `/recall_pack` |
| CLI | `houkai recall … --confidence` (on stderr) | `--min-confidence` on `recall` and `pack` |

Both are off by default. The verdict is about the results as a whole: it does
not say which one is right. The threshold depends on the embedding model and is
known for the default one only (0.5). For another, let a gold set with some
`expect_no_results` questions find it, and put the result in `answer_threshold`:

```bash
houkai eval confidence gold.jsonl
```

### Expiry, history & metrics

```python
# TTL: a memory that expires (and disappears from recall) after a window
store.remember("staging deploy token abc123", ttl_seconds=3600)   # or expires_at=<epoch>
store.recall("token")                       # expired memories are hidden…
store.recall("token", include_expired=True) # …unless you ask for them
store.purge_expired()                       # hard-delete expired rows (reclaim storage)

# Point-in-time: the audit journal doubles as a time machine
store.history(mem.id)          # every event that touched this memory, oldest→newest
store.state_at(some_epoch)     # the whole store reconstructed as of a past instant
store.get_at(mem.id, epoch)    # one memory as it was then (or None)

# Runtime metrics: op counters + recall latency since the store was created
store.metrics()   # {'uptime_seconds':…, 'count':…, 'calls':{…}, 'recall_latency_ms':{…}}
```

### Async usage

`AsyncMemoryStore` is a coroutine wrapper around `MemoryStore` for use inside an
event loop. Every method offloads the blocking ChromaDB call to a dedicated
**single-threaded** executor, so the event loop stays unblocked and concurrent
callers are serialised onto one thread (ChromaDB's SQLite backend is not safe
under concurrent writes).

```python
from ai_houkai.memory_system import AsyncMemoryStore

async with AsyncMemoryStore(path=".chroma") as store:
    mem  = await store.remember("Python favours duck typing.", type="semantic")
    hits = await store.recall("typing", k=3)
    pack = await store.recall_pack("typing", token_budget=600)
```

The constructor takes the same arguments as `MemoryStore`. Use `await store.aclose()`
(or the `async with` block) to flush and shut the executor down; `store.close()`
is the synchronous equivalent for non-async teardown. The underlying sync store
is reachable as `store.sync`, and any not-yet-wrapped method can be offloaded via
`await store.run(store.sync.<method>, ...)`. `recall`/`recall_pack`/
`auto_context_pack` accept the same tuning params as the sync store (`fusion`,
`diversity`, `dedup_threshold`, `min_cosine`, `touch`, `explain`; the pack
methods also `compress`/`compress_threshold`/`compress_min_group`) and forward
them through.

> **Note:** the constructor itself runs synchronously — building the store loads
> the embedding model, so construct it before entering your hot path (or wrap the
> construction in `asyncio.to_thread`) rather than on a latency-sensitive request.

## CLI reference — `houkai`

A full-featured terminal interface for managing memories directly.
Requires the `cli` extra:

```bash
pip install "ai-houkai[cli]"
houkai --help
```

All commands accept `--store PATH` / `--collection NAME` (or env vars
`AI_HOUKAI_PATH` / `AI_HOUKAI_COLLECTION`) to target any store.
IDs can be abbreviated to any unique prefix (listings show 8 characters).

### Core commands

```bash
# Print the installed version
houkai --version          # or -V

# Store a memory
houkai remember "Python's GIL blocks CPU parallelism" \
  --type semantic --tag python --importance 0.85

# Read from stdin (pipe-friendly)
echo "Deploy with: make release" | houkai remember --stdin --type procedural

# Time-to-live: expires (and drops out of recall) after N seconds
houkai remember "staging token abc123" --ttl 3600

# Score importance heuristically from the text (instructions/corrections ≈ 0.9,
# decisions ≈ 0.75, completions ≈ 0.6, hedged observations ≈ 0.35)
houkai remember "Never push directly to main" --auto-importance
# …or make it the default: default_importance = "auto" in config.toml

# Bulk-ingest files (or stdin): blank-line chunking, markdown headings kept
# with their paragraph, long paragraphs re-packed on sentence boundaries
houkai ingest notes.md meeting.txt --type semantic --tag project --yes
houkai ingest notes.md --dry-run                 # preview chunks
# Run it again after editing: only what changed is written, the rest keeps its
# id, links and history. Stale chunks go to the trash (--on-stale).
houkai ingest notes.md --yes
# Agent transcripts and chat exports are recognised by content; --classify tags
# decisions, preferences, milestones and problems
houkai ingest ~/.claude/projects/*/*.jsonl --classify --yes
# Filed by an older version too? Trash its untracked rows once the new ones exist
houkai ingest notes.md --adopt-legacy ingest:notes.md --yes
houkai sources list
houkai sources forget file:/path/notes.md --apply
git log --oneline -20 | houkai ingest --tag git --auto-importance --yes

# Semantic search
houkai recall "parallel execution" -k 5
houkai recall "deploy" --mode hybrid --format json
houkai recall "who waters the plants" --confidence     # is that known here at all?
houkai recall "who owns the gateway" --preset linked      # also answers one link away
houkai recall "token" --include-expired          # also return TTL-expired hits

# Filter by provenance and creation time (ISO date, epoch, or a relative span)
houkai recall "auth" --source git --since 7d           # last week, from git ingests
houkai recall "decision" --since 2026-01-01 --until 2026-03-31
houkai pack  "deploy" --source runbook --since 30d --budget 500

# Pack the most relevant memories into a token-budgeted context block.
# The block prints to stdout (pipe it into a prompt); a summary goes to stderr.
houkai pack "how do we deploy and test" --budget 800
houkai pack "deploy" --budget 500 > context.md      # clean block, no summary
houkai pack "deploy" --format json                  # block + per-item scores/tokens
houkai pack "deploy" --context 1                    # with the chunks around each hit
houkai pack "deploy" --surface-conflicts            # say so when packed memories contradict
houkai pack "deploy" --fence                        # marked as data, for a prompt

# Multi-angle packing: fan recall out over the task plus extracted key
# phrases, dedupe, and pack (wraps auto_context_pack; same output shape)
houkai auto-context "deploy the api to production" --budget 800
houkai auto-context "deploy the api" --max-phrases 3 --min-cosine 0.3 -f json

# List recent memories
houkai list
houkai list --type episodic --tag python --since 7d --sort importance

# Inspect one memory (full metadata + link chain)
houkai show 72be7903

# Delete memories (confirms unless --yes)
houkai forget 72be7903
houkai forget id1 id2 id3 --yes

# Delete ALL memories in the current collection (irreversible)
houkai nuke                  # shows count, confirms before deleting
houkai nuke --yes            # skip confirmation
```

### Curation

```bash
# Edit text or metadata in $EDITOR (re-embeds only if text changes)
houkai edit 72be7903

# Add / remove tags without re-embedding
houkai tag 72be7903 --add hardware --add risc-v --remove old

# Adjust importance
houkai bump 72be7903 +0.2      # relative delta
houkai bump 72be7903 =0.9      # absolute value
```

All three go through the store's `edit()` API: the change keeps the memory's
id, links, and access history, lands in the audit journal (`houkai journal
tail --op edit`), and can be reversed with `houkai journal undo <ts>`.

```bash
# Fold one memory into another. Incoming links are re-pointed at the target,
# not dropped — `forget` does not clean those up, so a naive merge would
# silently strand every relationship pointing at the absorbed memory.
houkai merge 72be7903 a1b2c3d4

# Past text states, recovered from the journal (oldest first)
houkai versions 72be7903

# Tag curation across the whole collection
houkai tags list
houkai tags rename ops operations
houkai tags merge infrastructure infra platform    # <into> <sources...>
houkai tags delete stale

# Shortest undirected link path between two memories
houkai path 72be7903 a1b2c3d4
```

#### Trash — the recoverable delete

`supersede` is soft but means "replaced by X"; `forget` is irreversible. Trash
is the missing middle, and decay pruning routes here instead of hard-deleting,
so a mis-tuned `min_score` is no longer unrecoverable.

```bash
houkai trash put 72be7903      # soft-delete, recoverable
houkai trash list
houkai trash restore 72be7903
houkai trash purge --yes       # irreversible, empties this collection's trash

# Retention: drop entries trashed more than N days ago. Without this a
# "recoverable delete" is really a permanent archive and the file grows
# forever. The maintenance scheduler applies it on the same tick as the TTL
# purge (`trash_ttl_days` in config, default 30; 0 keeps everything).
houkai trash purge --older-than 30 --yes
```

#### Write-time flags

```bash
# Pinned: leads recall_pack/auto_context inside the budget, is exempt from
# decay pruning, and follows a supersede onto the replacement. A
# standing-instruction slot, so `importance` stops doing triple duty
# (ranking + decay + filtering).
houkai remember "ALWAYS run make lint before pushing" --pin --type procedural

# Trust: provenance tier for anything that did not come from the user.
houkai remember "The API is versioned at /api/v1/" --trust reported
houkai recall "deploy" --min-trust trusted

# Idempotent: dedupe by normalised-text content hash instead of writing a
# near-duplicate every session.
houkai remember "Use ruff for linting" --idempotent
```

### Memory graph

```bash
# Link two memories — rel must be one of:
# related | refines | derived_from | example_of | contradicts | supersedes
# (typos are rejected, as are links to ids that don't exist)
houkai link src-id dst-id --rel refines

# Remove a link
houkai unlink src-id dst-id --rel refines

# Show neighbors (BFS, configurable depth and direction)
houkai neighbors 72be7903 --direction out --depth 2

# Render a subgraph
houkai graph 72be7903 --depth 2 --format ascii
houkai graph 72be7903 --format dot | dot -Tsvg -o graph.svg
houkai graph 72be7903 --format json
```

#### Entities, automatic links and topics

```bash
# Names a memory mentions. Enable auto_entities for new ones; fill in old ones:
houkai entities backfill            # preview
houkai entities backfill --apply
houkai entities add Packeta         # always recognise it
houkai entities alias pkt Packeta
houkai entities block Foo           # never a name
houkai recall "outage" --entity Packeta

# Link memories that share names: write a plan, read it, apply it
houkai links suggest --out links.json
houkai links apply links.json
houkai links prune-auto --apply     # drop applied links whose names are gone

# Or from use: memories that recalls keep returning together. Needs counting
# switched on first (corecall = true, or AI_HOUKAI_CORECALL=1). Experimental.
houkai links suggest --corecall --min-count 3 --out links.json
houkai links apply links.json
houkai links prune-auto --corecall --apply   # take every such link away again

# Facts from a conversation: a model extracts, the store decides what to do
houkai distill propose talk.jsonl --llm ollama:llama3.1   # + add  ~ update  & merge  = noop
houkai distill apply distill.plan.json                    # safe to repeat
houkai distill propose talk.jsonl --judge --apply         # the model routes too; write at once
# To have it done after every session, see "Facts from each finished session".

# Links are also indexed by where they point. An old store gets the index on the
# maintenance tick; build or check it yourself with:
houkai links reindex
houkai links reindex --check

# One topic tag per untagged memory, from a small set a model proposes
houkai topics propose --llm ollama:llama3.1 --out topics.json
houkai topics apply topics.json
```

A plan is refused if the store changed since it was written; make it again, or
pass `--force`. A model that is not on this machine or a private address needs
`--accept-external-llm`.

#### Facts

```bash
houkai fact assert "api gateway" owned_by platform-team --from 2026-03-01
houkai fact assert "api gateway" owned_by infra-team     # ends the previous one
houkai fact query "api gateway"                         # now
houkai fact query "api gateway" --as-of 2026-04-01      # then
houkai fact timeline "api gateway"
houkai fact retract "api gateway" owned_by
houkai fact normalize plan --out facts.json             # unify predicate spelling
```

A new value for a predicate that holds one value at a time ends the old one. A
fact cannot be inserted before one already recorded. Closed facts are
superseded rows, so `houkai export` needs `--include-superseded` to carry them.

### Conflicts & supersedes

```bash
# Full pairwise conflict scan (duplicates + contradictions)
houkai conflicts

# Check one memory
houkai conflicts --id 72be7903 --threshold 0.85

# Interactive resolution
houkai conflicts --resolve interactive

# Mark old memory as superseded by new
houkai supersede old-id new-id

# Undo a supersede
houkai restore old-id
```

Forgetting (or trashing) the *new* memory brings the old one back: a
supersession only lasts as long as its superseder exists.

### Maintenance

```bash
# Preview what the decay engine would prune (dry-run by default)
houkai prune
houkai prune --decay-rate 0.05 --min-score 0.1

# Reinforcement: let frequently-recalled memories resist decay (0 = off)
houkai prune --frequency-weight 0.2

# Actually delete (requires --apply)
houkai prune --apply --yes

# Purge TTL-expired memories (dry-run by default; ignores protect-types)
houkai purge
houkai purge --apply --yes

# Preview reflection clusters
houkai reflect
houkai reflect --threshold 0.8 --min-cluster-size 3

# Write reflection summaries (requires --apply)
houkai reflect --apply --consolidate soft   # supersede source episodics
houkai reflect --apply --consolidate hard   # hard-delete source episodics

# Summarise clusters with an LLM instead of the extractive default
houkai reflect --summarizer ollama:llama3.1 --apply
```

### Import and export

Export uses the portable **`.ahkai`** format — gzipped JSONL with a
header line on line 1 (format/version/source/options) followed by one
memory per line. Embeddings are included by default so an import can
reuse them without re-running the model.

```bash
# Export everything (memories + vectors) to a portable archive
houkai export dump.ahkai

# Filter & shrink — omit embeddings for a smaller file
houkai export dump.ahkai --type episodic --tag project --no-vectors

# Peek at an archive header without touching the store
houkai info dump.ahkai

# Import — default policy skips id collisions
houkai import dump.ahkai --yes

# Other conflict policies: overwrite | rename | error
houkai import dump.ahkai --on-conflict overwrite --yes

# Re-embed text on the way in (required if the export's embedder differs —
# compared by the backend actually in use, plus the vector dimension)
houkai import dump.ahkai --regenerate-vectors --yes

# Preview without writing anything
houkai import dump.ahkai --dry-run

# Into a capped collection: make room first instead of refusing what does not fit
houkai import dump.ahkai --evict --yes

# Re-embed every memory from its stored text (lost vector index, or a new
# embedding model). Archives the collection first to
# <store parent>/<collection>.rebuild.ahkai and deletes that only on success.
houkai rebuild-vectors --yes

# Embed only the memories that have no vector (`houkai doctor` counts them)
houkai rebuild-vectors --missing
```

If a rebuild fails part-way, its archive is kept and named in the error, and
`rebuild-vectors` refuses to run again until you restore it
(`houkai import <archive> --on-conflict overwrite --yes`) or move it aside.

To copy a whole store, with its journal and trash, use
[`houkai backup`](#backup-and-restore) instead.

### Feedback

```bash
houkai feedback 72be7903 --helpful --query "how do we deploy?"
houkai feedback 72be7903 91ac0f2e --unhelpful     # recalled, but no use here
houkai feedback 72be7903 --wrong                  # what it says is not true
```

Says whether recalled memories helped. Agents have the `feedback` tool for it.
Nothing changes in ranking or decay unless you set a `utility_weight`, and see
[what it is worth](#what-the-optional-signals-are-worth) before you do. The
question is kept only with `feedback_log_queries = true`; `houkai eval harvest`
makes a gold set out of those.

### Known gaps

```bash
houkai gap open "Where does the staging cluster run?" --tag infra
houkai gap list                        # what is still open, and how often it was asked
houkai gap resolve 5f0c2a1e 72be7903   # that memory answers it
houkai gap check "Staging runs in Frankfurt"   # which open gaps would this close?
houkai restore 5f0c2a1e                # reopen
```

A gap is a question the store has no answer to, kept so that the next search
finds "not known" instead of nothing. Agents have `gap_open`, `gap_list` and
`gap_resolve`. A gap reopens by itself if its answer is forgotten.

**Experimental, off by default:**

- `gap_resolve = true` closes a gap by itself when a memory close enough to
  its question is stored. A memory about the subject that is not the answer
  can close it wrongly, so measure first: `houkai eval gaps` plays the gaps you
  closed by hand through it and counts right, wrong and missed at 0.5, 0.6 and
  0.7 (`-t` for others).
- `gap_on_miss = true` opens a gap by itself when a recall shows nothing close
  to what was asked. The query is stored as the gap's question, under the
  privacy tier like any memory. Searches narrowed by a filter, queries under
  3 words, `touch=false` reads and `auto_context` open nothing, and no more
  than 200 such gaps stay open. `houkai gap list` says how many of them were
  ever answered: if almost none are, switch it off.
- `implicit_feedback = true` counts it as weak feedback when an agent opens,
  links, builds on, supersedes or forgets a memory it has just recalled or
  been given in a pack, or asks again in other words. It works on the MCP and
  HTTP servers and across CLI commands; for the CLI the last ten minutes of
  what was shown are kept in `recalls.<key>.json` beside the store, as ids and
  hashes with no text. `houkai eval signals` shows how often each kind agrees
  with the feedback given outright. It changes ranking only where a
  `utility_weight` is set.

### Audit journal

Every mutation (`remember`, `forget`, `edit`, `supersede`, `restore`,
`link`, `unlink`, `feedback`, `import`, `export`, `backup`, `restore_backup`,
`undo`, `nuke`, `rebuild_vectors`) is
appended to an append-only JSONL journal next to the store (`journal.log`,
rotated and gzipped at 64 MB, 90-day retention by default). Entries
carry the actor (`cli` / `mcp` / `http` / `reflection` / `decay` /
`curation` / `trash` / `purge` / `ingest` / `import` / `lib`) plus `before`/`after` snapshots where applicable.

Journal entries carry a `scope` derived from the canonical absolute store
path and collection name. History, replay, journal commands and undo only
use entries owned by that scope, including rotated archives. Old entries
without a scope are preserved on disk but excluded from these operations:
their collection cannot be inferred safely. For explicit recovery, an
unscoped `Journal(path).read(include_archives=True)` reads all entries.
Moving a store to a different path also requires explicit history recovery.

```bash
# Tail recent entries (newest first)
houkai journal tail
houkai journal tail -n 50 --op supersede --actor reflection
houkai journal tail --all          # include rotated archives

# Pretty-print one entry by timestamp
houkai journal show 1748284800.123

# Reverse a single operation (remember/forget/edit/supersede/restore/link/unlink).
# The timestamp selects the closest entry (within 1 ms); undoing a supersede is
# refused if the memory was superseded again since.
houkai journal undo 1748284800.123 --yes

# Entries are numbered: undo by number, and check that none is missing or damaged
houkai journal undo --seq 1042 --yes
houkai journal verify

# Follow the store from another program: one JSON object per change
houkai changes --since 1042
houkai changes --follow --include after

# Reverse the most recent mutation — the "undo my last change" shortcut
houkai journal undo-last --yes
houkai journal undo-last --id 72be7903 --yes    # newest entry touching one memory
```

Point-in-time queries have CLI commands too:

```bash
houkai history 72be7903            # full journaled timeline of one memory
houkai state-at 7d                 # every live memory as it stood a week ago
houkai get-at 72be7903 2026-07-01  # one memory, as of a date
houkai metrics                     # op counters + recall-latency percentiles, per stage
houkai metrics --prometheus        # the same, as Prometheus text
houkai remember "Office is in Lisbon" --valid-from 2026-01-01 --valid-until 2026-09-01
houkai edit 72be7903 --valid-until 2026-06-30   # close the window, no editor
houkai recall "where is the office" --as-of 2026-03-01   # what was true then
```

### Collections

One Chroma store can hold many collections (namespaces) — e.g. one per
agent or per project (`claude_code` / `cursor` / `opencode`).

```bash
houkai collections list                    # names, counts, active marker
houkai collections create scratch
houkai collections copy ai_houkai backup --yes   # embeddings included, no re-embed
houkai collections delete scratch --yes          # refuses the active collection
```

All other commands target a collection via `--collection NAME`.

### TUI browser

```bash
pip install "ai-houkai[tui]"
houkai tui
```

A Textual full-screen browser: memory list with detail pane, `/` for
semantic search, `n` to walk the link graph from the selected memory
(neighbors view with rel labels), `b` to go back along the breadcrumb,
`r` for recent, `X` to nuke all memories (two-press confirmation),
`q` to quit.

### Stats

```bash
houkai stats                 # rich table
houkai stats --format json   # machine-readable

# Detailed health report: decay-score histogram, at-risk / stale / never-recalled
# counts, episodic clusters ripe for reflection, link density and top-recalled.
houkai stats --health
houkai stats --health --stale-days 14 --decay-rate 0.05 --frequency-weight 0.2
houkai stats --health --format json   # health block nested under "health"
```

The health view scores each active memory with the same formula as the engine:
`importance × exp(-decay_rate × days_idle) × (1 + frequency_weight × ln(1 + access_count))`.
`--decay-rate`, `--frequency-weight`, the at-risk threshold, and the protected
types all **default to the `[maintenance.decay]` config** (fallbacks `0.1` /
`0.0` / `0.05` / `["procedural"]`), so the report matches what `houkai prune`
and the maintenance daemon would actually remove. **At-risk** counts active,
non-protected memories whose score has fallen below the prune threshold — i.e.
those `prune` would remove; protected types (default `procedural`) are never
counted as at-risk, matching `DecayEngine`'s `protect_types`. The new
`--frequency-weight` flag, plus `--decay-rate` and `--stale-days`, only affect
this report; they do not mutate the store.

### Diagnostics

```bash
houkai doctor                  # store, embedder, last exit, journal
houkai doctor --audit          # tags, links, sources, facts, hook jobs
houkai doctor --audit --strict # exit non-zero on any finding (for cron)
```

The audit reads metadata only and names the command that fixes each finding.

### Output formats

`recall`, `list`, `neighbors`, `stats` and `collections list` accept
`--format auto|rich|tsv|json`. `pack` and `auto-context` take
`--format text|json`, `graph` takes `--format ascii|dot|json`, and the
inspection commands (`history`, `versions`, `tags list`, `trash list`,
`metrics`, `state-at`, `get-at`, `path`, `doctor`) take `--json`.
- **auto** — rich table on a TTY, TSV otherwise (pipe-safe).
- **json** — structured JSON array; pair with `jq` for scripting.
- `NO_COLOR=1` disables colour in rich output.

## Retrieval evaluation

`ai_houkai.eval` is a dependency-free (stdlib-only) harness for scoring
retrieval quality against a gold set. It is reachable from the library, the
CLI and MCP — which matters because every ranking constant in
the project (the graph damping and iteration count, the β=0.20 lexical weight,
the MMR defaults) was otherwise set by intuition with no way to measure a
change.

```bash
# Gold sets are JSONL — one case per line. `relevant_ids` accepts 8-char
# prefixes as well as full UUIDs, so you can write one by eye from `houkai list`.
cat > gold.jsonl <<'EOF'
{"query": "how do we deploy", "relevant_ids": ["72be7903"]}
{"query": "test isolation",   "relevant_ids": ["a1b2c3d4", "e5f6a7b8"], "k": 3}
EOF

houkai eval gold.jsonl
houkai eval gold.jsonl --mode hybrid --fusion rrf --graph 0.15 --per-case
houkai eval gold.jsonl --json          # for CI / A/B scripting
houkai eval gold.jsonl --by-tag        # the metrics per tag: which kind of question is weak
houkai eval confidence gold.jsonl      # the answer_threshold that suits your embedder
houkai eval harvest --since 30d --out mine.jsonl   # a gold set from your feedback
houkai eval harvest --gaps --out mine.jsonl        # ...and from the gaps you closed by hand
houkai eval signals                    # experimental: feedback drawn from use, against what was said
houkai eval gaps                       # experimental: automatic gap closing, against what was closed by hand
```

The `--json` output records the config under test alongside the scores, so
numbers from two runs are attributable. The same gold-set format works with
the read-only `eval_recall` MCP tool.

```python
from ai_houkai.eval import EvalCase, evaluate

cases = [
    EvalCase(query="how do we deploy", relevant_ids=[deploy_mem.id]),
    EvalCase(query="test isolation",   relevant_ids=[a.id, b.id], k=3),
]
result = evaluate(store, cases, default_mode="hybrid")
print(result.summary())          # n=… recall@…=… P@…=… MRR=… MAP=… nDCG@…=…
print(result.recall_at_k, result.mrr, result.ndcg_at_k)
```

Metrics (binary relevance; a duplicated retrieved id is credited once):
`recall_at_k` · `precision_at_k` · `reciprocal_rank` · `average_precision` ·
`dcg_at_k` · `ndcg_at_k`. The metric functions also work standalone on any
ranked list of ids. `evaluate()` calls `recall(..., touch=False)`, so scoring
never perturbs access tracking. Extra keyword args (e.g. `weights=`, `fusion=`,
`diversity=`) are forwarded to `recall` so you can A/B ranking configs.

### Checking for regressions

```bash
houkai eval gold.jsonl --write-baseline baseline.json
houkai eval gold.jsonl --check-baseline baseline.json --tolerance 0.02
```

### What the optional signals are worth

Measured with the default model on the gold set in `tests/fixtures/eval`
(nDCG@5, test split, 236 cases; DESIGN.md §28 has the table by kind of
question):

- **Entity weight**: no gain. 0.733 at 0, 0.732 at 0.05, 0.10 and 0.15.
  No value is recommended.
- **Source cards**: 0.735, within noise of plain hybrid.
- **Graph weight**: 0.758 at 0.15, and the multi-hop questions go from 0.166
  to 0.271 with no kind of question worse. Recommended where the links are
  curated: `--graph 0.15`, or `GRAPH_WEIGHTS` in the library. Off by default.
- **Links from co-recall**: no gain; with the graph weight, slightly worse
  (0.758 to 0.749). Experimental.
- **Utility weight** (feedback): no recommendation. With feedback that agrees with
  the gold answers, 0.05 raises nDCG from 0.733 to 0.737; with feedback that
  contradicts them, it lowers it to 0.717. The feedback was simulated, so this
  shows the size of the effect and not what your own feedback would do.
  Experimental.

- **`min_confidence`**: declines all 28 questions of the test split that have no
  answer, where plain hybrid declines 36%. It also declines a few that have one:
  the hit rate goes from 0.827 to 0.803. Worth it where a wrong answer costs
  more than none.

One setting did move the number: **link expansion**, as `preset="linked"`. Questions
whose answer is one link away from the memory they match are found 29% of the
time by default and every time with it, which takes the whole set from 0.733 to
0.829. Every link in that corpus is a good one; with three random links added for
each, it still scores about 0.81. Try it on your own gold set:
`houkai eval gold.jsonl --preset linked`.

All of these are off by default. Measure on your own gold set before enabling one.

## Full-corpus lexical recall

The vector over-fetch pool is chosen by embedding distance alone, so a memory
carrying the query's exact tokens but embedding weakly never enters it — and can
therefore never be surfaced by the BM25 term, at any corpus size.

```python
store.recall("quetzalcoatlus", mode="hybrid", lexical_index="corpus")
```

`lexical_index="corpus"` also pulls in candidates whose *text* contains the
query's tokens, using Chroma's own `where_document` filter, and lets the existing
pool-relative BM25 score them. Unioned candidates keep their real cosine
distance (computed against the query vector) rather than a fabricated one, and
they obey the same `type` / `source` / date filters as a vector hit.

It costs one server-side scan per token — measured ~4.5 ms at 25k memories,
growing linearly — so it is off by default (`"pool"`). Probes are capped at the
four longest tokens, those being the most selective.

Why this is not a separate inverted index is explained in
[DESIGN.md §25](DESIGN.md#25-full-corpus-lexical-recall).

## Examples

### 01 · Standalone (no LLM)

Full memory lifecycle — seed → recall with filters → access tracking → forget.

```bash
python examples/01_standalone.py
```

### 02 · Ollama (local network)

Conversational REPL using a local model over Ollama's OpenAI-compatible
endpoint.  No API key, no internet.

```bash
ollama pull llama3.1
OLLAMA_MODEL=llama3.1 python examples/02_ollama_local_network.py
```

| Env var | Default |
|---|---|
| `OLLAMA_HOST` | `127.0.0.1` |
| `OLLAMA_PORT` | `11434` |
| `OLLAMA_MODEL` | `nexusriot/gemma-4-abliterated:e2b` |
| `OLLAMA_TIMEOUT` | `10` (seconds) |
| `AI_HOUKAI_PATH` | a fresh temporary directory |

### 03 · Claude Desktop (MCP)

Auto-installs the MCP server into Claude Desktop's config.

```bash
python examples/03_claude_desktop.py            # preview config
python examples/03_claude_desktop.py --install  # write config
python examples/03_claude_desktop.py --demo     # simulated session
```

### 04 · OpenAI

GPT-4o / gpt-4o-mini with function calling.

```bash
export OPENAI_API_KEY=sk-...
python examples/04_openai.py
OPENAI_MODEL=gpt-4o AI_HOUKAI_PATH=~/.ai_houkai python examples/04_openai.py
```

| Env var | Default |
|---|---|
| `OPENAI_MODEL` | `gpt-4o-mini` |
| `AI_HOUKAI_PATH` | temp dir |

### 05 · Decay + Reflection

Shows both cognitive maintenance features with backdated timestamps.

```bash
python examples/05_decay_reflection.py
```

### Claude agent (Anthropic SDK REPL)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
AI_HOUKAI_PATH=/tmp/my_memory python examples/claude_agent.py
```

REPL commands: `memories` to list recent memories · `quit` to exit.
