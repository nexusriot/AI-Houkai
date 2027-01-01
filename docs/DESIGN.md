# AI-Houkai — Architecture & Design

> The remote surface (67 MCP tools, 67 HTTP routes, 4 MCP resources,
> 3 resource templates and 6 prompts) is not a claim, it is
> asserted: [`parity.json`](../parity.json) is the single source of truth and
> the test suite checks the servers against it (§23).

## Table of Contents

1. [Motivation](#1-motivation)
2. [System Overview](#2-system-overview)
3. [Data Model](#3-data-model)
4. [Storage Layer](#4-storage-layer)
5. [Memory Lifecycle](#5-memory-lifecycle)
6. [Decay Engine](#6-decay-engine)
7. [Reflection Engine](#7-reflection-engine)
8. [MCP Server](#8-mcp-server)
9. [Installers](#9-installers)
10. [Agent Integrations](#10-agent-integrations)
11. [Test Architecture](#11-test-architecture)
12. [Memory Linking](#12-memory-linking)
13. [Conflict / Contradiction Detection](#13-conflict--contradiction-detection)
14. [Hybrid Retrieval](#14-hybrid-retrieval)
15. [Extension Points](#15-extension-points)
16. [CLI — houkai](#16-cli--houkai)
17. [Scheduled Maintenance](#17-scheduled-maintenance)
18. [Audit Journal](#18-audit-journal)
19. [Portable Import / Export](#19-portable-import--export)
20. [HTTP / REST API](#20-http--rest-api)
21. [Memory Expiry (TTL)](#21-memory-expiry-ttl)
22. [Runtime Metrics](#22-runtime-metrics)
23. [Surface Manifest](#23-surface-manifest)
24. [Pluggable Embedding Backends](#24-pluggable-embedding-backends)
25. [Full-Corpus Lexical Recall](#25-full-corpus-lexical-recall)
26. [Curation & Trash](#26-curation--trash)
27. [Working Set: Pinned, Trust, Idempotent](#27-working-set-pinned-trust-idempotent)
28. [Retrieval Evaluation](#28-retrieval-evaluation)
29. [Ingestion & Sources](#29-ingestion--sources)
30. [Hooks, the Spool & Wake-up](#30-hooks-the-spool--wake-up)
31. [Entities, Automatic Links & Topics](#31-entities-automatic-links--topics)
32. [Neighbour Context & Source Cards](#32-neighbour-context--source-cards)
33. [Facts](#33-facts)
34. [Operating Modes: Read-only & Profiles](#34-operating-modes-read-only--profiles)
35. [Safety Rails](#35-safety-rails)
36. [Quota](#36-quota)
37. [Feedback](#37-feedback)
38. [Privacy: Redaction, Erasure, Compaction, Encryption](#38-privacy-redaction-erasure-compaction-encryption)
39. [Clients, Adapters and Change Notifications](#39-clients-adapters-and-change-notifications)
40. [Experimental: Known Gaps and Learning From Use](#40-experimental-known-gaps-and-learning-from-use)
41. [Memories Tied to Code](#41-memories-tied-to-code)
42. [Sync Between Machines](#42-sync-between-machines)
43. [Feature Matrix](#43-feature-matrix)

---

## 1. Motivation

LLM context windows are finite and stateless.  Every new conversation
starts from scratch.  AI-Houkai gives an agent a **persistent,
searchable memory** that survives across sessions — without requiring
cloud services or API keys for the memory layer itself.

Four cognitive operations model how humans manage long-term memory:

| Operation | Human analogy | AI-Houkai component |
|---|---|---|
| **Store** | Encoding an experience | `MemoryStore.remember()` |
| **Retrieve** | Remembering relevant context | `MemoryStore.recall()` |
| **Forget** | Natural fading of unimportant events | `DecayEngine.prune()` |
| **Reflect** | Summarising experiences into knowledge | `ReflectionEngine.reflect()` |

---

## 2. System Overview

```
┌──────────────────────────────────────────────────────────────┐
│                         Agent / LLM                          │
│   (Claude · OpenAI · Ollama · any tool-use capable model)    │
└───────────────┬───────────────────────────┬──────────────────┘
                │ tool calls                │ tool results
                ▼                           │
┌──────────────────────────┐                │   ┌─────────────────────┐
│      _dispatch_tool()    │◄───────────────┘   │   houkai CLI        │
│  (examples/claude_agent, │                    │  (ai_houkai.cli)    │
│   04_openai, 02_ollama)  │                    └──────────┬──────────┘
└───────────┬──────────────┘                               │
            │  or via MCP                                  │ direct Python
            ▼                                              ▼
┌──────────────────────────────────────────────────────────────┐
│                      MemoryStore                             │
│   remember()  edit()  recall()  recall_pack()                │
│   auto_context_pack()  forget()  nuke()  count()             │
│   list_recent()  link()  unlink()  neighbors()  subgraph()   │
│   supersede()  restore()  find_conflicts()  undo()           │
│   purge_expired()  history()  state_at()  get_at()  metrics()│
└───────────────────────────┬──────────────────────────────────┘
                            │
            ┌───────────────┼────────────────┐
            ▼               ▼                ▼
┌─────────────────┐ ┌──────────────┐ ┌──────────────────────┐
│  ChromaDB HNSW  │ │ DecayEngine  │ │  ReflectionEngine    │
│  (cosine space) │ │  prune()     │ │  clusters()          │
│ PersistentClient│ │  score_all() │ │  reflect()           │
└────────┬────────┘ └──────────────┘ └──────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  sentence-transformers          │
│  all-MiniLM-L6-v2  (local)      │
│  384-dim cosine embeddings      │
└─────────────────────────────────┘
```

The **MCP server** (`ai_houkai/mcp_server/server.py`) wraps `MemoryStore`
and exposes the same operations as MCP tools so any MCP client (Claude Code,
Claude Desktop, custom agents) can call them without Python glue code.

### Package structure

```
ai_houkai/                        pip package name: ai-houkai
├── __init__.py                   convenience re-exports
├── embed.py                      pluggable embedders — build_embedder("openai:…|ollama:…|local:…")
├── eval.py                       retrieval-quality metrics + the evaluate() harness
├── prometheus.py                 metrics() as Prometheus text, stdlib only (§22)
├── timeparse.py                  parse_timestamp — epoch / ISO-8601 / relative spans
├── testing.py                    FakeEmbedder — the model-free seam the fast suite runs on
├── client.py                     HoukaiClient: the HTTP routes, on the standard library (§39)
├── integrations/                 LangChain and LlamaIndex adapters, behind extras (§39)
├── sidecar.py                    names and atomic writes for files beside a store
├── spool.py                      the write-behind queue client hooks use (§30)
├── inflight.py                   marker that exists only during a write (§35)
├── transcripts.py                agent transcripts and chat exports → turns
├── transcript_cursor.py          verified offset into a growing transcript
├── redact.py                     best-effort credential removal
├── privacy.py                    finding and redacting personal data (§38)
├── crypto.py                     optional encryption of the journal and exports (§38)
├── llm.py                        build_llm — ollama / openai / anthropic, with consent check
├── backup.py                     finding, verifying and restoring backups (§19)
├── capabilities.py               what each tool may do, read-only and profiles (§34)
├── data/                         JSON tables (predicates, entities, capabilities, …) and the OpenCode plugin
├── hooks/                        ai-houkai-hook — stdlib only, never opens a store
├── memory_system/
│   ├── __init__.py               exports Memory, MemoryStore, MemoryType,
│   │                             Link, Graph, HybridWeights, ExpandSpec,
│   │                             Conflict, ConflictError, ConflictFn,
│   │                             PackResult, PackedMemory,
│   │                             ExportSummary, ImportSummary,
│   │                             ImportConflictError, Journal, JournalEntry,
│   │                             DecayEngine, ReflectionEngine, build_summarizer,
│   │                             AsyncMemoryStore, CompressedGroup, Reranker,
│   │                             extract_key_phrases, fanout_queries,
│   │                             score_importance, RememberItem,
│   │                             RebuildSummary, VectorIndexError,
│   │                             MEMORY_TYPES, LINK_RELS, RECALL_MODES,
│   │                             FUSIONS, LEXICAL_INDEXES, CONFLICT_POLICIES,
│   │                             IMPORT_POLICIES, DIRECTIONS,
│   │                             EXPORT_FORMAT, EXPORT_VERSION
│   ├── store.py                  MemoryStore: construction, reads and writes; the mixins below add the rest
│   ├── models.py                 dataclasses, vocabularies, errors (re-exported by store.py)
│   ├── gateway.py                the only code that changes a row (§4)
│   ├── recall.py · packing.py    search and ranking; fitting it into a token budget
│   ├── freshness.py              sees other processes' writes; reloads a failed engine (§19)
│   ├── links.py · link_index.py  typed links; the index of incoming ones (§12)
│   ├── conflicts.py              duplicate and contradiction detection (§13)
│   ├── timeline.py               history, past states, undo, the change feed (§18)
│   ├── portable.py · backup.py   export, import, rebuild; backing up a whole store (§19)
│   ├── quota.py · feedback.py    a cap on memories (§36); whether they helped (§37)
│   ├── scope.py                  working within an owner / agent / session scope (§15)
│   ├── embedder_guard.py         one collection, one embedder (§35)
│   ├── textmath.py               BM25, cosine, tokenising — pure functions
│   ├── async_store.py            AsyncMemoryStore — coroutine wrapper, single-threaded executor
│   ├── journal.py                Journal — append-only JSONL audit log
│   ├── curation.py               merge / versions / tags / find_path / trash (MemoryStore mixin)
│   ├── trust.py                  provenance trust levels + worst-case propagation
│   ├── decay.py                  DecayEngine
│   ├── reflection.py             ReflectionEngine
│   ├── summarizers.py            build_summarizer — LLM summarizer specs
│   ├── importance.py             score_importance — heuristic auto-assignment
│   ├── ingest.py                 chunkers — markdown-aware and question/answer
│   ├── sources.py                tracked incremental ingest (§29)
│   ├── kinds.py                  decision / preference / milestone / problem markers
│   ├── diary.py · wakeup.py · spool_drain.py   sessions (§30)
│   ├── entities.py · autolinks.py · topics.py  names and what they connect (§31)
│   ├── corecall.py               links proposed from what is recalled together (§31)
│   ├── privacy.py · erasure.py   the privacy tier; erasing a scope (§38)
│   ├── gaps.py · implicit.py     known gaps; feedback drawn from use (§40, experimental)
│   ├── distill.py                facts from a conversation: add / update / merge / noop (§29)
│   ├── index_slack.py            no leftovers in the vector index files (§19)
│   ├── session_distill.py        the same after each session, by itself (§30)
│   ├── confidence.py             whether the results answer the question (§14)
│   ├── presets.py                named sets of recall options (§14)
│   ├── projects.py               `project:` tags, and what fits a project (§14)
│   ├── anchors.py                memories tied to code, and whether it changed (§41)
│   ├── replica.py · sync.py      merging copies of a collection; through a folder (§42)
│   ├── context.py · cards.py     neighbour chunks and source cards (§32)
│   ├── facts.py                  subject–predicate–object with history (§33)
│   ├── sanitize.py · fence.py · identity.py    safety rails (§35)
│   └── audit.py                  checks behind houkai doctor --audit
├── tui/
│   ├── data.py                   View/Navigator view models (no textual import)
│   └── app.py                    HoukaiTui — Textual browser (houkai tui)
├── maintenance/
│   ├── __init__.py
│   ├── durations.py              parse/format human duration strings
│   ├── state.py                  MaintenanceState — JSON run history
│   ├── scheduler.py              MaintenanceScheduler — tick + run_forever
│   └── daemon.py                 PID file helpers + spawn_detached
├── mcp_server/
│   ├── __init__.py
│   ├── gated.py                  offers only what the active mode allows
│   ├── resources.py · prompts.py what a client can attach or start with (§8)
│   ├── notify.py                 tells subscribed clients a resource changed (§39)
│   └── server.py                 MCP server (mcp 2.x) — 67 tools
├── http_server/
│   ├── __init__.py
│   └── server.py                 stdlib JSON HTTP/REST server (houkai serve)
├── cli/
│   ├── __init__.py
│   ├── __main__.py               python -m ai_houkai.cli
│   ├── main.py                   Typer app, shared --store/--collection flags
│   ├── config.py                 env → config file → defaults resolution
│   ├── output.py                 rich / TSV / JSON, id prefix, fmt_age
│   └── commands/
│       ├── remember.py           houkai remember
│       ├── recall.py             houkai recall
│       ├── pack.py               houkai pack / auto-context
│       ├── list_cmd.py           houkai list
│       ├── show.py               houkai show
│       ├── forget.py             houkai forget
│       ├── nuke.py               houkai nuke  (bulk delete all memories)
│       ├── edit.py               houkai edit / tag / bump
│       ├── link.py               houkai link / unlink / neighbors / graph
│       ├── conflicts.py          houkai conflicts / supersede / restore
│       ├── decay.py              houkai prune / purge  (DecayEngine + TTL)
│       ├── reflect.py            houkai reflect (wraps ReflectionEngine)
│       ├── maintenance.py        houkai maintenance tick/run/start/stop/status
│       ├── journal.py            houkai journal tail/show/undo/undo-last/verify
│       ├── io.py                 houkai export / import / rebuild-vectors / info
│       ├── backup.py             houkai backup create / list / verify / restore
│       ├── sync.py · verify.py   houkai sync (§42), houkai verify (§41)
│       ├── quota.py              houkai quota status / plan / evict
│       ├── feedback.py           houkai feedback
│       ├── ingest.py             houkai ingest
│       ├── sources.py            houkai sources list / forget
│       ├── spool.py              houkai spool status / drain / distill / retry-failed
│       ├── diary.py              houkai diary write / read, houkai wakeup
│       ├── entities.py           houkai entities show / add / alias / block / backfill
│       ├── links.py              houkai links suggest / apply / prune-auto / reindex
│       ├── topics.py             houkai topics propose / apply
│       ├── distill.py            houkai distill propose / apply / list / show / discard
│       ├── privacy.py            houkai privacy check / scan / erase / keygen
│       ├── gap.py                houkai gap open / list / resolve / check
│       ├── facts.py              houkai fact assert / retract / query / timeline / normalize
│       ├── serve.py              houkai serve  (HTTP/REST front-end)
│       ├── stats.py              houkai stats
│       ├── curation.py           houkai merge / versions / tags / path / trash
│       ├── timetravel.py         houkai history / state-at / get-at / metrics / changes
│       ├── eval_cmd.py           houkai eval / eval harvest  (retrieval-quality scoring)
│       ├── doctor.py             houkai doctor  (diagnostics / readiness)
│       ├── tui_cmd.py            houkai tui  (Textual browser)
│       └── collections.py        houkai collections (group)
└── installers/
    ├── __init__.py               re-exports ClaudeCodeInstaller, CursorInstaller, OpenCodeInstaller
    ├── common.py                 JSONConfigInstaller base, merge_server_block, verify_server, MEMORY_GUIDE
    ├── claude_code.py            ClaudeCodeInstaller — claude mcp add / ~/.claude.json / .mcp.json
    ├── cursor.py                 CursorInstaller — patches ~/.cursor/mcp.json and hooks.json
    └── opencode.py               OpenCodeInstaller — patches ~/.config/opencode/opencode.json, writes the hook plugin
```

Import styles:

```python
# Subpackage (canonical)
from ai_houkai.memory_system import MemoryStore, DecayEngine, ReflectionEngine

# Top-level convenience re-export (from ai_houkai/__init__.py)
from ai_houkai import MemoryStore, DecayEngine, ReflectionEngine, AsyncMemoryStore
```

---

## 3. Data Model

### Memory dataclass

```python
@dataclass
class Memory:
    id:            str          # UUID-4
    text:          str          # the memory content
    type:          MemoryType   # see below
    tags:          list[str]    # freeform topic labels
    importance:    float        # 0.0 – 1.0
    created_at:    float        # Unix timestamp
    last_accessed: float        # updated on every recall hit
    access_count:  int          # total recall hits
    source:        str | None   # optional provenance label
    # linking
    links:         list[Link]   # directed edges to other memories
    # conflict management
    superseded_by: str          # id of superseding memory, or ""
    superseded_at: float        # epoch when superseded
    polarity:      int          # -1 / 0 / +1
    # expiry (TTL)
    expires_at:    float        # epoch after which the memory is expired; 0 = never
    # working set (§27)
    pinned:        bool         # always-in-context standing instruction
    trust:         TrustLevel   # trusted | reported | untrusted
    content_hash:  str          # sha256 of the normalised text, 32 hex chars
    # validity window (§27)
    valid_from:    float        # epoch the fact became true; 0 = unbounded
    valid_until:   float        # epoch the fact stopped being true; 0 = unbounded
    # sessions, sources and names (§29–§31)
    chunk_index:   int          # position within an ingested source; -1 = none
    idem_key:      str          # caller's retry key, or ""
    entities:      list[str]    # names the text mentions
    # the code it is about (§41); empty on most
    anchors:       list[dict]
    # structured fact (§33); all "" on an ordinary memory
    fact_subject:   str
    fact_predicate: str
    fact_object:    str
    # evidence from feedback (§37), as of fb_at
    fb_pos:         float
    fb_neg:         float
    fb_at:          float
```

Each row also carries `links_in`, the links that point at it. It is an index and
not part of the record, so it is not on the dataclass (§12).

`polarity` plays two roles. Beyond driving `polarity_diff` conflict detection
(§13 — two non-zero opposite polarities at high similarity flag a
contradiction), it also contributes a small **additive ranking bonus** at
recall time via `HybridWeights.polarity_weight` (default `0.05`): `+ζ` for
`+1`, `−ζ` for `−1`, nothing for neutral. See §14.

### Link dataclass

```python
@dataclass
class Link:
    to:  str   # destination memory id
    rel: str   # relation vocabulary below
```

Standard `rel` vocabulary:

| `rel` | Meaning | Created by |
|---|---|---|
| `supersedes`    | replaces another memory             | `supersede()` |
| `refines`       | adds detail to another memory       | manual / agent |
| `derived_from`  | reflection summary ← source episodic | `ReflectionEngine` |
| `example_of`    | concrete instance of a rule         | manual / agent |
| `contradicts`   | intentional disagreement            | `find_conflicts()` + user |
| `related`       | catch-all weak association          | manual / agent |

`rel` is an open string — callers may add their own.

### Memory types

| Type | Intended use |
|---|---|
| `episodic` | Time-stamped events: "Deployed v2.1 on Monday" |
| `semantic` | Distilled facts: "Python's GIL blocks CPU parallelism" |
| `procedural` | How-to knowledge: "Run `make release` to deploy" |
| `feedback` | User preferences: "User prefers concise answers" |

Types affect two behaviours:

- **Filtering** — `recall(type="procedural")` narrows the vector search.
- **Protection** — `DecayEngine` never prunes `procedural` memories by
  default (configurable via `protect_types`).

### Enum vocabularies (validated in the store)

The store is the single validation point for every enum-ish parameter, so
all surfaces (CLI, HTTP, MCP, TUI) reject typos in one place instead of
silently degrading (e.g. `mode="hybird"` used to fall through to semantic
search; an unknown `on_conflict` used to scan and then discard the
conflicts). The vocabularies are exported from `ai_houkai.memory_system`:

| Constant | Values | Validated in |
|---|---|---|
| `MEMORY_TYPES` | `episodic, semantic, procedural, feedback` | `remember`, `edit`, `recall(type=)` |
| `LINK_RELS` | `related, refines, derived_from, example_of, contradicts, supersedes` | `link`, `unlink`, `neighbors(rel=)` |
| `RECALL_MODES` | `semantic, hybrid` | `recall`, `recall_pack`, `auto_context_pack` |
| `FUSIONS` | `weighted, rrf` | `recall(fusion=)` |
| `CONFLICT_POLICIES` | `ignore, warn, supersede, raise` | `MemoryStore(conflict_policy=)`, `remember(on_conflict=)` |
| `IMPORT_POLICIES` | `skip, overwrite, rename, error` | `import_(on_conflict=)` |
| `DIRECTIONS` | `out, in, both` | `neighbors(direction=)` |

A bad value raises `ValueError` naming the parameter and the allowed
vocabulary; `polarity` is likewise restricted to `-1/0/+1`. `link()` also
rejects a `dst_id` that does not resolve — graph walkers skip unresolvable
targets, so a dangling edge would be stored but permanently unreachable.
Blank text (empty or whitespace-only) is a `ValueError` on `remember` and
`remember_many`, matching `edit`: a blank memory is unfindable noise that still
costs an embedding.

### Numeric parameters: a supplied zero means zero

Every count, depth and budget a caller can set is taken **literally**. Zero
means zero, and a negative value is a `ValueError` (a 400 over HTTP), never a
silently substituted default:

| Parameter | 0 | negative |
|---|---|---|
| `list_recent(limit=)`, `GET /memories?limit=`, `houkai list --limit` | no memories | `ValueError` / 400 |
| `neighbors(depth=)`, `?depth=` | no neighbours | no neighbours |
| `recall_pack(token_budget=)`, `auto_context_pack(token_budget=)` | empty pack | empty pack |
| `auto_context_pack(max_phrases=)` | the task alone | `ValueError` |
| `recall(k=)` | no results | no results |
| `houkai journal tail -n` | no entries | `BadParameter` |

The zero worth defending is the **computed** one — `limit = min(remaining,
page_size)`, a depth budget walked down to nothing, a token budget with no
room left. Every one of those reaches zero on the step where the correct
answer is "nothing", and the failure mode of reading it as "unset" is to
return *everything* instead.

One thing made this easy to get wrong: **Python's slices are quietly wrong
for a negative count.** `xs[:-1]` drops the *last* item and `xs[-(-1):]` drops
the *first*, so neither errors; `xs[-0:]` is the whole list, which is why
`houkai journal tail -n 0` used to print the entire journal.
`MemoryStore.list_recent` guards against this, and `cli.output.non_negative()`
now carries the same guard for the commands that slice locally.

Integer parameters are also **not rounded**: JSON has one number type, so
`{"k": 2.7}` arrives as a float, and the servers answer 400 rather than
truncating to 2 and hiding the caller's bug.

### Metadata serialisation

ChromaDB metadata values must be scalar.  Tags are stored as a
comma-joined string (which is why `remember()`/`edit()` reject a comma
inside a tag — it would silently split into two tags on the next read, and
why they also reject a *blank* one: `""` is swallowed by the same join and
never seen again, and a tag of spaces reaches `houkai tags list` as an empty
row nobody can select. The write path and the curation path apply the same
two rules, or a caller could create a tag `rename_tag` then refused to
touch. A tag that merely *contains* a space is ordinary);
`links` are JSON-encoded:

```python
# write
{
    "tags":          "deploy,api,prod",
    "links":         '[{"to":"a8...","rel":"refines"}]',
    "superseded_by": "",
    "superseded_at": 0.0,
    "polarity":      0,
    "expires_at":    0.0,
}

# read — all new fields default safely for old records
tags       = [t for t in meta.get("tags", "").split(",") if t]
links      = json.loads(meta.get("links") or "[]")
expires_at = float(meta.get("expires_at", 0.0))   # 0 = never expires
```

Every field added over the project's life (`links`, `superseded_by`,
`superseded_at`, `polarity`, `expires_at`, `pinned`, `trust`, `content_hash`,
`valid_from`, `valid_until`) is read with a safe default, so a
`.chroma` written by an older version loads unchanged — no migration step.

---

## 4. Storage Layer

### ChromaDB

`MemoryStore` uses a `PersistentClient` which writes to a local
directory (default `./.chroma`).  This gives:

- **Persistence** across Python process restarts.
- **Test isolation** — each test gets its own `tmp_path` directory so
  collections never share state.

```python
chromadb.PersistentClient(
    path=path,
    settings=Settings(anonymized_telemetry=False),
)
```

The collection is created with `hnsw:space=cosine` so distances are
cosine distances (0 = identical, 2 = opposite).  The store converts to
similarity at query time: `similarity = 1.0 − distance`.

### Embedding function

`SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`
produces 384-dimensional vectors.  The model runs fully offline once
downloaded.  It is the default only when the `[local]` extra is installed; to
use a different provider pass `MemoryStore(embedding_function=…)` or set
`AI_HOUKAI_EMBEDDER` (§24).

### HNSW index

ChromaDB uses the HNSW (Hierarchical Navigable Small World) graph for
approximate nearest-neighbour search.  At the scale of a single agent's
memory (hundreds to low thousands of entries), exact search would also
be fine — HNSW ensures queries stay fast as collections grow.

### One gateway for writes

Every `collection.add`, `update`, `upsert` and `delete` is made by
`memory_system/gateway.py`, and a test fails if one appears elsewhere. What must
hold for all of them is therefore said once: the in-flight marker (§35), the
embedder check (§35), the lock a backup waits for (§19), the cap (§36) and the
index of incoming links (§12).

An operation made of several writes, or of a write and its journal entry, is
marked `@whole`, and a backup sees all of it or nothing. Locks are always taken in
the order write, trash, journal.

---

## 5. Memory Lifecycle

```
                 ┌─────────────────────┐
                 │    remember(text)   │  ← optional ttl_seconds / expires_at
                 └────────┬────────────┘
                          │  UUID assigned
                          │  text embedded (384-dim)
                          │  metadata written
                          ▼
                 ┌─────────────────────┐
                 │   ChromaDB HNSW     │◄── persists to disk
                 └────────┬────────────┘
          ┌───────────────┼──────────────┬─────────────────┬───────────────┐
          ▼               ▼              ▼                 ▼               ▼
   recall(query)    list_recent()   edit(id, …)       forget(id)    purge_expired()
          │               │              │                 │               │
     vector search   chronological  in-place update   hard delete   hard-delete every
     metadata filter    sort        re-embeds on      returns bool   memory past its TTL
   hide superseded  hide superseded text change                     (journaled, actor
    + expired         + expired                                      "purge")
          │
          ▼
    _touch(memory)
    ├── last_accessed = now
    └── access_count += 1
```

**Expiry (TTL).** `remember(ttl_seconds=…)` or `remember(expires_at=…)` stamps
an `expires_at` epoch. Once it passes, the memory is **soft-hidden** — excluded
from `recall()` and `list_recent()` by default (like superseded), overridable
with `include_expired=True` — but still physically present and fetchable by id.
`purge_expired()` reclaims the storage with a per-row journaled `forget`
(actor `"purge"`); unlike decay's `prune()` it ignores `protect_types` (an
explicit TTL is a stronger signal than the decay heuristic). The scheduled
maintenance tick runs it automatically on a `purge_every` cadence (§17).

`edit()` updates fields of an existing memory **keeping its id**: omitted
fields stay unchanged (`source` uses a sentinel so `source=None` explicitly
clears it), text changes are re-embedded, and links / supersede state /
access tracking / `created_at` all survive — unlike a `forget()` +
`remember()` round-trip. The change is journaled (op `edit`, with
before/after snapshots) and reversible via `undo()`; a call that changes
nothing is a true no-op (no write, no journal entry).

#### recall() filtering pipeline

1. Build the `where` clause (`_build_where`) from `type`, `min_importance`,
   `source`, `since`, `until` and over-fetch a cosine pool.
2. Post-filter by `tag` (ChromaDB only supports `$eq` on scalar fields,
   not array membership — tag filtering happens in Python).
3. Score the pool: weighted hybrid (`_hybrid_score`), `fusion="rrf"`
   (`_rrf_score`), or semantic (`_semantic_filter`); `min_cosine` drops any
   candidate below an absolute cosine floor.
4. **Drop expired** memories (`expires_at != 0 and expires_at <= now`) unless
   `include_expired=True` — a post-filter, so pre-TTL records (no key) are
   unaffected (§21).
5. **Rerank** (optional): if a `reranker` is configured (per-store or per-call),
   rescore the surviving pool with it and re-sort before the cut (§14).
6. Optional re-selection: when `diversity` or `dedup_threshold` is set,
   `_mmr_select` re-orders/drops near-duplicates (min-max-normalising
   relevance first); otherwise take the top-k.
7. Unless `touch=False`, batch-bump access tracking for **all** hits in ONE
   Chroma write (`_touch_many`).
8. Optional multi-hop graph expansion out to `expand.depth` with a per-hop
   `expand.decay` multiplier (`_expand_links`).
9. Return `(Memory, score)` pairs — or `(Memory, score, breakdown)` triples
   when `explain=True` (§14).

#### recall_pack() — token-budgeted assembly

`recall_pack()` is a thin read-path layer over `recall()` that solves the
agent's real consumption pattern: *"fill ~N tokens of context with the most
useful memory,"* not *"give me exactly k rows."*

1. Rank candidates via `recall(query, k=max_items, …)` — inheriting hybrid
   scoring (the pack default), tag/type filters, link expansion, superseded
   exclusion, and `_touch()` for free. No query logic is duplicated.
2. Walk candidates in rank order, rendering each as `- (type) text` and
   estimating its token cost. Greedily admit items while the running total
   stays within `token_budget`; a candidate that doesn't fit is skipped but
   the walk continues, so a smaller lower-ranked memory can still slot in.
3. Return a `PackResult` — the rendered block (`text`), the admitted `items`
   (each with its `score` and `tokens`), `used_tokens`, `budget`, and a
   `truncated` flag (true when any ranked candidate was dropped to fit).

Token estimation is tokenizer-free (`max(1, round(len/4))`), so `token_budget`
is a **soft ceiling** covering the memory lines only — the header is excluded.
Callers needing exact budgets pass `token_counter=`. The budget has no
data-model impact and is purely additive on the read path.

`recall_pack()` forwards `fusion` / `diversity` / `dedup_threshold` /
`min_cosine` / `touch` straight through to `recall()`, so all the ranking
controls from §14 are available on the pack path too. With `compress=True`,
candidates that were dropped for exceeding the budget are clustered by
token-Jaccard similarity (`compress_threshold`, default `0.30`); each cluster
of ≥ `compress_min_group` (default `2`) members is folded into a single
`- (compressed)` summary line that is packed if it fits the remaining budget,
surfaced separately as `compressed_groups`.

![recall_pack greedy token-budget packing, default vs compress=True](resources/recall_pack_budget.png)

*Greedy fit to the default `token_budget = 800`: items are admitted in rank
order until the budget is exhausted; an item too large for the remaining space
is skipped while the walk continues, so a smaller lower-ranked memory can still
slot in. `compress=True` folds the dropped candidates into one `- (compressed)`
summary line when they cluster.*

#### auto_context_pack() — multi-angle fan-out

`auto_context_pack()` sits alongside `recall_pack()` for tasks with compound
concepts. It extracts up to `max_phrases` key bigram/keyword phrases from the
task (`extract_key_phrases`), runs `recall()` for the task **and** each phrase
angle independently, deduplicates by id (keeping the **best** score seen per
memory), then packs greedily through the **same** packer (`_pack_ranked`) that
`recall_pack()` uses — so `compress` works here too. It also accepts
`min_cosine` (an absolute floor applied to every fan-out query, so an
off-topic task injects nothing rather than weak padding) but deliberately
omits `fusion="rrf"`, whose pool-relative scores are not comparable across the
different fan-out pools (see §14).

The query list itself comes from `fanout_queries()`, which is the task followed by its phrases **with duplicates dropped**, compared
case-insensitively over collapsed whitespace. A short task is frequently
identical to its own top phrase — a one-word task always is, and
`"android client"` tokenizes to exactly that bigram — so the plain
`[task] + extract_key_phrases(task)` embedded and recalled the same query twice.
It is exported because the HTTP and MCP surfaces report the fan-out back to the
caller: they call the same helper rather than re-deriving the list and drifting
from what was actually searched.

---

## 6. Decay Engine

### Formula

```
score(m) = importance × exp(−λ × days_since_last_access) × reinforcement × usefulness
reinforcement = 1 + frequency_weight × ln(1 + access_count)
usefulness    = max(0.1, 1 + utility_weight × (2 × utility − 1))
```

| Parameter | Default | Effect |
|---|---|---|
| `decay_rate` (λ) | `0.1` | Half-life ≈ 7 days for importance=0.5 |
| `min_score` | `0.05` | Prune threshold |
| `protect_types` | `("procedural",)` | Types immune to pruning |
| `frequency_weight` | `0.0` | Recall reinforcement strength (0 = off) |
| `utility_weight` | `0.0` | How much feedback counts (0 = off; §37) |

![Exponential decay curves for importance 0.90/0.50/0.30 against the 0.05 prune line](resources/decay_curves.png)

*With λ = 0.1 a memory crosses the `min_score = 0.05` prune line at ~29 days
(importance 0.90), ~23 days (0.50), or ~18 days (0.30); the dotted line marks
the ≈6.9-day half-life.*

![Decay survival region over importance × idle days](resources/decay_heatmap.png)

*The same score as a 2-D field — everything above the red `0.05` contour is
retained, everything below is pruned.*

### Recall reinforcement

`access_count` (incremented on every `recall()` hit) feeds back into the
score: a frequently-recalled memory ages out more slowly than an untouched
one of equal importance and age. With the default `frequency_weight = 0.0`
the reinforcement factor is exactly `1.0`, so scoring matches the
recency-only behaviour and nothing changes. As `frequency_weight` rises,
often-used memories resist pruning — e.g. `0.2` lets a memory recalled ~10
times survive a prune that drops its never-reread twin. Note the score can
then exceed `importance`; `min_score` is compared against the reinforced
value. Configurable via `[maintenance.decay].frequency_weight`,
`houkai prune --frequency-weight`, and the `MaintenanceScheduler`.

![Reinforcement multiplier and the extra survival days recalls buy](resources/reinforcement.png)

*The multiplier grows with `ln(1 + access_count)`, so each extra recall resists
decay a little less than the last; the right panel converts that into days of
added lifetime before the prune line.*

Score examples with λ=0.1 (no reinforcement, `frequency_weight=0`):

| importance | age | score | verdict |
|---|---|---|---|
| 0.9 | 1 day | 0.81 | kept |
| 0.9 | 7 days | 0.45 | kept |
| 0.9 | 30 days | 0.04 | **pruned** |
| 0.5 | 1 day | 0.45 | kept |
| 0.1 | 7 days | 0.05 | **pruned** |

### Tuning λ

| λ | Half-life (imp=0.5) | Use case |
|---|---|---|
| 0.01 | ~69 days | Long-lived knowledge bases |
| 0.05 | ~14 days | Normal agent memory |
| 0.1 | ~7 days | Fast-changing environments |
| 0.2 | ~3.5 days | Ephemeral session contexts |

![Decay curves for λ = 0.05/0.10/0.20 at importance 0.50](resources/halflife.png)

*Turning λ up steepens the forgetting curve: 0.05 → ~14-day half-life,
0.10 → ~7, 0.20 → ~3.5.*

![Half-life as a function of decay_rate, t½ = ln2/λ](resources/halflife_vs_lambda.png)

*Half-life is `ln(2)/λ`, so it falls off hyperbolically as λ rises — the three
marked points are the defaults from the table above.*

### API

```python
from ai_houkai.memory_system import MemoryStore, DecayEngine

engine = DecayEngine(store, decay_rate=0.1, min_score=0.05,
                     protect_types=("procedural",),
                     frequency_weight=0.0)   # >0 → frequent recalls resist decay

score     = engine.score(mem)            # single memory
pairs     = engine.score_all()           # all, sorted desc
candidates = engine.prune(dry_run=True)  # preview
removed    = engine.prune()              # delete stale memories
```

`now` can be overridden in both `score()` and `prune()` for
deterministic testing or time-travel simulations.

---

## 7. Reflection Engine

Implements the **Generative Agents** reflection pattern: cluster
semantically similar episodic memories and condense them into a single
semantic "summary" memory.

### Algorithm

```
1. Fetch candidates of the configured types from ChromaDB (with embeddings).
2. Sort by importance descending — highest importance seeds first.
3. Greedy single-linkage clustering:
      for each unseeded memory (highest importance first):
          start a new cluster with this memory as seed
          absorb every other unseeded memory whose cosine
          similarity to the seed ≥ similarity_threshold
4. Discard clusters with fewer than min_cluster_size members.
5. Skip any cluster whose members are already at max_level.
6. For each qualifying cluster:
      text       = summarizer(cluster_members)
      tags       = ["reflection", "level:N"] + union of source tags
      importance = mean(source importances)
      trust      = worst trust among the sources
      store new semantic memory  →  MemoryStore.remember()
7. consolidate: none = leave sources; soft = supersede them;
   hard = delete them.
```

### What gets clustered, and how deep

`types` was hard-coded to `("episodic",)`, which had two consequences. Semantic
memories — **including reflections themselves** — never consolidated, so a
long-lived store accumulated summaries without bound; and `feedback` /
`procedural` never benefited at all. It is now a parameter, defaulting to
`("episodic",)` so existing behaviour is unchanged.

Letting reflections re-cluster raises the opposite risk: a summary of summaries
of summaries, eating the store. Each summary is tagged `level:N` and a cluster
whose members already sit at `max_level` is skipped. `max_level=1` (the default)
reproduces the old behaviour — summaries are produced but never re-summarised —
and raising it builds a deliberate tier hierarchy.

A summary inherits the **worst** trust among its sources: reflecting over
content the agent did not author would otherwise launder it into a `trusted`
memory that `min_trust="trusted"` happily returns (§27). It is born `pinned`
only when `consolidate` removes the sources from the working set — see §27.

Candidates are filtered before clustering, and the reasons rhyme. A
**superseded** row was already consolidated, so re-clustering it would emit a
duplicate summary every run. A **lapsed** row (§21) is hidden from recall and
waiting for `purge_expired`; folding it in would copy its text into a fresh
summary carrying no TTL of its own, turning a deliberate lifetime into a
permanent row. In both cases a summary must not grant its sources more reach
than they had — the same rule as the trust inheritance above.

**Known limitation.** `_cluster` is O(n²) over a pure-Python `_cosine`: fine at
a thousand memories, painful at twenty thousand. The cheap mitigation, if it
ever bites, is to cluster within a vector-index candidate pool rather than the
full cross-product.

### Clustering properties

- **Seed-based**: highest-importance memory anchors each cluster.
- **Single-linkage**: a memory joins if similar to the *seed*, not all
  existing members — O(n) per seed, avoids chaining artefacts.
- **Non-overlapping**: each memory belongs to at most one cluster.

### Similarity threshold guide

| threshold | Effect |
|---|---|
| 0.95 | Only near-duplicates |
| 0.80 | Same topic, similar phrasing |
| 0.75 | Same topic, varied phrasing (default) |
| 0.60 | Broadly related content |

### Default summarizer (extractive)

```python
def _default_summarizer(memories):
    ordered = sorted(memories, key=lambda m: m.importance, reverse=True)
    body = " | ".join(m.text for m in ordered)
    return ("[Reflection ×N] " + body)[:512]
```

### LLM summarizers (`summarizers.py`)

`build_summarizer(spec)` turns a `provider:model` string into a
summarizer callable:

```python
from ai_houkai.memory_system import ReflectionEngine, build_summarizer

engine = ReflectionEngine(store, summarizer=build_summarizer("ollama:llama3.1"))
```

| Provider | Transport | Notes |
|---|---|---|
| `extractive` | — | the built-in default; also used for `None`/`""` |
| `ollama:MODEL` | stdlib `urllib` → OpenAI-compat `/v1/chat/completions` | no SDK dependency; `OLLAMA_BASE_URL` env (default `http://localhost:11434`); model may contain colons (`ollama:llama3.1:8b`) |
| `openai:MODEL` | `openai` SDK (lazy import) | raises ImportError with an `ai-houkai[openai]` hint if absent |
| `anthropic:MODEL` | `anthropic` SDK (lazy import) | `ai-houkai[claude]` hint; joins `text` content blocks |

All providers share one prompt (`render_prompt()`): events ordered by
importance, an instruction to produce a 1–3 sentence summary without
inventing facts.

**Fallback wrapper** (default on): if the LLM call raises or returns
empty/whitespace output, the extractive summarizer is used for that
cluster and a warning is logged.  This matters because reflection runs
unattended inside the maintenance daemon — a down Ollama box must not
fail the tick.  Pass `fallback=False` to surface errors instead.

Spec errors (`unknown provider`, missing model) raise `ValueError` at
build time, so a typo'd config fails fast at CLI/daemon startup — not
silently at 3 AM inside a tick.

The single config key `[maintenance.reflect].summarizer` (env override
`AI_HOUKAI_SUMMARIZER`) feeds all three consumers: `houkai reflect`
(overridable per-run with `--summarizer`), `houkai maintenance
tick/run/start`, and the MCP `maintenance_tick` tool.

### Custom summarizer

Any `Callable[[list[Memory]], str]` still works:

```python
def my_summarizer(memories):
    prompt = "\n".join(m.text for m in memories)
    return call_llm(f"Summarise these events into one insight:\n{prompt}")

engine = ReflectionEngine(store, summarizer=my_summarizer)
```

### API

```python
from ai_houkai.memory_system import MemoryStore, ReflectionEngine

engine = ReflectionEngine(store,
                          similarity_threshold=0.75,
                          min_cluster_size=2,
                          summarizer=None,
                          types=("episodic",),   # what to cluster
                          max_level=1)           # tiers of reflection-of-reflection

clusters = engine.clusters()              # list[list[Memory]], no writes
previews = engine.reflect(dry_run=True)   # list[Memory], not persisted
created  = engine.reflect()               # persist summaries, sources untouched
created  = engine.reflect(consolidate=True)   # + supersede the sources
created  = engine.reflect(consolidate="hard") # + delete the sources
```

### ChromaDB numpy array guard

ChromaDB returns embeddings as numpy arrays.  Using `raw or []` raises
`ValueError: The truth value of an array is ambiguous`.  The engine
uses an explicit `None` check:

```python
raw  = res.get("embeddings")
embs = [] if raw is None else raw   # safe for numpy arrays
```

---

## 8. MCP Server

`ai_houkai/mcp_server/server.py` uses the MCP SDK's server class (2.x, §39) to expose 67 tools. Parameters marked `?` are optional; the
lists below are the live tool schemas.

**Core tools**

| Tool | Parameters | Purpose |
|---|---|---|
| `remember` | `text`, `type?`, `tags?`, `importance?`, `source?`, `on_conflict?`, `polarity?`, `expires_at?`, `ttl_seconds?`, `pinned?`, `trust?`, `idempotent?`, `valid_from?`, `valid_until?`, `entities?`, `anchors?` | Store a memory → `{id, stored, importance, expires_at}`, or `{stored:false, conflicts:[…]}`; an idempotent repeat returns the existing row with `stored:false` |
| `remember_many` | `items`, `batch_size?`, `on_conflict?`, `idempotent?` | Batched bulk write (`ceil(N/batch)` encodes) → `{stored, ids}`; `on_conflict=raise` unsupported |
| `get` | `memory_id` | Fetch one memory by exact id |
| `edit` | `memory_id`, `text?`, `type?`, `tags?`, `importance?`, `polarity?`, `source?`, `clear_source?`, `expires_at?`, `pinned?`, `trust?`, `valid_from?`, `valid_until?`, `entities?`, `anchors?` | Update fields in place, keeping the id; journaled and undoable |
| `recall` | `query`, `k?`, `type?`, `tag?`, `min_importance?`, `source?`, `since?`, `until?`, `mode?`, `overfetch?`, `include_superseded?`, `include_expired?`, `explain?`, `fusion?`, `diversity?`, `dedup_threshold?`, `min_cosine?`, `graph?`, `touch?`, `expand_rels?`, `expand_depth?`, `expand_cap?`, `expand_score?`, `expand_decay?`, `expand_rerank?`, `expand_score_by?`, `expand_lift?`, `preset?`, `project?`, `lexical_index?`, `min_trust?`, `as_of?`, `sanitize_query?`, `entity?`, `entity_weight?`, `utility_weight?`, `context?`, `exclude_tags?` | Semantic or hybrid search → list of memories with `score` (and `explain` when asked) |
| `recall_pack` | `query`, `token_budget?`, `type?`, `tag?`, `min_importance?`, `source?`, `since?`, `until?`, `mode?`, `max_items?`, `include_superseded?`, `compress?`, `compress_threshold?`, `compress_min_group?`, `fusion?`, `diversity?`, `dedup_threshold?`, `min_cosine?`, `graph?`, `touch?`, `header?`, `expand_rels?`, `expand_depth?`, `expand_cap?`, `expand_score?`, `expand_decay?`, `expand_rerank?`, `expand_score_by?`, `expand_lift?`, `preset?`, `project?`, `lexical_index?`, `min_trust?`, `include_pinned?`, `as_of?`, `sanitize_query?`, `fence?`, `entity?`, `entity_weight?`, `utility_weight?`, `context?`, `exclude_tags?`, `surface_conflicts?` | Token-budgeted context block → `{text, used_tokens, budget, truncated, items, compressed_groups}` |
| `auto_context` | `task`, `token_budget?`, `max_phrases?`, `mode?`, `min_cosine?`, `touch?`, `header?`, `compress?`, `compress_threshold?`, `compress_min_group?`, `lexical_index?`, `min_trust?`, `sanitize_query?`, `fence?`, `utility_weight?`, `project?` | Context block from a task description, fanned out over several recall angles |
| `forget` | `memory_id` | Permanently delete one memory |
| `list_recent` | `limit?`, `include_superseded?`, `include_expired?` | Most recently created memories |
| `stats` | — | `{count, path, collection}` |
| `metrics` | — | Runtime counters and recall latency (§22) |
| `ready` | — | Readiness probe: store reachable, embedder working |
| `feedback` | `ids`, `signal`, `weight?`, `query?` | Say whether recalled memories were `helpful`, `unhelpful` or `wrong` → `{rated, unknown}` (§37) |
| `gap_open` | `question`, `tags?`, `importance?` | Record that memory does not hold something (§40) |
| `gap_list` | `status?`, `limit?` | What is known not to be held: `open`, `resolved` or `all` |
| `gap_resolve` | `gap_id`, `answer_id` | Close a gap with the memory that answers it |

**Linking tools**

| Tool | Parameters | Purpose |
|---|---|---|
| `link` | `src_id`, `dst_id`, `rel?` | Add a directed link |
| `unlink` | `src_id`, `dst_id`, `rel?` | Remove link(s); all rels when `rel` is omitted |
| `neighbors` | `memory_id`, `rel?`, `direction?`, `depth?` | Memories reachable over links |
| `subgraph` | `memory_ids`, `depth?` | Link graph around the given ids |
| `find_path` | `from_id`, `to_id`, `max_depth?` | Shortest undirected link path between two memories |

**Conflict and curation tools**

| Tool | Parameters | Purpose |
|---|---|---|
| `find_conflicts` | `memory_id?`, `threshold?` | Duplicates and contradictions, for one memory or the whole store |
| `supersede` | `old_id`, `new_id` | Soft-delete `old_id` in favour of `new_id` |
| `restore` | `memory_id` | Undo a supersede |
| `merge` | `target_id`, `other_id`, `separator?` | Fold one memory into another, re-pointing incoming links (§26) |
| `versions` | `memory_id` | Past text states of a memory |
| `list_tags` | `include_superseded?` | Every tag with its usage count |
| `rename_tag` | `old`, `new` | Rename a tag across the collection |
| `merge_tags` | `sources`, `into` | Fold several tags into one |
| `delete_tag` | `tag` | Strip a tag from every memory |

**Trash tools (§26)**

| Tool | Parameters | Purpose |
|---|---|---|
| `trash` | `memory_id` | Recoverable delete |
| `trash_list` | — | Everything in the trash |
| `trash_restore` | `memory_id` | Bring a trashed memory back with id, tags and links |
| `trash_purge` | `memory_id?`, `older_than_days?` | Permanently drop trashed memories |

**Source, session and fact tools (§29–§33)**

| Tool | Parameters | Purpose |
|---|---|---|
| `ingest` | `text`, `source`, `type?`, `tags?`, `importance?`, `trust?`, `chunker?`, `max_chars?`, `min_chars?`, `classify?`, `on_stale?`, `restore_missing?`, `max_chunks?`, `card?`, `dry_run?` | File a document; repeat it to update only what changed |
| `list_sources` | `prefix?` | Every tracked source |
| `forget_source` | `source`, `dry_run?`, `hard?` | Remove every chunk filed from a source |
| `checkpoint` | `items`, `diary?`, `dedup_threshold?` | File a session's worth of memories at once |
| `diary_write` | `agent`, `entry`, `topic?`, `project?`, `importance?`, `idempotency_key?` | Append to an agent's diary |
| `diary_read` | `agent`, `last_n?`, `project?`, `since?` | Its latest entries |
| `wakeup` | `token_budget?`, `project?`, `min_trust?` | The context a new session starts with |
| `spool_status` | — | What client hooks have queued |
| `suggest_links` | `max_links?`, `max_per_memory?`, `basis?`, `min_count?` | Propose links between memories that share names, or (`basis="corecall"`) that are recalled together |
| `apply_links` | `plan`, `force?` | Create the proposed links, of either kind of plan |
| `fact_assert` | `subject`, `predicate`, `object`, `valid_from?`, `single_valued?`, `importance?`, `trust?`, `source?` | State a fact, ending the previous value |
| `fact_retract` | `subject`, `predicate`, `object?`, `ended?` | End a fact without a new value |
| `fact_query` | `subject?`, `predicate?`, `as_of?`, `include_history?`, `min_trust?` | Facts that hold now or held then |
| `fact_timeline` | `subject`, `limit?` | Everything recorded about a subject |

**Maintenance and audit tools**

| Tool | Parameters | Purpose |
|---|---|---|
| `maintenance_tick` | `reflect_apply?` | Run one scheduled tick; `reflect_apply` omitted → config `[maintenance.reflect] apply` |
| `purge_expired` | `dry_run?` | Hard-delete TTL-expired memories (§21) |
| `journal_tail` | `n?`, `op?`, `since_seconds?` | Recent journal entries, newest first |
| `history` | `memory_id` | Full journaled timeline of one memory (§18) |
| `state_at` | `ts` | Store reconstructed as of `ts` (§18) |
| `get_at` | `memory_id`, `ts` | One memory as of `ts` (§18) |
| `changes` | `since?`, `limit?`, `include?` | What changed after a journal number → `{changes, next, head, reset}` (§18) |
| `undo` | `ts?`, `memory_id?`, `seq?` | Reverse a journaled mutation, the newest by default |
| `nuke` | `confirm?` | Delete every memory in the collection; requires the confirm string |
| `erase_scope` | `owner_id?`, `agent_id?`, `session_id?`, `apply?`, `confirm?` | Erase one scope from every file the store keeps; counts only without `apply`, which needs `confirm="ERASE"` (§38) |
| `pii_scan` | `limit?` | Which memories hold personal data: ids and kinds, never a value (§38) |
| `verify_code` | `memory_ids?` | Which memories are about code that has changed since (§41); changes nothing |
| `reanchor` | `memory_ids?` | Follow code that only moved; for named memories, tie them to the code as it is now (§41) |
| `compact_journal` | `keep_days?` | Fold journal history older than that into one snapshot per memory (§38) |
| `eval_recall` | `cases`, `k?`, `mode?`, `fusion?`, `graph?`, `diversity?`, `dedup_threshold?`, `min_cosine?` | Score retrieval against a gold set, read-only (§28) |
| `export` | `path`, `include_vectors?`, `include_superseded?`, `type?`, `tag?`, `since?` | Write a `.ahkai` archive |
| `import` | `path`, `on_conflict?`, `regenerate_vectors?`, `dry_run?`, `evict?` | Read a `.ahkai` archive |
| `backup` | `path?`, `tar?` | Back up the whole store on the server's machine (§19). There is no restore tool: restoring needs the server stopped |
| `sync` | `dry_run?` | Take in and hand on changes through the folder set on the server (§42) |

`maintenance_tick` honours the `[maintenance]` schedule from
`~/.config/ai_houkai/config.toml` — jobs only run when their interval has
elapsed, **including dry-run reflection** (the schedule gates the work, not
the writes), so MCP clients may call it freely (see §17). `reflect_apply`
defaults to the config's `[maintenance.reflect] apply` setting; when it
resolves to false, `reflected` is the number of summaries a real run
*would* create and `reflect_applied` is `false`.

Configuration via environment variables:

| Variable | Default |
|---|---|
| `AI_HOUKAI_PATH` | `./.chroma` |
| `AI_HOUKAI_COLLECTION` | `ai_houkai` |
| `AI_HOUKAI_MCP_PROFILE` | `full` (also `standard`, `core`; §34) |
| `AI_HOUKAI_READ_ONLY` | off (§34) |
| `AI_HOUKAI_MAX_MEMORIES` / `AI_HOUKAI_QUOTA_POLICY` | no cap / `reject` (§36) |
| `AI_HOUKAI_CODE_ROOT` | the repository the server was started in (§41) |
| `AI_HOUKAI_SYNC_DIR` | none: `sync` is refused (§42) |

### Resources and prompts

Next to the tools, which the model calls, MCP has resources, which a client
attaches, and prompts, which a user picks.

| Resource | Holds |
|---|---|
| `houkai://wakeup` | what a new session starts with (§30) |
| `houkai://pinned` | the standing instructions |
| `houkai://recent` | the newest memories |
| `houkai://stats` | counts, and the quota if there is one |
| `houkai://memory/{id}` | one memory |
| `houkai://diary/{agent}` | an agent's latest diary entries |
| `houkai://facts/{subject}` | what holds about a subject now |

| Prompt | Asks the agent to |
|---|---|
| `recall-first` | look in memory before starting a task |
| `checkpoint-session` | save what this session decided and learned |
| `remember-decision` | record one decision with its reason |
| `what-do-you-know` | say what memory holds on a topic |
| `review-conflicts` | go through contradictions with the user |
| `curate-topic` | tidy the memories on a topic |

A client can subscribe to a resource and is told when it changed (§39).
Reading a resource does not touch the memories in it, so a client that refreshes
one does not keep it from decaying. Text from memory is fenced (§35) and held to
800 tokens. A prompt quotes no memory; it names the tools to call.
`data/mcp_surface.json` says which profile offers which, and a prompt whose tools
the active mode hides is hidden with them.

The `run()` function is the **console-script entry point**:

```python
# ai_houkai/mcp_server/server.py
def run() -> None:
    mcp.run()

# pyproject.toml
[project.scripts]
ai-houkai-mcp = "ai_houkai.mcp_server.server:run"
```

### Claude Code integration

Claude Code discovers MCP servers from `~/.claude.json` (user scope) or a
project-level `.mcp.json` — **not** from `settings.json`, which has no
`mcpServers` key. The supported registration interface is
`claude mcp add --scope user|project`, and the installer prefers it.

```
Claude Code CLI
    │
    │  reads at startup / per-invocation
    ▼
~/.claude.json (user scope)  /  ./.mcp.json (project scope)
    │
    │  spawns subprocess
    ▼
ai-houkai-mcp                         (console script)
    │
    │  stdio transport (JSON-RPC 2.0)
    ▼
ai_houkai.mcp_server.server  ──►  MemoryStore  ──►  ChromaDB on disk
```

**Quickest setup** — one command:

```bash
claude mcp add ai-houkai -- ai-houkai-mcp
```

**Programmatic setup** — three equivalent paths, all backed by the same
installer module (`ai_houkai.installers.claude_code`):

```bash
# console script (installed by pip)
ai-houkai-install-claude-code --install

# python -m
python -m ai_houkai.installers.claude_code --install

# example wrapper (also offers --demo)
python examples/06_claude_code.py --install
```

**Library usage** — embed installation in your own bootstrap scripts:

```python
from ai_houkai.installers import ClaudeCodeInstaller

inst = ClaudeCodeInstaller(
    memory_path = "~/.ai_houkai/.chroma",
    collection  = "my_project",          # per-project namespace
)
inst.install()                   # `claude mcp add --scope user`, or ~/.claude.json
inst.install(scope="project")    # project scope → ./.mcp.json
inst.verify()
print(inst.claudemd_snippet())
```

The installer is a small dataclass (no global state, idempotent
registration, atomic JSON-merge into existing `mcpServers`) so it composes
well with project scaffolding tooling.

#### CLAUDE.md guidance

Adding memory instructions to `CLAUDE.md` teaches Claude Code *when*
to use the tools autonomously — without the user needing to prompt:

```markdown
## Memory (AI-Houkai MCP)
- recall() before starting any task
- remember() conventions, decisions, corrections
- edit() to fix or refine an existing memory (keeps id, links, history)
- forget() outdated facts
```

Generate a full snippet: `python examples/06_claude_code.py --claudemd`

### Claude Desktop integration

```
Claude Desktop
    │
    │  reads at startup
    ▼
~/.config/claude/claude_desktop_config.json   (Linux)
~/Library/Application Support/Claude/…        (macOS)
%APPDATA%\Claude\…                             (Windows)
    │
    │  spawns subprocess
    ▼
python -m ai_houkai.mcp_server.server
    │
    │  stdio transport (JSON-RPC 2.0)
    ▼
MemoryStore ──► ChromaDB on disk
```

`examples/03_claude_desktop.py --install` locates the platform-specific
config path and patches the `mcpServers` block automatically.

---

## 9. Installers

The `ai_houkai.installers` subpackage isolates the boilerplate needed to
register the MCP server with various MCP clients.  Three installers ship
today — **Claude Code**, **Cursor**, and **OpenCode** — all built on a
shared `common.py`: command resolution, JSON load/patch/write, the
`merge_server_block()` read-modify-write, the `verify_server()` smoke test,
the one `MEMORY_GUIDE` all three snippets wrap, and the
`JSONConfigInstaller` base that Cursor and OpenCode subclass outright.  The logic
used to live inside `examples/06_claude_code.py`; promoting it to a real
module means:

- Third-party tools can import the installers as a library.
- The console scripts (`ai-houkai-install-claude-code`,
  `ai-houkai-install-cursor`, `ai-houkai-install-opencode`) are available
  immediately after `pip install ai-houkai` — no example file required.
- Tests can target the installers directly without `spec_from_file_location`
  hacks for digit-prefixed examples.

### `ClaudeCodeInstaller`

```python
@dataclass
class ClaudeCodeInstaller:
    memory_path: str = "~/.ai_houkai/.chroma"
    collection:  str = "claude_code"
    config_path: str = "~/.claude.json"   # direct-write fallback (user scope)
    server_name: str = "ai-houkai"
    extra_env:   dict = {}

    def build_env(self)            -> dict
    def build_mcp_block(self)      -> dict       # {"type": "stdio", ...}
    def build_settings_block(self) -> dict
    def install(self, *, scope="user") -> str    # what was written (cmd or path)
    def print_config(self)         -> None
    def verify(self)               -> bool
    @staticmethod
    def claudemd_snippet()         -> str
```

### Behaviour

- **CLI-first**: when `claude` is on PATH, `install()` shells out to
  `claude mcp remove` + `claude mcp add --scope user|project` — robust to
  future config-layout changes. Without the CLI it merges the stdio block
  into `~/.claude.json` (user) or `./.mcp.json` (project) directly.
- **Idempotent**: re-running `install()` replaces the `ai-houkai` entry
  but preserves all other servers and top-level keys.
- **Atomic writes**: direct config edits go through write-to-temp +
  `os.replace` (`common.write_json`) so a crash can never truncate the
  user's client config.
- **Unparseable config**: refuses and reports by default — treating garbage
  as `{}` would replace the user's whole client config with just our server
  block. `overwrite_unparseable=True` opts into replacing it, after parking
  a `.bak` copy of the original.
- **No import side effects**: the MCP server module creates its store
  lazily (`get_store()`, on first tool use), so importing the installers —
  or `ai_houkai.mcp_server.server` itself — never materialises a stray
  `./.chroma` or loads the embedding model. `verify()` reports the count of
  the store actually being installed (`memory_path`/`collection`), not the
  env-default one.
- **Common shape**: all installers expose the same surface
  (`build_mcp_block` / `build_settings_block` / `install` / `print_config`
  / `verify` + a client-specific guidance snippet) so callers can dispatch
  generically. For a client that simply stores its servers in a JSON file,
  that shape is now inherited rather than re-typed — subclass
  `JSONConfigInstaller` (below) and declare the differences.

### `CursorInstaller` and `OpenCodeInstaller`

Both are **subclasses of `common.JSONConfigInstaller`** and declare only
what differs:

| | Cursor | OpenCode |
|---|---|---|
| Settings file | `~/.cursor/mcp.json` (`--project` → `./.cursor/mcp.json`) | `~/.config/opencode/opencode.json` (`--project` → `./opencode.json`) |
| Config schema | same `mcpServers` block as Claude | own `mcp` schema: `command` array, `environment`, `enabled`, `type: local` |
| Default collection | `cursor` | `opencode` |
| Guidance snippet | `rule_snippet()` → `.cursor/rules/*.mdc` | `agents_snippet()` → `AGENTS.md` |
| Console script | `ai-houkai-install-cursor` | `ai-houkai-install-opencode` |

These two started as one file copied to the other, and stayed that way:
`_main()` (57 lines) and `verify()` (18) were character-for-character
identical, and the rest differed only in the strings above. The shared base
owns the identical parts —

```python
@dataclass
class JSONConfigInstaller:
    memory_path / collection / settings_path / server_name / extra_env
    mcp_command, build_env, build_settings_block
    install()        # merge-and-write, via common.merge_server_block
    print_config()   # the paste-this-block preview
    verify()         # smoke test + "is it registered in <file>"
    main(argv)       # the whole argparse front end
```

— and a subclass supplies `build_mcp_block()` plus a handful of class
attributes (`config_key`, `default_collection`, the config paths, the
reload hints, and the instruction snippet). `config_defaults()` is the one
extra hook, for OpenCode's top-level `$schema`. Each subclass is now under
40 lines of its own.

`ClaudeCodeInstaller` deliberately does **not** subclass it: it prefers the
`claude mcp add` CLI and only falls back to writing a file, and its public
field is `config_path`, not `settings_path`. It shares the file-level
helpers instead — including `merge_server_block`, which replaced its
hand-rolled copy of the same read-modify-write.

### Session hooks

`--hooks` and `--remove-hooks` work the same for all three; `HooksFile` in
`common.py` does the reading, merging and removing for the two JSON formats.

| | Where | What is written |
|---|---|---|
| Claude Code | `~/.claude/settings.json` | four hook groups that run `ai-houkai-hook` |
| Cursor | `~/.cursor/hooks.json` | the same command under Cursor's own event names |
| OpenCode | `~/.config/opencode/plugins/ai-houkai.js` | a plugin rendered from `data/opencode_plugin.js` |

Only entries that run our command are ever replaced or removed. The plugin file
carries a marker in its first line, and a file without it is left alone.

### One memory guide, three wrappers

`common.MEMORY_GUIDE` is the client-agnostic "when to use memory" text.
Each installer wraps it in its client's instruction-file format — a
`.cursor/rules/*.mdc` with YAML frontmatter, an `AGENTS.md` section, a
`CLAUDE.md` section — and adds nothing else.

It is shared because it did not used to be, and the copies drifted: the
Claude Code snippet had lost the `edit()` bullet and its two table rows.
Every snippet is now derived from the one source, and
`test_memory_guide_is_shared_not_copied` asserts it.

### Console script wiring (`pyproject.toml`)

```toml
[project.scripts]
ai-houkai-mcp                 = "ai_houkai.mcp_server.server:run"
ai-houkai-install-claude-code = "ai_houkai.installers.claude_code:_main"
ai-houkai-install-cursor      = "ai_houkai.installers.cursor:_main"
ai-houkai-install-opencode    = "ai_houkai.installers.opencode:_main"
houkai                        = "ai_houkai.cli.main:_main"
```

---

## 10. Agent Integrations

All agent examples share the same `_dispatch_tool(name, arguments)`
interface.  Only the SDK and message format differ.

### Unified dispatch signature

```python
def _dispatch_tool(name: str, arguments: str) -> str:
    inputs: dict = json.loads(arguments)   # JSON string in, JSON string out
    if name == "remember":   ...
    elif name == "recall":   ...
    elif name == "forget":   ...
    else: return json.dumps({"error": f"unknown tool: {name}"})
```

This JSON-string interface matches the OpenAI/Ollama function-calling
format natively.  The Claude example serialises its dict input before
calling dispatch.

### Provider comparison

| | Claude (`claude_agent.py`) | OpenAI (`04_openai.py`) | Ollama (`02_ollama_local_network.py`) |
|---|---|---|---|
| SDK | `anthropic` | `openai` | `openai` (compat endpoint) |
| Tool definition | `{"name":…,"input_schema":{…}}` | `{"type":"function","function":{…}}` | same as OpenAI |
| Tool call access | `block.name`, `block.input` (dict) | `tc.function.name`, `tc.function.arguments` (str) | same as OpenAI |
| Arguments | dict → `json.dumps()` | JSON string | JSON string |
| Endpoint | `api.anthropic.com` | `api.openai.com` | `localhost:11434/v1` |
| API key required | yes | yes | no |

### Message flow (generic)

```
user message
     │
     ▼
LLM API  ──►  tool_call: {name, arguments}
     │
     ▼
_dispatch_tool(name, arguments)
     ├── "remember" ──► store.remember()  ──► {"id":…, "stored":true}
     ├── "recall"   ──► store.recall()    ──► {"results":[…]}
     └── "forget"   ──► store.forget()    ──► {"deleted":true/false}
     │
     ▼
tool result appended to messages
     │
     ▼
LLM API  ──►  assistant reply to user
```

---

## 11. Test Architecture

### 3773 tests across 106 files

| File | Tests | What it covers |
|---|---|---|
| `test_maintenance.py` | 75 | Maintenance scheduler/daemon: tick, run-forever, duration parsing, state history, PID files, dry-run reflect schedule gating, **TTL purge job** (gating, state persistence, disabled); run history keyed per store + collection |
| `test_http_server.py` | 118 | HTTP/REST API: all endpoints, auth token, 404/405/400/413 handling, keep-alive body-drain, `/health` topology-leak guard, plus `/metrics`, `/purge_expired`, `history`, `state_at`, `get_at`, TTL + `include_expired` + `explain`, POST-`/recall` advanced knobs (`graph` weight + `expand` rerank gating), and `POST /memories/batch` bulk write (`remember_many`), plus the **surface boundaries**: a supplied 0 means zero on every count/depth/budget, a non-integer where an integer is required is 400 rather than truncated, and an empty batch is 200 (it created nothing), plus **browser drive-by protection** (any `Origin` → 403; tokenless servers refuse non-IP/non-localhost `Host`), batch items keeping `trust`/`pinned`/valid-time, `touch` on `/recall_pack` + `/auto_context`, and percent-decoded `DELETE /tags/{tag}` |
| `test_hybrid.py` | 55 | Hybrid retrieval: BM25 pool scoring, `HybridWeights`, blended ranking, link expansion, RRF fusion, MMR diversity & near-duplicate dedup, `min_cosine` gate, `explain` breakdowns, `recency_basis`, multi-hop expansion decay, CJK tokenization |
| `test_graph_fusion.py` | 30 | Graph-proximity fusion (`HybridWeights.graph`): PPR-lite spread math, weighted/RRF no-op at `graph=0`, hub lift, `explain` graph term; gated expansion (`ExpandSpec.rerank`): respects `k`, dedups, RRF scale-remap doesn't bury primaries, drops un-embeddable nodes, `seen_ids` shielding |
| `test_pack.py` | 90 | `recall_pack` / `auto_context_pack`: token-budget packing, truncation, custom counter, filters, rank-order preservation, near-duplicate compression, `min_cosine`, and `fanout_queries` (no duplicate fan-out query; a negative `max_phrases` is rejected, not reinterpreted) |
| `test_validation.py` | 64 | Shared validation layer: store enum vocabularies (incl. `lexical_index`, so the retired `"fts"` spelling errors instead of silently reading as `"pool"`), dangling-link rejection, HTTP body coercion + status codes (400/404, HEAD, non-ASCII auth), clean CLI errors, **zero-means-zero** for `limit`/`depth`/`token_budget`, and blank tags refused by the write path as well as the curation path; blank text refused by `remember` / `remember_many` |
| `test_cli.py` | 60 | CLI round-trips: remember → list → show → forget → nuke, tag/bump, link/neighbors/unlink, supersede/restore, export/import, stats, prune dry-run, stdin, pack, edit re-embed, interactive conflict resolution, **`--ttl` + `purge`**, `info` applying import's header checks, the store opened **lazily** (so `info` builds none), and the counts that slice locally (`list --limit`, `journal tail -n`, `eval -k`) refusing a negative and honouring a zero; `maintenance tick` exits non-zero when the purge job fails |
| `test_touch_flush.py` | 13 | Deferred access bumps (`touch_flush_interval`): off by default (each bump written at once); when on, recalls write nothing until a flush, reads (get, list) see the pending bumps, many bumps go out as one write, a touch after the interval flushes, flushes are absolute and safe after edit/forget and idempotent, a failed flush keeps its bumps, `touch()` bumps only what it is given, export flushes and nuke drops them, the interval is validated; the async store takes every sync constructor knob (embedder and reranker were missing) and flushes on close |
| `test_conflicts.py` | 62 | Conflict/contradiction detection, `on_conflict` policies, supersede/restore, negation heuristic, that a **lapsed** candidate never clashes with a new write, and that a refused `raise` write leaves no row, no journal entry and no metric behind; forgetting/trashing a superseder releases what it superseded, and `restore` hands back only a pin that supersede moved; supersede refuses cycles of any length and a second head (restore first); `find_conflicts(limit=)` keeps the strongest pairs; the whole-store scan's NumPy prefilter gives results identical to the unfiltered scan (threshold-edge pairs kept, fallback when NumPy cannot help, bit-identical cached-norm cosines) |
| `test_memory.py` | 34 | `MemoryStore`: remember, forget, nuke, recall (filters, touch control), list_recent, `Memory` dataclass serialisation; recall, list, tags and conflict scans make no `count()` round trip (empty and small stores still answer; the fast path refetches when a full page is filtered) |
| `test_links.py` | 28 | Typed links: `link`/`unlink`/`neighbors`/`subgraph`, direction, depth, cycles, dangling targets |
| `test_reflection.py` | 27 | `ReflectionEngine`: clustering, reflect (dry-run, consolidate, tags, custom summarizer), skips superseded **and lapsed** sources, polarity-cluster separation |
| `test_async_store.py` | 51 | `AsyncMemoryStore`: coroutine API parity with sync store (incl. `probe_embedding`/`readiness`), executor lifecycle, aclose, plus a mechanical signature check — walking the MRO, so the twelve curation methods inherited from `CurationMixin` are covered too — so a wrapper cannot quietly drop a parameter the sync method gained |
| `test_summarizers.py` | 24 | `build_summarizer`: spec parsing, ollama/openai/anthropic providers (stubbed), extractive fallback, config + scheduler wiring |
| `test_journal.py` | 41 | Append-only audit journal: tail/show/undo (incl. restore-after-forget), rotation, actor attribution, store/collection ownership, and archive replay/undo after reopening via canonical path aliases; undo-by-ts picks the closest entry in a batch, undo of a stale supersede is refused, undoing a superseder's remember releases its predecessor; `Journal.tail` reads backwards (same entries as a full read, damaged lines skipped, missing journal empty) |
| `test_ingest.py` | 29 | `chunk_text` + `houkai ingest` / `houkai collections` round-trips, and that splitting a long paragraph never loses a short fragment to the noise filter; a runaway sentence is broken at word boundaries and an unbroken blob sliced |
| `test_ttl.py` | 21 | **Expiry/TTL**: `remember(ttl_seconds/expires_at)`, recall + list hide-expired / `include_expired`, `edit`, `purge_expired` (dry-run, custom now, journaled), serialisation round-trip + migration |
| `test_vector_index.py` | 24 | **Damaged vector index**: a real store stripped of its HNSW files still counts, lists and exports every memory — `vector_index_ok` detects it, recall refuses to answer rather than reporting a false empty, and `rebuild_vectors` re-embeds from the surviving text; a second rebuild never clobbers the backup a failed one kept; Chroma index failures on query raise `VectorIndexError`, other errors pass through; memories missing one by one are found by `unindexed`, reported by `doctor` and re-embedded alone by `repair_vectors`; a backup keeps the vectors that are left |
| `test_edit.py` | 21 | `MemoryStore.edit()`: in-place update, re-embedding, journaling, undo, no-op detection, async wrapper, CLI edit/tag/bump, HTTP `PATCH` |
| `test_decay.py` | 26 | `DecayEngine`: score formula, score_all sorting, prune (dry-run, protect, custom now, empty store, routing to the trash, and not counting a row whose removal failed), recall reinforcement (`frequency_weight`) |
| `test_remember_many.py` | 30 | **Batch write**: `remember_many` input order/field mapping, batched embed (`ceil(N/batch)` `collection.add` calls), one-journal-entry-per-id + per-id undo, validation aborts before any write, `ignore`/`warn`/`supersede` (earlier-wins, no cycle) + `raise` rejected, TTL, async wrapper |
| `test_mcp_server.py` | 29 | MCP tools in-process: lazy `get_store()` env honoring, `edit` dicts, `maintenance_tick` config, plus `metrics`, `purge_expired`, `history`, `state_at`, `get_at`, TTL + `explain`, and `remember_many` (bulk store, bad-item + `raise` rejection); `maintenance_tick` uses the per-store state file |
| `test_importance.py` | 18 | `score_importance`: tier matching, modifiers, clamping, store/config wiring |
| `test_export_import.py` | 73 | Portable `.ahkai` archives: export filters, import conflict policies, dry-run, vector regen, and every shape of **broken archive** (not gzipped, truncated, empty, unparseable header, foreign `format`, future `version`, one bad row) raising one error class without writing anything; import refuses vectors from a different embedder (unless `regenerate_vectors`); hostile rows refused (over-long lines, wrong-dimension vectors even into an empty store, blank text, non-list tags, path-like ids, non-finite numbers); imports read and write per chunk with row-at-a-time outcomes, a failing batched write retried row by row, one dimension probe; damaged archives and rows are reported, not fatal |
| `test_tui.py` | 18 | TUI view models, Navigator stack, Textual pilot runs (list/detail, neighbors, search), parallel-link row collapse |
| `test_stats_health.py` | 15 | `houkai stats` and `--health` report: decay histogram, at-risk/stale counts, cluster detection, decay-formula alignment with `DecayEngine` (frequency reinforcement) and protected-type exclusion |
| `test_installers.py` | 62 | Claude Code installer: `claude mcp add` invocation, `~/.claude.json` / `.mcp.json` direct writes, config preservation, atomic `write_json`, side-effect-free import of installers and the MCP server module; session hooks for Cursor (`hooks.json`) and OpenCode (the plugin): other entries kept, foreign plugin file refused, removal |
| `test_eval.py` | 22 | Retrieval-quality metrics for `ai_houkai/eval.py`: recall/precision@k, MRR, (n)DCG, the `evaluate()` harness over a gold set |
| `test_trust.py` | 13 | **Provenance trust** rules: `worst_trust` takes the worst case (so a derived memory cannot launder its sources), `trust_rank` separates an *absent* level — old rows, which read as trusted — from an *unrecognised* one, which fails safe as least-trusted so a hand-edited or future-version row is filtered out rather than crashing a `min_trust` recall (ranked pool and the `include_pinned` lane alike) |
| `test_recall_filters.py` | 12 | `source`/`since`/`until` metadata filters pushed into ChromaDB `where` clauses |
| `test_doctor.py` | 39 | **Diagnostics**: `probe_embedding`/`readiness` (incl. embedder-failure, cache TTL, no-cache-on-failure, a deadline for an embedder that never answers), `GET /ready` (200/503, auth-exempt, sanitized body, 503 within `AI_HOUKAI_READY_TIMEOUT`), `houkai doctor` CLI (text + `--json`) |
| `test_history.py` | 10 | **History / point-in-time**: `history()` timeline (incl. link/supersede counterparts), `state_at` / `get_at` replay, nuke reset, link-delta replay |
| `test_bitemporal.py` | 32 | **Bi-temporal validity**: the half-open `[valid_from, valid_until)` interval a memory was true in the world, as distinct from the transaction time `state_at` replays; `recall(as_of=T)` admitting superseded rows so "what was true then" is not answered with today's beliefs; `include_pinned` skips pinned rows outside their valid time (and honours `as_of`); the CLI flags `--valid-from` / `--valid-until` / `--as-of` |
| `test_timeparse.py` | 8 | `parse_timestamp`: epoch, ISO-8601, relative spans (`7d`, `24h`), error cases |
| `test_dispatch.py` | 24 | `_dispatch_tool` for all three providers × remember / recall / forget / unknown tool |
| `test_reranker.py` | 7 | **Reranking**: reorders results, promotes below-top-k candidates, per-store + per-call hooks, explain `rerank` block, wrong-length error |
| `test_metrics.py` | 15 | **Runtime metrics**: op counters (incl. link/unlink/restore/purge mutators), recall-latency recording + p50/p95/p99 percentiles, empty-recall counting, backend count; latency per recall stage; the Prometheus text format (line grammar, one TYPE per family, label escaping) over HTTP and the CLI |
| `test_curation.py` | 76 | **Curation**: `merge` (text join, outgoing-link transfer, **incoming-link re-pointing**, self-merge + missing-id errors, journaling), `versions` from the journal incl. archives, tag list/rename/merge/delete, `find_path` (undirected, depth cap, no-path, trivial), **trash** put/list/restore/purge and the decay-prune routing; merge keeps supersede chains live (a merge into its own superseder is live; rows the absorbed memory superseded re-point at the merged row); merge unions both sides' tags; a damaged trash file is set aside and what can be read of it kept |
| `test_corpus_lexical.py` | 17 | **Full-corpus lexical recall**: reaches a candidate outside the vector pool, real-cosine (not fabricated) distance for unioned hits, no duplication of a pool member, metadata/superseded/expired filters still applied, short-token skip + probe cap, punctuation safety, the merged pool keeping its embeddings so MMR/dedup still apply, and the Chroma-native `purge_expired` range query |
| `test_working_set.py` | 70 | **Pinned** tier (packing order, budget interaction, decay exemption), **trust** tier (default, filtering, packer annotation, ingest boundaries), **idempotent** writes (normalised-text content hash, `remember_many`); idempotent writes never match a row whose valid time has ended |
| `test_mcp_retrieval_knobs.py` | 41 | Every ranking knob reaches MCP `recall`/`recall_pack`/`auto_context` and forwards correctly; omitting them is byte-for-byte the previous behaviour; actual recall/pack results respect trust, expiry and valid time during graph expansion |
| `test_embed.py` | 47 | **Pluggable embedder**: OpenAI-compatible + Ollama backends against a stub server (auth, batching, out-of-order reindexing, count mismatch, wrapped errors), `build_embedder` spec grammar, credentials never from the spec, the store seam + env var + precedence, `FakeEmbedder` determinism/normalisation, and a full store round-trip with no model; query-embedding cache: one query-path embed per text across collections and for the hybrid corpus pass, via `embed_query` like Chroma, bounded and keyed per embedder; the local model is loaded with the first text, once |
| `test_eval_wiring.py` | 35 | Gold-set parsing (comments, malformed lines, id-prefix resolution, unresolvable id is an error not a zero score), `houkai eval` scores + recorded config + read-only guarantee, `--by-tag`, the `eval_recall` MCP tool |
| `test_surface_coverage.py` | 40 | Store capabilities that had no remote surface: MCP + HTTP `undo` (newest / by ts / by memory), `restore`, `subgraph`, guarded `nuke`, `journal`, `export`/`import`, and the CLI `history`/`state-at`/`get-at`/`metrics` commands; collection-scoped HTTP/CLI undo, HTTP graph eligibility in packed context, and import failure atomicity |
| `test_code_style.py` | 31 | House rules enforced mechanically: no banner comments (trailing rules **and** dash-bookended labels, across .py/.sh/.yml/.toml/Makefile/Dockerfile), no import below module top, plus the detectors' own discrimination cases |
| `test_docs.py` | 7 | Documented numbers match what they describe: every test module has a row in the table above, every count in it is current, the headline totals and the `needs_model` figure agree with pytest's own collection, and no doc quotes a tool or route count that disagrees with `parity.json` |
| `test_public_get.py` | 9 | `MemoryStore.get()` as public API: plain read (no touch, no journal), returns superseded/expired, async wrapper, deprecated `_get_by_id` alias, MCP `get` tool |
| `test_parity.py` | 16 | The remote surface matches `parity.json` — MCP tool list, HTTP routes, recall knobs — and every tool/route appears in its module docstring; resources, templates and prompts too |
| `test_fd_hygiene.py` | 1 | ChromaDB file-descriptor reclamation across many store open/close cycles |
| `test_autolinks.py` | 18 | Automatic links: ubiquitous and generic names ignored, one shared name only when rare, per-memory budget, stale plans refused, `prune-auto` leaves the user's own links |
| `test_call_budget.py` | 75 | Database and embedder calls per operation, at two sizes: batch writes, checkpoints, bulk removal, tag renames, graph walks and source removal do not go row by row; bulk removals stay undoable one by one and release what they superseded; batches cost one embedder request, one database write and one journal write |
| `test_cards.py` | 30 | Source cards: made and kept current by ingest, linked to chunks, nominate but never answer for them, excluded by tag, removed with the source |
| `test_confidence.py` | 41 | **Answer confidence**: the score and its parts, the same whatever the ranking; no verdict without a threshold for the embedder; `min_confidence` as all or nothing, with nothing touched or expanded; configuration, calibration, every surface; the default threshold chosen on dev and held on test |
| `test_context.py` | 24 | Neighbour context: chunks either side by position, merged runs, no touch, trust of a run, superseded and expired neighbours left out |
| `test_diary.py` | 11 | Diary and `checkpoint`: idempotency key, per-agent reads, near-duplicate skipping |
| `test_embedder_identity.py` | 25 | Embedder record: written after the first write, mismatch refused before embedding, adoption of old stores, rebuild and moves |
| `test_entities.py` | 57 | Entity extraction against recorded cases, generic-name filter, user registry, `recall(entity=)`, ranking channel, backfill, export/import |
| `test_eval_gate.py` | 32 | The committed gold set: eight configurations against `baseline.json`, each kind of question against its own baseline, fixture integrity (317 queries, one kind each), the set is hard enough to show a change; the feedback weight with agreeing and contradicting signals; the bar the `linked` preset has to clear |
| `test_facts.py` | 62 | Facts: single-valued replacement, retraction, `as_of`, no insertion into the past, normalisation, 10 000 random histories against a model, crash injection |
| `test_hooks.py` | 56 | `ai-houkai-hook`: what each event queues, always exits 0, imports nothing heavy, `[hooks]` settings; Cursor and OpenCode against recorded and hand-written payloads, the plugin run under Node |
| `test_kinds.py` | 22 | Decision / preference / milestone / problem markers against recorded cases |
| `test_llm.py` | 31 | `build_llm` specs, local-endpoint detection, external consent, JSON reply parsing |
| `test_profiles.py` | 8 | MCP profiles: what each offers, `core` at most 35 % of the full listing, hidden parameters still accepted |
| `test_read_only.py` | 43 | Read-only mode over MCP and HTTP: writes hidden and refused, recall leaves no trace |
| `test_sanitize.py` | 27 | Query sanitiser against recorded cases, and that the remote surfaces apply and report it |
| `test_sources.py` | 43 | Tracked ingest: unchanged text does nothing, edits keep rows, `on_stale` policies, resume after a crash, removed chunks stay removed |
| `test_session_distill.py` | 25 | **Distilling finished sessions** with a fake model: off by default, plan or apply, a resumed session read once, an absent model costs no attempt, a slow one holds up nothing, redaction and consent, reviewing plans |
| `test_spool.py` | 15 | The hook queue: dedupe key, retries, `failed/`, presence and drain locks |
| `test_topics.py` | 12 | Topic plans: one topic each, existing topics kept, consent, stale plans refused |
| `test_transcript_cursor.py` | 16 | The verified cursor: right counts after appends, rewrites, truncation and partial lines |
| `test_transcripts.py` | 45 | Transcript formats, redaction and the exchange chunker, pinned turn by turn against fixtures |
| `test_api_surface.py` | 2 | Public names and signatures against a committed snapshot, so moving code between modules cannot change an import |
| `test_backup.py` | 23 | Backup and restore: contents, checksums, damaged and foreign archives refused, the old store moved aside, moved stores keep history and undo, pruning, no write lost or halved while one runs |
| `test_change_feed.py` | 44 | Journal numbers and checksums, several processes writing, rotation, 0.40.1 journals, `verify`, `changes()` paging and resets, `GET /changes` waiting |
| `test_index_slack.py` | 5 | Unused room in the vector index files: empty after the first write, every save and a read-only recall, not so without the clearing; no vector lost over saves by three processes; done only after a save and under the lock |
| `test_freshness.py` | 19 | **Several processes, one store**: a recall finds what another process wrote, processes writing at once lose nothing, the index is locked whenever it is used and never while embedding, a write that happened is no error, nothing is lost when both save the index, the index is loaded again only for new vectors; a full disk neither hangs the engine nor loses anything (needs `unshare`) |
| `test_mcp_wire.py` | 9 | Every MCP tool called by an SDK client in JSON-RPC; the listed surface, every resource read and every prompt rendered in both protocol revisions; a refused value reaches the model in words |
| `test_mcp_notify.py` | 32 | **Change notifications**: which addresses a change touches; the watcher (starts at the present, nothing twice, other processes, other collections, scopes, resets, long backlogs); the interval; a `subscriptions/listen` client told of what it asked about and nothing else, of changes made outside the server, not of the past; the older `resources/subscribe` with unsubscribe, a client that left, and a bound on what is kept |
| `test_client.py` | 34 | **HTTP client**: its route table against `parity.json`, every route of a live server called through it; what is sent (escaping, query strings, explicit nulls, scope headers); refusals; errors by status and code, no answer, no redirect followed; imports nothing but the standard library |
| `test_integrations_langchain.py` | 22 | **LangChain adapters** over a store and over a server: retriever documents and options; chat history order, sessions, window, clear; the core imports neither framework. Skipped without `langchain-core` |
| `test_integrations_llamaindex.py` | 21 | **LlamaIndex adapters** over a store and over a server: scored nodes whose metadata the model is not shown; the memory block's fenced context and what it stores, inside a real `Memory`. Skipped without `llama-index-core` |
| `test_recall_deleted_rows.py` | 7 | A row deleted by another process between query and read is left out of recall instead of failing it |
| `test_feedback.py` | 33 | Feedback: evidence, fading, the cap, ranking and decay weights off by default, questions kept only on request, `eval harvest`, every surface |
| `test_gaps.py` | 47 | **Known gaps**: a gap as a memory, asking again, closing by hand and reopening, automatic closing off by default and on every way of storing, a gap never answering a gap, scopes, read-only; the replay of gaps closed by hand; gold cases; MCP, HTTP, client, CLI and configuration |
| `test_implicit.py` | 26 | **Learning from use**: off by default; opened, linked and asked-again signals with their weights, once per recall, within the window, only the results read; it is feedback (journal, undo, cap, question kept on request); scopes, erasure, threads; the agreement measure; MCP tools and HTTP routes telling the store |
| `test_use_signals.py` | 61 | **More from use**: a gap opened by itself when a recall shows nothing close (off by default, the five results read, what is no question, narrowed searches, the cap, read-only, a failure kept from the recall, its scope, configuration), and closed again by its answer; echo, superseded and forgotten signals with their weights; more of a pack counting as read; the recall window kept on disk for the CLI (no question or name in it, expiry, a damaged file, erasure, concurrent processes); the CLI, HTTP and MCP surfaces; the async store |
| `test_inbound_links.py` | 46 | Incoming links: same answers as the scan after random histories, overflow, writes by an older version, crash between the two ends, reindex |
| `test_mcp_prompts.py` | 14 | Prompts: arguments, only tools that exist, hidden with the tools they need |
| `test_mcp_resources.py` | 21 | Resources: budget, fence, no touch, names checked, by profile |
| `test_quota.py` | 29 | The cap: each policy, order, protected memories, batches all or nothing, import, restore and undo past the cap, 507 and exit code 3 |
| `test_store_layout.py` | 3 | Module sizes, and that no mixin imports the store |
| `test_write_gateway.py` | 10 | Every write goes through the gateway; writers and a backup exclude each other, across threads and processes |
| `test_distill.py` | 64 | **Distillation** with a fake model: turns in several shapes, long talks read in pieces, unusable replies dropped; add / update / merge / noop by rule and by `judge`; update through `supersede`, merge keeps the id and lowers trust; a second run and a second apply write nothing; stale targets, edited plans, plans that are not plans; scope, read-only, async, CLI |
| `test_corecall.py` | 36 | **Co-recall links**: off by default and then nothing written; pairs counted per touching recall, bounded, kept across restarts; plan by count with caps, applied once, recorded with their origin; `prune-auto --corecall` removes exactly these and leaves hand-made links; CLI, HTTP, MCP |
| `test_presets.py` | 31 | **Recall presets**: what each name stands for, an option passed beside one wins, single `expand` fields merge into it, unknown names refused; `ExpandSpec.lift`; every surface |
| `test_privacy.py` | 83 | **Privacy tier**: each kind found and its near misses left alone (Luhn, mod 97, lengths); `off` / `tag` / `redact`; idempotency and facts still match; imported rows; `pii_scan` without values; **the canary gate**: six kinds of value through every way in, then export, backup, rotation and compaction, and a search of every file; hooks, configuration, CLI, MCP, HTTP |
| `test_erasure.py` | 45 | **Scope erasure**: **the gate** (plant, erase, search the directory; plain and encrypted journal); the receipt and what it does not say; dry run; narrower and other scopes, other collections; journal numbering, history, undo and the change feed afterwards; rows known only to the journal; records beside the store; residue reported; CLI, HTTP, MCP with their guards |
| `test_journal_compact.py` | 30 | **Journal compaction**: verify passes and `state_at` answers the same for kept history; one snapshot per memory, numbers without a hole; readers reset or carry on; kept lines byte for byte; idempotent; an interrupted run finished by the next reader; several collections, scoped rows, an encrypted and a pre-numbering journal; refusals; CLI, HTTP, MCP |
| `test_encryption.py` | 56 | **Encryption at rest**: files round-trip, wrong keys and every kind of damage refused; the journal sealed and still readable, rotated, verified and undone; a wrong or missing key writes nothing; sealing older lines and decrypting; sealed exports and their import, with the store's key or another; configuration and CLI |
| `test_scope.py` | 126 | **Scopes**: every public `MemoryStore` method classified as read, write, whole-store or exempt, and every read path called as one owner looking for another's canary text; unscoped stores unchanged; nesting, validation, quota and counts per scope, journal, trash and undo; the scope over HTTP headers, CLI flags, MCP environment and the async store |
| `test_rough_input.py` | 71 | Input nobody should send: half surrogate pairs, NaN, huge `k`, unusable paths, settings with a typo, an embedding service that is slow or away; random operations against a dictionary |
| `test_wakeup.py` | 15 | The session-start block: order, budget, trust floor, project filter, one snapshot per project |
| `test_projects.py` | 27 | `project=` on recall and packs: what fits, links, pinned memories, a crowd of other projects, every surface |
| `test_anchors.py` | 50 | **Memories tied to code**: what is recorded and refused, every status, following moved lines, repository names without credentials, pack marks, MCP and CLI |
| `test_replica.py` | 172 | **Merge rules**: each kind of concurrent change, deletions, and 150 random histories of two to four replicas that must end the same |
| `test_sync.py` | 31 | **Sync** on real stores: conflicts, deletions, copied, restored and emptied stores, damaged files, encryption, quota, every surface |

### The embedder seam and the fast suite

Most of the suite runs against `ai_houkai.testing.FakeEmbedder`, which hashes
text into a deterministic unit vector. An autouse `conftest.py` fixture patches
`local_embedder` — the single place the store resolves its default — so *every*
store built during a test inherits it: the MCP server's lazy store, CLI runs
under `CliRunner`, the HTTP fixtures, and direct constructions alike.

Exactly **31 tests** are marked `needs_model` and opt back into real
sentence-transformers, because their assertions depend on genuine semantic
similarity: conflict thresholds, reflection clustering, and ranking quality.
Everything else is testing plumbing, where hash vectors are indistinguishable
from real ones. Re-derive the marker set with
`AI_HOUKAI_TEST_REAL_EMBEDDER=1 pytest tests/ -q` — whatever fails needs the
marker.

### Running the suites

From a checkout, one command gives an environment the fast suite runs in:

```bash
make install                 # .venv with .[test]: no torch, no model download
```

`make install EXTRAS=dev` adds the local model for the `needs_model` and
functional tests. Then (`make` alone lists every target):

```bash
make test-unit               # the fast subset — no torch, no download
make test-model              # the needs_model tests
make test-functional         # 21 black-box e2e tests
make test-hermetic           # container without a network: unit + functional
make test-hermetic SUITE=functional   # or SUITE=unit
```

The functional suite drives the installed `houkai` / `ai-houkai-serve` console
scripts as subprocesses; running it in the container is the only thing that
exercises a genuinely clean install. CI runs the unit and functional suites plus a surface-manifest job
— see [.github/workflows/ci.yml](../.github/workflows/ci.yml).

This is what makes CI viable: the fast job installs the `[test]` extra, which
deliberately omits `sentence-transformers`, and asserts the module is absent so
the promise cannot rot.

### Building and publishing

```bash
make build                   # wheel + sdist into dist/, then `twine check`
make build-docker            # the same in a container, built without a network
make publish-docker REPOSITORY=testpypi   # build and upload a rehearsal
make publish-docker          # build and upload to PyPI (`make publish`: no docker)
make clean                   # build output and caches; never a store or .venv
```

Publishing takes an API token from `TWINE_PASSWORD`, or else `~/.pypirc`. It
refuses a checkout with uncommitted changes (`ALLOW_DIRTY=1` overrides) and asks
before uploading (`YES=1` answers for it), because PyPI never takes the same
version twice: raise `version` in `pyproject.toml` first. The container sees the
token only while it uploads; it is never part of an image.

### Test isolation strategy

`EphemeralClient()` shares an in-process SQLite database.  All tests
use `PersistentClient` with a `tmp_path`-backed directory:

```python
# tests/conftest.py
@pytest.fixture()
def store(tmp_path) -> MemoryStore:
    s = MemoryStore(path=str(tmp_path / "chroma"), collection="test_memory")
    yield s
    s.client.close()      # PersistentClient leaks FDs without explicit close
```

pytest's `tmp_path` fixture creates a unique directory per test and
cleans it up afterwards.  The fixture `yield`s and then closes the
client — `PersistentClient` holds file handles open until closed, and
without teardown the OS FD limit (~1024) is exhausted after ~100 tests.

### Loading digit-prefixed modules

`importlib.import_module("04_openai")` raises `ModuleNotFoundError`.
`test_dispatch.py` uses `spec_from_file_location` instead:

```python
path = os.path.join(_EXAMPLES_DIR, filename)
spec = importlib.util.spec_from_file_location(module_name, path)
mod  = importlib.util.module_from_spec(spec)
sys.modules[module_name] = mod
spec.loader.exec_module(mod)
```

### SDK stubbing

Agent examples import `openai` and `anthropic` at module level.
Tests inject stubs before loading so no network calls happen:

```python
fake_client = types.SimpleNamespace(
    chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=lambda **kw: None)),
    messages=types.SimpleNamespace(create=lambda **kw: None),
)
sys.modules["openai"].OpenAI = lambda **kw: fake_client
sys.modules["anthropic"].Anthropic = lambda: fake_client
```

---

## 12. Memory Linking

Typed directed edges between memories — `Link(to, rel)` stored as a
JSON string in ChromaDB metadata.

### API

```python
store.link(src_id, dst_id, rel="related")    # idempotent
store.unlink(src_id, dst_id, rel=None)       # rel=None → remove all
store.neighbors(memory_id, rel=None,
                direction="both", depth=1)   # BFS, returns [(Memory, rel)]
store.subgraph(memory_ids, depth=1)          # Graph(nodes, edges)
store.links_reindex(check=False)             # rebuild the index of incoming links
```

### Incoming links

A link is stored on its source, in a string the database cannot search. So each
destination also lists its incoming links in `links_in`, and "who points here?"
is one read instead of a scan of the whole collection.

- **The sources remain the truth.** `links_in` can always be built again.
- **One place maintains it.** The gateway compares the links of every row before
  and after a write and updates the other ends, so no operation has to remember
  to. The source is written first: a crash in between leaves a missing index
  entry, never an invented link.
- **`links.<key>.json` says the index is complete.** It holds the journal number
  the index is good for. Without the file, or when an older version has written
  since, reads fall back to the scan. The maintenance tick builds it for an old
  store; so does `houkai links reindex`, and `--check` only reports differences.
- **An import takes the cheapest way.** Into an empty store the incoming links
  are worked out from the file and written with the rows; a file small beside the
  store is followed like any other write; otherwise the index is dropped with the
  first row and built again at the end. An import that writes nothing leaves it.
- **A row with more than 512 incoming links stops listing them** and is answered
  by a scan. Its metadata would otherwise outgrow its text.

`rel` must be one of `LINK_RELS` (§3) and `dst_id` must resolve — both are
validated in the store, so a typo'd relation or a dangling target raises
instead of silently creating an edge no graph walker can follow.

Two memories may be joined by several differently-typed edges;
`neighbors()` reports one `(memory, rel)` pair per edge while still
visiting/expanding each node once. `subgraph()` tracks the best remaining
hop budget per node (not a plain visited set), so diamond shapes expand
fully — a node first reached at the depth limit is re-expanded when a
shorter path reaches it with budget to spare. `unlink()` journals the
removed rels, so undoing a rel=None unlink restores every edge it dropped.

### Supersede (soft-delete)

```python
store.supersede(old_id, new_id)   # marks old as superseded + adds "supersedes" link
store.restore(memory_id)          # undo a supersede
```

`superseded_by != ""` hides a memory from default `recall()` / `list_recent()`.
Pass `include_superseded=True` to see them.

A supersession lives only as long as its superseder. `forget()` / `trash()` of
the superseding memory (and undoing the `remember` that created it) clears
`superseded_by` on every row it superseded, journaled as a `restore` with
`meta.reason = "superseder_deleted"` — otherwise those rows would stay hidden
behind an id that no longer exists. `merge(target, other)` re-points rows that
`other` superseded at `target` (the merged text contains other's); if `target`
itself was superseded by `other`, the merge leaves it live.

`supersede()` moves a pin from the old row to the new one when only the old
was pinned (journaled as an `edit` with `meta.pinned_from`); `restore()` hands
the pin back only when that record shows supersede moved it, so a superseder
that was pinned in its own right keeps its pin.

---

## 13. Conflict / Contradiction Detection

### Detection algorithm

```
candidates(a) = recall(a.text, n=12)
for b in candidates:
    if b.superseded_by             → skip
    if b has lapsed (expires_at)   → skip
    if b.type != a.type            → skip
    if sim(a,b) < threshold        → skip   (default 0.80)
    if both have tags & disjoint   → skip   (an untagged side never triggers
                                             the guard)
    if both polarities nonzero
       and opposite                → kind="contradiction", reason="polarity_diff"
    elif negation_diff(a, b)       → kind="contradiction", reason="negation_diff"
    elif contradiction_fn(a, b)    → kind="contradiction", reason="custom_fn"
    else                           → kind="duplicate",     reason="similarity"
```

`negation_diff`: strips apostrophes, tokenises, counts negation words
(`not`, `never`, `no`, `dont`, …), returns True if parity differs.

Superseded and **lapsed** candidates are skipped for the same reason
`find_by_content_hash` skips them: they are hidden from recall, list and stats,
so letting one clash with a new write would reject it under
`on_conflict="raise"` with a conflict the caller cannot see or resolve — and
under `"supersede"` would re-label a row that is already on its way out.

### on_conflict policies

| Policy | Effect on `remember()` |
|---|---|
| `ignore` (default) | no check |
| `warn` | `warnings.warn()` listing conflicts |
| `supersede` | auto-supersede conflicting memories |
| `raise` | raises `ConflictError(conflicts)` — **nothing is written** |

`raise` is resolved *before* the insert; `warn` and `supersede` after it.
That split is not cosmetic. `supersede` has to point the older memories at an id
that already exists, so it cannot run first. `raise` must not run second: it
used to insert, journal a `remember`, notice the clash, `forget()` the row
(journaling that too) and only then raise — so the caller was told the write had
not happened while the journal said it had happened and been deleted, the
`remember`/`forget` metrics counted a write that never landed, and `undo()` of
that phantom `forget` re-created the very memory the store had refused. The scan
matches on text/embedding, not on the row's presence, so checking first costs
nothing but the count floor moves by one (`_check_conflicts(..., stored=False)`).

Any other value raises `ValueError` (see `CONFLICT_POLICIES`, §3) — both in
the constructor's `conflict_policy` and per-call `on_conflict`.

```python
store = MemoryStore(conflict_policy="warn", conflict_threshold=0.85)
store.find_conflicts()                       # global pairwise scan (O(n²))
store.find_conflicts(memory_id=x)            # check one memory
```

### Saying so in a packed block

A store may hold both sides of a contradiction: `on_conflict` is `ignore` by
default, and a pair found later is not resolved by finding it. Packed into one
block they reach a model as two facts that agree. `recall_pack(
surface_conflicts=True)` compares the memories it packed, by the rules above
and their stored vectors, and adds a line per contradicting pair:

```
- (conflict) "We deploy on Fridays." and "We do not deploy on Fridays." contradict each other; the second is newer.
```

- **It chooses nothing.** The same memories are packed in the same order as
  without it; neither side is dropped, and the note takes no side beyond saying
  which is newer (by valid time, else by when it was stored).
- **The notes are paid for.** Each comes out of what is left of `token_budget`
  after the memories. One that does not fit is left out; `PackResult.conflicts`
  lists every pair either way, and `conflicts_noted` says how many are in the
  text.
- **Contradictions only.** Duplicates are what `dedup_threshold` and
  `diversity` are for.
- **Off by default**, and a response says nothing about conflicts unless asked:
  `surface_conflicts` on the MCP tool and `POST /recall_pack`,
  `houkai pack --surface-conflicts`. `auto_context` does not offer it.

---

## 14. Hybrid Retrieval

### Score formula

```
final = α·cosine + β·BM25_local + γ·recency + δ·importance + ζ·polarity
        + υ·(2·utility − 1)
```

| Weight | Default |
|---|---|
| α cosine          | 0.55 |
| β lexical         | 0.20 |
| γ recency         | 0.15 |
| δ importance      | 0.10 |
| ζ polarity_weight | 0.05 |
| η graph           | 0.00 |
| υ utility         | 0.00 (experimental, §37) |

![Hybrid blend weights and a worked candidate ranking](resources/hybrid_weights.png)

*Cosine dominates at 0.55; the worked example shows how the additive blend
ranks an exact-and-fresh hit (A, 0.95) above a strong keyword-only match
(C, 0.61) and a stale semantic paraphrase (B, 0.52).*

The polarity term is `ζ · mem.polarity` (so `+ζ` for `polarity=+1`, `−ζ`
for `−1`, nothing for neutral). It is **not** confined to hybrid mode: the
default `mode="semantic"` path also adds the same `ζ·polarity` bonus and
re-sorts its results whenever `polarity_weight ≠ 0` (with `ζ=0` the order is
the pure cosine ranking, unchanged).

`recency = exp(−λ · age_days)` — same λ as `DecayEngine` (default 0.1).
By default `age_days` is measured from `created_at`
(`HybridWeights.recency_basis="created"`), so a memory's recency score is
**stable across recalls** — it reflects how recently the fact was *learned*.
Setting `recency_basis="accessed"` measures from `last_accessed` instead,
restoring the older retrieved-recency behaviour, which is self-reinforcing
because every recall hit `_touch`-bumps `last_accessed`.

**BM25 is computed locally** over the cosine over-fetch pool only — no
second index, O(1) additional storage.

![BM25 term-frequency saturation for k1 = 1.0/1.5/2.5](resources/bm25_saturation.png)

*BM25's `k1 = 1.5, b = 0.75` saturate term frequency: the 10th occurrence of a
term adds far less than the 1st, unlike a linear tf count.*

#### Graph-proximity fusion (`η graph`)

Off by default (`graph = 0.0`, a byte-for-byte no-op). When set, a candidate's
**connectedness to the other strong hits in the pool** lifts its score — a
lightweight, HippoRAG-style associative signal. `_graph_spread` runs
personalised-PageRank-lite (`graph_damping = 0.85`, `graph_iters = 1`, both
fields of `HybridWeights`) over the links
*within the candidate pool only*, treated as **undirected** (so both a memory's
outgoing links and their reverse are followed), seeded by each candidate's
min-max-normalised base relevance. The spread is min-max normalised to `[0, 1]`
and folded in per fusion mode: an additive `η · spread` term for the weighted
blend, and a rank-transformed extra signal for RRF (so it stays scale-free).
Restricting the walk to the pool keeps it `O(pool · links)` — no full-store scan
and no per-node `neighbors()` call. Returns nothing (and the term is skipped)
when the pool has no internal edges.

**Tuned, and still off by default.** The shape of the spread was swept on the
dev split of the eval fixture (§28): weight 0.05–0.6, damping 0.3–0.85, 1–6
steps. One long step won at every weight; further steps hand relevance on to
memories two links away and blur whom it came from. Through 0.45 the shape was
fixed at damping 0.5 and 3 steps, so a store that already sets `graph` ranks a
little differently now. The recommended profile for a store whose links are
curated is `GRAPH_WEIGHTS` = `HybridWeights(graph=0.15)`: on the test split it
takes the multi-hop questions from nDCG 0.166 to 0.271 (hit rate 0.29 to 0.44)
and costs no kind of question anything (§28 has the table). It stays opt-in because it is only as
good as the links, and the term can reorder only what the candidate pool
already holds: where the answer is not in the pool, link *expansion* is what
finds it.

> **Scope.** Like the other `HybridWeights` terms, `graph` only takes effect in
> `mode="hybrid"` — a default `semantic` recall ignores custom weights. And both
> `graph` and `ExpandSpec.rerank` are reachable from every surface: the
> library, `POST /recall` / `POST /recall_pack` (a `graph` field and a nested
> `expand` object), and the MCP `recall` / `recall_pack` tools (a `graph`
> number plus flat `expand_*` parameters — MCP tool schemas are flat, so the
> nested object is spelled one parameter per field). `parity.json` asserts the
> full knob list (§23).

#### Gated graph expansion (`ExpandSpec.rerank`)

Graph-walk expansion (below) normally *appends* neighbours after the top-`k`
cut, where they bypass the relevance floor, dedup and diversity selection and
can overflow `k`. Setting `ExpandSpec.rerank=True` instead **merges** the
expanded neighbours into the candidate pool *before* `min_cosine` / dedup / MMR
/ top-`k`, so they compete for the `k` slots on equal footing and can neither
inject near-duplicates nor exceed `k`. Expanded nodes carry no query-embedding,
so they are re-fetched/re-embedded for MMR/dedup; `min_cosine` (a query-relevance
gate) does not apply to them since they are graph-justified, not cosine-justified.
`rerank=False` (default) preserves the original append-after behaviour.

`ExpandSpec.lift=True` (with `rerank`) lets a link raise a memory the search had
already found. Without it such a row keeps its own low score, and since the
search looks at `k * overfetch` rows, expansion does nothing at all in a store no
larger than that. A lifted row takes the better of its own and its hop score, so
nothing is ever lowered. `explain` then shows both. Off by default.

#### Fusion modes

| `fusion` | Blend |
|---|---|
| `"weighted"` (default) | the weighted sum above (`α·cosine + … + ζ·polarity`). |
| `"rrf"` | Reciprocal Rank Fusion — each signal ranks the pool independently and the fused score is `Σ weight_s / (rrf_k + rank_s)` with `rrf_k=60`; polarity stays a tiny additive nudge. |

RRF is **scale-free** (it consumes only ordinal ranks, so it is immune to
the BM25-vs-cosine magnitude mismatch), but its scores are **pool-relative**
— comparable only across identically-pooled fan-outs, not arbitrary recalls.
That is why `auto_context_pack` (which fans out over several different query
pools and dedupes by score) deliberately does **not** expose `fusion="rrf"`.

![Reciprocal Rank Fusion contributions per signal](resources/rrf_fusion.png)

*RRF sums `weight / (60 + rank)` across signals. Scores are tiny by design —
only the relative order matters — which is exactly what makes it immune to the
BM25-vs-cosine magnitude mismatch the weighted blend has to normalise around.*

#### Re-selection, dedup, and gating

- `diversity` (0..1) re-selects results with Maximal Marginal Relevance
  (`_mmr_select`): `score = λ·relevance − (1−λ)·max_cosine_to_selected`,
  higher → more relevance, lower → more novelty. Relevance is min-max
  normalised to [0,1] so the trade-off is on the same scale as the cosine
  novelty penalty (critical for the tiny RRF scores).
- `dedup_threshold` hard-drops a candidate whose cosine to an
  already-selected result is ≥ the threshold (e.g. `0.92`).
- `min_cosine` is an **absolute** cosine floor; candidates below it are
  dropped so a caller can receive *nothing* rather than weak hits. Out of
  the `[-1, 1]` range → `ValueError` (as do out-of-range `diversity` /
  `dedup_threshold`).
- `touch=False` makes recall read-only (no access-count / `last_accessed`
  bump) — e.g. for evaluation.
- `explain=True` returns `(Memory, score, breakdown)` triples.
- `diversity` / `dedup_threshold` also apply in `mode="semantic"`.

![MMR relevance-versus-novelty trade-off and the crossover λ](resources/mmr_tradeoff.png)

*MMR's `λ · relevance − (1 − λ) · redundancy`: below the crossover λ a novel,
slightly-less-relevant item beats a near-duplicate of something already
selected; above it, raw relevance wins.*

#### Lexical renormalisation

When a query yields **zero** BM25 across the whole pool (e.g. an
all-stopword or out-of-vocabulary query), the lexical weight is dropped and
the remaining core weights (`cosine`, `recency`, `importance`) are
renormalised so scores are not artificially depressed — unless the config is
lexical-only (nothing to scale the weight into), in which case the weights
are left untouched.

#### CJK / Korean tokenization

`_tokenize` emits character **bigrams** for non-Latin runs (Hiragana,
Katakana, CJK ideographs, and Hangul), so BM25 and the Jaccard similarity
used elsewhere still produce a lexical signal for CJK/Korean text that has no
whitespace word boundaries.

### API

```python
store.recall(query, k, mode="hybrid")                    # default weights
store.recall(query, k, mode="hybrid",
             weights=HybridWeights(cosine=0.8, lexical=0.1,
                                   recency=0.05, importance=0.05))
store.recall(query, k, overfetch=6)                      # larger cosine pool

# Ranking controls
store.recall(query, k, fusion="rrf")                     # Reciprocal Rank Fusion
store.recall(query, k, diversity=0.7, dedup_threshold=0.92)  # MMR + near-dup drop
store.recall(query, k, min_cosine=0.2)                   # absolute relevance gate
store.recall(query, k, touch=False, explain=True)        # read-only + breakdowns
store.recall(query, k, reranker=my_cross_encoder)        # second-stage rerank
store.recall(query, k, include_expired=True)             # keep TTL-expired hits
store.recall(query, k, mode="hybrid",
             weights=HybridWeights(graph=0.15))          # graph-proximity fusion
store.recall(query, k, mode="hybrid", lexical_index="corpus") # full-corpus lexical (§25)
store.recall(query, k, min_trust="trusted")              # provenance floor (§27)

# Graph-walk expansion after scoring (multi-hop BFS)
store.recall(query, k,
             expand=ExpandSpec(rels=("refines","example_of"),
                               depth=2, cap=5, score=0.70, decay=0.8))
#   hop-h neighbour scored score·decay**(h-1); decay=1.0 (default) = old
#   distance-independent behaviour; depth>1 now does a real BFS over links.
store.recall(query, k,
             expand=ExpandSpec(rels=("refines",), cap=5, rerank=True))
#   rerank=True merges expanded nodes into the pool BEFORE dedup/MMR/top-k
#   (they compete for the k slots); rerank=False (default) appends after.

# Metadata filters — provenance + creation-time window
store.recall(query, k, source="git", since=ts_a, until=ts_b)
```

Default `mode="semantic"` is unchanged — zero risk for existing callers.

The `explain=True` breakdown shape **varies by scoring path**:

| Path | Breakdown keys |
|---|---|
| weighted hybrid | `cosine`, `lexical`, `recency`, `importance`, `polarity`, `weights`, `score` (plus `graph` + `weights.graph` when `graph > 0`) |
| `fusion="rrf"`  | `signals` (per-signal `{rank, contribution}`, incl. `graph` when `graph > 0`), `polarity`, `rrf_k`, `score` |
| semantic        | `cosine`, `polarity`, `score` |
| graph-expanded  | `{source:"graph_expansion", rel, hop, score}` |

Both servers surface `explain` on request (HTTP `?explain=true` / body
`{"explain": true}`; MCP `explain: true`), attaching the breakdown under an
`explain` key on each hit.

#### Second-stage reranking

The blended score is a cheap first stage. A **reranker** — a stronger, usually
cross-encoder relevance model — can rescore the candidate pool before the
top-`k` cut, the standard retrieve-then-rerank pattern (Elasticsearch's
`rescore`, ColBERT, cross-encoders). It is a pluggable hook, not a bundled
model, so the core stays dependency-free:

```python
Reranker = Callable[[str, list[Memory]], list[float]]   # query, pool → one score/mem

MemoryStore(..., reranker=fn)          # per-store default
store.recall(query, k, reranker=fn)    # per-call override (wins over the default)
```

The reranker receives the query and the surviving first-stage pool (so raise
`overfetch` to give it more to work with) and returns one score per memory in
order; `recall()` re-sorts by those scores — the reranker's score **replaces**
the blended score — then applies the top-`k` cut. Under `explain=True` each
hit gains a `rerank` block recording `first_stage_score` / `first_stage_rank`
and the new `score` / `rank`, so a promotion is auditable. A reranker is a live
callable, so it is a **library / server-config** concern — it cannot cross the
JSON boundary, and the servers simply honour whatever reranker their store was
built with (no per-request reranker parameter).

#### Answer confidence

A nearest-neighbour search always finds something, and `min_cosine` alone
cannot tell "about us, but unknown" from "about us" (§28).
`answer_confidence(query, results)` (`memory_system/confidence.py`) judges the
results together, from two signals:

```
confidence = (max cosine + 0.5 · max coverage) / 1.5
coverage   = share of the query's words, stop words aside, found in one result
```

A question about something never recorded scores middling on the first and low
on the second; a paraphrase scores high on the first, an exact identifier on the
second. The similarity is read from the stored vectors, so the ranking that
produced the results (hybrid, RRF, expansion) does not change the scale.

- **`answerable`** compares it with a threshold that belongs to the embedding
  model. Only the default model has a measured one (0.5); with another it is
  `None`, not a guess, until `answer_threshold` is set. `houkai eval confidence`
  finds it from a gold set.
- **`min_confidence`** on `recall` and `recall_pack` returns nothing below it: all
  results or none. Declined results are neither touched nor expanded, and pinned
  memories stay in a pack. With `gap_on_miss` (§40) a declined question can open
  a known gap.
- **It says that the store seems to hold something on the question, not which
  result is right.** A multi-hop question whose first hop is found counts as
  answerable.

Left out: `auto_context` (a task is not one question), and stemming, so "deploys"
does not cover "deploy".

#### Recall presets

The options that work best together are many and easy to get wrong, and an agent
on the `core` MCP profile cannot reach most of them. `preset="…"` on `recall` and
`recall_pack` names a set of them (`memory_system/presets.py`):

| Preset | Stands for |
|---|---|
| `linked` | `mode="hybrid"`, `expand=ExpandSpec(rels=("related", "derived_from", "refines", "example_of"), rerank=True, lift=True)` |
| `confident` | `mode="hybrid"`, `min_confidence` at the store's `answer_threshold` |

- **It fills gaps only.** An option passed beside a preset wins, so
  `preset="linked", min_confidence=0.5` is both. To tell "left out" from "asked
  for", `mode` is now `None` by default, which reads as before: `semantic` for
  `recall`, `hybrid` for `recall_pack`.
- **Over MCP and HTTP single `expand` fields merge into it**: `expand_cap=2` keeps
  the relations of `linked`. In the library an `ExpandSpec` is passed whole.
- **`confident` refuses to guess.** With an embedder that has no known threshold it
  is an error, unless `answer_threshold` or `min_confidence` is given.

Left out: `auto_context` (as with `min_confidence`, a task is not one question),
and presets defined in the configuration.

**Projects.** One store usually serves several repositories, and what is true in
one is noise in another. `project="alpha"` leaves out the memories tagged
`project:<name>` for other projects only (`memory_system/projects.py`).

- **Untagged means everywhere.** A memory tagged for no project is always kept,
  and one tagged for several is kept for each. That is the difference from a
  scope (§15), which is strict and never shows a row that does not name it. A
  project is a matter of relevance, not isolation: nothing stops a caller
  from leaving it out.
- **Case does not count**, since the hooks write a directory's name in lower case.
- **It holds on every way in**: linked memories, neighbouring chunks, and
  pinned memories in a pack.
- **A crowd of other projects does not hide ours.** Tags cannot be filtered
  inside Chroma's search, so the filter comes after it. When a full page held
  other projects' rows and fewer than `k` are left, the page is made four times
  larger and asked again, up to 5,000 rows, and not past `min_cosine`.
- **Not a gap.** A recall that names a project counts as narrowed, so
  `gap_on_miss` (§40) opens nothing for it.

#### The recall pipeline

Where each stage from §5 sits — and the exact insertion points for expiry
filtering, reranking, and explain:

```
  query
    │  embed
    ▼
 ┌──────────────────────┐   over-fetch  k · overfetch  (default 4×)
 │  ChromaDB HNSW query  │──────────────────────────────┐
 └──────────────────────┘                               ▼
                                       ┌───────────────────────────────────┐
   where-clause pool  ◄────────────────│ type · min_importance · source ·  │
   (type/imp/src/time)                 │ since · until                     │
                                       └───────────────┬───────────────────┘
                                                       ▼
                                   tag · superseded · min_cosine  (in scorer)
                                                       ▼
                          ┌────────────────────────────────────────────┐
                          │ score: _hybrid_score / _rrf_score /         │──► explain{}
                          │        _semantic_filter                     │    (per hit,
                          └────────────────────────┬───────────────────┘     if explain)
                                                    ▼
                          drop expired  (unless include_expired)   ◄── §21 TTL
                                                    ▼
                          reranker(query, pool)  →  re-sort          ◄── §14 rerank
                                                    ▼
                          MMR / dedup  (if diversity|dedup)  ELSE  top-k
                                                    ▼
                          _touch_many  (unless touch=False)
                                                    ▼
                          graph expand  (if expand)  →  append neighbours
                                                    ▼
                          [(Memory, score)]  or  [(Memory, score, explain)]
```

#### Metadata filters

`recall` (and `recall_pack`) accept `source`, `since` and `until` alongside
the existing `type` / `tag` / `min_importance`. `source` matches the exact
provenance string set at `remember` time; `since`/`until` are Unix timestamps
bounding `created_at` (inclusive). `type`, `min_importance`, `source`, `since`
and `until` push down into Chroma's `where` clause; `tag` is still matched
post-query against the comma-joined tag list.

ChromaDB ≥ 1.x rejects a multi-key `where` (`{"a":1,"b":2}`) and a
multi-operator leaf (`{"created_at":{"$gte":x,"$lte":y}}`) — each leaf must
carry exactly one operator, with conjunctions expressed via an explicit
`$and`. `store._build_where()` centralises this: it returns `None` for no
filters, a flat single-condition clause for one, and an `$and` of
single-operator leaves otherwise (the `since`/`until` range becoming two
separate `created_at` leaves). This also fixed a latent bug where combining
`type` with `min_importance` previously emitted a rejected two-key clause.

The user-facing layers parse human time inputs through
`ai_houkai/timeparse.py::parse_timestamp`, which accepts epoch seconds, an
ISO-8601 date/datetime (naive values read as UTC, trailing `Z` honoured), or a
relative span like `"7d"` / `"24h"` (→ now minus that span).

---

## 15. Extension Points

> The designs in [PROPOSALS.md](PROPOSALS.md) are now implemented (§12–14).
> Hybrid retrieval scoring is built in (§14, `mode="hybrid"`), and scheduled
> maintenance shipped as the `ai_houkai.maintenance` subsystem (§17) — no
> hand-rolled threads needed.  The sketches below remain valid as quick
> recipes for further customisation.

### Multi-user / multi-agent

Each `MemoryStore` targets a single collection.  Isolate agents by
passing distinct collection names:

```python
from ai_houkai.memory_system import MemoryStore

alice = MemoryStore(path=".chroma", collection="agent_alice")
bob   = MemoryStore(path=".chroma", collection="agent_bob")
```

### Scopes: owner, agent, session

A collection per tenant stops scaling once there are many of them: each has
its own index, and nothing can be asked across them. A **scope** partitions
one collection instead. Every memory may carry `owner_id`, `agent_id` and
`session_id`; a store working in a scope stamps what it writes and sees only
what matches.

```python
from ai_houkai.memory_system import MemoryStore, Scope

store = MemoryStore(path=".chroma", scope=Scope(owner_id="alice"))   # for its lifetime
with store.scoped(agent_id="planner"):                              # narrower, for a block
    store.remember("…")              # owner_id=alice, agent_id=planner
    store.recall("…")                # only rows carrying both
```

The rules, in `memory_system/models.py` (`Scope`, `_ScopedCollection`) and
`memory_system/scope.py` (the store's side):

- **Matching is strict.** A scoped read sees the rows that carry *every* value
  it names. A row without scope fields belongs to no scope: an unscoped store
  sees everything, a scoped one never sees unscoped rows. Stores written before
  scopes existed are therefore unchanged, and nothing in them leaks into a scope.
- **A level left empty is open.** `Scope(owner_id="alice")` sees all of
  alice's agents and sessions.
- **Nesting narrows.** `scoped()` inside a scope may add a level; changing one
  already set raises `ScopeError`.
- **Enforced at the choke point, not per method.** The `collection` property
  returns a wrapper that adds the scope to every `get`, `query`, `count` and
  `delete`. A read path cannot forget to filter, because it never holds the
  unfiltered collection. The store's own bookkeeping (link index, embedder
  guard) uses `_whole`.
- **The journal is filtered the same way.** Entries written in a scope are
  marked, and `history`, `changes`, `state_at`, `get_at`, the trash and `undo`
  show a scope only its own. `nuke` in a scope removes that scope's rows and
  replays as such.
- **Sources and quota are per scope.** The same source name in two scopes is
  two sources. A cap counts the scope's rows when the store is scoped.
- **Whole-store operations are refused in a scope**: `backup`, `import_`,
  `rebuild_vectors`, `repair_vectors`, `unindexed`, `links_reindex` raise
  `ScopeError` there, since they cannot mean anything narrower.

`tests/test_scope.py` holds the guarantee: it lists every public method of
`MemoryStore`, fails when a new one is not classified, and calls each read
path as one owner looking for another owner's canary text.

| Surface | How the scope is given |
|---|---|
| Library | `MemoryStore(scope=)`, `store.scoped(...)`, `AsyncMemoryStore(scope=)` |
| CLI | `--owner` / `--agent` / `--session` before the command, or the env vars below |
| HTTP | `X-Houkai-Owner` / `X-Houkai-Agent` / `X-Houkai-Session` per request, inside any scope the server was started in |
| MCP | the process's env vars: one server, one scope |
| Env | `AI_HOUKAI_OWNER_ID` · `AI_HOUKAI_AGENT_ID` · `AI_HOUKAI_SESSION_ID` |

**A scope partitions; it does not authenticate.** Anyone who can reach the
HTTP API with the token can name any owner. Put identity in front of the
server and have it set the headers.

Left out, on purpose or for now: MCP tools take no per-call scope (an agent
should not choose whose memories it reads); `AsyncMemoryStore` has no
`scoped()` (the scope is ambient, and concurrent tasks would share it); the
entity registry, automatic-link and topic plans and the feedback tallies are
per collection, not per scope; an unscoped `list_sources` does not list
sources ingested inside a scope.

### Pluggable embeddings

Pass `MemoryStore(embedding_function=…)` or set
`AI_HOUKAI_EMBEDDER=provider:model`; see §24. Do not reassign
`store.collection`: vectors already stored were produced by the previous
model and are not comparable (`houkai rebuild-vectors` re-embeds them).

### LLM reflection summarizer

Built in — see §7 (`build_summarizer("ollama:llama3.1")` /
`openai:…` / `anthropic:…`, configured via
`[maintenance.reflect].summarizer`).  For anything beyond the three
providers, pass any callable:

```python
from ai_houkai.memory_system import ReflectionEngine

def my_summarizer(memories):
    prompt = "\n".join(f"- {m.text}" for m in memories)
    return call_llm(f"Distil these events into one insight:\n{prompt}")

engine = ReflectionEngine(store, summarizer=my_summarizer)
```

### Importance auto-assignment

Built in — `ai_houkai/memory_system/importance.py` implements the tiers
below as a deterministic regex heuristic (`score_importance(text, type,
tags)`), wired via `MemoryStore(importance_fn=…)`, the CLI
(`--auto-importance` or `default_importance = "auto"`), and the MCP
server (`AI_HOUKAI_AUTO_IMPORTANCE=1`):

- **High** (0.9): explicit user instructions, corrections, preferences
- **Medium-high** (0.75): decisions, conventions, policies
- **Medium** (0.6): task completions, durable project facts
- **Low** (0.35): hedged/passing observations
- Modifiers: +0.10 procedural/feedback, −0.15 questions, −0.10 fragments

![Heuristic importance tiers with example phrases](resources/importance_tiers.png)

*Each bar is the score the shipped `score_importance()` actually returns for
the quoted phrase; the highest matching tier wins.*

![Importance base tier through modifiers to the final clamped value](resources/importance_waterfall.png)

*Base tier → modifiers → final, clamped to `[0.05, 0.98]`. A procedural
instruction saturates at the 0.98 ceiling (0.90 tier + 0.10 type bonus), while
the short question "Slow?" drops to 0.25 (−0.15 question, −0.10 fragment).*

Still open as an extension: **LLM-based** scoring (ask the model to rate
0–1 before storing) — pass any callable as `importance_fn`.

---

## 16. CLI — houkai

The `houkai` command gives a human operator direct terminal access to
the same `MemoryStore` that agents and MCP clients use.  It is an
optional dependency (`pip install "ai-houkai[cli]"`) so the core memory
library stays dep-light.

### Dependency strategy

```toml
# pyproject.toml
[project.optional-dependencies]
cli = ["typer>=0.12", "rich>=13.7"]

[project.scripts]
houkai = "ai_houkai.cli.main:_main"
```

`typer` and `rich` are not imported at the module level of any
`memory_system` or `mcp_server` code — the CLI subtree is the only
consumer.  A `try/except ImportError` guard at the entrypoint prints a
friendly install hint if the extras are absent.

### Architecture

```
houkai (bin)
  └── ai_houkai/cli/main.py          Typer app; registers 40 commands plus
                                     sub-command groups (maintenance,
                                     journal, collections, tags, trash,
                                     sources, spool, diary, entities, links,
                                     topics, distill, privacy, gap, fact, …);
                                     shared --store / --collection flags
        ├── config.py                Config resolution chain:
        │                             1. --store / --collection CLI flags
        │                             2. AI_HOUKAI_PATH / AI_HOUKAI_COLLECTION env
        │                             3. ~/.config/ai_houkai/config.toml
        │                             4. ~/.ai_houkai/.chroma  /  ai_houkai
        ├── output.py                Output layer:
        │                             - rich Table (TTY)
        │                             - TSV (non-TTY / pipe)
        │                             - JSON (--format json)
        │                             - id prefix resolution (8-char → UUID)
        │                             - fmt_age(), fmt_importance() helpers
        └── commands/
              *.py                   One module per logical group;
                                     each file exports plain functions
                                     registered in main.py via
                                     app.command("name")(fn)
```

All command functions take `ctx: typer.Context` as their first
parameter.  The shared callback puts a `_CliContext` in `ctx.obj` carrying
the resolved `config`, and **builds the store on first access** rather than
before dispatch.

Laziness matters because not every command has a store. `houkai info
archive.ahkai` reads a gzip header, and eagerly constructing one cost it
twelve seconds loading sentence-transformers, left a fresh `chroma.sqlite3`
behind, and made it fail outright when the *default* store happened to be
unopenable — on a command with nothing to do with it. `_CliContext` is a
`dict` subclass with a `__missing__` hook so all fifty-odd
`ctx.obj["store"]` call sites are unchanged and an explicitly assigned store
(a test, or a caller embedding the app) still wins.

`houkai list` applies the same principle to its flags: `--limit -1` is
rejected before a collection is opened, not after.

### Command inventory

| Command | Module | Wraps |
|---|---|---|
| `remember` | `remember.py` | `store.remember()` |
| `recall` | `recall.py` | `store.recall()` |
| `pack` | `pack.py` | `store.recall_pack()` |
| `auto-context` | `pack.py` | `store.auto_context_pack()` — multi-angle fan-out packing |
| `list` | `list_cmd.py` | `store.list_recent()` + Python filters |
| `show` | `show.py` | `store.get()` |
| `forget` | `forget.py` | `store.forget()` |
| `nuke` | `nuke.py` | `store.nuke()` — deletes all memories; confirms unless `--yes` |
| `edit` | `edit.py` | `store.edit()` in place (re-embeds when text changed; id + links preserved; journaled + undoable) |
| `tag` | `edit.py` | `store.edit(tags=…)` — journaled + undoable |
| `bump` | `edit.py` | `store.edit(importance=…)` — journaled + undoable |
| `link` | `link.py` | `store.link()` |
| `unlink` | `link.py` | `store.unlink()` |
| `neighbors` | `link.py` | `store.neighbors()` |
| `graph` | `link.py` | `store.subgraph()` |
| `conflicts` | `conflicts.py` | `store.find_conflicts()` |
| `supersede` | `conflicts.py` | `store.supersede()` |
| `restore` | `conflicts.py` | `store.restore()` |
| `merge` | `curation.py` | `store.merge()` — fold one memory into another |
| `versions` | `curation.py` | `store.versions()` — past text states of a memory |
| `path` | `curation.py` | `store.find_path()` — shortest link path |
| `prune` | `decay.py` | `DecayEngine.prune()` |
| `purge` | `decay.py` | `store.purge_expired()` — hard-delete TTL-expired memories (dry-run by default, `--apply`) |
| `reflect` | `reflect.py` | `ReflectionEngine.reflect()` |
| `export` | `io.py` | `store.export()` → `.ahkai` archive |
| `import` | `io.py` | `store.import_()` ← `.ahkai` archive |
| `rebuild-vectors` | `io.py` | `store.rebuild_vectors()` — re-embed every memory after an embedder change or index damage; `--missing` → `store.repair_vectors()`, only those without a vector |
| `info` | `io.py` | inspect a `.ahkai` archive without importing |
| `backup` (group) | `backup.py` | create/list/verify/restore — the whole store (§19) |
| `sync` | `sync.py` | take in and hand on changes through a shared folder (§42) |
| `verify` | `verify.py` | which memories are about code that has changed (§41); exit 1 if any |
| `quota` (group) | `quota.py` | status/plan/evict (§36) |
| `feedback` | `feedback.py` | `store.feedback()` (§37) |
| `gap` (group) | `gap.py` | open/list/resolve/check (§40) |
| `changes` | `timetravel.py` | `store.changes()`; `--follow` keeps printing (§18) |
| `stats` | `stats.py` | `store.list_recent()` + Counter; `--health` reuses the engine decay formula (incl. frequency reinforcement) with `decay_rate` / `min_score` / `protect_types` / `frequency_weight` loaded from `[maintenance.decay]` config (overridable via `--decay-rate` / `--frequency-weight`) so its at-risk count matches `prune()` |
| `metrics` | `timetravel.py` | `store.metrics()` |
| `history` | `timetravel.py` | `store.history()` — journaled timeline of one memory |
| `state-at` | `timetravel.py` | `store.state_at()` — every live memory as of a past time |
| `get-at` | `timetravel.py` | `store.get_at()` — one memory as of a past time |
| `eval` (group) | `eval_cmd.py` | `ai_houkai.eval.evaluate()` against a JSONL gold set (§28); `harvest` makes one from feedback (and, with `--gaps`, from gaps closed by hand); `signals` and `gaps` measure the two experiments of §40 |
| `doctor` | `doctor.py` | `store.readiness()` + config/embed-dim/journal checks — active embedder probe (latency + dim), embedder-identity check, last-exit check; `--audit` / `--strict` (§35); `--json`; exits non-zero on failure |
| `ingest` | `ingest.py` | `store.ingest()` / `ingest_transcript()` — tracked, repeatable (§29) |
| `serve` | `serve.py` | `http_server.serve()` — starts JSON HTTP API on `--host`/`--port`, optional `--token` |
| `tui` | `tui_cmd.py` | `HoukaiTui` (Textual; needs the `tui` extra) |
| `maintenance` (group) | `maintenance.py` | `MaintenanceScheduler` — tick/run/start/stop/status |
| `journal` (group) | `journal.py` | `Journal` — tail/show/undo/undo-last/verify, compact/encrypt/decrypt (§38) |
| `privacy` (group) | `privacy.py` | check/scan/erase/keygen (§38) |
| `tags` (group) | `curation.py` | list/rename/merge/delete across the collection |
| `trash` (group) | `curation.py` | put/list/restore/purge — recoverable deletes (§26) |
| `wakeup` | `diary.py` | `store.wakeup_pack()` (§30) |
| `sources` (group) | `sources.py` | list/forget — tracked sources (§29) |
| `spool` (group) | `spool.py` | status/drain/distill/retry-failed — hook jobs (§30) |
| `diary` (group) | `diary.py` | write/read |
| `entities` (group) | `entities.py` | show/add/alias/block/backfill (§31) |
| `links` (group) | `links.py` | suggest/apply/prune-auto, from shared names or `--corecall` (§31), reindex (§12) |
| `topics` (group) | `topics.py` | propose/apply (§31) |
| `distill` (group) | `distill.py` | propose/apply: facts from a conversation (§29); list/show/discard: plans from finished sessions (§30) |
| `fact` (group) | `facts.py` | assert/retract/query/timeline/normalize (§33) |
| `collections` (group) | `collections.py` | Chroma client — list/create/delete/copy (embeddings copied verbatim) |

### Output system

`output.py` selects the renderer at call time (not import time) by
checking `sys.stdout.isatty()` and `NO_COLOR`:

```
stdout isatty + no NO_COLOR  →  rich Table  (colour, box-drawing)
stdout not a TTY              →  TSV         (tab-separated, machine-readable)
--format json                 →  JSON array  (explicit override)
```

Every table row uses an 8-char id prefix.  Full UUIDs are accepted on
input; `resolve_id_prefix()` performs a linear scan of all memories and
raises `ValueError` on ambiguous or missing prefixes.

### Safety rules

- **Destructive commands** (`forget`, `nuke`, `prune --apply`, `reflect --apply
  --consolidate hard`, `import`) confirm interactively unless `--yes`.
- `nuke` deletes **all** memories in the active collection in one call;
  it shows the count before prompting, and returns the number deleted.
- `prune` and `reflect` default to **dry-run** — matching the underlying
  engine conventions — and require an explicit `--apply` flag to write.
- `tag` and `bump` update only metadata (via `store.edit()`); the embedding
  vector is unchanged, keeping the semantic index consistent.
- `edit` updates the record in place via `store.edit()`, keeping the same
  id and all links; the text is re-embedded only when it changed. All three
  curation commands are journaled (op `edit`) and reversible with
  `houkai journal undo`.
- **Clean errors**: store validation failures (bad enum value, unknown id,
  self-link, supersede cycle) surface as a one-line `Error: …` + exit 1 via
  `output.friendly_errors()`, never a traceback. `remember --on-conflict
  raise` hitting a real conflict prints the conflicts and exits — the
  policy outcome, not a crash.

### Config file

`~/.config/ai_houkai/config.toml` (read with `tomllib`; on Python 3.10 the `tomli` backport):

```toml
store_path         = "~/.ai_houkai/.chroma"
collection         = "ai_houkai"
default_type       = "semantic"
default_importance = 0.5
editor             = "nvim"    # fallback: $EDITOR env, then "nano"
```

### Testing strategy

`tests/test_cli.py` uses Typer's `CliRunner` — no subprocess, no disk
I/O outside `tmp_path`.  Each test creates a fresh isolated store via
`--store tmp_path/chroma --collection cli_test`.

HF Hub model load warnings are emitted to stdout through the runner;
UUID extraction uses a regex (`_first_uuid()`) rather than assuming the
output is only the UUID, making tests robust to logging noise.

---

## 17. Scheduled Maintenance

Decay and reflection only matter if they run regularly.  The
`ai_houkai.maintenance` subpackage orchestrates both on a schedule
without any external dependency (no APScheduler, no celery).

### Components

```
maintenance/
├── durations.py   parse_duration("24h") → seconds; format_duration() back
├── state.py       MaintenanceState — JSON file with last-run timestamps
│                  and bounded run history; next_run_at() schedule math
├── scheduler.py   MaintenanceScheduler — tick() + run_forever(stop_event)
│                  TickResult — per-job ran/count/error + summary()
└── daemon.py      PID-file helpers (get/write/remove/is_alive/stop)
                   + spawn_detached() for `houkai maintenance start`
```

### Tick semantics

`tick()` is the single unit of work and is **idempotent with respect to
the schedule**: each job (decay, reflect, **purge**) runs only if its
configured interval (`decay_every`, default 24 h; `reflect_every`, default
7 d; `purge_every`, default 24 h) has elapsed since the last run recorded in
`MaintenanceState`.
Callers may therefore invoke it as often as they like — from cron, from
the foreground loop (`tick_interval`, default 5 min), from an MCP client
via the `maintenance_tick` tool, or ad hoc.

The **purge job** reclaims TTL-expired memories: it calls
`store.purge_expired()` (§21), stamping `last_purge_at` and accumulating
`total_purged` in `MaintenanceState` (both fields default to 0, so older state
files load unchanged). It is safe to run always-on: expired memories are a new
concept, so an existing store has none, and the job only ever deletes memories
whose TTL has already passed.

**Trash retention rides the same job**: after a successful purge the tick calls
`trash_purge_expired(trash_ttl_days)` (§26, default 30; `<= 0` disables it) and
accumulates `total_trash_purged`. This matters more now that decay pruning
routes into the trash — without retention the file would grow with every prune.
The sweep is reported as `trash_purged` on the tick result and in the
one-line summary.

**Two more jobs.** A tick builds the index of incoming links when the collection
has none (§12; `links_reindex = false` turns that off). With `backup_every` set
it also backs up the whole store (§19) and keeps the newest `backup_keep` of the
backups it made itself; those a person made are never pruned.

**Concurrent tickers serialise.** The whole load→run→save cycle holds an
exclusive `flock` on `<state file>.lock`, so the daemon loop, a cron tick,
and the MCP tool can share one state file without double-running a job or
clobbering each other's timestamps: a blocked ticker waits, re-loads the
fresh state, and sees the job as no longer due. (On non-POSIX platforms
without `fcntl`, ticks run unlocked as before.)

**Run history is per store.** The configured `state_path` is a template:
each store ticks against `<stem>.<key><suffix>`, where `key` is the first 12
hex chars of `sha256("<realpath of store path>\n<collection>")`. A single
global file let whichever ticker ran first (say the daemon on `ai_houkai`)
stamp the schedule for every other collection, so the per-client
collections the installers create never got decay, TTL purge or trash
retention. The key is deterministic, so two tickers configured with the same
`state_path` on the same store share (and lock) one file.

**The schedule gates the work, not the writes.** A reflection run stamps
`last_reflect_at` even in dry-run mode: clustering is O(n²) and the
summarizer may call an LLM, and both costs are paid on a dry-run too.
(Before this rule, a dry-run-configured caller re-ran full reflection —
LLM call included — on *every* tick, forever.) `TickResult.reflect_applied`
records which mode ran, and `summary()` says `reflect would create N
(dry-run)` vs `reflect created N`. Totals (`total_reflected`) only count
persisted summaries.

Errors in one job never block the others; they are captured in
`TickResult.decay_error` / `reflect_error` / `purge_error` and surfaced in
`summary()`. A failed job does **not** advance its schedule — it retries next
tick.

### Three deployment modes

| Mode | Command | Mechanism |
|---|---|---|
| cron one-shot | `houkai maintenance tick` | synchronous tick, exit |
| foreground loop | `houkai maintenance run` | `run_forever()` until SIGINT/SIGTERM |
| background daemon | `houkai maintenance start/status/stop` | `spawn_detached()` + PID file, logs to `~/.ai_houkai/maintenance.log` |

Configuration lives in the `[maintenance]` section of
`~/.config/ai_houkai/config.toml` (see [CONFIGURING.md](CONFIGURING.md#scheduled-maintenance) for the full key list);
`reflect.apply` defaults to **false** so reflection observes without
writing until explicitly enabled, and `reflect.summarizer` selects an
LLM summarizer spec (§7) for the daemon's reflection runs.

---

## 18. Audit Journal

Every mutation of the store is appended to a JSONL journal
(`journal.log` next to the Chroma directory) by
`ai_houkai/memory_system/journal.py`.

### Entry format

One compact JSON object per line:

```json
{"seq":1042,"ts":1748284800.123,"op":"supersede","actor":"reflection",
 "id":"72be7903-…","before":{…},"after":{…},"meta":{"new_id":"…"},
 "scope":"<store-and-collection-sha256>","crc":"9f3c01aa"}
```

- **seq** — counts up by one across all collections of the store. It is the
  position to resume from; two entries can share a timestamp, never a number.
  Entries written before numbering have none
- **crc** — CRC-32 of the line without it. `houkai journal verify` reports lines
  that no longer match, numbers that are missing and lines cut short

- **op** — `remember | forget | edit | supersede | restore | link | unlink |
  import | export | undo | nuke | rebuild_vectors | feedback | backup |
  restore_backup`. Reflection and decay are
  not ops: their work appears as ordinary entries under their actor
- **actor** — who performed it: `cli` / `mcp` / `http` / `reflection` /
  `decay` / `curation` / `trash` / `purge` / `quota` / `ingest` / `import` / `lib`
- **scope** — SHA-256 of the canonical absolute store path, a NUL separator,
  and collection name (UTF-8). Store-bound journal reads filter ownership
  before timestamp lookup or limits; undo also rejects foreign entries.
  Unscoped legacy entries remain available through `Journal(path).read(...)`
  for explicit recovery, but are excluded from store history and undo because
  their owner cannot be inferred. Moving the store path changes its scope.
- **before / after** — full memory snapshots where applicable; these are
  what make `undo` possible.

### Design properties

- **Best-effort writes** — a journal failure is logged, never raised; the
  memory operation itself always wins.
- **Crash-safe appends** — writers take a lock, read the last number and append
  in one step. A line cut short by a crash is closed off by the next writer and
  skipped by readers. Without `flock` (Windows) only the writers of one process
  are kept apart, so a store there should have one.
- **Size-based rotation** — file size is checked every 256 appends;
  beyond `rotate_mb` (64 MB) the log is gzipped to a timestamped archive,
  and archives older than `keep_days` (90) are pruned. Older history can
  also be folded into snapshots instead of dropped (§38).
- **Crash-safe rotation** — the active file is renamed first (atomic), then
  compressed through a temp name: a crash can never destroy entries appended
  mid-rotation or leave a truncated file under the archive name. Reads prefer
  a plain rotated `.log` over a same-stem `.log.gz` (no double-count) and
  tolerate truncated archives instead of failing the whole scan.

### Undo

`MemoryStore.undo(entry)` reverses a single entry where possible
(`remember` → forget, `forget` → re-add from the `before` snapshot,
`edit` → restore the `before` snapshot (re-embedding the text),
`supersede`/`restore`/`link`/`unlink` → inverse op).  It refuses rather
than clobbers: e.g. undoing a `forget` fails if the id already exists
again, and undoing an `edit` or `unlink` fails if the memory (or a link
endpoint) has since been forgotten.  Undoing a `supersede` is refused
when the memory has since been superseded by a *different* row — that newer
supersession is not this entry's to reverse.  Every successful undo is itself
journalled with `op="undo"`.

Undo by timestamp (`houkai journal undo <ts>`, MCP `undo(ts=)`,
`POST /undo {"ts": …}`) resolves through `Journal.find_by_ts`, which returns
the entry **closest** to the given time within a 1 ms tolerance (an exact
match wins, the earliest on a tie). Batch operations (`remember_many`,
supersede + pin move, merge) write several entries microseconds apart, so
"first entry in the window" would have reversed a sibling instead.

### The change feed

`store.changes(since)` turns the journal into something another program can
follow: a cache, a search index, a sync job.

```python
page = store.changes(since=1042, limit=500)   # ChangePage(changes, next, head, reset)
```

Each change says what to do: `upsert` (fetch the memory again), `delete`, `link`
(its edges changed), `signal` (informational) or `reset` (list everything again).
Carry on from `page.next`. `page.reset` means the feed cannot answer from there —
the entries were rotated away, or everything was replaced — so list the memories
first and then apply the page.

`GET /changes?since=&wait=` waits up to 25 s for something new. The waiting
requests are limited to 16 and hold neither the store nor its lock.

### History &amp; point-in-time queries

Because every mutating op writes a full `before`/`after` snapshot, the journal
doubles as a **time machine** for read-only auditing:

```python
store.history(memory_id)          # → [JournalEntry] touching this memory, oldest→newest
store.state_at(timestamp)         # → [Memory] the whole store, reconstructed as of t
store.get_at(memory_id, t)        # → Memory | None — one memory as of t
```

`history()` returns every entry that concerns a memory — as the op's subject
(`entry.id`) **and** as a counterpart recorded only in `meta`: a link target
(`dst_id`), the superseding memory (`new_id`), or a restore's `superseder_id`.
So `B`'s history shows the `link A→B` even though that entry is filed under `A`.

`state_at()` / `get_at()` **replay** the log up to `t`: `remember`/`import`/
`edit`/`supersede`/`restore` set the memory to their `after` snapshot,
`forget` deletes it, `link`/`unlink` apply the meta delta, and `nuke` clears
everything. It is a **best-effort audit tool, not an event-source of record**:
it sees only what was journaled, so it is accurate back to the oldest retained
archive (rotation prunes past `keep_days`), a `nuke` in the window resets the
reconstruction (it snapshots nothing), memories written with the journal
disabled are invisible, and reconstructed memories carry no embedding.

```
journal (oldest → newest, replayed until t):
  remember A {v1}   edit A {v2}   remember B   link A→B   forget B   nuke
  └─ state[A]=v1    └─ state[A]=v2  └ state[B]  └ A.links  └ del B   └ state={}
                    ▲                                                  ▲
              state_at(t₁) = {A:v2, …}                         state_at(t₂) = {}
```

Both are exposed over HTTP (`GET /memories/{id}/history`, `GET /state_at?ts=`,
`GET /memories/{id}/at?ts=`) and MCP (`history`, `state_at`, `get_at`).

---

## 19. Portable Import / Export

`MemoryStore.export()` / `import_()` move memories between stores via
the **`.ahkai`** format: gzipped JSONL with a header object on line 1
(format name, version, source store/collection, embedding model,
options) followed by one memory per line.

### Export

- Streams in `created_at` ascending order, so two exports of the same
  store are byte-identical modulo the header timestamp.
- Embeddings are included by default (`include_vectors=True`) so the
  importing side can skip re-running the model; `--no-vectors` shrinks
  the file when portability matters more than speed.
- Filterable by `types`, `tags`, `since`, `include_superseded`.

### Import

- **Conflict policies** on id collision: `skip` (default) ·
  `overwrite` · `rename` (new UUID) · `error`.
- **Rename re-points references**: after a rename, every other imported
  row's `links` / `superseded_by` that named the old id is rewritten to the
  new UUID (journalled as edits) — left alone they would silently point at
  the unrelated pre-existing memory that caused the collision.
- **Model safety**: if the archive's embedding model differs from the
  importing store's, the import raises unless
  `regenerate_vectors=True`, which re-embeds text on the way in. The header
  records the embedder **actually in use**: the local default keeps its
  historical label (`embedding_model`, e.g. `all-MiniLM-L6-v2`), while an
  injected or `AI_HOUKAI_EMBEDDER`-selected backend is identified by its own
  name (e.g. `ai_houkai.ollama:nomic-embed-text`). When the labels match, the
  archive's vector dimension is also checked against the store's (an existing
  row, else a probe embed) — a dimension clash would make every later recall
  fail.
- **dry_run** previews counts without writing; all real imports are
  journalled with `actor="import"`.

### A broken archive is one error, not six

An `.ahkai` file is caller-supplied data, so every way it can be unusable
raises `ImportError` naming the file — not gzipped, truncated mid-stream,
empty, an unparseable header, a foreign `format`, or a `version` past
`EXPORT_VERSION`. Decompression failures did not used to go through that
door: gzip raises `OSError`/`EOFError`, so pointing `houkai import` at a
plain `.json` printed a raw traceback where every sibling corruption printed
one clean line, and the HTTP route answered 500 instead of 4xx. A *row* that
will not parse is different and stays a reported error rather than a raised
one — one bad line must not abandon the rest of the archive.

`EXPORT_FORMAT` and `EXPORT_VERSION` are exported from
`ai_houkai.memory_system`: the writer stamps them and the reader checks
against them, because a reader and a writer can only disagree about the
format they exchange if the marker is written twice.

`houkai info dump.ahkai` prints the header **without opening a store** — it
also applies those same two header checks, since its job is to answer "can I
import this?". Without them any gzipped JSON object was reported as a valid
archive with a memory count, and a file from a newer writer looked healthy
right up until the import refused it.

### Backup and restore

An archive moves one collection. A backup is the whole store:

```
20261223T101500.ahkbak/
  manifest.json                    counts and SHA-256 of every file; written last
  collections/<name>.ahkai         each with vectors, superseded and expired rows
  sidecars/                        journal, trash, ingest records, registry, …
```

- **One moment.** Every write takes a shared lock on `write.<key>.lock`,
  and a backup takes all of them exclusively. Operations made of several writes
  hold it throughout, so a backup never catches one halfway. If a writer does not
  finish in time the backup raises `BackupBusyError`.
- **Why not copy Chroma's files**: SQLite and the vector files are only
  consistent with each other at a moment nothing outside Chroma can name.
- **Which files belong** is declared once, in `sidecar.SIDECARS`. Files that can
  be built again (the link index, the wake-up block) are left out, as are locks.
- **Restore builds beside, then swaps.** `ai_houkai.backup.restore()` checks every
  checksum, builds the store in its own directory, opens it and counts the rows.
  Only then is the old one moved to `<store>.pre-restore-<time>/` and the new one
  moved in. A failure at any step leaves the old store in place.
- **Moved stores keep their history.** Journal entries are re-scoped to the new
  path, so undo and history work there. Numbering carries on, and a
  `restore_backup` entry tells followers of the change feed to start over.
- **No remote restore.** It replaces the files under a running server, so only
  the library and the CLI offer it.

### Rebuilding the vector index

`MemoryStore.rebuild_vectors()` (`houkai rebuild-vectors`) re-embeds every
memory from its stored text — the repair for a collection whose HNSW segment
was lost while the sqlite text survived (`VectorIndexError`), and the way to
move a collection onto a new embedding model in place. It first writes a
vectorless backup archive (default `<store parent>/<collection>.rebuild.ahkai`),
then replaces the collection and re-adds every row; the backup is deleted only
once the rebuilt count matches. If the rebuild fails part-way the archive is
kept and named in the error. A later rebuild **refuses to start while that
archive exists**: it may be the only copy of what the failed run dropped, and
exporting the now-partial collection over it would lose those memories for
good. Restore it with `import_(path, on_conflict="overwrite")` or move it aside,
then retry.

When only some memories have no vector, `unindexed()` lists them, `doctor`
reports how many there are, and `repair_vectors()`
(`houkai rebuild-vectors --missing`) embeds just those. Until then no recall
finds them, though they count and list as usual. An export or backup made
meanwhile keeps the vectors there are.

### Several processes on one store

An MCP server, the CLI and the client hooks open the same directory, but
Chroma loads its vector index once per process. Rows written elsewhere are then
in the database and not in the index: listed, never recalled, and lost from the
index for good once this process saves its own copy over the other's.
`freshness.py` prevents that. Before a search or a write it compares the
journal's size with what this process has seen (one `stat`), reads only the new
entries, and loads the index again if any of them changed a vector — some
5–20 ms, and nothing for links, importance or feedback.

Chroma does not guard the files of the index either. A process loading them
while another saved them got an error, a crash, or an index without the other's
rows, and since a search can save the index as well, readers were as dangerous
as writers. So every single call that uses the index holds `index.<key>.lock`
for its own length, across processes: a few milliseconds, longer for a big
import, and never while text is being embedded. A counter in that file and the
times of the index files say whether another process has been there since; if so
the index is loaded again first. The first call to a newly loaded engine, even a
count, brings the index up to date, so one is made under the lock. Without `fcntl` (Windows) only the threads of
one process are kept apart.

Chroma creates an index with room for a hundred vectors, and writes that room
to disk as it was allocated: with pieces of whatever the process had in memory,
which can be a text before it was redacted, or a key. Until some thousand
vectors bring the first real save, every process that opens the store does so
again, a read-only one too. `index_slack.py` zeroes the room after each write of
these files, before the lock is given up. Looking whether there was one costs
some 10 µs per call.

Chroma stores the rows of a write before it updates its index. If only the
second step fails, the write has happened: it is checked, journaled and logged as
a warning instead of being reported as an error.

A write that Chroma fails, on a full disk above all, leaves its transaction
open, and every later call in that process would wait for ever. So the engine
is loaded again after such a write, and until that works calls raise the
error instead of hanging. A recall whose access times cannot be written still
answers.

---

## 20. HTTP / REST API

`ai_houkai/http_server/` exposes the same `MemoryStore` over a small JSON
HTTP API, for clients that cannot speak MCP — web apps, shell scripts,
automation tools, non-MCP agents. It is **standard-library only**
(`http.server.ThreadingHTTPServer`), so it adds no dependency beyond the
core memory layer, mirroring the project's lean-deps stance (cf. the stdlib
`urllib` Ollama summarizer in §7).

### Surface

| Method & path | Store call |
|---|---|
| `GET /health` | `count()` — always reachable (liveness, skips auth); returns only `{status, count}`, omitting the collection name |
| `GET /ready` | `readiness()` — backend + embedder probe; **200** when ready, **503** otherwise; skips auth like `/health`. Body is deliberately minimal (overall flag + per-check `ok` only — no error strings / dim / latency / paths), and the probe is cached ~5 s (a failure ~1 s) so rapid polling can't hammer a billed remote embedder. An embedder that has not answered within `AI_HOUKAI_READY_TIMEOUT` seconds (default 5) counts as down, so the route answers 503 instead of waiting; only one probe is ever in flight |
| `GET /stats` | path / collection / count |
| `GET /metrics` | `metrics()` — runtime counters + recall latency (§22) |
| `GET /memories` | `list_recent(limit, include_superseded, include_expired)` |
| `POST /memories` | `remember(...)` incl. `ttl_seconds` / `expires_at` → 201, or 409 on `ConflictError` |
| `POST /memories/batch` | `remember_many(items, batch_size?, on_conflict?, idempotent?)` → 201 `{stored, memories}`; 400 on a bad item or `on_conflict="raise"`. Each item carries the same fields as `POST /memories` (`text`, `type`, `tags`, `importance`, `source`, `polarity`, `expires_at`/`ttl_seconds`, `pinned`, `trust`, `valid_from`, `valid_until`) |
| `GET /memories/{id}` | `get` → 404 if absent |
| `PATCH /memories/{id}` | `edit(...)` incl. `expires_at` — in-place, journaled; 404 if absent, 400 on bad field |
| `DELETE /memories/{id}` | `forget` → 404 if absent |
| `GET /memories/{id}/neighbors` | `neighbors(rel, direction, depth)` |
| `GET /memories/{id}/history` | `history(id)` → journaled timeline; 404 if id unknown (§18) |
| `GET /memories/{id}/at?ts=` | `get_at(id, ts)` → 404 if it didn't exist then (§18) |
| `GET /state_at?ts=` | `state_at(ts)` → all live memories reconstructed as of `ts` (§18) |
| `POST /purge_expired` | `purge_expired(dry_run?)` → count + ids (§21) |
| `GET\|POST /recall` | `recall(...)` incl. `source`/`since`/`until`/`include_expired`/`explain`; the POST body also carries the advanced knobs (`fusion`, `diversity`, `dedup_threshold`, `min_cosine`, `graph` weight, and an `expand` object incl. `rerank`) that don't map onto a query string |
| `POST /recall_pack` | `recall_pack(...)` incl. `graph` weight + `expand` (rerank) and `touch` |
| `POST /links` · `POST /unlink` | `link` / `unlink` |
| `POST /supersede` · `POST /restore` · `POST /conflicts` | `supersede` / `restore` / `find_conflicts` |
| `POST /auto_context` | `auto_context_pack(task, ...)` — multi-angle context block (honours `touch`); response adds the fan-out `queries` |
| `POST /subgraph` · `POST /find_path` | `subgraph(memory_ids, depth?)` / `find_path(a, b)` |
| `POST /merge` · `GET /memories/{id}/versions` | `merge` (re-points incoming links) / `versions` (§26) |
| `GET /tags` · `POST /tags/rename` · `POST /tags/merge` · `DELETE /tags/{tag}` | tag curation (§26); `{tag}` is percent-decoded after routing, so `DELETE /tags/my%20tag` strips `my tag` |
| `GET /trash` · `POST /trash` · `POST /trash/restore` · `POST /trash/purge` | recoverable delete (§26) |
| `GET /journal?n=&op=&since=` · `POST /undo` | audit-journal tail / reverse a journaled mutation (`{ts?, memory_id?, seq?}`) (§18) |
| `GET /changes?since=&limit=&include=&wait=` | the change feed (§18); 429 when too many clients are waiting |
| `POST /feedback` | whether memories helped: `{ids, signal, weight?, query?}` (§37) |
| `POST /gaps` · `GET /gaps?status=&limit=` · `POST /gaps/{id}/resolve` | known gaps: open one (`{question, tags?}`; 201, or 200 when it was open already), list them, close one with `{answer_id}` (§40) |
| `POST /backup` | back up the whole store to a server-side path (§19). Like `/export`, it requires a configured auth token |
| `POST /sync` | `sync_with` the folder set on the server (§42), `dry_run?`. Requires a configured auth token; a request cannot name a folder |
| `POST /ingest` · `GET /sources` · `POST /sources/forget` | tracked ingestion; the body carries the text, never a path (§29) |
| `POST /checkpoint` · `GET /diary` · `POST /diary` · `GET /wakeup` · `GET /spool` | sessions (§30) |
| `POST /links/suggest` · `POST /links/apply` | automatic links, in two steps (§31) |
| `POST /facts` · `GET /facts` · `POST /facts/retract` · `GET /facts/timeline` | structured facts (§33) |
| `POST /nuke` | delete every memory — guarded by `{"confirm": "DELETE ALL"}` (and, like every route, refused for browser-origin requests — see Auth below) |
| `POST /erase` | `erase_scope(...)`: counts only unless `apply`, which needs `{"confirm": "ERASE"}`; refused on a server or request bound to a scope (§38) |
| `GET /privacy/scan` | `pii_scan(limit?)` (§38) |
| `POST /code/verify` | `verify_code(ids?)` against the server's `code_root` (§41); 400 without one |
| `POST /code/reanchor` | `reanchor(ids?)` (§41) |
| `POST /journal/compact` | `compact_journal(keep_days?, before?)` (§38) |
| `POST /export` · `POST /import` | `.ahkai` archives at server-side paths (§19). Because they reach past the store onto the filesystem, they **require a configured auth token** — a tokenless server refuses them |

`GET /recall` takes `query`, `k`, `type`, `tag`, `min_importance`, `source`,
`since`, `until`, `mode`, `include_superseded`, `include_expired`, `explain`,
`overfetch`, `as_of`, `min_trust`, `lexical_index` and `touch`; the POST body
additionally takes `fusion` (`weighted`|`rrf`), `diversity`,
`dedup_threshold`, `min_cosine`, `graph` and a nested `expand` object.
`/recall_pack` accepts the same ranking knobs plus the compression trio
`compress`/`compress_threshold`/`compress_min_group` (responses include a
`compressed_groups` list). `/auto_context` takes `task` (required) plus
`token_budget`, `max_phrases`, `mode`, `min_cosine`, `header` and the same
compression trio. A configured `reranker` still applies (it is store config,
not a request param).

`touch=false` makes recall read-only — access counters aren't bumped, so
eval/monitoring traffic doesn't feed decay reinforcement. String `tags` in
`POST /memories` / `PATCH /memories/{id}` are coerced to a one-element list
(anything other than a string or list of strings is a `400`). Every serialised
memory carries `pinned` and `trust` explicitly — including their defaults
(`false` / `"trusted"`) — because an absent key would be indistinguishable
from "not pinned" / "unlabelled". `POST /memories` returns `201`/`stored:true`
when a row is created, `200`/`stored:false` when `idempotent` matched an
existing one, and `409` only for a real conflict rejection.

### Design

- **Framework-free routing.** A single `_ROUTES` table of
  `(method, compiled_regex, handler, needs_body)` rows. Each handler is a
  plain function `(store, match, query, body) -> (status, payload)`. One
  `_dispatch` method serves every verb (`do_GET = do_POST = … = _dispatch`).
  `HEAD` is dispatched as `GET` with the response body suppressed, so
  `HEAD /health` liveness probes work. A path that matches a row but not
  the verb returns `405`; no match is `404`.
- **Input coercion.** Query-string params go through `_as_int` / `_as_float`
  / `_as_bool`; JSON-body params go through the matching `_body_int` /
  `_body_float` / `_body_bool` twins, which accept JSON-native types and
  numeric strings and raise `HttpError(400)` on anything else (a JSON
  `"false"` is falsy, `null` falls back to the default). Store-level
  validation errors (bad `mode` / `type` / `rel` / `polarity` /
  `on_conflict`, self-link, supersede cycle) surface as
  `400 {"error": "<message naming the allowed values>"}`; unknown ids are
  `404`.
- **Errors.** Handlers raise `HttpError(status, message)` for expected
  failures (400 bad input or a server-side path that cannot be used, 404
  missing, 413 oversized body); an embedding service that is away is `503`, and
  a text it refuses `400`; any other
  exception is caught and rendered as
  `500 {"error": "internal server error", "request_id": "<hex>"}` so a single
  bad request never takes the server down. The exception type, message, and
  traceback are deliberately **not** leaked to the client — only the
  `request_id` is, so a failure can be correlated to a server-side log.
  Request bodies are capped at 4 MiB and parsed as a JSON object.
- **Auth.** Optional bearer token (`auth_token` arg / `AI_HOUKAI_HTTP_TOKEN`).
  When set, every route except `/health` and `/ready` requires
  `Authorization: Bearer <token>`, compared with `hmac.compare_digest` over
  UTF-8 **bytes** (constant-time, so a wrong token can't be recovered by
  timing; the str overload would raise on a non-ASCII header and kill the
  request thread instead of returning 401). Binds `127.0.0.1` by default;
  exposing `0.0.0.0` is left to a deliberate `--host` / env override behind a
  trusted network or reverse proxy.
- **One lock around the store**, held while a request uses it. A search embeds
  its query before taking it, so that waiting for a hosted embedder holds up
  nobody else; the search then finds the vector in the cache. A write embeds
  under the lock.
- **Browser drive-by protection.** A loopback bind does not keep web pages
  out: a `text/plain` cross-origin POST is a CORS "simple request" that needs
  no preflight, so without a token any page the user visits could call
  `/nuke` or `/trash/purge`, and DNS rebinding would let it read memories too.
  So, before auth: any request carrying an `Origin` header (browsers add it
  to every cross-origin fetch and every non-GET; API clients do not) is
  refused with **403**, and a tokenless server also refuses a `Host` that is
  not an IP literal, `localhost` or `*.localhost` (**403**). With a token
  configured any `Host` is accepted — a rebinding page cannot authenticate.
  Behind a reverse proxy that forwards a named `Host`, configure a token.
- **A full collection.** A write past the cap (§36) is `507` with
  `{error, used, max, needed}`.
- **Attribution.** The server sets the store's actor to `"http"`, so journal
  entries from API writes are distinguishable from `cli` / `mcp` / `lib`.
- **Concurrency.** The server is multi-threaded but serialises all store
  access through a single lock, because `MemoryStore` writes (links,
  supersede, the access-count bump on every recall) are read-modify-write and
  would otherwise race under concurrent requests. ChromaDB already serialises
  internally, so the lock costs little; for true parallelism run multiple
  processes against separate stores. (`AsyncMemoryStore` gives the same
  guarantee in-process via a single-threaded executor, since ChromaDB's
  SQLite backend is not safe under concurrent writes.)

### Entry points

- `houkai serve [--host --port --token]` — reuses the CLI-selected store.
- `ai-houkai-serve` console script → `http_server.server:run`, configured
  purely by env (`AI_HOUKAI_PATH`, `AI_HOUKAI_COLLECTION`,
  `AI_HOUKAI_HTTP_HOST`, `AI_HOUKAI_HTTP_PORT`, `AI_HOUKAI_HTTP_TOKEN`) so it
  needs no CLI extras — symmetric with `ai-houkai-mcp`.
- `make_server(...)` / `serve(...)` / `build_handler(...)` for embedding the
  API in another process or test (tests drive a real server on port 0).

---

## 21. Memory Expiry (TTL)

Some memories are useful only for a bounded window — a sprint's context, a
session token, a "remind me until Friday" note. **Expiry** is an explicit,
absolute deadline that complements the statistical `DecayEngine` (§6): decay is
a soft, importance-and-recency curve; a TTL is a hard "gone after this instant."

### Data model

One field, `Memory.expires_at` (epoch seconds, `0` = never), serialised
alongside the other scalar metadata and read with a safe default so pre-TTL
records load as "never expires" (§3). A memory is **expired** when
`expires_at != 0 and expires_at <= now`.

### Setting a TTL

```python
store.remember(text, ttl_seconds=3600)      # relative — now + 1 h
store.remember(text, expires_at=epoch)       # absolute
store.edit(id, expires_at=epoch)             # set/extend; expires_at=0 clears it
```

`ttl_seconds` and `expires_at` are mutually exclusive (passing both, or a
non-positive `ttl_seconds` / negative `expires_at`, raises `ValueError`).

### Two-stage removal — hide, then reclaim

Expiry is a **soft-delete that mirrors supersede** (§12), not an immediate
`forget`:

1. **Hidden** — once `expires_at` passes, the memory is excluded from
   `recall()` and `list_recent()` by default (post-filter, so old records are
   unaffected; §5), overridable with `include_expired=True`. It is still in the
   store and fetchable by id (`GET /memories/{id}`, `get_at`), so nothing is
   lost the instant a deadline slips past.
2. **Reclaimed** — `store.purge_expired(now=None, dry_run=False)` hard-deletes
   every expired memory, returning those purged, each with a per-row journaled
   `forget` (actor `"purge"`) so it is auditable and individually undoable.
   Unlike decay's `prune()`, purge **ignores `protect_types`** — an explicit
   TTL is a stronger, user-set signal than the decay heuristic. The scheduled
   maintenance tick runs it on the `purge_every` cadence (§17); `houkai purge`
   (dry-run by default, `--apply` to delete) and the `purge_expired` MCP tool /
   `POST /purge_expired` endpoint expose it on demand.

### Surface

| Layer | Set TTL | Hide/show | Reclaim |
|---|---|---|---|
| Python | `remember(ttl_seconds=/expires_at=)`, `edit(expires_at=)` | `recall/list_recent(include_expired=)` | `purge_expired()` |
| MCP | `remember`, `edit` args | `recall`, `list_recent` `include_expired` | `purge_expired` tool |
| HTTP | `POST/PATCH` `ttl_seconds`/`expires_at` | `?include_expired=` | `POST /purge_expired` |
| CLI | `houkai remember --ttl <s>` | `--include-expired` | `houkai purge [--apply]` |

---

## 22. Runtime Metrics

`stats()` reports **content** aggregates (counts, type/tag breakdowns) computed
from the store's rows. `metrics()` is the complementary **operational** view —
process-local counters and recall latency accumulated since the store object
was created:

```python
store.metrics()
# {
#   "uptime_seconds": 1234.5,
#   "count": 812,                         # live backend count
#   "calls": {"remember": 40, "recall": 210, "forget": 3, "edit": 12,
#             "supersede": 5, "link": 18, "unlink": 2, "restore": 1,
#             "purge_expired": 4, "export": 1, "import": 1},
#   "recall_latency_ms": {"count": 210, "sum": 1743.0, "avg": 8.3, "max": 141.2,
#                         "p50": 6.1, "p95": 22.7, "p99": 58.4},
#   "recall_stage_ms": {"query": {"count": 210, "sum": 912.4, "max": 60.2}, …},
# }
```

Counters are bumped inside the core ops — `remember` / `recall` / `forget`
/ `edit` / `supersede` plus `link` / `unlink` / `restore` / `purge_expired` /
`export` / `import` (curation, trash, tag and `nuke` calls have no counter of
their own). Recall wraps its body to record wall-clock latency (the
empty-store early return still counts, so the numbers match call volume) and
keeps a bounded ring of the last 1024 samples to derive **p50/p95/p99**
percentiles (exact over the window) alongside `avg`/`max`. The registry is
**in-memory and per-instance** — not persisted, reset on restart, and not
shared across processes — so it is a cheap liveness/throughput signal for a
long-running server, not a durable analytics store. The HTTP server's
`store_lock` already serialises access. Exposed as the `metrics` MCP tool,
`GET /metrics` and `houkai metrics`.

**Where recall spends its time.** `recall_stage_ms` splits the latency by
stage: `query` (embedding the question and the vector search), `lexical`,
`score`, `expand`, `rerank`, `select`, `touch` and `context`. A stage that did
not run in a call records nothing, so each count says how often it ran.

**Prometheus.** `GET /metrics?format=prometheus` and `houkai metrics
--prometheus` render the same numbers in the text exposition format (0.0.4),
written by the stdlib-only `ai_houkai/prometheus.py`: there is no client
library to install. Durations are in seconds, as the format's conventions ask.

| Metric | Type | Labels |
|---|---|---|
| `ai_houkai_uptime_seconds`, `ai_houkai_memories` | gauge | |
| `ai_houkai_calls_total` | counter | `op` |
| `ai_houkai_recall_latency_seconds` (+ `_sum`, `_count`) | summary | `quantile` |
| `ai_houkai_recall_latency_max_seconds` | gauge | |
| `ai_houkai_recall_stage_seconds_sum`, `…_count` | counter | `stage` |
| `ai_houkai_recall_stage_max_seconds` | gauge | `stage` |
| quota gauges and counters, when a cap is set | | |

The quantiles are over the last 1024 recalls of this process, like the JSON
view. The MCP `metrics` tool stays JSON: a scraper speaks HTTP.

---

## 23. Surface Manifest

The MCP tool list, the HTTP routes and the recall knobs are a declared
contract. That was previously checked by hand, and it drifted: the MCP `recall` silently lacked five ranking
knobs (`fusion`, `diversity`, `dedup_threshold`, `min_cosine`, `touch`) and
nothing noticed, because nothing compared it against a declared surface.

[`parity.json`](../parity.json) at the repo root is now the single source of
truth for the MCP tool list, the resources and prompts, the HTTP routes and the
recall knobs.
`tests/test_parity.py` asserts against it by introspecting `mcp.list_tools()`
and the `_ROUTES` table, so a surface added without updating the manifest
fails the build. The manifest lists are kept sorted and unique (itself
asserted), which keeps diffs readable and duplicates impossible.

The test additionally checks that every tool and route appears in its
module's docstring inventory — the docstring is the thing agents and readers
actually see, and it had already drifted (`POST /memories/batch` was missing).

Its `tool_capabilities` block mirrors `data/tool_capabilities.json`, which
drives read-only mode, profiles and annotations (§34); the suite fails when the
two differ or a tool has no entry.

**CLI commands are deliberately not asserted.** The CLI is a convenience
layer over the library, not a remote contract, so it is free to differ from
the tool list.

---

## 24. Pluggable Embedding Backends

`MemoryStore` previously hard-wired `SentenceTransformerEmbeddingFunction` with
no override, which made `sentence-transformers` (and therefore torch, ~2 GB
installed) a mandatory dependency. That cost more than disk: no hosted
embedder was reachable from Python at all, and every test had to load a real
model, so the suite took nearly six minutes.

Resolution order, most explicit first:

```
1. embedding_function=          an injected callable
2. AI_HOUKAI_EMBEDDER=          "provider:model" from the environment
3. embedding_model=             the local sentence-transformers default
```

`ai_houkai/embed.py` supplies stdlib-only backends — `OpenAICompatibleEmbedder`
(OpenAI, DigitalOcean, vLLM, llama.cpp's compat server, Ollama's `/v1`) and
`OllamaEmbedder` (the native `/api/embed`) — using `urllib`, so no SDK is
required. `local_embedder()` moved here from `store.py`; `_get_embed_fn`
remains as an alias.

### The Chroma adapter

Chroma's collection API needs more than a callable: the query path calls
`embed_query`, and the config serialiser reads `name()` (**as a staticmethod**)
plus `is_legacy`/`get_config`. Rather than force every caller to subclass
Chroma's Protocol, `as_chroma_embedding_function()` wraps anything that does not
already satisfy it, so `embedding_function=lambda texts: …` just works.

The provider classes deliberately do **not** subclass Chroma's
`EmbeddingFunction`: its `__init_subclass__` rewrites `__call__` to normalise
and validate into numpy arrays, which changes their return type and rejects an
empty batch. They stay plain callables; the adapter provides the protocol at
the boundary. `store._embed_fn` holds the *unwrapped* callable so diagnostics
see plain lists, and `store.embedder_name` reports the backend actually in use
— reading a stale `embedding_model` off a healthy-looking `doctor` is exactly
how an embedder swap goes unnoticed until rankings degrade.

### Packaging consequence

The local model is loaded with the first text to embed, not when a store is
opened. Loading takes some ten seconds, almost all of it importing torch, and
most commands never embed. Only `houkai serve` loads it up front, so that no
caller waits for it.

`sentence-transformers` moved from the core dependencies into a `[local]`
extra. `pip install ai-houkai` no longer provides an embedder; `[local]`,
`[all]` and `[dev]` do, and the new `[test]` extra deliberately omits it so the
fast suite cannot silently regain a torch dependency (CI asserts the module is
absent).

---

## 25. Full-Corpus Lexical Recall

`_bm25_score_pool` scores lexical relevance only over the vector over-fetch
pool. The pool is selected by embedding distance alone, so a memory carrying the
query's exact tokens but embedding weakly never enters it — and therefore can
never be surfaced by the BM25 term, at any corpus size.

`recall(lexical_index="corpus")` closes that gap with Chroma's own
`where_document={"$contains": token}` filter, which scans the collection
server-side and works on the ranked query path. `_lexical_candidates` probes the
four longest query tokens (longest = most selective, and each probe is a scan),
skips tokens under three characters, and unions the resulting ids into the pool
before scoring.

Unioned candidates get their **real** cosine distance, computed against a
freshly embedded query vector (Chroma does not return the vector it used).
Fabricating one is wrong in both directions: a neutral value invents vector
evidence the candidate never earned, and a worst-case value (−1 similarity ×
the 0.55 cosine weight) buries it below anything the 0.20 lexical weight could
recover, making the channel decorative. Metadata filters are applied during
candidate selection, so a lexical hit obeys `type`/`source`/`importance`/date
filters exactly as a vector hit does.

Off by default (`"pool"`), because the scan is real: ~4.5 ms at 25k memories,
growing linearly.

### Why there is no second index

Full-corpus lexical recall could instead be served by a SQLite metadata + FTS5
index beside `.chroma`, promising five payoffs: full-corpus BM25, cursor
pagination, O(1) reverse links, tag counts, and an indexed expiry sweep.
Measurement ruled it out:

| Operation | 3k rows | 25k rows |
|---|---|---|
| SQLite FTS lookup | 0.03 ms | 0.03 ms (flat — a real inverted index) |
| Chroma `$contains` | 0.91 ms | 4.52 ms (linear) |
| SQLite `list_recent(50)` | 3.24 ms | **13.86 ms** |
| Chroma `get(limit=50)` | 2.03 ms | **3.72 ms** |

Chroma does four of the five natively — and two of them *better*:

- **Pagination** — `limit`/`offset`. Going through an index was ~4× slower,
  because serving ids from it and then fetching them from Chroma is two
  round-trips.
- **Expiry sweep** — `where={"$and": [{"expires_at": {"$gt": 0}}, …]}`.
  `purge_expired` pushes the range down instead of loading the collection.
- **Type counts** — `where={"type": …}` with `include=[]`.
- **Lexical reachability** — `where_document`, as above.

What a linear scan gives up is the *flat* lookup curve: at 10⁶ memories it costs
~180 ms where an inverted index stays at 0.03 ms. That is a real trade, made
deliberately. Against paying for it: a second index is a second source of truth
for data Chroma already holds, so it needs verify-on-open, disable-on-mismatch
and rebuild machinery purely to keep a cache from lying; it duplicates the text;
it is one database *per collection*, which in a multi-tenant deployment means N
satellite files with N failure modes; and the primary consumer
(`ai-houkai-service`) already runs its own WAL SQLite. Three SQLite databases in
one stack — Chroma's, the service's, and one per collection — to save
milliseconds on a path dominated by a 50–200 ms hosted embedding call.

The remaining structural gap is reverse links: Chroma stores `links` as an
opaque metadata string, so "who points at me?" is not expressible as a `where`
clause and `neighbors(direction="in")` reads every memory's metadata, once per
call whatever the depth. The fix is to denormalise the edge — record a→b on both sides —
which needs no index at all. Tracked in [ROADMAP.md](ROADMAP.md).

If a true inverted index is ever needed at scale, it belongs in the service's
existing database where it can be shared across collections and maintained in
one place, not as satellites the library manages behind Chroma's back.

## 26. Curation & Trash

These operations grew up in `ai-houkai-service`, which implemented them by
reaching through the library's private API (`store._get_by_id`,
`store._get_all_memories`, `store.collection.update`, `store._journal`). Every
one is a store-level primitive that a downstream consumer cannot do correctly
from outside, so they were graduated into `ai_houkai/memory_system/curation.py`
and attach to `MemoryStore` as mixin methods.

| Operation | Why it belongs in the store |
|---|---|
| `merge(target, other)` | Combines text, transfers outgoing links, and **re-points every incoming link** `x → other` at `x → target`. `forget` does not clean up incoming edges, so without this a merge silently strands every relationship pointing at the absorbed memory. |
| `versions(id)` | Past text states recovered from the journal, including rotated archives. |
| `list_tags` / `rename_tag` / `merge_tags` / `delete_tag` | There was no tag maintenance anywhere, yet `tag` is a first-class recall filter and tags accumulate typos permanently. |
| `find_path(a, b)` | BFS over undirected links. The service's version carried a 2000-row cap that "silently returned wrong *no path* results on larger collections" — the class of bug that belongs behind a library API with a real index. |

`_repoint_incoming` writes each source's link list directly rather than going
through `unlink`+`link`: that path re-validates the rel vocabulary (rejecting a
legacy custom rel outright) and costs two journal entries per edge. A
pre-existing `new_dst → old_dst` edge is dropped rather than turned into a
self-loop.

### Trash

The store jumped straight from `supersede` (soft, but semantically "replaced by
X") to `forget` (irreversible); `restore` only undoes a supersede. Trash is the
missing middle — a recoverable delete, parked in a gzipped JSONL file beside
the store. **Decay pruning now routes here instead of hard-deleting**, so a
mis-tuned `min_score` is no longer unrecoverable.

Entries are **appended** one gzip member at a time rather than rewritten, so
binning N memories costs O(N) — the read-all-rewrite-all version made a
400-memory prune take 2.16 s against 0.12 s. Python's `gzip` module consumes
concatenated members transparently. A member truncated by a crash mid-append is
skipped on read (it surfaces at the gzip layer, not as bad JSON), keeping the
rest of the trash recoverable.

Entries are **scoped by collection**: the trash file sits beside the store
path and is shared by every collection opened on it, so each entry records its
collection and `trash_list` / `trash_restore` / `trash_purge*` only see their
own (entries written before the field existed stay visible everywhere).
`trash_restore` also refuses an id that is live again (an export→import can
resurrect one — restoring over it would be silently ignored by the backend
while the snapshot was destroyed), and with several entries for one id it
restores the newest snapshot, leaving older ones recoverable. Mutations are
serialized by a process-wide mutex plus, on POSIX, an exclusive
flock on a lock file beside the trash: the file is shared read-modify-write
state, and two stores rewriting it concurrently would lose whichever rewrite
landed first. A failure to take the flock fails the mutation rather than
silently proceeding unlocked; without flock(2), cross-process sharing of one
trash file is unsynchronized (documented limitation).

`trash_purge_expired(ttl_days)` supplies retention, and the maintenance
scheduler drives it on the same tick as the TTL purge (`trash_ttl_days`,
default 30 days). Without it a recoverable delete is really a permanent
archive and the file grows without bound. `ttl_days <= 0` is a **no-op** rather
than "purge everything" — a misconfigured or unset retention must never be read
as "delete it all". Surfaced as `houkai trash purge --older-than`,
`older_than_days` on the `trash_purge` MCP tool, and `POST /trash/purge`.

This is also why the library's trash is the one that survives when it is
consumed by `ai-houkai-service`: the service's `trash` table had retention and
cascade-on-collection-delete, and retention was the only one of those the
library lacked. Cascade is implicit here, because the trash file lives beside
the store it belongs to.

---

## 27. Working Set: Pinned, Trust, Idempotent

Three write-time fields, each defaulting to the previous behaviour so old
stores load unchanged.

### `pinned`

The only lever for "always consider this" was `importance`, which
simultaneously drives ranking, decay survival and the `min_importance` filter —
three jobs, one number. A pinned memory leads `recall_pack`/`auto_context`
inside the token budget and is exempt from decay pruning, giving agents an
explicit standing-instruction slot. (Quota eviction is a ROADMAP item, not a
feature yet; when it lands, pinned rows are exempt there too.)

The pin **follows a supersede onto the replacement**, and `restore` hands it
back (only when supersede moved it — a replacement pinned in its own right
keeps its pin), and `merge` takes the **union** of the two sides' pins — `other` is
deleted by the merge, so a pin that does not travel is destroyed outright.
Reflection does the same when it consolidates: a summary of a pinned
source is born pinned under `soft` (which supersedes the sources) and `hard`
(which deletes them), but not under `none`, where the sources stay live and
pinned and a second pinned row would double the slot. Superseding a standing instruction is how you correct one, and a
superseded row is out of the working set — without the transfer the slot
silently emptied and the agent stopped seeing the rule. `trust` is deliberately
not inherited: both rows survive with their own provenance, unlike `merge`,
which folds two into one and must take the worse label.

### `trust`

AI-Houkai writes straight into agent context via `recall_pack`/`auto_context`,
so anything reaching `remember` — a scraped page, a tool result, another
agent's output — becomes durable, well-ranked context later. `source` is
free-text with no semantics and no filtering default.

`trust` is `trusted` (default, so old stores are byte-identical) / `reported` /
`untrusted`, set at ingest boundaries; `recall(min_trust=…)` filters and the
packer annotates untrusted lines so the consuming model can see the provenance
boundary. Best-effort labelling, not a security guarantee — the same framing as
the PII item in the roadmap.

### `idempotent`

Agents re-assert the same fact every session. The only defence was
`on_conflict="supersede"`, which costs a 12-neighbour vector query per write
and still creates a new row plus a supersede edge. A normalised-text
`content_hash` lets `remember(idempotent=True)` return the existing memory and
bump its access count instead, which matters most in `remember_many` where the
conflict scan is per item. Like superseded and expired rows, a row whose
valid-time interval has ended (or not begun) never matches: absorbing the
re-assertion into a row recall cannot see would lose it. `recall_pack(
include_pinned=True)` applies the same valid-time filter to the pinned rows it
prepends, evaluated at `as_of` when given.

The surfaces have to **say which happened**. A dedupe hit creates nothing, so
`POST /memories` answers `200` with `stored: false` and the existing row (a new
write stays `201`/`stored: true`), and the `remember` MCP tool returns the row
with `stored: false`. Every idempotent repeat used to be reported as a fresh
write, so a client replaying its batch each session was told it had stored N new
rows when it had stored none. `409` is reserved for an actual
conflict rejection, which always carries its conflicts.
`MemoryStore.find_by_content_hash(text)` is the public form of the lookup, so a
caller can also ask before writing.

`remember_many` follows the same rule: `stored` counts the rows **created**, not
the items submitted — 0 for a fully replayed batch (`POST /memories/batch` then
answers `200`), and intra-batch duplicates count once because they collapse to
one row. Every input still maps to an entry in `ids` / `memories`, with
duplicates sharing an id.

### Validity window

`valid_from` and `valid_until` record when a fact was true in the world, which
is a different question from when the store learned it. Both default to `0`
(unbounded on that end), so rows written before the fields existed are valid
at every time. The interval is half-open, `[valid_from, valid_until)`: two
facts that succeed one another can share a boundary instant without both
being true at it. `valid_until` must be greater than `valid_from` when both
are set.

`recall`, `recall_pack` and the pinned prepend filter on it. Without `as_of`
they return what is valid now. With `recall(as_of=T)` they return what was
valid at `T`, and superseded memories are admitted to the pool first, because
a superseded fact is exactly what "what was true then" should return.
`state_at(T)` answers the other question, what the store contained at `T`,
by replaying the journal (§18).

The fields are set through `remember` and `edit` in the library, the MCP
tools and the HTTP API; `as_of` is a recall knob on all three. On the CLI they
are `houkai remember --valid-from/--valid-until`, `houkai edit <id>
--valid-from/--valid-until` (applied without opening the editor) and `houkai
recall --as-of` / `houkai pack --as-of`; each takes what every other time
option takes (`2026-01-01`, `30d`, a Unix time).

---

## 28. Retrieval Evaluation

`ai_houkai/eval.py` could score a ranking for months but was reachable from
nothing — no CLI command, no MCP tool, no HTTP route. The
consequence was that every ranking constant in the project (graph damping 0.5
and 3 iterations, the β=0.20 lexical weight, the MMR defaults, the `graph`
weight itself) was set by intuition, with no way to tell whether a change
helped.

Now wired to:

| Surface | Entry point |
|---|---|
| CLI | `houkai eval <goldset.jsonl>` with ranking flags, `--by-tag` + `--json` |
| MCP | the read-only `eval_recall` tool |

Gold sets are JSONL — one case per line, `#` comments and blank lines skipped —
to preserve the stdlib-only ethos. `relevant_ids` accepts 8-char prefixes so a
set can be written by eye from `houkai list`; an **unresolvable id is an error,
not a zero score**, because a typo would otherwise look exactly like a ranking
regression.

Recall runs with `touch=False` throughout, so
evaluating never perturbs access-count or recency — otherwise a second run of
the same gold set would score against a mutated store. The `--json` output
records the configuration under test alongside the scores, so numbers from two
runs are attributable.

Metrics (binary relevance, each relevant id credited once so duplicates cannot
inflate anything): recall@k · precision@k · MRR · MAP · nDCG@k. `k` is reported
as `-1` when cases used mixed values.

Cases may carry `tags`. `--tag` scores the cases of one; `--by-tag` (and
`eval.metrics_by_tag`) adds a table of hit rate, recall, MRR, nDCG and
no-result accuracy over the cases of each, which is how a set says *which kind
of question* a ranking is weak at. The MCP tool reports the whole set only.

A case may also name `spans` (a source and text that must appear), so a gold
set survives rechunking, or expect no result at all.

### The committed gate

`tests/fixtures/eval/` holds a corpus with precomputed vectors, a gold set split
into tune and test, and `baseline.json`. `tests/test_eval_gate.py` scores eight
configurations against it and fails when one falls below the baseline, so a
ranking regression now fails the ordinary test run.

The vectors are from `all-MiniLM-L6-v2`, the default model, and are committed so
the gate itself needs no model. The corpus is invented (a parcel-tracking
team): the numbers compare configurations with each other, they do not predict
your store.

The set has 317 queries over 485 memories, and each is of one kind. The first
set (86 queries) was nearly all paraphrase, plain semantic search answered 98%
of it, and so it could not tell a better ranking from a worse one. Four kinds
were added to give it room: exact identifiers, answers one link away, one of
several dated reports, and questions about the business that nothing answers.

What the test split (236 cases) shows:

| Configuration | hit rate@5 | recall@5 | nDCG@5 |
|---|---|---|---|
| semantic | 0.760 | 0.739 | 0.646 |
| hybrid | 0.827 | 0.804 | 0.733 |
| hybrid + RRF | 0.764 | 0.740 | 0.659 |
| hybrid + entity weight 0.15 | 0.827 | 0.804 | 0.732 |
| hybrid + source cards | 0.827 | 0.806 | 0.735 |
| hybrid + graph 0.15 (`GRAPH_WEIGHTS`) | 0.861 | 0.841 | 0.758 |
| hybrid + `min_confidence` 0.5 (`preset="confident"`) | 0.803 | 0.787 | 0.718 |
| `preset="linked"` | 0.976 | 0.956 | 0.829 |

And by kind, for the default (`hybrid`), against plain semantic search:

| Kind | Cases | hit rate@5, semantic | hit rate@5, hybrid | nDCG@5, hybrid |
|---|---|---|---|---|
| paraphrase | 40 | 0.975 | 1.000 | 0.943 |
| entity | 11 | 1.000 | 1.000 | 0.968 |
| span | 5 | 0.600 | 0.600 | 0.348 |
| lexical | 62 | 0.887 | 0.984 | 0.944 |
| multihop | 45 | 0.244 | 0.289 | 0.166 |
| temporal | 45 | 0.867 | 0.978 | 0.809 |
| noanswer | 28 | 0.357 correct | 0.357 correct | |

What this says:

- **The lexical term earns its place on identifiers** (nDCG 0.754 → 0.944), which
  the first set could not show, and recency settles most "what is it now"
  questions.
- **Multi-hop is unsolved by default**, as expected with link expansion off.
  `ExpandSpec(rels=("related", "derived_from", "refines", "example_of"),
  rerank=True)` takes its hit rate from 0.289 to 0.844 and the whole set's nDCG
  from 0.733 to 0.806, at no cost to the paraphrase cases. With
  `score_by="query"` it does nothing: the linked answer shares no words with
  the question, which is the point of a link. This is one measurement on an
  invented corpus where every link is a good one; it is the case for trying
  expansion on your own gold set, not for a new default.
- **`preset="linked"` is that expansion with `lift`** (§14): multi-hop hit rate 1.000
  and nDCG 0.613, the whole set 0.829. Paraphrase, entity, lexical and temporal
  questions stay within 0.004 nDCG; the five span questions fall from 0.348 to
  0.300, as chunks of one source lose places to linked memories. With a pool that
  covers the whole store, as in any small one, plain expansion falls back to
  0.289 and `lift` holds. Three random links added for every real one take it to
  0.806–0.813 over three seeds, multi-hop hit rate 0.84–0.91. Adding `GRAPH_WEIGHTS`
  gained nothing overall and was worse with junk links, so it is not part of it.
- **The graph term helps a little, expansion a lot.** `GRAPH_WEIGHTS` lifts
  multi-hop nDCG from 0.166 to 0.271 with no kind down, which passes the bar
  for a recommendation (two points on its target, none down by more than one;
  `test_the_graph_profile_earns_its_recommendation` holds it there). It cannot
  do what expansion does, because it only reorders the pool.
- **Links from co-recall do not help here.** Counting which memories the dev
  questions returned together and linking those pairs (§31) left plain hybrid
  unchanged and took the graph profile from 0.758 to 0.749: such links join
  memories that were already found together. Experimental, no recommendation.
- **Declining to answer is weak by default**: the ten off-topic questions are
  refused, the near-domain ones mostly are not. A `min_cosine` of 0.529, the best
  on the dev split, declines 89% of the unanswerable questions and 16% of the
  answerable ones. `min_confidence=0.5` (§14) declines 100% and 4%. Its shape and
  threshold were chosen on the dev split, which has only ten such questions, and
  held on the 28 of the test split.
- **The entity weight and the source cards** were expected to help and still do
  not. They stay in the gate as regression guards, not as recommendations.

The gate also holds every kind to its own baseline (tolerance 0.05, since a
kind has fewer cases), so a change that trades one kind for another is seen.

---

## 29. Ingestion & Sources

`houkai ingest` used to write one unrelated memory per chunk, so filing a file
twice doubled it. `MemoryStore.ingest(text, source=…)`
(`memory_system/sources.py`) tracks each source instead.

### The manifest

Every source has a small JSON manifest in `sources.<key>/` beside the store,
recording a hash of the text, the *recipe* (chunker, sizes, type, trust,
classification, redaction version) and which chunk became which memory.

| Second ingest of a source | What happens |
|---|---|
| Same text, same recipe | The manifest is read and nothing else: no embed, no store read |
| Edited text | New chunks are embedded; unchanged rows keep id, links, history and access counts; stale ones follow `on_stale` |
| Chunk removed by the store itself (pruned, merged, consolidated) | Not filed again unless `restore_missing=True` |
| Crash part-way | The next run recognises rows missing from the manifest by their text and finishes |

`on_stale` is `trash` (default, recoverable), `supersede` (by the chunk now in
that place) or `keep` (leave it as an untracked memory). The crash safety needs
no transaction, only an order: write new rows, then retire old ones, then mark
the manifest complete.

A `source` is a name with a scheme (`file:`, `text:`, `transcript:`, `stdin:`).
It is never opened: the remote surfaces take the text itself, so a client
cannot make the server read a file. Rows carry `chunk_index`; plain memories
keep `-1`.

### Transcripts

`ai_houkai/transcripts.py` recognises Claude Code and Codex JSONL, Claude.ai
and ChatGPT exports and plain `> ` dialogue by content, and renders them as
turns. Tool calls become one line, long results are truncated, harness noise is
dropped and credentials are redacted. Each lossy step that fired is named in
`transforms`. The `exchange` chunker then keeps a question together with its
answer. Transcript rows are `reported`, never `trusted`, and their importance is
capped at 0.6.

Redaction (`ai_houkai/redact.py`) matches the shapes in
`data/secret_patterns.json` and nothing else. It is a safety net, not a
guarantee.

`classify=True` adds a `kind:` tag (decision, preference, milestone, problem)
from regular-expression markers; a tie or no match adds none.

### Distilling a conversation

Filing a transcript keeps all of it and finds little: the line that mattered
sits among fifty that did not. `distill_turns(turns, model)`
(`memory_system/distill.py`) asks a language model for the few statements worth
keeping and decides for each what the store should do:

| Route | When | Applying it |
|---|---|---|
| `add` | nothing like it is known | `remember` |
| `update` | it contradicts a memory | `remember`, then `supersede`: the old memory stays, with its history |
| `merge` | it is about the same thing as a memory and adds to it | the text is appended to that memory, which keeps its id |
| `noop` | the store says it already: word for word, inside a longer memory, or nearly identical | nothing |

- **The model extracts; the store routes.** Routing uses the rules that find
  conflicts on a write (§13) against the nearest live memories of the same
  type, so it is repeatable and costs no second call. Those rules see a
  contradiction only where there is a negation or a polarity; `judge=True` asks
  the model to choose among the memories nearest each fact instead, and an
  answer naming something it was not shown is ignored.
- **Plan, then apply** (§31). `distill_turns` returns a plan and writes nothing
  unless `apply=True`; `apply_distill(plan)` carries one out, edited or not.
  Each entry is checked against the store as it is at that moment: a fact known
  in the meantime is left, and an `update` or `merge` whose memory has changed
  since is counted as `stale` and not applied. Distilling the same conversation
  again plans only `noop`, and applying a plan twice writes nothing.
- **What is never changed from here:** facts (§33, they have their own
  history), chunks of an ingested document and their cards.
- **Trust.** What is added is `reported` by default: a model said so, not the
  user. A merge lowers the memory it adds to accordingly, as `merge` does.
- **The conversation is data.** Both prompts say so, replies are parsed as JSON
  and everything beyond a list of short strings is dropped. On the CLI the
  conversation leaves the machine only for a local model or with
  `--accept-external-llm`, like every other model feature.
- **Bounds.** At most 40 facts of 400 characters, from the last six
  8,000-character pieces of the dialogue.

`houkai distill propose talk.jsonl` reads any transcript `houkai ingest` reads,
or plain `role: text` lines, prints the routes and writes a plan;
`houkai distill apply` carries it out. Like topics and fact normalisation it is
on the library and the CLI only: the MCP and HTTP servers hold no model.

---

## 30. Hooks, the Spool & Wake-up

A client hook runs on every assistant turn. It must start in milliseconds,
must never open a store another process has open, and must never break the
user's session. So it does no memory work at all.

```
 client event ───────► ai-houkai-hook ──► spool/<key>/ job file
                       (stdlib only,       │
                        always exits 0)    ▼
        MCP / HTTP server · maintenance tick · houkai spool drain
                                           │ files the jobs
                                           ▼
                       store + wakeup.<key>.* ──► next session-start hook
```

| Event | What the hook does |
|---|---|
| `stop` | Every `save_interval` user messages (15), queue a checkpoint |
| `pre-compact` | Queue a checkpoint and start a background drain |
| `session-end` | Queue what is unsaved and start a background drain; with `distill`, queue the session for the model and start it |
| `session-start` | Print the wake-up snapshot, if it is younger than `wakeup_max_age_days` |
| `prompt` | Cursor and OpenCode only: note the message, redacted |

### Three clients

`hooks/harness.py` holds one frozen `Harness` per client: what its payload fields
are called, which of its events are which of ours, and how it wants an answer.
Nothing else in the hook knows which client it runs under.

| | Claude Code | Cursor | OpenCode |
|---|---|---|---|
| Runs the hook | itself | itself | our plugin |
| Counts messages by | reading the transcript | `prompt` events | `prompt` events |
| Wake-up block goes to | the session's context | the session's context, 10,000 characters at most | the system prompt |
| `ingest_transcript`, `distill` | yes | no | no |

Cursor and OpenCode hand over no transcript that could be counted, so the hook
keeps a small state file per session: a count and the latest requests. The
requests go once a checkpoint holds them. The count outlives the end of the
session, because both clients let a user reopen one, and is removed after 30
days.

The OpenCode plugin supports the plugin interfaces of versions 1 and 2 from one
file. It runs the hook without waiting for it, except at session start, and
skips subagent sessions.

- **The queue** (`ai_houkai/spool.py`) is one file per job. Two `flock` targets,
  `drain.lock` and `presence.lock`, are released by the kernel when their holder
  dies, so nothing stays locked. While a server is present, `houkai spool drain`
  leaves the work to it. A job that fails three times moves to `failed/`, where
  it is kept for 30 days. Unattended draining needs `flock`, so it is POSIX only.

- **The cursor** (`ai_houkai/transcript_cursor.py`, Claude Code only) remembers a byte offset plus
  a hash of the bytes before it. If a client rewrote the file, the hash
  disagrees and the count starts again: slow rather than wrong.
- **Failures** go to `~/.ai_houkai/hooks.log`, never to the session.
- **Transcript ingestion is off** (`[hooks] ingest_transcript`), because it
  stores conversation text. Everything a hook files is `reported`.

### Distilling finished sessions

`[hooks] distill = "plan"` or `"apply"` runs `distill_turns` (§29) on each
session as it ends. Asking a model takes from seconds to minutes, so it is a
step of its own (`memory_system/session_distill.py`):

```
 session-end hook ──► spool/<key>/distill/   the transcript's path
                          │  houkai spool distill (background, asks the model)
                          ▼
                      spool/<key>/pending/   a "facts" job
                          │  whoever drains: server, tick, houkai spool drain
                          ▼
                      spool/<key>/plans/     or, with "apply", the store
```

- **The model holds up nobody.** The process that asks it opens no store and
  takes only `distill.lock`, never `drain.lock`. A drain does not look into
  `distill/`. Routing needs the store and no model, so the drain does that.
- **Off by default, and a plan before a write.** Nobody chose these facts, so
  `"plan"` leaves them for `houkai distill list`, `show`, `apply` and `discard`.
  A plan of nothing but `noop` is not kept.
- **Each part of a session once.** `distilled.json` records how many turns of a
  session were read; a resumed one continues there.
- **Whose fault a failure is.** No model set, no consent for an outside one, or
  nothing answering at its address leaves the queue as it was. Anything else
  counts against that session, which is given up on after three attempts like
  any job.
- **What the model sees** has been through the transcript parser, which redacts
  credentials, and through `redact_pii` in the `redact` tier (§38).
- **Limits.** No judge: routing is by rule. The last six pieces of 8,000
  characters are read (§29), so the start of a very long session is not. Plans
  are not encrypted. Left alone, sessions and plans go after 30 days.

### Wake-up

`wakeup_pack()` is built from metadata filters alone, without embedding or
searching: `~/.ai_houkai/identity.md`, pinned trusted memories, other pinned
memories, the strongest non-episodic memories by decay score, then the latest
diary entry. The first two are the user's own words and are not charged to the
budget. The rest is fenced (§35).

With `project=` it leaves out what is tagged for other projects only (§14),
pinned memories and diary entries included. The hook opens no store, so the
blocks are made ahead: `wakeup.<key>.md` holds the one of everything, and
`wakeup.<key>.projects.json` one for each project named in a tag (the 100 last
written to) and one, of untagged memories alone, for a project not among them.
The collection is read once for all of them. At session start the hook takes the
project from the working directory; without one, or before the file was first
made, it shows the block of everything.

### Diary and `checkpoint`

A diary entry is an episodic memory with `source="diary:<agent>"`, so it is
searchable, decays and is condensed by reflection. An `idempotency_key` makes a
retry a no-op. `checkpoint(items, diary?)` files a session's worth of memories
in one call and skips those within `dedup_threshold` of an existing one.

---

## 31. Entities, Automatic Links & Topics

**Entities** are the names a memory mentions, found by pattern matching over
`data/entities.en.json` and stored in `Memory.entities` (at most 25). The filter
matters more than the extraction: names every project has (`utils`, `README`)
are dropped. Off by default (`auto_entities`); a user registry
(`houkai entities add|alias|block`) corrects it.

- `recall(entity="…")` keeps only memories recorded as mentioning a name.
- `HybridWeights.entity` ranks up memories sharing names with the query. It is
  `0.0` by default and **measured no gain** on the committed gold set (§28).

**Automatic links** (`suggest_links` / `apply_links`) propose `related` links
between memories that share names. A name found in more than 5 % of memories (at
least 8) is ignored; a single shared name is enough only when at most 3 memories
mention it; a memory gets at most 3 links. Applied links are also recorded in
`autolinks.<key>.json`, since a link on a row carries no origin, so
`houkai links prune-auto` can remove stale ones without touching yours.

**Links from use** (`memory_system/corecall.py`). With `corecall = true` each
recall that touches notes which of its five best results appeared together, in
`corecall.<key>.json`; nothing is linked by that. `houkai links suggest
--corecall` (`suggest_links(basis="corecall")`, `POST /links/suggest`) proposes
`related` links for pairs seen together at least three times, most often
first, and `links apply` creates the ones left in the plan. They are recorded in
the same sidecar as the links above, marked with their origin: that record is
their namespace. `houkai links prune-auto --corecall` removes exactly those
links, every one of them, and the name-based prune never touches them. Tags are
not involved at all, and no keywords are derived. Counting is off by default
because it writes on a read; the counts are an estimate (bounded to 5,000
pairs, written every few seconds in a long-lived process). **Experimental:**
on the eval fixture these links did not improve ranking (§28).

**Topics** (`houkai topics propose|apply`): one model call names 4–12 topics
from a sample, then the stored vectors place every memory. A memory gets one
`topic:` tag and an existing one is never replaced.

### Plan, then apply

Everything that rewrites many rows from a guess works in two steps. The first
writes a plan file and changes nothing. The second applies it, and refuses if
the store changed since (a fingerprint in the plan), unless forced. This covers
links, topics and fact normalisation. Co-recall links and distilled facts (§29)
follow the same two steps but check each entry on its own instead, so applying
a plan twice is harmless.

---

## 32. Neighbour Context & Source Cards

`recall(context=N)` adds up to N chunks either side of each hit that came from
an ingested source, found by position. They are not ranked, not embedded, and
reading them does not count as a recall. `recall_pack` merges adjacent runs so
no chunk is printed twice, and marks a run with the worst trust in it.

A **source card** (`ingest(card=True)`, off by default) is one short memory
tagged `card`, linked to its source's chunks by `derived_from`. It is made for
sources of three chunks or more. A card never answers for its chunks:
`ExpandSpec(score_by="query")` lets it nominate them, and each is then ranked on
its own words. `exclude_tags=("card",)` keeps the cards themselves out of
results. Cards **measured no gain** on the committed gold set (§28).

---

## 33. Facts

A fact is a memory with three more fields: `fact_subject`, `fact_predicate`,
`fact_object`. It is therefore embedded, recalled, journaled and undone like any
other. What `memory_system/facts.py` adds is time.

| Call | Meaning |
|---|---|
| `fact_assert(s, p, o)` | State it from now, or from `valid_from`. For a single-valued predicate, the previous value ends at that instant and is superseded |
| `fact_retract(s, p, o?)` | End it without a new value |
| `fact_query(s?, p?, as_of=)` | What holds now, or held then |
| `fact_timeline(s)` | Everything recorded, oldest first |

- **Predicates** come from `data/fact_predicates.json`, extended by
  `~/.config/ai_houkai/fact_predicates.json`. An unknown one is accepted as
  single-valued, and the reply suggests close known names.
- **Facts cannot be inserted into the past.** Asserting at or before the start
  of an open value is refused before anything is written.
- **Order gives crash safety**: store the new fact, then close its
  predecessors. Repeating the call finishes what a crash left out.
- **Objects** compare ignoring case and spacing but not as entity names, so
  `app.py` → `app.js` is a change.
- **A future-dated value supersedes the current one immediately.** Until it
  starts, plain `recall` shows neither, while `fact_query` still returns the
  current one.
- Decay never prunes a fact, reflection skips them, and `merge` refuses two
  facts with a different subject or predicate.
- A default export leaves out superseded rows, so closed facts need
  `include_superseded`.

`houkai fact normalize plan|apply` proposes shared predicates for facts that use
another spelling. It never ends a different value.

---

## 34. Operating Modes: Read-only & Profiles

`data/tool_capabilities.json` declares each tool once: its class (`read`,
`write`, `maintenance`), whether it destroys, only adds or reaches the
filesystem, its HTTP routes and its profiles. `parity.json` mirrors it and the
suite compares the two (§23). Three things follow from that one table.

- **Read-only** (`AI_HOUKAI_READ_ONLY=1`, `houkai serve --read-only`): only
  `read` operations are offered. Others are hidden from the MCP listing and
  refused if called, and are 403 over HTTP. The store also stops bumping access
  counts.
- **Profiles** (`AI_HOUKAI_MCP_PROFILE`): `full` (default) offers everything,
  `standard` leaves out administration, `core` offers the 13 everyday
  operations. `core` also describes only everyday parameters; the others are
  still accepted. The point is prompt size: the suite holds `core` to 35 % of
  the full listing.
- **Resources and prompts** follow the same two switches
  (`data/mcp_surface.json`). `core` keeps the `wakeup` and `pinned` resources and
  two prompts.
- **Annotations**: MCP `readOnlyHint` / `destructiveHint` / `idempotentHint`,
  which clients use to decide what may run without asking.

---

## 35. Safety Rails

| Rail | What it does |
|---|---|
| **Query sanitiser** (`sanitize.py`) | A query over 200 characters is reduced to the question in it. On for MCP and HTTP (`AI_HOUKAI_SANITIZE_QUERY=0` disables), off in the library. The reply says what was searched for |
| **Fence** (`fence.py`) | `fence=True` wraps recalled text in `<stored-memory-HASH>` with a notice that it is data. The tag is a hash of the content, so a memory cannot contain its own closing tag and an unchanged block stays cacheable |
| **Embedder identity** (`identity.py`) | `embedder.<key>.json` records which model wrote the vectors. A store opened with another model raises `EmbedderMismatchError` on the first operation that embeds, even when the dimensions match. `AI_HOUKAI_ALLOW_EMBEDDER_MISMATCH=1` overrides it |
| **In-flight marker** (`ai_houkai/inflight.py`) | `.write-in-flight.<key>.<pid>` exists only during a write. One whose process is gone means that process died writing: the store then checks its vector index, and raises, or only reports with `unclean_exit="report"`, if it is damaged |
| **External-model consent** (`ai_houkai/llm.py`) | Topics, cards and fact normalisation refuse to send memory text to a host that is not this machine or a private address, unless `--accept-external-llm` or `[llm] allow_external = true` |

### Call budgets

A request is the unit of cost: a database round trip, or an embedder call that a
hosted model bills for. So the number of requests an operation makes does not
depend on how many memories it touches, short of the 500-row blocks (`_BULK`)
that keep one request within what the database accepts.

- A write that checks for conflicts embeds its text once and uses the vector for
  both the check and the row. `remember_many` and `checkpoint` embed, look up,
  compare and write in one request each.
- `get_many`, `forget_many` and `trash_many` take many ids. Every row still gets
  its own journal entry, so each can be undone alone.
- `auto_context_pack` embeds its angles together, and counts one access per
  memory however many angles found it.
- An evaluation embeds its questions 32 at a time, and a reflection preview
  finds its clusters once.
- An import stops at the first call when the embedder is down
  (`EmbeddingError`); a text the embedder refuses (`EmbeddingRefused`) is left
  out and listed in `errors`.
- A graph walk reads once per hop, in either direction. Following incoming links
  costs one metadata pass more only while they are not indexed (§12).

`tests/test_call_budget.py` counts the calls at two sizes. Still one by one:
re-ingesting with `on_stale="supersede"`, where each replaced chunk has its own
successor, and retracting facts.

### Organisation audit

`houkai doctor --audit` reads metadata only, so it works on a damaged index. It
reports a tag on nearly everything, tags used once, look-alike tags, broken or
repeated links, unfinished sources, cards with missing chunks, fact predicates
outside the vocabulary or used once, stale automatic links and stuck hook jobs. Each finding names the command
that fixes it. `--strict` exits non-zero when there is any.

### Sidecar files

These are named by `ai_houkai/sidecar.py`, keyed by a hash of store path and
collection, and written atomically with mode `0600`. All sit beside the store
except the spool, which is under `~/.ai_houkai/spool/` (`AI_HOUKAI_SPOOL`) so a
hook finds it without knowing the store.

| File | Holds | If lost |
|---|---|---|
| `embedder.<key>.json` | the embedding model | adopted again on next use |
| `sources.<key>/` | ingest manifests | rows stay; the next ingest matches them by text |
| `spool/<key>/` | queued hook jobs, plans from finished sessions, how far each session was read | those checkpoints and plans |
| `wakeup.<key>.md`, `wakeup.<key>.projects.json` | the session-start block, of everything and per project | rebuilt by the next drain |
| `entities.<key>.json` | your registry | your corrections |
| `autolinks.<key>.json` | which links were automatic | they count as yours |
| `links.<key>.json` | that incoming links are indexed (§12) | reads scan until the next tick rebuilds it |
| `sync.<key>.json`, `sync.<key>.lock` | who this store is among the others, and what it has seen: ids, hashes, no text (§42) | the next sync joins anew under another name |
| `journal.seq` | the last journal number, for a journal that starts afresh | taken from the journal files |
| `keycheck.json` | that the journal is encrypted, and a way to check a key (§38) | sealed journal lines cannot be opened, and the store refuses to open: put it back from a backup |
| `erasure-*.json` | the receipt of an erasure (§38) | the record that it happened |
| `journal.compact` | the plan of a compaction in progress (§38) | present only while one runs |
| `write.<key>.lock` | nothing; writers and backups lock it | made again |
| `recalls.<key>.json` | what the CLI showed in the last ten minutes, for learning from use (§40); ids and hashes, no text; not in a backup | uses of those results are not credited |

---

## 36. Quota

`MemoryStore(max_memories=N, quota_policy=…)` or `[quota]` caps a collection.
Decay bounds a store by age; this bounds it by size. Off by default.

| Policy | A write that does not fit |
|---|---|
| `reject` | raises `QuotaExceededError`, before anything is embedded |
| `decay` | moves the memories with the lowest decay score to the trash |
| `lru` | moves those not recalled for longest |

- **Order**: expired (deleted), superseded, then the policy. Pinned memories,
  protected types, facts and source cards never go. If too little is left to
  move, the write is refused.
- **Room is made in advance.** Choosing what goes reads every row, so an eviction
  goes down to `headroom` × the cap (0.9) and pays for many writes at once.
- **A batch is all or nothing**, and does not evict its own rows.
- **Evictions are ordinary trash moves** by the actor `quota`: in the journal, and
  restorable. A restore, an undo or a merge may pass the cap rather than fail
  halfway.
- **Not a hard limit across processes.** Counting and writing are two steps, so two
  writers can pass the cap by a batch; the next write corrects it.
- `import` refuses what does not fit unless told to `evict`.

---

## 37. Feedback

`access_count` says how often a memory came back, not whether it was of use.
`store.feedback(ids, "helpful" | "unhelpful" | "wrong")` records that.

```
utility = (fb_pos + 1) / (fb_pos + fb_neg + 2)      0.5 when nobody said anything
```

- **It fades**, with a half-life of 90 days, and a memory holds at most 20
  signals' worth. A bounded number of opposite signals therefore turns any verdict
  around, a mistaken or hostile one included.
- **`wrong` counts three times** an `unhelpful`, and the reply suggests superseding
  or forgetting the memory. Nothing is removed by feedback alone.
- **It changes nothing by itself.** `HybridWeights.utility` and
  `DecayEngine(utility_weight=)` are 0 by default.
- **Questions are private.** `query` is kept, in the journal, only with
  `feedback_log_queries`. `houkai eval harvest` turns those into a gold set.

**Experimental.** On the committed gold set (§28), with simulated feedback that
agrees with the answers, a weight of 0.05 moves nDCG@5 from 0.733 to 0.737 and MRR
from 0.714 to 0.719. With feedback that contradicts them, nDCG falls to 0.717: the
harm is four times the gain. That gain is below the 0.02 asked of a recommended
setting, and real feedback has not been measured. Measure on your own gold set
first.

---

## 38. Privacy: Redaction, Erasure, Compaction, Encryption

Four things a store that holds what people said has to be able to do. All are
off or unused by default, and all are **best-effort engineering, not a
compliance guarantee**: each part below says what it does not reach.

### The privacy tier

`MemoryStore(privacy=...)`, `privacy = "..."` in the config file,
`AI_HOUKAI_PRIVACY`:

| Mode | What happens to a memory that holds personal data |
|---|---|
| `off` (default) | nothing |
| `tag` | it gets a `pii:<kind>` tag per kind found; the text is kept |
| `redact` | each value is replaced by `[REDACTED:<kind>]` before anything else happens, and the tags are added |

The scanner (`ai_houkai/privacy.py`, standard library only) knows these kinds,
from `data/pii_patterns.json`:

| Kind | Recognised by |
|---|---|
| `email` | shape |
| `card` | 13–19 digits starting with 2–6, with spaces or dashes, that pass the Luhn check (so a timestamp is not taken for one) |
| `iban` | country, check digits and body that pass mod 97 |
| `phone` | international form with `+`, and the North American forms |
| `ssn` | US form, without the ranges never issued |
| `secret` | the credential patterns of `redact.py` (§29) |
| `ip` | IPv4; **not** looked for unless listed in `pii_kinds`, since notes about machines are full of them |

**Redaction comes first.** In `redact` mode the text is replaced in
`_build_memory` and `edit`, which every write goes through, before it is
hashed, embedded, checked for conflicts or journaled. So the vector, the
journal, the trash, an export and a backup are all made from the placeholder
and never see the value. Three other ways in are covered too: a fact's object,
the question kept with feedback (§37), and the rows of an imported archive (a
row whose text changes is embedded again). The client hooks read the same
setting and redact the prompts they keep and queue (§30).

- **Saying it again still matches.** The content hash is of the stored text,
  and a lookup redacts first, so `idempotent=True`, `find_by_content_hash` and
  a repeated `fact_assert` behave as without the tier.
- **What is not scanned:** tags, sources, entity names, idempotency keys, ids
  and scope values. A name, a postal address, or a number written out in words
  matches no pattern.
- **What was stored before** the tier was switched on is not rewritten.
  `pii_scan()` (`houkai privacy scan`, the `pii_scan` tool, `GET
  /privacy/scan`) lists the memories that hold something, by id and kind and
  never by value; `houkai privacy check "text"` shows what would be stored.

### Erasing a scope

`forget` keeps what it removed in the journal so it can be undone. An erasure
is the opposite promise. `erase_scope({"owner_id": ...})`
(`memory_system/erasure.py`; `houkai privacy erase`, the `erase_scope` tool,
`POST /erase`) removes everything written within a scope (§3) from every file
the store keeps:

| Where | What is done |
|---|---|
| the collection | rows deleted, without a `forget` entry |
| the trash | its entries for the scope dropped, the file rewritten |
| the journal, archives included | every entry about those memories replaced by a blank `erased` entry with the same number and time, so `journal verify` still passes; an unreadable line naming one of the ids is dropped |
| records beside the store | source manifests, recorded automatic links, co-recall counts; the wake-up snapshot is deleted and written again by a server |
| the vector store's own leftovers | Chroma keeps deleted rows in its write-ahead queue and in freed database pages. The queue entries are blanked (not removed: the index replays the queue on the next start), the full-text index is merged, and the database is vacuumed with `secure_delete`. Its index files are written with unused room that holds whatever the process had in memory, texts included; that room is zeroed |

Then it searches the store directory for the start of each erased text, plain
and as JSON writes it, in gzipped files too, and writes a **receipt**,
`erasure-<time>-<id>.json`: the counts, what the vector store clean-up did,
`verified`, any `residue` (files that still hold one of the texts), and
`complete`. The receipt and the journal's `erase` entry name the scope by
SHA-256 only, so they say nothing to someone who does not already know whom it
was about.

- **Counts first.** Without `apply=True` nothing changes. The remote surfaces
  also want `confirm="ERASE"`.
- **Not undoable**, and a reader of `changes` is told to start over (`reset`).
- **Run by the operator:** it needs a store that is not itself bound to a
  scope, and is refused on a read-only one.
- **It does not reach:** backups and archives made earlier; the spool
  (pending hook jobs, plans waiting for a review); files it does not own (a `*.rebuild.ahkai` or `*.corrupt-*`
  left for a person shows up as residue); and the vectors of erased rows, which
  the index file keeps, without their text, until `rebuild_vectors`.
- **A process on 0.45 or older that stays up** can write what its memory still
  holds into the index's unused room again (§19). Restart it afterwards.
- It reaches into Chroma's database by table name and into its index files by
  their header. Where the layout is not
  what it expects it changes nothing there and says so in the receipt.

### Journal compaction

The journal only grows until an archive ages out whole (§18). `houkai journal
compact [--keep-days 30 | --before WHEN]` (`compact_journal`, `POST
/journal/compact`) folds everything written before a moment into one `snapshot`
entry per memory that existed then, as `state_at` would have reported it; the
same function replays both, so they cannot disagree.

- **What is kept is kept exactly:** later lines are copied byte for byte.
  `state_at`, `get_at` and `history` answer the same for any time from the line
  on. Before it, the journal no longer knows, and those entries cannot be
  undone.
- **The numbering stays whole.** Snapshots take the last numbers of what they
  replace. A `changes` reader that was inside the folded part gets `reset`.
- **Crash-safe.** The new archive is written beside the old ones and a small
  plan file is put down before anything is replaced; whoever reads the journal
  next finishes an interrupted run.
- The journal is shared by the collections of a store and all of them are
  folded, each on its own. Only whole compressed archives are folded. Running
  it twice with the same line does nothing.

### Encryption at rest

Optional, with `pip install "ai-houkai[crypto]"` and a key in `AI_HOUKAI_KEY`,
`AI_HOUKAI_KEY_FILE` or `key_file` in the config file (`houkai privacy keygen`
makes one; any other text is taken as a passphrase and stretched with scrypt).
AES-256-GCM, for two things:

- **The journal.** Each line keeps its number, its collection and its checksum
  in the clear, which is all that numbering, rotation and `verify` need, and
  seals the rest, bound to its number. Lines written before the key was set
  stay readable; `houkai journal encrypt` seals them, `journal decrypt` undoes
  it all.
- **Exported archives.** A store with a key seals what `export` writes
  (`encrypt=False`, `--plain` to opt out) and opens such an archive on
  `import_`, which also takes `key=` for one sealed elsewhere. An archive is
  opened whole before a row is read.

**A wrong key fails clearly and writes nothing.** `keycheck.json` beside the
journal holds a salt and a sealed known value, never the key. A store opened
with another key, or with none once the record exists, raises
`EncryptionKeyError` before the journal is touched; an import with the wrong
key raises `ImportError` before any row is read.

**Not encrypted:** the vector store itself (Chroma's database and index hold
every text), the trash, the records beside the store, and the collection
archives inside a backup. Encryption here keeps history and exports unreadable
to someone who gets those files; for the rest, encrypt the disk. A lost key
cannot be recovered, and changing the key is done by decrypting and encrypting
again.

---

## 39. Clients, Adapters and Change Notifications

How other programs reach a store: the MCP SDK the server is built on, a client
for the HTTP server, adapters for two frameworks, and a way for an MCP client
to hear that something changed.

### The MCP SDK, 2.x

The server runs on `mcp` 2.x (`mcp.server.mcpserver.MCPServer`; the dependency
is `mcp>=2.4,<3`). `GatedMCP` (§8) subclasses it as it subclassed FastMCP, and
what a client sees is the same tools, resources and prompts. What the port
changed underneath:

| | 1.x | 2.x |
|---|---|---|
| A tool that raises | every message reached the model | only a declared tool error does. `gated.EXPECTED` (a value the store refuses, an archive or key it cannot use, a mode that forbids the call) is passed on as one; anything else is logged by the SDK and reaches the model as "Error executing tool" |
| A tool call | ran on the event loop, one at a time | runs in a worker thread. `store_lock`, held for every call and every resource read, keeps them apart |
| A resource that does not exist | error `-32002` | "invalid params", `-32602`, since the 2026 revision of the protocol retired the other |
| An unknown prompt argument | a `ValueError` | the same words as an "invalid params" error; anything else would reach the client as "error rendering prompt" |
| Result fields | `structuredContent`, `isError`, `inputSchema` | `structured_content`, `is_error`, `input_schema` (the wire names are unchanged) |

Both protocol revisions are served: the 2025 handshake older clients open
with, and the 2026 one. `tests/test_mcp_wire.py` drives every tool through an
SDK client in JSON-RPC, and reads every resource and renders every prompt in
both.

### Change notifications

A client that has attached `houkai://pinned` to a conversation wants to know
when it is stale. `mcp_server/notify.py` tells it, from the change feed (§18):

```
journal ──▶ ChangeWatcher.look()  ──▶ uris_for(change) ──▶ ResourceUpdated(uri)
            every AI_HOUKAI_NOTIFY_INTERVAL s,                  │
            only while somebody is subscribed       ┌───────────┴───────────┐
                                          subscriptions/listen     resources/subscribe
                                          (2026 clients; the       (2025 clients; kept
                                           SDK's bus)               per connection)
```

| A change to | Touches |
|---|---|
| any memory (stored, edited, forgotten, restored) | `houkai://memory/{id}`, `houkai://recent`, `houkai://stats`, `houkai://wakeup` |
| a pinned one, before or after | also `houkai://pinned` |
| a diary entry | also `houkai://diary/{agent}` |
| a fact | also `houkai://facts/{subject}` |
| a link | `houkai://memory/{id}` and `houkai://stats` |
| everything (`nuke`, an erasure, a restore, a journal that lost the reader's place) | the four fixed resources |

- **Fed from the journal, not from the tool calls**, so a change made by the
  CLI, the HTTP server or a hook draining its queue is told too.
- **It says that, not what.** A notification carries the address; the client
  reads the resource again. Nothing is replayed: the watcher starts from the
  present when the first client subscribes, and a client that was away reads
  again when it returns.
- **No cost when nobody listens.** The feed is not read, and the store is not
  opened, until there is a subscriber.
- **Scopes hold.** A server bound to a scope (§3) reads a journal that holds
  its own entries only, so it never mentions a memory outside it.
- `AI_HOUKAI_NOTIFY_INTERVAL` is the seconds between looks (default 1, least
  0.05); `0` switches notifications off.

**Left out:** after a reset only the four fixed resources are announced, not
each subscribed `memory`, `diary` or `facts` address (the SDK does not tell the
server which addresses its listeners asked for), so follow `houkai://stats`
beside them. The lists of tools, resources and prompts do not change while a
server runs, so no `list_changed` is ever sent. The HTTP server has `GET
/changes?wait=` (§20) for the same purpose and no push.

### The HTTP client

`ai_houkai/client.py` is `HoukaiClient`: one method per route of the HTTP
server (§20), named as the store method or MCP tool that does the same.

```python
from ai_houkai.client import HoukaiClient

houkai = HoukaiClient("http://127.0.0.1:8077", token="...", owner_id="alice")
houkai.remember("The staging cluster runs in Frankfurt", tags=["infra"])
for hit in houkai.recall("where is staging", k=3)["results"]:
    print(hit["score"], hit["text"])
```

- **Standard library only**, and it imports nothing of the store: a program
  that only talks to a server needs neither ChromaDB nor a model. A test runs
  it in a fresh interpreter and checks what got imported.
- **Held against the manifest.** `ROUTES` maps each method to its route, and
  `tests/test_client.py` compares it with `parity.json` and calls every route
  of a live server through it. A route added without a method fails the build.
- **Thin on purpose.** A method names what its route requires and passes any
  other keyword on, so an option the server gains is usable at once. Answers
  are the server's JSON as dicts, not model objects.
- **Errors:** `HoukaiError` carries the status, the server's message and its
  `code` (`read_only`, `quota`, …); `HoukaiConnectionError` (also a
  `ConnectionError`) when there is no answer. `get` returns `None` for a
  memory that is not there, and `ready` returns the report of a server that is
  not ready.
- It follows no redirect (the token would go along) and uses no proxy from the
  environment unless told to.

### Framework adapters

`ai_houkai/integrations/`, each behind an extra, each working over a
`MemoryStore` in the process or a `HoukaiClient`:

| Extra | Module | What it gives |
|---|---|---|
| `langchain` (`langchain-core`) | `integrations.langchain` | `HoukaiRetriever`: recall as documents. `HoukaiChatMessageHistory`: a conversation kept as diary entries, one per message, which can also be recalled by meaning |
| `llamaindex` (`llama-index-core`) | `integrations.llamaindex` | `HoukaiRetriever`: recall as scored nodes. `HoukaiMemoryBlock`: a long-term block for `Memory`, which stores what leaves the short-term window and puts a fenced, budgeted block about the latest user message into the prompt |

Nothing in the package imports them, so the core dependencies are what they
were; importing one without its framework says which extra to install. The
adapters keep text only: a tool call without words is not stored, and message
attachments are not.

---

## 40. Experimental: Known Gaps and Learning From Use

Two bets. Both are off by default, and both stay marked experimental until
they show a gain on a gold set made from a store's real use. Neither has: no
such set exists for this project yet. What is here is the feature and the way
to measure it.

### Known gaps

An agent that looked and found nothing usually says nothing, and the next
session looks again. `store.gap_open("Where does staging run?")` keeps the
question (`memory_system/gaps.py`).

- **A gap is a memory**, tagged `gap` with source `gap`. A later search for the
  same thing finds "this is not known" instead of nothing, `gap_list` shows
  what is open, and decay, scopes, the privacy tier, export and the journal
  treat it as they treat any row.
- **Asking again stores nothing.** An open gap with the same text is touched,
  so `asked` (its access count plus one) says how often it was wanted.
- **It is closed by being superseded by its answer**: `gap_resolve(gap, answer)`.
  The answer links back to the question, the closed gap leaves the working
  set, `restore` reopens it, and it reopens by itself when the answer is
  forgotten. Nothing new had to be built for any of that (§7).

```
gap_open ──▶ [gap, open] ──gap_resolve / the answer is stored──▶ [superseded by the answer]
                  ▲                                                        │
                  └──────────── restore · the answer is forgotten ─────────┘
```

**Closing by itself** is the experimental part: `MemoryStore(gap_threshold=0.65)`
(`gap_resolve = true` in the config file, or the similarity itself). Every row
written, by `remember`, `remember_many`, the diary, facts or ingestion, is
compared with the open gaps (at most 500, newest first), and a gap whose
question is that close to the new text is closed by it. The journal names
`gaps` as the actor, so such a closing can be told from one made by hand. A
gap never answers a gap, and three more things do not close one: a memory not
stored as `trusted` (a fetched page must not be able to settle a question), one
in another scope (the asker could not read its own answer), and one already
expired. The new rows' vectors are read back from the store, not computed
again, and a failure here is logged and never fails the write that caused it. `gap_matches(text)` shows what a text would close
without closing it.

The risk is a memory *about* the subject that is not the answer. On twelve
made-up questions, each with such a memory stored before the real answer
(all-MiniLM-L6-v2):

| Similarity | Right | Wrong | Missed |
|---|---|---|---|
| 0.50 | 4 | 7 | 1 |
| 0.60 | 8 | 2 | 2 |
| **0.65** | 9 | 0 | 3 |
| 0.70 | 7 | 0 | 5 |
| 0.80 | 3 | 0 | 9 |

That sample is where the default of 0.65 comes from, and it is not the gate:
it was written for the purpose. The gate is `gap_replay()` (`houkai eval
gaps`) on a store in use. It reads from the journal the gaps people closed by
hand and plays each through automatic closing, meeting the memories stored
between its opening and its closing in the order they came: right, wrong or
missed, at any threshold, with nothing changed and nothing embedded (it uses
the vectors the store holds).

### A gap opened by itself

`MemoryStore(gap_on_miss=0.3)` (`gap_on_miss = true` in the config file, or the
similarity itself) opens a gap when a recall an agent made showed nothing that
close to what was asked: none of the five best results, or no result at all.

- **The question is the query**, stored like any memory, so the privacy tier
  applies to it. The gap carries the tag `auto` and the journal names `gaps`
  as who opened it.
- **Not every recall is a question worth tracking.** A query of fewer than 3
  or more than 60 words opens nothing; nor does a search narrowed by a filter
  (type, tag, source, dates, entity, trust), a read with `touch=false`, or
  `auto_context`, whose task is not a question. At most 200 such gaps stay
  open; beyond that none is added until some are answered.
- **Asking again is the same gap**, asked once more.
- **It costs one read**: the query's vector is the one the recall just used,
  and the results' vectors are read from the store. A failure is logged and
  never reaches the recall.
- **With `gap_resolve` as well the loop closes without anyone**: a recall that
  finds nothing opens the gap, and storing the answer closes it.

The 0.3 is a guess for all-MiniLM-L6-v2, where a question and a text that
answers it usually sit above 0.4 and unrelated ones below 0.2; it is not
measured. The measure is in `gap_status()` (`houkai gap list`): of the gaps
the store opened, how many were ever answered. A store where almost none are
is collecting noise and should have this off.

### Learning from use

Feedback (§37) needs an agent to say something. `MemoryStore(implicit_feedback=True)`
(`memory_system/implicit.py`) draws weak feedback from what it does instead:

| After a recall, the agent | Counts as | Weight |
|---|---|---|
| opens one of the results by id (`get`) | `helpful` | 0.25 |
| links one of them to something | `helpful` | 0.5 |
| stores something that builds on one of them (an *echo*: the new text is within 0.6 of the result's) | `helpful` | 0.25 |
| supersedes or forgets one of them | `unhelpful` | 0.5 |
| asks again in other words within two minutes | `unhelpful`, for the results it had not used and did not get again | 0.1 |

- **Only the five best results of a recall** can be credited, once per recall,
  for ten minutes. Of a pack (`recall_pack`, `auto_context`) it is the first
  twenty: a pack is put before the agent whole.
- **An echo embeds nothing.** It compares the vectors the store holds for the
  new memory and for the results shown. The 0.6 is a guess, not a measurement.
- **Superseding and forgetting are said before the memory goes**, so the copy
  that `restore` or the trash can bring back carries it.
- **A read that leaves no trace is not counted**: a recall with `touch=false`
  (evaluation, monitoring) is no agent at work.
- **It is ordinary feedback.** Each signal is journaled as `feedback` by the
  actor `implicit`, with `via: implicit:opened` (or `linked`, `echoed`,
  `superseded`, `forgotten`, `reasked`), so it
  fades, is capped at the same 20 signals' worth, shows in `history`, and can
  be undone. The question is kept under the same rule: only with
  `feedback_log_queries`.
- **It changes ranking no more than feedback does**: not at all, unless a
  `utility_weight` is set.
- **The surfaces tell the store** (`note_recall`, `note_use`, `note_write`):
  the MCP tools, the HTTP routes and the CLI commands for recall, the two
  packs, get, link, remember, supersede and forget. The store's own methods
  are also called from inside, where a read is not something an agent chose to
  do. A program using the library calls the three itself.
- **What was shown is kept in memory** by a server: the last 64 recalls, by
  scope. The CLI is a new process for each command, so it keeps them in
  `recalls.<key>.json` beside the store (`keep_recalls_on_disk`): ids, times
  and hashes of the words asked and of the scope, never a question or a name,
  nothing older than ten minutes, and not part of a backup. A signal drawn
  across two commands therefore carries no question. Erasing a scope drops its
  memories from both.

The measure is `signal_agreement()` (`houkai eval signals`): for memories that
have both, how often a drawn signal says what was said outright. Until that is
high on a store, a `utility_weight` there is fed with noise.

### The gate

`houkai eval harvest` makes the gold set: from feedback said outright (feedback
drawn from use is left out unless `--implicit`, since a set made of it cannot
check it), and with `--gaps` from the gaps closed by hand, each a question and
the memory chosen as its answer.

**Left out:** automatic closing compares with the question as it was asked, so
a gap worded far from its answer is closed by hand. An echo is looked for only
where a surface stores one memory or a batch, not in ingest, facts or the
diary.

---

## 41. Memories Tied to Code

A memory about code is right until the code changes, and nothing in the text
shows that it has. An anchor records which code a memory is about, so that it can
be checked (`memory_system/anchors.py`).

| Written as | Means | Found again by |
|---|---|---|
| `pkg/a.py` | the whole file | its path, compared by hash |
| `pkg/a.py:10-20`, `pkg/a.py#L10-L20` | these lines | their hash, wherever in the file they now are |
| `pkg/a.py#def first()` | this text somewhere in the file | the text |

What is stored is the repository's name, the path inside it, a hash and the
commit; of the code itself, only a text you gave (at most 200 characters). Hashes
ignore line endings and trailing spaces. The repository is named by its remote
without credentials (`github.com/org/app`), so every clone has the same name;
without a remote, by its directory.

| Status | |
|---|---|
| `ok` | the code is as it was |
| `moved` | the same lines, elsewhere in the file |
| `changed` | the lines, the text or the file are no longer that |
| `missing` | no such file |
| `unchecked` | an anchor into another repository than the one at hand |

- **Checking changes nothing.** `verify_code()` reports; a memory with several
  anchors counts as its worst one. Nothing is hidden, demoted or deleted for it:
  changed code does not make a memory wrong, only worth reading again.
- **Packs say so.** A line of `recall_pack` begins with `[code changed]` or
  `[code gone]`, inside the token budget. `recall` and `get` over MCP and HTTP
  carry `code` and `anchors`. Without a code root none of this is looked at.
- **Two ways to settle it.** `reanchor()` follows lines that only moved.
  `reanchor([id])` means "I read it, it still holds" and takes the code as it is
  now. Both are journaled and can be undone.
- **Where the code is.** `code_root` on the store. The CLI takes the working
  directory; the MCP server the repository it was started in; the HTTP server
  only what is configured. Paths cannot leave the repository, symlinks included.

**Left out:** a renamed file shows as `missing`. Code elsewhere that the anchored
lines depend on is not followed. The wake-up block is made ahead of time and is
not marked. The `core` MCP profile has the marks but not `verify_code`.

---

## 42. Sync Between Machines

`houkai sync <folder>` keeps a collection the same on several machines through a
folder they already share: a network drive, Syncthing, a USB stick. There is no
server and nobody is in charge.

```
machine a ── writes ──► <folder>/<collection>/<a>.ahksync ──► reads ── machine b
machine b ── writes ──► <folder>/<collection>/<b>.ahksync ──► reads ── machine a
```

Each store writes only its own file, whole and atomically, so a file-sync program
never has two versions of one to choose from. It holds the store's rows as they
are, what version each part of them is, and which rows are gone. The merge rules
are a model of their own without I/O (`memory_system/replica.py`), which the
tests run through random histories; `sync.py` applies them to a store.

**What wins.** A row is merged in parts (text, tags, links, standing, validity,
supersession, feedback), so a tag added on one machine and a text corrected on
another both hold. A version says which changes it has seen. One that has seen
the other replaces it, whatever the clocks say. Only for changes made without
knowing of each other does time decide:

| Changed on both | Result |
|---|---|
| the text | the later one. The other is kept as a memory of its own, superseded by the winner and tagged `sync-conflict` |
| tags, links | both sets |
| another part | the later one |
| text here, deleted there | the text stays |
| anything else here, deleted there | deleted |
| use counts, last use | the higher |

- **Deletions go to the trash** of each store they reach. When more than 20
  rows, and more than half of the store, were deleted since its last sync, it does not
  hand that on until `--allow-deletes`. `--rejoin` is for a store that lost its rows by accident: it takes them
  from the others instead of telling them to delete.
- **A restored or copied store is a new participant.** It notices that its rows or
  its own file are not what it recorded and takes another name, so that no two
  stores ever write as one. Old rows do not bring back what was deleted since.
- **A damaged, partial or newer file is skipped** with a warning, and the store
  keeps what it knew. A folder that does not exist is an error, not an empty one: a
  drive that is not mounted must not look like a fresh start.
- **Key, privacy and quota hold.** With an encryption key the files are sealed
  with it. Rows that arrive pass through the privacy tier. A sync that would
  exceed the cap is refused whole.
- **Incoming changes are journaled** with the actor `sync`. Use counts are not.

**Left out, and what to know:**

- It runs when asked: the command, the tool, or each maintenance tick with
  `[sync] dir` set. It is not live.
- Whole collections only, not one scope. Ingest records, the entity registry and
  the journal stay with each store.
- The folder holds your memories, in the clear unless a key is set.
- Erasing a scope (§38) reaches the others as deletions: run `sync` afterwards, and
  erase on each machine too, since their trash, journal and backups keep the text.
- Restoring a backup does not roll the others back; they bring the restored store
  up to date.
- The same fact asserted on two machines gives two rows.
- A tag removed on one machine while tags were changed on another comes back.
- Ids of deleted rows are kept for good. The file of a machine you no longer have
  can be deleted by hand once the others have synced.

Cost with 5,000 memories and a fake embedder: 1.7 s for the first sync, 1.3 s when
nothing changed, 7.6 s for an empty store that takes all of them in.

---

## 43. Feature Matrix

One line per shipped capability; the numbered sections above explain the internals.

| Feature | Description |
|---|---|
| **Vector search** | Cosine-space HNSW via ChromaDB + sentence-transformers |
| **Memory types** | `episodic` · `semantic` · `procedural` · `feedback` |
| **Rich metadata** | `importance`, `tags`, `source`, access tracking |
| **In-place edit** | `edit()` — update text/metadata keeping id, links, history; journaled + undoable |
| **Validated vocabularies** | Enum params (`type`, `rel`, `mode`, `fusion`, policies, `direction`) checked once in the store — typos raise, never silently degrade |
| **Decay** | Exponential forgetting — prune old, unimportant memories |
| **Reflection** | Cluster episodic memories → condense into semantic summaries |
| **Memory linking** | Typed directed edges — `refines`, `supersedes`, `derived_from`, … |
| **Conflict detection** | Duplicate / contradiction scan with configurable policies |
| **Hybrid retrieval** | Cosine + BM25 + recency (creation-time by default) + importance + polarity blended scoring; CJK/Korean lexical tokenization |
| **Retrieval controls** | RRF fusion · MMR diversity · near-duplicate dedup · `min_cosine` relevance gate · read-only/`explain` recall |
| **Graph-proximity fusion** | Opt-in `HybridWeights.graph` — PPR-lite spread over the link graph lifts candidates connected to strong hits; gated expansion (`ExpandSpec.rerank`) routes expanded nodes through the same dedup/MMR/top-k as primary hits |
| **Reranking** | Pluggable second-stage `reranker` (e.g. a cross-encoder) rescores the candidate pool before the top-k cut |
| **Answer confidence** | `answer_confidence` says whether the results answer the question at all; `min_confidence` returns nothing when they do not; threshold per embedder, found by `houkai eval confidence` (§14) |
| **Recall presets** | `preset="linked"` also finds answers one link away, `preset="confident"` returns nothing rather than a guess; options passed beside one win (§14) |
| **Projects** | `recall(project=…)` and packs leave out what is tagged for other projects; each session starts with its own project's wake-up block (§14, §30) |
| **Memories tied to code** | `anchors` name a file, lines or a text; `houkai verify` and packs say when that code has changed (§41) |
| **Sync between machines** | `houkai sync` merges stores through a folder you already share; no server, no lost edits (§42) |
| **TTL / expiry** | Per-memory `ttl_seconds`/`expires_at` — expired memories hidden from recall, reclaimed by `purge_expired` |
| **Validity window** | `valid_from`/`valid_until` on a memory + `recall(as_of=T)` — "what was true at T", separate from the journal's "what did we know at T" |
| **History / point-in-time** | `history()` timeline per memory + `state_at()`/`get_at()` journal replay ("what did I know as of T?") |
| **Runtime metrics** | `metrics()` — op counters (the core ops) + recall latency (avg/max + p50/p95/p99), via `GET /metrics` and the `metrics` MCP tool |
| **Retrieval eval** | `houkai eval <goldset.jsonl>` + the `eval_recall` MCP tool — stdlib-only harness scoring recall/precision/MRR/MAP/nDCG against a gold set |
| **Pluggable embedder** | `MemoryStore(embedding_function=…)` or `AI_HOUKAI_EMBEDDER=provider:model` — stdlib OpenAI-compatible / Ollama backends in `ai_houkai.embed`; the local sentence-transformers model is now the `[local]` extra, so the core install needs no torch |
| **Full-corpus lexical recall** | Opt-in `lexical_index="corpus"` — pulls candidates whose text contains the query's tokens into the pool via Chroma's own `where_document`, so an exact-token match with a weak embedding is reachable at all. No second database |
| **Curation** | `merge` (re-points incoming links) · `versions` · tag rename/merge/delete · `find_path` — graduated out of ai-houkai-service, which had been reaching through the library's private API |
| **Trash** | Recoverable delete between `supersede` and `forget` — `trash` / `trash_list` / `trash_restore` / `trash_purge`; decay pruning routes here instead of hard-deleting |
| **Pinned working set** | `pinned` memories lead `recall_pack`/`auto_context` inside the budget and are exempt from decay — a standing-instruction slot, so `importance` stops doing three jobs |
| **Idempotent writes** | `remember(idempotent=True)` dedupes by normalised-text content hash instead of writing a near-duplicate every session |
| **Provenance trust** | `trust` = `trusted` / `reported` / `untrusted`, set at ingest boundaries; `recall(min_trust=…)` filters and the packer annotates untrusted lines |
| **Tiered reflection** | `ReflectionEngine(types=…)` instead of episodic-only, with a `level` tag so reflections-of-reflections form a hierarchy under a `max_level` guard |
| **Test helpers** | `ai_houkai.testing` — hash-based `FakeEmbedder` + `fake_store` fixtures, so a suite runs with no torch and no model download |
| **Context packing** | `recall_pack` — assemble top-ranked memories into a token-budgeted, ready-to-inject block |
| **Importance auto-assignment** | Heuristic 0–1 scoring from text (instructions > decisions > completions > observations) |
| **Tracked ingest** | `houkai ingest` — documents and agent transcripts; filing a source again writes only what changed (§29) |
| **Session hooks** | `ai-houkai-hook` for Claude Code, Cursor and OpenCode — checkpoints, wake-up context, optional transcripts, through a queue that never opens the store (§30) |
| **Diary & checkpoint** | Per-agent diary and one call that files a session's worth of memories (§30) |
| **Entities** | Names recorded per memory — filter, optional ranking channel, user registry (§31) |
| **Automatic links & topics** | Proposed as a plan, applied on request (§31) |
| **Neighbour context & cards** | `context=N` around a hit; optional index memory per source (§32) |
| **Facts** | Subject–predicate–object with history: the new value ends the old, `as_of` answers for the past (§33) |
| **Read-only & profiles** | One capability table drives read-only mode, slimmer MCP profiles and tool annotations (§34) |
| **Safety rails** | Query sanitiser, content-hash fence, embedder identity guard, unclean-exit detection, organisation audit (§35) |
| **Batch write** | `remember_many` / `POST /memories/batch` / MCP `remember_many` — bulk store with batched embedding (`ceil(N/batch)` encode passes instead of N) |
| **Collections** | `houkai collections` — list/create/delete/copy namespaces in one store |
| **TUI browser** | `houkai tui` — Textual UI: search, detail pane, link-graph walking |
| **Scheduled maintenance** | Automatic decay + reflection daemon — cron, foreground loop, or background daemon |
| **Audit journal** | Append-only JSONL log of every mutation — `journal tail` / `journal show` / `journal undo` |
| **Change feed** | `changes(since)` over numbered, checksummed journal entries — CLI `--follow`, HTTP long-poll, MCP (§18) |
| **Backup & restore** | The whole store at one moment, checksummed; restore builds beside and swaps (§19) |
| **Conversation distillation** | `distill_turns`: a model extracts facts, the store routes each as add / update / merge / noop; plan, then apply (§29) |
| **Conflict notes in packs** | `recall_pack(surface_conflicts=True)` says when two packed memories contradict; same items, inside the budget (§13) |
| **Links from co-recall** | Opt-in counts of what is recalled together, proposed as `related` links in their own namespace; experimental (§31) |
| **MCP 2.x** | The server runs on the 2.x SDK and serves both protocol revisions (§39) |
| **Change notifications** | A subscribed MCP client is told when a resource changed, from the change feed (§39) |
| **HTTP client** | `HoukaiClient`: every route, standard library only (§39) |
| **Framework adapters** | LangChain retriever and chat history, LlamaIndex retriever and memory block, behind extras (§39) |
| **Known gaps** | Questions the store has no answer to, kept and listed; closed by the answer, by hand or (experimental, off by default) by itself (§40) |
| **Learning from use** | Experimental, off by default: weak feedback from what an agent opens, links or asks again (§40) |
| **Privacy tier** | `privacy = off / tag / redact`: personal data found by pattern and check digit, tagged or replaced before it reaches the disk (§38) |
| **Scope erasure** | `erase_scope`: rows, trash, journal history and the vector store's leftovers, with a receipt and a search for what remains (§38) |
| **Journal compaction** | Older history folded into one snapshot per memory; numbering and `state_at` keep working (§38) |
| **Encryption at rest** | Optional AES-256-GCM for the journal and exported archives (§38) |
| **Scopes** | `owner_id` / `agent_id` / `session_id` partition one collection; enforced where rows are read, journal and trash included (§15) |
| **Prometheus metrics** | `GET /metrics?format=prometheus`, `houkai metrics --prometheus`; per-stage recall latency; no client library (§22) |
| **Quota** | A cap per collection: refuse, or evict to the trash by decay or last use (§36) |
| **Feedback** | Helpful / unhelpful / wrong per memory; optional ranking and decay weight, experimental (§37) |
| **Portable import/export** | Gzipped `.ahkai` archives with embedded vectors, conflict policies, dry-run |
| **Recall filters** | Narrow search by `source` provenance and a `since`/`until` creation-time window |
| **MCP server** | 67 tools, 4 resources, 3 resource templates and 6 prompts for any MCP client |
| **HTTP/REST API** | `houkai serve` — stdlib JSON server (remember/recall/pack/links/history/metrics), `/health` + `/ready` probes, optional bearer-token auth |
| **Diagnostics** | `houkai doctor` — active embedder probe (latency + dim), embedder identity, store/journal checks, `--audit`; `GET /ready` readiness endpoint (200/503, auth-exempt, minimal body, ~5 s cached, 5 s probe deadline) |
| **CLI (`houkai`)** | 42 commands + 18 sub-groups — CRUD, graph, curation, trash, tags, sources, sessions, entities, facts, maintenance, diagnostics, eval, I/O |
| **Surface manifest, enforced** | `parity.json` is the single source of truth for the MCP tool list, HTTP routes and recall knobs; the suite asserts the servers against it, so drift fails a build instead of going unnoticed |
| **Multi-provider** | Claude · OpenAI · Ollama (local) agent examples |

Related documents: the original proposals for hybrid retrieval, conflict
detection and memory linking (all shipped) are archived in
[PROPOSALS.md](PROPOSALS.md); forward-looking recommendations live in
[ROADMAP.md](ROADMAP.md).
