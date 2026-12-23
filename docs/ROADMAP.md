# AI-Houkai — Roadmap & Recommendations

Forward-looking feature recommendations for AI-Houkai, grounded in a deep read
of the current codebase and a competitive scan of
comparable agent-memory systems (Mem0, Zep/Graphiti, Letta/MemGPT, LangMem,
cognee).

This is a **living backlog**, not a commitment. Every item was checked against
the shipped code to avoid re-proposing existing behaviour; see
[DESIGN.md](DESIGN.md) for what already exists.

## Guiding constraints

Any item below is expected to honour the same three constraints that shaped the
original [PROPOSALS.md](PROPOSALS.md):

- **No new infra by default** — stay on ChromaDB + sentence-transformers +
  stdlib. New dependencies must be optional and justified.
- **Backwards compatible** — old stores load unchanged; new metadata fields
  default to neutral values.
- **Off by default** — anything that changes ranking or write behaviour is
  opt-in.

Effort key: **S** ≈ ½–1 day · **M** ≈ 2–4 days · **L** ≈ ≥1 week.

---

## ✅ Shipped

### Operations and other clients (0.45)

MCP 55→58 tools plus 4 resources, 3 resource templates and 6 prompts; HTTP 55→58
routes.

| Feature | Notes |
|---|---|
| **Store split** (§2) | `store.py` became one module per concern, with one gateway for all writes (§4). Imports are unchanged. |
| **Numbered journal and change feed** (§18) | Sequence numbers, checksums, `changes(since)`, `houkai journal verify`. |
| **Incoming links indexed** (§12) | `neighbors(direction="in")`, `merge` and `find_path` no longer scan. |
| **Backup and restore** (§19) | The whole store at one moment; restore builds beside the old store and swaps. |
| **Quota** (§36) | A cap with `reject`, `decay` or `lru`. |
| **Feedback** (§37) | Shipped as experimental: the measured gain is too small to recommend a weight. |
| **MCP resources and prompts** (§8) | Offered by profile, read-only safe. Change notifications to clients were left out. |
| **Hooks for Cursor and OpenCode** (§30) | The same checkpoints and wake-up block as Claude Code. |

Checks that need a person, an account or another platform, still to do before
relying on the release (which client facts were confirmed, and how, is in
`tests/fixtures/hooks/README.md`):

- **Cursor, signed in**: a session with `--hooks` gives a checkpoint after 15
  messages, and a new one starts with the wake-up block. The hook was written
  from Cursor's shipped code, not from live events.
- **OpenCode 1**: the plugin's version-1 half has only been run against a
  stand-in. Version 2 was checked live.
- **macOS and Windows**: backup, quota and the journal lock. Windows has no
  `flock` and is documented as one writer per store.

### Sources, hooks, facts and entities (0.32)

MCP 41→55 tools, HTTP 41→55 routes.

| Feature | Notes |
|---|---|
| **Committed gold set and gate** (§28) | A ranking regression fails the test run. Vectors from the default model are committed, so the gate needs no model. |
| **Tracked ingest and transcripts** (§29) | Filing a source again writes only what changed. |
| **Session hooks, diary, wake-up** (§30) | A queue between client hooks and the store. |
| **Entities, automatic links, topics** (§31) | Plan first, apply on request. The entity ranking weight showed no gain and stays off. |
| **Neighbour context and source cards** (§32) | Cards showed no gain and stay off. |
| **Facts** (§33) | Subject–predicate–object with history. |
| **Read-only mode, profiles, safety rails** (§34, §35) | One capability table; query sanitiser, fence, embedder identity, unclean-exit check, audit. |

Checks that need a person or a second platform, still to do before relying on
the release:

- A real Claude Code session with `--hooks`, on Linux and macOS: 15 prompts give
  a diary checkpoint, a short session leaves one when it closes, and the next
  session starts with the wake-up block.
- A real Claude Code session with `--profile core` (the shorter tool list) and
  one read-only (`remember` refused with a clear message).
- `houkai links suggest` on a store of 500 or more memories: label 50 proposals
  by hand; at least 40 should be right.

Considered and left out: a separate SQLite fact database and pluggable storage
backends (§25), a daemon that routes every write (the hook queue covers the one
case here), a lossy text dialect (likely to lower recall), link strength that
decays (links carry no weight), a regex fact checker, and an agent-to-agent event log (a separate product).

### Previous cycle (rationale for each lives in the matching [DESIGN.md](DESIGN.md) section)

| Feature | Notes |
|---|---|
| **Full MCP ranking surface** | `recall`/`recall_pack`/`auto_context` now expose `fusion`, `diversity`, `dedup_threshold`, `min_cosine`, `graph`, `lexical_index`, `min_trust`, `touch`, `header` and flat `expand_*` knobs. Three cycles of retrieval work had been invisible to MCP clients. |
| **Public `get()`** | `_get_by_id` promoted (alias kept), plus `AsyncMemoryStore.get` and an MCP `get` tool. |
| **Surface coverage** | MCP 23→41 tools, HTTP 24→41 routes, CLI 30→39 commands. `undo` was the sharpest gap: the append-only journal is the project's differentiator and undo was reachable only from a local shell. |
| **Pluggable embedder** (§24) | `embedding_function=` seam + `AI_HOUKAI_EMBEDDER`, stdlib OpenAI-compatible/Ollama backends, `sentence-transformers` moved to a `[local]` extra, `ai_houkai.testing.FakeEmbedder`. |
| **CI + enforced surface manifest** (§23) | `.github/workflows/{ci,release}.yml`; `parity.json` asserted by the suite; a fast suite that needs no torch. |
| **Eval harness wired** (§28) | `houkai eval` and the `eval_recall` MCP tool. Ranking constants are now measurable. |
| **Full-corpus lexical recall** (§25) | `lexical_index="corpus"` via Chroma's `where_document`, plus a Chroma-native range query for `purge_expired`. A SQLite FTS index was measured against it and rejected — see §25 for the numbers and the trade. |
| **Curation + trash** (§26) | `merge`/`versions`/tag ops/`find_path` graduated out of ai-houkai-service; recoverable delete between `supersede` and `forget`, with decay pruning routed through it. |
| **Tiered reflection** | `ReflectionEngine(types=…)` instead of episodic-only, with a `level` tag and `max_level` guard so reflections-of-reflections form a hierarchy. |
| **Pinned / trust / idempotent** (§27) | A standing-instruction slot, a provenance tier, and content-hash dedupe on write. |

### Earlier cycles

| Feature | Notes |
|---|---|
| **Graph-proximity fusion** (`HybridWeights.graph`) | PPR-lite spread over intra-pool links, fused into both weighted and RRF scoring; `graph=0.0` default is a byte-for-byte no-op. |
| **Gated graph expansion** (`ExpandSpec.rerank`) | Expanded neighbours can be merged into the pool *before* `min_cosine`/dedup/MMR/top-k. |
| **`houkai doctor` + `GET /ready`** | Active embedder probe (latency + dim), embed-dim guardrail, store/journal checks. |
| **Batch write & embed** (`remember_many`) | `ceil(N/batch_size)` encode passes instead of N. |
| **Metrics** | Real p50/p95/p99 percentiles over a bounded sample ring, plus counters on the core ops. Only the Prometheus exposition format and per-stage latency remain (below). |

---

## Tier 1 — highest leverage

### 1. Multi-tenant scope metadata (`owner_id` / `agent_id` / `session_id`) · value 5 · fit 5 · M
Today isolation exists only by using N separate collections. Add three optional
string metadata fields (default `""` = global), thread them through
`remember`/`edit`/`ingest` and the `recall*` filters, and push them into the
`_build_where` machinery exactly as `type`/`source` already are. One shared HNSW
index then serves many users/agents (Mem0-style scoping) — and it unlocks
per-scope quotas, stats, GDPR erasure, and agent hand-off.
- **Watch-out:** Chroma equality won't match legacy rows lacking the key —
  backfill once or filter client-side, keeping "missing key = unscoped"
  semantics.

---

## Tier 2 — retrieval quality (Mem0 / Zep / HippoRAG-inspired)

| Feature | V/Fit/Eff | Sketch |
|---|---|---|
| **Conversation fact-distillation ingest** | 4/4/M | `distill_turns()` extracts atomic facts from raw dialogue, then routes each via ADD/UPDATE/MERGE/NOOP with a dry-run plan. ~70% new extraction; MERGE reuses `remember(on_conflict="supersede")`. |
| **CLI flags for the validity window** | 2/5/S | `valid_from`/`valid_until` and `recall(as_of=T)` shipped in the library, MCP and HTTP (DESIGN §27); `houkai remember`/`edit`/`recall` have no `--valid-from`/`--valid-until`/`--as-of` yet. |
| **Full graph-proximity tuning** (follow-up to the shipped fusion) | 3/4/M | Empirically tune damping / iteration count / default `graph` weight — the gold set for it is committed (§28). On it, a graph weight has not helped so far; a larger set with more links is needed. Document a recommended profile. |

---

## Tier 3 — observability & ops

| Feature | V/Fit/Eff | Sketch |
|---|---|---|
| **Prometheus metrics** | 3/5/S | p50/p95/p99 and the full mutator counters already ship; what remains is per-*stage* latency and a dependency-free `GET /metrics?format=prometheus`. |

---

## Tier 4 — safety & privacy

| Feature | V/Fit/Eff | Sketch |
|---|---|---|
| **PII scanner + privacy tier** | 4/4/M | Stdlib regex + Luhn; `off`/`tag`/`redact`. In redact mode, scrub *before* `collection.add` so vectors/journal/exports carry only placeholders. Best-effort, not a compliance guarantee. |
| **At-rest encryption** | 3/4/M | Optional encryption for the plaintext journal and `.ahkai` export archives. |
| **GDPR cascade forget-me** | 4/3/L | Per-scope right-to-erasure with journal redaction + an erasure receipt (depends on Tier 1 scoping). |
| **Journal compaction** | 2/4/S | A `journal compact` command. Numbering and checksums shipped (§18). |

---

## Tier 5 — developer experience & ecosystem

| Feature | V/Fit/Eff | Sketch |
|---|---|---|
| **Typed remote SDK client** | 3/5/L | A thin stdlib `HoukaiClient` mirroring the REST surface. |
| **LangChain / LlamaIndex adapters** | 4/4/M | Memory/retriever adapters — the primitives already match. |
| **Contradiction-surfacing context packing** | 4/5/M | Opt-in `surface_conflicts` on `recall_pack` that *annotates* (does not resolve) conflicts among packed items — reuses two shipped-but-disconnected features. |

---

## Novel / higher-risk bets

- **Memory-utility learning** — explicit feedback shipped (§37), but its ranking
  weight is not recommended yet: it needs a gold set made from real feedback
  (`houkai eval harvest`). Learning from what an agent does with a result, without
  being told, remains open.
- **Known-gap memories** — first-class tracked unknowns with auto-resolution.
- **Hebbian co-recall links** — build an associative `related` graph from actual
  retrieval co-occurrence (a natural feeder for the shipped graph-proximity
  signal). Namespace derived keywords so they don't pollute curated `tags`.

---

## Latent issues worth a quick correctness pass

Both previously listed here (the `metrics()` doc/impl mismatch and the
incomplete op counters) were already fixed in the shipped code — percentiles
and every mutator counter are live, so only the Prometheus exposition format
and per-*stage* latency remain open (see [DESIGN.md](DESIGN.md) §22).

- **`/ready` has no probe deadline** — the 5 s is a cache TTL, not a timeout,
  and the route is auth-exempt and never caches a failure.
- **`mcp` is capped at `<2`** — mcp 2.0.0 removed `mcp.server.fastmcp` (the
  FastMCP server was renamed to `mcp.server.mcpserver`), so an unbounded
  requirement made every fresh install resolve to a version the code cannot
  import. The cap restores reproducible installs; porting
  `mcp_server` to the 2.x API is real work across 58 tools, the resources and the
  prompts, and should lift the cap in the same change.
- **`houkai list --format json` on an empty store** prints a human message to
  stderr and nothing to stdout, so the output is not parseable JSON. Any script
  piping it has to tolerate the empty case (see `list_ids` in
  `functional_tests/test_e2e.py`).
- **Corpus-lexical recall is a linear scan** — ~4.5 ms at 25k rows, growing with
  the collection. Fine at agent scale, and off by default; if a deployment needs
  a flat lookup curve, the index belongs in the consuming service's database
  rather than back in the library (§25).
