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

## Where the backlog stands

Three observations from the 0.45 code decide the order of the tiers below.

- **The gold set could not justify ranking work.** It had 86 queries, and plain
  semantic search reached a 0.98 hit rate on it; the entity, cards, graph and
  feedback weights all showed no gain. Tier 1 replaced it with a harder one, so
  Tier 2 has something to be measured on.
- **Isolation existed only per collection.** Nothing scoped a memory to an
  owner, an agent or a session. Tier 1 added that; per-scope erasure and
  hand-off build on it.
- **`mcp` was capped at `<2`.** mcp 2.0.0 removed `mcp.server.fastmcp`, so an
  unbounded requirement made every fresh install resolve to a version the code
  could not import. Tier 4 ported the server; the requirement is now
  `mcp>=2.4,<3`.

## Gates for every tier

A tier is done when its own gate passes and all of these still hold:

1. The fast suite (`pytest -q -m "not needs_model"`) is green on Python 3.11
   and 3.12, and the real-embedder job is green.
2. `tests/test_eval_gate.py` shows no metric below `baseline.json` with the new
   feature switched off.
3. The parity, API-surface and docs tests pass. A new capability is offered on
   MCP, HTTP and the CLI, or the manifest names it as left out.
4. The `store_0_25_0` and `journal_0_40_1` fixtures load unchanged.
5. Anything that changes ranking or writes is off by default.
6. `python scripts/bench.py --compare docs/resources/bench_baseline.json` shows
   no slowdown beyond noise on the same machine.

---

## Tier 0 — land and stabilise · S

| Feature | Acceptance | State |
|---|---|---|
| **Input hardening** | `tests/test_rough_input.py` passes: broken text, non-finite numbers, unusable paths, mistyped settings and absent services each give a clear error and never a traceback or a corrupt row. | In the working tree |
| **`/ready` probe deadline** | With an embedder that hangs, `/ready` answers 503 within `AI_HOUKAI_READY_TIMEOUT` seconds (default 5). Only one probe is in flight at a time, and a failure is cached for about a second. | In the working tree |
| **`houkai list --format json` on an empty store** | Prints `[]` to stdout, so the output always parses. | Already shipped; `tests/test_cli.py` holds it |
| **Reproducible dev environment** | One documented command gives an environment in which the fast suite runs ([DESIGN.md](DESIGN.md) §11, *Running the suites*). | In the working tree |

**Gate:** CI is green on `main` with a clean working tree. The checks that need
a person or another platform (see *Shipped* above: Cursor signed in, OpenCode 1,
macOS and Windows) are either done or written down as unsupported.

---

## Tier 1 — scoping and a trustworthy yardstick · M

In the working tree, not yet committed.

| Feature | Acceptance | State |
|---|---|---|
| **Scope metadata** (`owner_id` / `agent_id` / `session_id`) | With no scope given, results are what they were: the same ids and scores. A scoped read never returns another scope's rows through any read path. A legacy row without the keys is unscoped. Quota and stats can be asked per scope. | Done as an ambient scope enforced where rows are read ([DESIGN.md](DESIGN.md) §15), on the library, CLI, HTTP (headers) and MCP (process environment). `tests/test_scope.py` |
| **A harder gold set** | At least 300 queries, each tagged with a category: lexical identifiers, multi-hop through links, temporal, no-answer. Semantic hit rate at or below about 0.85. `houkai eval` reports the metrics per category. | 317 queries, 7 categories, semantic hit rate 0.76 with `all-MiniLM-L6-v2`; `houkai eval --by-tag`; the gate checks each category (§28) |
| **CLI flags for the validity window** | `houkai remember`/`edit` take `--valid-from`/`--valid-until` and `houkai recall` takes `--as-of`, with the same results as the library, MCP and HTTP (§27). | Done, and `houkai pack --as-of` |
| **Prometheus metrics** | `GET /metrics?format=prometheus` passes a format check with no new dependency, and latency is reported per recall stage (§22). | Done, and `houkai metrics --prometheus` |

**Gate:** one test walks every read path looking for a cross-scope leak. The new
baseline is committed with per-category metrics.

Left for later tiers, and named so they are not mistaken for done:

- MCP tools take no per-call scope, and `AsyncMemoryStore` has no `scoped()`.
- The entity registry, automatic-link and topic plans and the feedback tallies
  are per collection, not per scope. Per-scope erasure is Tier 3.
- What the new gold set shows to be weak is Tier 2's work: multi-hop answers
  (29% found by default, 84% with link expansion) and declining near-domain
  questions that have no answer (36% correct).

---

## Tier 2 — retrieval and write quality · M–L

In the working tree, not yet committed.

| Feature | Acceptance | State |
|---|---|---|
| **Conversation fact-distillation ingest** | `distill_turns()` extracts atomic facts from dialogue and routes each as ADD, UPDATE, MERGE or NOOP. It plans first and applies on request. With a fake LLM the plan is deterministic, a second run writes nothing, and UPDATE goes through `supersede`. | Done ([DESIGN.md](DESIGN.md) §29): library and `houkai distill propose/apply`; after each session with `[hooks] distill` (§30). `tests/test_distill.py`, `tests/test_session_distill.py` |
| **Contradiction-surfacing context packing** | Opt-in `surface_conflicts` on `recall_pack` annotates conflicts among packed items. It never drops or reorders one, and the annotation is counted in the token budget. | Done (§13), on the library, MCP, HTTP and `houkai pack` |
| **Graph-proximity tuning** | Damping, iteration count and the default `graph` weight are tuned on the Tier 1 multi-hop category, and a recommended profile is documented. | Done (§14): the spread is now one step at damping 0.85; `GRAPH_WEIGHTS` (`graph=0.15`) is the recommended profile and a gated configuration. The default weight stays 0 |
| **Hebbian co-recall links** | A `related` graph built from which memories are recalled together. Derived links and keywords live in their own namespace and never touch curated `tags`; `links prune-auto` removes them. | Done as experimental (§31): opt-in counting, `links suggest --corecall`, `links prune-auto --corecall`. No keywords are derived |

**Gate:** a ranking default changes only with at least +2 points nDCG on the
category it targets and no category down by more than 1 point. Anything short of
that ships as experimental with no recommended weight, as feedback did (§37).

How each item stands against that gate, on the test split:

- **Graph profile**: multi-hop nDCG 0.166 → 0.271, no category down. It passes,
  and is recommended. The default `graph` weight is still 0: gate 5 above keeps
  ranking changes opt-in, and the term is only as good as a store's links.
- **Co-recall links**: no gain alone, and 0.758 → 0.749 under the graph
  profile. Experimental, no recommendation.
- **Distillation and conflict notes** change no ranking.

Left out, and named so:

- Distillation is on the library and the CLI only. The MCP and HTTP servers
  hold no model, as with topics and fact normalisation.
- `auto_context` does not offer `surface_conflicts`.
- The rule-based router sees a contradiction only through negation or
  polarity; anything subtler needs `judge`.
- Multi-hop is still mostly unsolved by default (hit rate 0.29, 0.44 with the
  graph profile, 0.84 with link expansion): expansion defaults are the open
  question for a later tier. Declining near-domain questions was the other one:
  see *declining to answer* below.

---

## Tier 3 — privacy and compliance · M–L

Depends on Tier 1 scoping. In the working tree, not yet committed.

| Feature | Acceptance | State |
|---|---|---|
| **PII scanner + privacy tier** | Stdlib regex + Luhn; `off`/`tag`/`redact`. In redact mode the raw value appears nowhere on disk: vectors, journal, exports, backups and the spool carry only placeholders. | Done ([DESIGN.md](DESIGN.md) §38): `privacy` setting, `pii_scan`, `houkai privacy check/scan`. `tests/test_privacy.py` |
| **Per-scope erasure** | After a forget-me for one scope, a byte search of the store directory finds none of its content, and an erasure receipt is written. | Done (§38): `erase_scope` on the library, CLI, MCP and HTTP. `tests/test_erasure.py` |
| **Journal compaction** | After `houkai journal compact`, `journal verify` passes and `state_at` still answers for the history that was kept. | Done (§38), on all four surfaces. `tests/test_journal_compact.py` |
| **At-rest encryption** | Optional, for the journal and `.ahkai` archives. A wrong key fails with a clear error and writes nothing. | Done (§38): `crypto` extra, AES-256-GCM. `tests/test_encryption.py` |

**Gate:** a test plants a canary value and searches the whole store directory
for it. The documentation calls all of this best-effort, not a compliance
guarantee.

The gate is two tests, each with a control that shows the search does find the
value when the feature is off:

- `TestCanary` in `tests/test_privacy.py` writes six kinds of value through
  every way in, then exports, backs up, rotates and compacts, and searches the
  directory, packed files included.
- `TestGate` in `tests/test_erasure.py` fills one scope, erases it and searches
  again, with a plain and with an encrypted journal.

Left out, and named so:

- **Redaction is not retroactive.** Memories stored before the tier was on are
  found by `privacy scan` and are not rewritten.
- **Only text is scanned**: not tags, sources, entity names or scope values.
  Names and postal addresses match no pattern.
- **Erasure does not reach** earlier backups and archives, the spool, or the
  vectors of erased rows in the index file (until `rebuild_vectors`). It is an
  operator's command: a store bound to a scope cannot erase, not even itself.
- **Encryption covers the journal and exports only.** The vector store, the
  trash, the records beside the store and the archives inside a backup are
  plain. There is no key rotation other than decrypt and encrypt again, and
  `encrypt_journal` is on the library and the CLI only.
- **Erasure reaches into Chroma's database** by table name, since Chroma has no
  call for it. An unexpected layout is reported in the receipt, not guessed at.

---

## Tier 4 — ecosystem · L

In the working tree, not yet committed.

| Feature | Acceptance | State |
|---|---|---|
| **Port to `mcp` 2.x** | Every tool, resource and prompt passes `tests/test_mcp_wire.py` on 2.x, and the `<2` cap is lifted in the same change. | Done ([DESIGN.md](DESIGN.md) §39): `mcp>=2.4,<3`. The wire test now goes through an SDK client, in both protocol revisions |
| **Typed remote client** | A thin stdlib `HoukaiClient` that covers every route in the parity manifest. | Done (§39): `ai_houkai/client.py`, held against `parity.json` by `tests/test_client.py` |
| **LangChain / LlamaIndex adapters** | Memory and retriever adapters behind optional extras; the core dependencies do not change. | Done (§39): `langchain` and `llamaindex` extras; `tests/test_integrations_*.py`, run by their own CI job |
| **MCP change notifications** | A subscribed client is told when a resource changes, fed from the change feed (§18). | Done (§39): `mcp_server/notify.py`, for `subscriptions/listen` and for `resources/subscribe`. `tests/test_mcp_notify.py` |

**Gate:** CI installs the built wheel into a fresh environment and starts the
server. The functional test in `functional_tests/` passes through the client.

The gate is the `wheel` job in `ci.yml` and `functional_tests/test_wheel.py`:
the wheel is installed with its declared dependencies only, `ai-houkai-serve`
and `ai-houkai-mcp` are started as the console scripts it installs, and
everything is done through `HoukaiClient` and the MCP SDK's client. No model is
downloaded: the servers are pointed at a small embedding service the test
starts.

Left out, and named so:

- **mcp 1.x is no longer supported.** The two majors differ in class and in
  result shape; one code base for both was not worth its tests.
- **After a reset, only the four fixed resources are announced**, not every
  subscribed `memory`, `diary` or `facts` address. No `list_changed` is sent:
  the lists do not change while a server runs.
- **The client returns the server's JSON**, not `Memory` objects, and has no
  async form and no retry. `GET /changes?wait=` is its way to follow a store.
- **The adapters keep text only**: no tool calls, no attachments. LangChain's
  removed `BaseMemory` classes and LangGraph's store interface are not
  implemented; the chat history and the retriever are.

---

## Tier 5 — bets

Both are built, off by default, and
**experimental: the gate below is not met.**

| Bet | State |
|---|---|
| **Known-gap memories** — first-class tracked unknowns that resolve themselves when the answer is stored. | Built ([DESIGN.md](DESIGN.md) §40). Gaps as memories, with `gap_open` / `gap_list` / `gap_resolve` on MCP, HTTP and the CLI. Resolving by itself is behind `gap_resolve` |
| **Memory-utility learning** — explicit feedback shipped (§37). Learning from what an agent does with a result, without being told. | Built (§40), behind `implicit_feedback`: opening, linking and asking again become weak feedback, on the MCP and HTTP servers |

**Gate:** each needs a gold set made from real use (`houkai eval harvest`) and
stays experimental until it shows a gain there.

Where the gate stands:

- **The gold set can now be made for both**: `harvest --gaps` adds the gaps
  closed by hand, and feedback drawn from use is kept out of the set that is
  to check it.
- **The measures exist**: `houkai eval gaps` (automatic closing replayed over
  the gaps closed by hand: right, wrong, missed) and `houkai eval signals`
  (how often a drawn signal agrees with what was said outright).
- **No gain has been shown**, because there is no real use to measure on yet.
  The only numbers are from twelve made-up questions (§40), which set the
  default similarity of 0.65 and prove nothing about a store in use. Both stay
  experimental until someone runs the two commands on one.

What Tier 5 left out is Tier 6.

## After Tier 5 — declining to answer, and presets · S

| Item | State |
|---|---|
| **Answer confidence** | Built ([DESIGN.md](DESIGN.md) §14). On the test split `min_confidence=0.5` declines all 28 questions without an answer (36% before) and 4% of those with one. Off by default. `tests/test_confidence.py` |
| **Recall presets** | Built (§14). `preset="linked"` takes the multi-hop hit rate of the test split from 0.289 to 1.0 and nDCG overall from 0.733 to 0.829; `preset="confident"` is the row above by name. `tests/test_presets.py` |

Left out: a threshold for any embedder but the default one (`houkai eval
confidence` finds it), and using the confidence instead of the similarity in
`gap_on_miss`.

## Tier 6 — the rest of the bets · M

In the working tree, not yet committed. All of it sits behind the experimental
switches, and **the Tier 5 gate still stands: none of it has shown a gain on a
store in use.**

| Item | State |
|---|---|
| **Packs and the CLI feed learning from use** | Built ([DESIGN.md](DESIGN.md) §40). `recall_pack` and `auto_context` count as recalls (the first twenty results). The CLI keeps the last ten minutes of what it showed in `recalls.<key>.json`, as ids and hashes with no text, so one command can credit what another showed |
| **A gap opened by itself** | Built (§40), behind `gap_on_miss`: a recall that shows nothing close to the question opens a gap tagged `auto`. With `gap_resolve` the loop closes with nobody saying anything |
| **Echo, supersede and forget as signals** | Built (§40), behind `implicit_feedback`: storing something that builds on a result is a weak `helpful`; superseding or forgetting one is a weak `unhelpful` |

**Acceptance:** each is off by default and does nothing until switched on;
none can fail the recall or the write it follows; a read with `touch=false`
draws nothing; the file the CLI keeps holds no question and no scope name, and
an erasure reaches it.

**Gate:** the same as Tier 5, with one measure more.

- `houkai eval signals` now reports `echoed`, `superseded` and `forgotten`
  beside the others: a kind that agrees with outright feedback less than half
  the time should lose its weight or go.
- `houkai gap list` says how many of the gaps the store opened were ever
  answered. That share is the measure for `gap_on_miss`.
- **Two numbers are guesses**: the similarity below which a recall is a miss
  (0.3) and the one above which a new memory is an echo (0.6). Neither was
  measured, not even on a made-up sample.

Left out, and named so:

- **An echo is looked for only where a surface stores a memory or a batch**,
  not in ingest, facts or the diary.
- **A signal drawn across two CLI commands carries no question**, since the
  file keeps none, so `houkai eval harvest --implicit` gets nothing from it.

---

## Project-aware memory · S–M

| Item | State |
|---|---|
| **Per-project wake-up** | Built ([DESIGN.md](DESIGN.md) §30). A session starts with its own project's block. `tests/test_wakeup.py` |
| **`project` on recall and packs** | Built (§14), on every surface. Off unless given. `tests/test_projects.py` |

Left out: tagging a memory with its project by itself (the agent guide asks for
the tag), a default project for a server, and `project` on facts and lists.

---

## Code anchors and sync · M each

| Item | State |
|---|---|
| **Memories tied to code** | Built ([DESIGN.md](DESIGN.md) §41). A memory names the code it is about; `houkai verify` and packs say when it changed. `tests/test_anchors.py` |
| **Sync between machines** | Built (§42). Stores merge through a shared folder, without a server. `tests/test_replica.py`, `tests/test_sync.py` |

Left out: following renamed files, marks in the wake-up block, syncing one scope
only, and syncing ingest records and the entity registry.

---

## Known limits, not scheduled

- **Corpus-lexical recall is a linear scan** — about 4.5 ms at 25k rows, growing
  with the collection. Fine at agent scale, and off by default; if a deployment
  needs a flat lookup curve, the index belongs in the consuming service's
  database rather than back in the library (§25).
