# Eval fixture

A fixed corpus, gold set and query vectors, so ranking changes can be judged
in CI without an embedding model. `tests/test_eval_gate.py` compares every run
with `baseline.json`.

| File | Edit by hand? | Content |
|---|---|---|
| `corpus.txt` | yes | The memories, one per line, about a fictional parcel-tracking team |
| `sources/` | yes | Two longer documents, filed as `ingest(card=True)` would: chunks and a card |
| `queries.txt` | yes | The gold set: queries with graded, binary or empty answers |
| `build.py` | yes | Turns those text files into the generated ones |
| `corpus.ahkai` | no | The corpus with vectors, as an ordinary export |
| `queries.json` | no | `{query text: vector}` for every gold query |
| `goldset.jsonl` | no | The gold set in `houkai eval` format |
| `baseline.json` | no | Recorded metrics, embedder and build time |

## Which embedder these vectors come from

`baseline.json` records it under `embedder`.

- `ai_houkai.lexical-hash:384`: a deterministic stand-in that hashes words and
  character trigrams. It sees shared spelling, not meaning. It makes a ranking
  regression visible, but its scores say nothing about real retrieval quality,
  and a ranking weight must not be tuned on them.
- `all-MiniLM-L6-v2`: the default model. This is what the fixture is meant to
  carry; it needs `sentence-transformers` and the model weights.

## Regenerating

```bash
python tests/fixtures/eval/build.py --embedder default   # or: lexical
```

This rewrites the vectors and the baseline together. When only the ranking
code changed, on purpose, rewrite just the recorded metrics:

```bash
AI_HOUKAI_UPDATE_BASELINE=1 pytest tests/test_eval_gate.py
```

Tune on cases tagged `dev`. The `test` cases are the gate, so tuning on them
would defeat it.

## Kinds of question

Every case carries exactly one of these tags besides its split, and
`baseline.json` records the metrics per kind under `categories`
(`houkai eval goldset.jsonl --by-tag` prints the same table for any store):

| Tag | The question | What it probes |
|---|---|---|
| `paraphrase` | says it in other words than the answer | meaning |
| `entity` | names a person, company or product | shared names |
| `span` | is answered by several chunks of one document | chunking and cards |
| `lexical` | is an exact identifier: `KES-4012`, `webhook.max_attempts`, `OPS-1217`, `kst-db-07` | spelling, where an embedding sees little |
| `multihop` | matches one memory, and is answered by the memory it links to | following links |
| `temporal` | has several dated answers, and wants the newest, the first or a named week | recency and dates |
| `noanswer` | is about this business and answered nowhere | declining to answer |

A case with none of these tags in `queries.txt` is a `paraphrase`, or a
`noanswer` when its answer is `NONE`.

The set is meant to be hard. With `all-MiniLM-L6-v2` plain semantic search
finds an answer for about three quarters of the `test` cases, and the default
ranking leaves two kinds mostly unsolved: `multihop` (link expansion is off by
default) and the near-domain half of `noanswer` (a fixed cosine floor cannot
tell "about us, but unknown" from "about us"). That is the room a ranking
change has to show itself in. The gate holds each kind to its own baseline,
with a wider tolerance than the whole set, since a kind has fewer cases.

`hybrid+entity` and `hybrid+cards` are guarded like the rest, but neither beats
`hybrid` here: they are kept so a change to them is noticed, not because they
are recommended.
