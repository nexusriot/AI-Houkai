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
would defeat it. Cases tagged `entity` name a person, company or product; the
answer to a `span` case lies in several chunks of one document.

`hybrid+entity` and `hybrid+cards` are guarded like the rest, but neither beats
`hybrid` here: they are kept so a change to them is noticed, not because they
are recommended.
