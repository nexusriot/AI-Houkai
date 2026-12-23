#!/usr/bin/env python3
"""Time the operations a change to the store could slow down.

Builds stores of several sizes with a hash-based embedder and a fixed seed, and
prints JSON. The committed ``docs/resources/bench_baseline.json`` is a reference
to compare against on the SAME machine, not a target for CI::

    python scripts/bench.py > after.json
    python scripts/bench.py --sizes 1000 --compare docs/resources/bench_baseline.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_houkai.memory_system import (  # noqa: E402
    EXPORT_FORMAT, EXPORT_VERSION, JournalEntry, Memory, MemoryStore)
from ai_houkai.testing import FakeEmbedder  # noqa: E402

SEED = 20240501
WORDS = ("cache index deploy tenant vector ledger parser socket thread schema token "
         "branch review latency backup shard cursor queue signal module").split()


def sentence(rng: random.Random, i: int) -> str:
    return f"note {i}: " + " ".join(rng.choice(WORDS) for _ in range(12))


def timed(fn: Callable[[], Any]) -> float:
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1000


def spread(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {"p50_ms": round(statistics.median(ordered), 3),
            "p95_ms": round(ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)], 3)}


def write_archive(path: Path, rows: int, embedder: FakeEmbedder) -> list[str]:
    """An export file of *rows* memories with two links each."""
    rng = random.Random(SEED)
    ids = [f"{rng.getrandbits(128):032x}" for _ in range(rows)]
    header = {"format": EXPORT_FORMAT, "version": EXPORT_VERSION, "exported_at": 0.0,
              "source": {"embedding_model": embedder.name(), "embedding_dim": embedder.dim},
              "options": {"include_vectors": True}}
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as f:
        f.write(json.dumps(header) + "\n")
        for i, mid in enumerate(ids):
            text = sentence(rng, i)
            links = [{"to": dst, "rel": "related"} for dst in rng.sample(ids, 2) if dst != mid]
            meta = Memory.from_dict({"id": mid, "text": text, "created_at": 1.7e9 + i,
                                     "last_accessed": 1.7e9 + i, "links": links}).to_dict()
            f.write(json.dumps({"id": mid, "text": text, "meta": meta,
                                "vector": embedder([text])[0]}) + "\n")
    return ids


def bench(rows: int, directory: Path) -> dict[str, Any]:
    embedder, rng = FakeEmbedder(), random.Random(SEED + rows)
    ids = write_archive(directory / "in.ahkai", rows, embedder)
    store = MemoryStore(path=str(directory / "store"), collection="bench",
                        embedding_function=embedder)
    out: dict[str, Any] = {}
    out["import_rows_per_s"] = round(
        rows / timed(lambda: store.import_(directory / "in.ahkai")) * 1000)
    # Not every checkout has the link index; where there is one, use it.
    reindex = getattr(store, "links_reindex", None)
    if reindex is not None:
        out["links_reindex_ms"] = round(timed(reindex), 1)
    out["export_rows_per_s"] = round(
        rows / timed(lambda: store.export(directory / "out.ahkai")) * 1000)

    texts = [sentence(rng, rows + i) for i in range(1100)]
    out["remember"] = spread([timed(lambda t=t: store.remember(t)) for t in texts[:60]])
    out["remember_many_1000_ms"] = round(timed(lambda: store.remember_many(texts[100:])), 1)
    for mode in ("semantic", "hybrid"):
        queries = [sentence(rng, i) for i in range(60)]
        out[f"recall_{mode}"] = spread(
            [timed(lambda q=q: store.recall(q, k=5, mode=mode, touch=False)) for q in queries])
    out["neighbors_in"] = spread(
        [timed(lambda m=m: store.neighbors(m, direction="in")) for m in rng.sample(ids, 10)])
    out["find_path"] = spread(
        [timed(lambda p=rng.sample(ids, 2): store.find_path(*p)) for _ in range(6)])
    pairs = rng.sample(ids, 12)
    out["merge"] = spread(
        [timed(lambda a=a, b=b: store.merge(a, b)) for a, b in zip(pairs[::2], pairs[1::2])])
    entry = JournalEntry(ts=0.0, op="edit", actor="bench", id=ids[0], before=None,
                         after={"text": texts[0]}, meta={})
    appends = sorted(timed(lambda: store.journal.append(entry)) for _ in range(2000))
    out["journal_append_p50_us"] = round(statistics.median(appends) * 1000, 1)
    store.client.close()
    return out


def flatten(results: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in results.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[prefix + key] = value
    return flat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10_000, 25_000])
    parser.add_argument("--dir", help="where to build the stores (default: a temp directory)")
    parser.add_argument("--compare", type=Path, help="print ratios against this earlier output")
    args = parser.parse_args()
    results = {}
    for rows in args.sizes:
        with tempfile.TemporaryDirectory(dir=args.dir, prefix="houkai-bench-") as tmp:
            results[str(rows)] = bench(rows, Path(tmp))
        print(f"{rows} rows done", file=sys.stderr)
    report = {"python": platform.python_version(), "machine": platform.machine(),
              "seed": SEED, "results": results}
    print(json.dumps(report, indent=2))
    if args.compare:
        before = flatten(json.loads(args.compare.read_text(encoding="utf-8"))["results"])
        for key, value in flatten(results).items():
            if before.get(key):
                print(f"{key:40} {before[key]:>12} -> {value:>12}  x{value / before[key]:.2f}",
                      file=sys.stderr)


if __name__ == "__main__":
    main()
