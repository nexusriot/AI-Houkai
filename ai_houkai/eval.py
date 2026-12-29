"""Retrieval-quality metrics and a tiny evaluation harness.

Dependency-free (stdlib only), matching the project's local-first philosophy.
Lets you measure ranking changes against a small gold set so retrieval tweaks
(weights, fusion, diversity, …) are no longer flying blind.

    from ai_houkai.eval import EvalCase, evaluate

    cases = [
        EvalCase(query="how do we deploy", relevant_ids=[deploy_mem.id]),
        EvalCase(query="test isolation",   relevant_ids=[a.id, b.id], k=3),
    ]
    result = evaluate(store, cases, default_mode="hybrid")
    print(result.recall_at_k, result.mrr, result.ndcg_at_k)

The metric functions also work standalone on any ranked list of ids:

    recall_at_k(["a", "b", "c"], relevant={"b"}, k=2)   # -> 1.0
"""

from __future__ import annotations

import math
import time
from collections.abc import Container
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ai_houkai.memory_system.sanitize import sanitize_query

__all__ = [
    "recall_at_k", "precision_at_k", "reciprocal_rank", "average_precision",
    "dcg_at_k", "ndcg_at_k", "graded_ndcg_at_k", "EvalCase", "EvalResult",
    "evaluate", "check_baseline", "cases_from_feedback", "GATED_METRICS", "MAX_GRADE",
    "metrics_by_tag", "calibrate_confidence",
]

MAX_GRADE = 3

# What a baseline comparison fails on. The other metrics are reported, but
# these three are the ones a user notices.
GATED_METRICS = ("recall_at_k", "ndcg_at_k", "no_result_accuracy")

# Per-case recall arguments a gold set may carry.
_CASE_FILTERS = ("min_cosine", "min_confidence", "type", "tag", "source")


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant ids that appear in the top-k retrieved.

    Counts *distinct* matches so a duplicated retrieved id can't push the value
    above 1.0.
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    top = set(retrieved[:k])
    return len(top & rel) / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top-k retrieved that are relevant."""
    rel = set(relevant)
    top = list(retrieved[:k])
    if not top:
        return 0.0
    return sum(1 for r in top if r in rel) / len(top)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant id (0 if none retrieved)."""
    rel = set(relevant)
    for i, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Average precision over the retrieved list (basis of MAP).

    Each relevant id is credited once, at its first occurrence.
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    seen: set[str] = set()
    hits = 0
    total = 0.0
    for i, r in enumerate(retrieved, start=1):
        if r in rel and r not in seen:
            seen.add(r)
            hits += 1
            total += hits / i
    return total / len(rel)


def dcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Discounted cumulative gain (binary relevance) over the top-k.

    A relevant id is credited once (at its first occurrence) so duplicate
    retrieved ids cannot inflate the gain.
    """
    rel = set(relevant)
    seen: set[str] = set()
    total = 0.0
    for i, r in enumerate(retrieved[:k], start=1):
        if r in rel and r not in seen:
            seen.add(r)
            total += 1.0 / math.log2(i + 1)
    return total


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Normalised DCG@k (binary relevance), in [0, 1]."""
    rel = set(relevant)
    if not rel:
        return 0.0
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / idcg


def graded_ndcg_at_k(retrieved: Sequence[str], judgments: Mapping[str, int],
                     k: int) -> float:
    """Normalised DCG@k with graded relevance (gain ``2**grade - 1``), in [0, 1].

    With every grade equal to 1 this is exactly :func:`ndcg_at_k`.
    """
    seen: set[str] = set()
    dcg = 0.0
    for i, r in enumerate(retrieved[:k], start=1):
        if r in seen:
            continue
        seen.add(r)
        dcg += (2 ** judgments.get(r, 0) - 1) / math.log2(i + 1)
    ideal = sorted(judgments.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


@dataclass
class EvalCase:
    """One query and what the right answer to it is.

    The answer is one of: ``relevant_ids`` (binary relevance), ``judgments``
    (graded, ``{id: 0..3}``; an id graded 1 or higher counts as relevant), or
    ``expect_no_results`` (the correct answer is an empty list).

    ``k``/``mode`` are ``None`` by default so they fall back to the
    ``default_k``/``default_mode`` passed to :func:`evaluate`; set them per-case
    only to override. ``recall_kwargs`` are forwarded to ``recall`` for this
    case and win over the run's own.
    """
    query: str
    relevant_ids: list[str] = field(default_factory=list)
    k: int | None = None
    mode: str | None = None
    judgments: dict[str, int] | None = None
    expect_no_results: bool = False
    tags: tuple[str, ...] = ()
    recall_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def relevant(self) -> list[str]:
        """Ids that count as relevant for the binary metrics."""
        if self.judgments is not None:
            return [i for i, grade in self.judgments.items() if grade >= 1]
        return self.relevant_ids

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "EvalCase":
        """Parse one gold-set entry; ValueError says what is wrong with it."""
        if not isinstance(obj, Mapping):
            raise ValueError("expected an object")
        query = obj.get("query")
        if not query:
            raise ValueError("missing 'query'")
        ids, judgments = obj.get("relevant_ids"), obj.get("judgments")
        empty = obj.get("expect_no_results", False)
        if not isinstance(empty, bool):
            raise ValueError("'expect_no_results' must be true or false")
        given = [name for name, present in (
            ("relevant_ids", ids is not None), ("judgments", judgments is not None),
            ("expect_no_results", empty)) if present]
        if len(given) > 1:
            raise ValueError(f"give exactly one of relevant_ids, judgments, "
                             f"expect_no_results — got {' and '.join(given)}")
        if judgments is not None:
            if not isinstance(judgments, Mapping) or not all(
                    isinstance(g, int) and not isinstance(g, bool)
                    and 0 <= g <= MAX_GRADE for g in judgments.values()):
                raise ValueError(
                    f"'judgments' must map ids to integers 0..{MAX_GRADE}")
            if not any(judgments.values()):
                raise ValueError("'judgments' must grade at least one id 1 or higher")
        elif not empty and (not isinstance(ids, list) or not ids):
            raise ValueError("'relevant_ids' must be a non-empty list (or give "
                             "'judgments' or 'expect_no_results')")
        tags = obj.get("tags") or []
        if not isinstance(tags, list):
            raise ValueError("'tags' must be a list")
        return cls(
            query=str(query),
            relevant_ids=[str(i) for i in ids or []],
            k=obj.get("k"),
            mode=obj.get("mode"),
            judgments=None if judgments is None else {
                str(i): g for i, g in judgments.items()},
            expect_no_results=empty,
            tags=tuple(str(t) for t in tags),
            recall_kwargs={f: obj[f] for f in _CASE_FILTERS
                           if obj.get(f) is not None},
        )


@dataclass
class EvalResult:
    n: int
    k: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    map: float
    ndcg_at_k: float
    per_case: list[dict] = field(default_factory=list)
    hit_rate_at_k: float = 0.0  # share of ranked cases with a relevant hit
    no_result_accuracy: float | None = None  # None when no case expects nothing
    latency_ms: dict[str, float] = field(default_factory=dict)  # p50, p95

    def metrics(self) -> dict[str, float | None]:
        """The scores alone, rounded — what a baseline file stores."""
        return {name: None if value is None else round(value, 6)
                for name, value in (
                    ("recall_at_k", self.recall_at_k),
                    ("precision_at_k", self.precision_at_k),
                    ("mrr", self.mrr), ("map", self.map),
                    ("ndcg_at_k", self.ndcg_at_k),
                    ("hit_rate_at_k", self.hit_rate_at_k),
                    ("no_result_accuracy", self.no_result_accuracy))}

    def summary(self) -> str:
        ks = "mixed" if self.k < 0 else str(self.k)
        return (f"n={self.n} | recall@{ks}={self.recall_at_k:.3f} "
                f"P@{ks}={self.precision_at_k:.3f} MRR={self.mrr:.3f} "
                f"MAP={self.map:.3f} nDCG@{ks}={self.ndcg_at_k:.3f}")


# Questions embedded per call: below the number of query vectors a store keeps.
_QUERY_BATCH = 32


def _embed_queries(store, cases: Sequence[EvalCase], recall_kwargs: Mapping) -> float:
    """Embed the questions of *cases* in one call, so each recall finds its vector
    ready: one by one, a gold set of 100 was 100 requests to a hosted embedder.
    Returns the milliseconds this took per case, which belong to its latency."""
    embed = getattr(store, "_query_embeddings", None)
    if embed is None:
        return 0.0
    texts = [sanitize_query(c.query).clean
             if {**recall_kwargs, **c.recall_kwargs}.get("sanitize_query") else c.query
             for c in cases if c.query.strip()]
    started = time.perf_counter()
    if texts:
        embed(texts)
    return (time.perf_counter() - started) * 1000.0 / len(cases)


def calibrate_confidence(store, cases: Sequence[EvalCase], *, default_k: int = 5,
                         default_mode: str = "hybrid") -> dict[str, Any]:
    """The ``answer_threshold`` that best tells the *cases* with an answer from
    those that expect none, and what it does to each kind.

    ``kept`` is the share of answerable questions at or above it, ``declined``
    the share of the others below it; the best threshold has the largest sum,
    and lies midway between the two scores it separates. ValueError without
    cases of both kinds.
    """
    scores: dict[bool, list[float]] = {True: [], False: []}
    for start in range(0, len(cases), _QUERY_BATCH):
        batch = cases[start:start + _QUERY_BATCH]
        _embed_queries(store, batch, {})
        for c in batch:
            # A floor would hide the very results that are to be judged.
            kwargs = {n: v for n, v in c.recall_kwargs.items()
                      if n not in ("min_cosine", "min_confidence")}
            hits = store.recall(c.query, k=c.k or default_k, mode=c.mode or default_mode,
                                touch=False, **kwargs)
            scores[not c.expect_no_results].append(
                store.answer_confidence(c.query, hits).confidence)
    known, unknown = scores[True], scores[False]
    if not known or not unknown:
        raise ValueError("needs cases with an answer and cases with expect_no_results")

    def at(threshold: float) -> dict[str, float]:
        return {"threshold": round(threshold, 3),
                "kept": sum(s >= round(threshold, 3) for s in known) / len(known),
                "declined": sum(s < round(threshold, 3) for s in unknown) / len(unknown)}

    seen = sorted({*known, *unknown})
    best = max((at((a + b) / 2) for a, b in zip([seen[0], *seen], seen)),
               key=lambda row: row["kept"] + row["declined"])
    current = store.answer_threshold
    return {"answerable": len(known), "unanswerable": len(unknown), "best": best,
            "current": None if current is None else at(current)}


def evaluate(
    store,
    cases: Sequence[EvalCase],
    *,
    default_k: int = 5,
    default_mode: str = "hybrid",
    **recall_kwargs,
) -> EvalResult:
    """Run each case through ``store.recall`` and aggregate ranking metrics.

    Recall is invoked read-only (``touch=False``) so evaluating does not perturb
    access-count / recency. Extra keyword args (e.g. ``weights=``, ``fusion=``,
    ``diversity=``) are forwarded to ``recall`` so you can A/B ranking configs.

    Cases expecting an empty answer are scored only by ``no_result_accuracy``;
    the ranking metrics average over the others.
    """
    rs = ps = rr = ap = ng = hr = 0.0
    ranked = empty = empty_ok = 0
    latencies: list[float] = []
    per: list[dict] = []
    ks_used: set[int] = set()
    embedding_ms = 0.0
    for at, c in enumerate(cases):
        if at % _QUERY_BATCH == 0:
            embedding_ms = _embed_queries(store, cases[at:at + _QUERY_BATCH], recall_kwargs)
        k = c.k if getattr(c, "k", None) is not None else default_k
        mode = c.mode if getattr(c, "mode", None) is not None else default_mode
        ks_used.add(k)
        started = time.perf_counter()
        hits = store.recall(c.query, k=k, mode=mode, touch=False,
                            **{**recall_kwargs, **c.recall_kwargs})
        latencies.append((time.perf_counter() - started) * 1000.0 + embedding_ms)
        ids = [m.id for m, *_ in hits]
        if c.expect_no_results:
            empty += 1
            empty_ok += not ids
            per.append({"query": c.query, "k": k, "expect_no_results": True,
                        "correct": not ids, "retrieved": ids})
            continue
        ranked += 1
        relevant = c.relevant
        m = {
            "query": c.query,
            "k": k,
            "recall_at_k": recall_at_k(ids, relevant, k),
            "precision_at_k": precision_at_k(ids, relevant, k),
            "rr": reciprocal_rank(ids, relevant),
            "ap": average_precision(ids, relevant),
            "ndcg_at_k": (graded_ndcg_at_k(ids, c.judgments, k)
                          if c.judgments is not None
                          else ndcg_at_k(ids, relevant, k)),
            "retrieved": ids,
        }
        per.append(m)
        hr += bool(set(ids[:k]) & set(relevant))
        rs += m["recall_at_k"]; ps += m["precision_at_k"]
        rr += m["rr"]; ap += m["ap"]; ng += m["ndcg_at_k"]
    denom = ranked or 1
    latencies.sort()

    def pct(p: float) -> float:
        return round(latencies[round(p * (len(latencies) - 1))], 3)

    # Label the result with the k actually used when uniform, else -1 ("mixed").
    result_k = next(iter(ks_used)) if len(ks_used) == 1 else -1
    return EvalResult(
        n=len(cases), k=result_k,
        recall_at_k=rs / denom, precision_at_k=ps / denom,
        mrr=rr / denom, map=ap / denom, ndcg_at_k=ng / denom,
        per_case=per,
        hit_rate_at_k=hr / denom,
        no_result_accuracy=empty_ok / empty if empty else None,
        latency_ms={"p50": pct(0.5), "p95": pct(0.95)} if latencies else {},
    )


def metrics_by_tag(cases: Sequence[EvalCase], result: EvalResult,
                   tags: Iterable[str] | None = None) -> dict[str, dict[str, float | None]]:
    """The metrics of *result* over the cases carrying each tag.

    One overall figure hides which kind of question a ranking is bad at; a
    gold set that tags its cases by kind (an exact identifier, an answer one
    link away, the newest of several) shows it. *result* must come from
    :func:`evaluate` over these same *cases*. *tags* limits and orders the
    report; by default every tag in the set, sorted.
    """
    if len(cases) != len(result.per_case):
        raise ValueError("the result is not of these cases")
    wanted = sorted({t for c in cases for t in c.tags}) if tags is None else list(tags)
    out: dict[str, dict[str, float | None]] = {}
    for tag in wanted:
        rows = [(c, m) for c, m in zip(cases, result.per_case) if tag in c.tags]
        ranked = [(c, m) for c, m in rows if not c.expect_no_results]
        empty = [m for c, m in rows if c.expect_no_results]
        n = len(ranked) or 1

        def mean(key: str) -> float | None:
            return round(sum(m[key] for _, m in ranked) / n, 6) if ranked else None

        out[tag] = {
            "n": len(rows),
            "hit_rate_at_k": (round(sum(bool(set(m["retrieved"][:m["k"]]) & set(c.relevant))
                                        for c, m in ranked) / n, 6) if ranked else None),
            "recall_at_k": mean("recall_at_k"),
            "mrr": mean("rr"),
            "ndcg_at_k": mean("ndcg_at_k"),
            "no_result_accuracy": (round(sum(m["correct"] for m in empty) / len(empty), 6)
                                   if empty else None),
        }
    return out


def check_baseline(metrics: Mapping[str, float | None],
                   baseline: Mapping[str, float | None],
                   tolerance: float = 0.02) -> list[str]:
    """Which gated metrics fell more than *tolerance* below *baseline*.

    Empty means the run passes. A metric the baseline never recorded is not
    compared; one it did record and this run cannot compute is a failure.
    """
    failures = []
    for name in GATED_METRICS:
        want = baseline.get(name)
        if want is None:
            continue
        got = metrics.get(name)
        if got is None or got < want - tolerance:
            shown = "nothing" if got is None else f"{got:.4f}"
            failures.append(f"{name}: {shown} is below the baseline {want:.4f} "
                            f"(tolerance {tolerance:g})")
    return failures


_AGAINST = ("reasked", "superseded", "forgotten")   # drawn signals that speak against a memory


def _implicit(meta: Mapping[str, Any]) -> str:
    """How a signal nobody gave outright was drawn ("opened", ...), or ""."""
    via = str(meta.get("via") or "")
    return via.partition(":")[2] if via.startswith("implicit:") else ""


def _standing_feedback(entries: Iterable[Any]) -> list[Any]:
    """The feedback entries that were not taken back."""
    said: dict[tuple[str, float], Any] = {}
    for e in entries:
        meta = e.meta or {}
        if e.op == "feedback":
            said[e.id, e.ts] = e
        elif e.op == "undo" and meta.get("of_op") == "feedback":
            said.pop((e.id, meta.get("of")), None)
    return list(said.values())


def signal_agreement(entries: Iterable[Any]) -> dict[str, Any]:
    """How often feedback drawn from use says what people said outright.

    For every memory that has both, each kind of drawn signal is held against
    the last thing said outright about that memory: ``opened``, ``linked`` and
    ``echoed`` agree with ``helpful``; ``reasked``, ``superseded`` and
    ``forgotten`` with ``unhelpful`` or ``wrong``.
    ``rate`` is ``None`` where there is nothing to compare.
    """
    outright: dict[str, str] = {}
    drawn: dict[str, list[str]] = {}
    for e in sorted(_standing_feedback(entries), key=lambda e: e.ts):
        how = _implicit(e.meta or {})
        if how:
            drawn.setdefault(how, []).append(e.id)
        else:
            outright[e.id] = str((e.meta or {}).get("signal"))
    report: dict[str, Any] = {"explicit": len(outright),
                              "implicit": sum(len(ids) for ids in drawn.values()), "by": {}}
    compared = agreed = 0
    for how, ids in sorted(drawn.items()):
        both = [outright[i] for i in ids if i in outright]
        same = sum(1 for said in both if (said == "helpful") == (how not in _AGAINST))
        compared, agreed = compared + len(both), agreed + same
        report["by"][how] = {"signals": len(ids), "compared": len(both), "agree": same,
                             "rate": round(same / len(both), 4) if both else None}
    report.update(compared=compared, agree=agreed,
                  rate=round(agreed / compared, 4) if compared else None)
    return report


def cases_from_gaps(entries: Iterable[Any], known: Container[str],
                    questions: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Gold-set lines from the gaps somebody closed by hand: the question, and
    the memory chosen as its answer. A gap the store closed by itself is left
    out (it is what such a set is there to check), and so is one reopened
    since or whose answer is gone.

    *questions* gives the text of gaps by id, for those opened before the
    first of *entries*: a gap closed within a window may be older than it."""
    questions = dict(questions or {})
    answers: dict[str, str] = {}
    for e in entries:
        row = e.after or {}
        if e.op == "remember" and row.get("source") == "gap":
            questions[e.id] = str(row.get("text") or "")
        elif e.op == "supersede" and e.id in questions and e.actor != "gaps":
            answers[e.id] = str((e.meta or {}).get("new_id") or "")
        elif e.op == "restore":
            answers.pop(e.id, None)
    return [{"query": questions[gap], "relevant_ids": [answer], "tags": ["gap"]}
            for gap, answer in answers.items() if answer in known and questions[gap]]


def cases_from_feedback(entries: Iterable[Any], known: Container[str], *,
                        implicit: bool = False) -> list[dict[str, Any]]:
    """Gold-set lines from journaled feedback, one per question.

    Memories that helped are what the question should find; those that were
    wrong are graded 0. The last word on a memory counts, and what was taken
    back does not. Memories not in *known* (deleted since) are left out, and so
    is a question nothing is known to answer. Feedback the store drew from
    use is left out unless *implicit*: a set made of it cannot check it.
    """
    said: dict[tuple[str, float], tuple[str, str]] = {}
    for e in entries:
        meta = e.meta or {}
        if e.op == "feedback" and meta.get("query") and (implicit or not _implicit(meta)):
            said[e.id, e.ts] = (str(meta["query"]), str(meta.get("signal")))
        elif e.op == "undo" and meta.get("of_op") == "feedback":
            said.pop((e.id, meta.get("of")), None)
    verdicts: dict[str, dict[str, str]] = {}
    for (mid, _), (query, signal) in said.items():
        if mid in known:
            verdicts.setdefault(query, {})[mid] = signal
    cases: list[dict[str, Any]] = []
    for query, signals in verdicts.items():
        helped = [i for i, s in signals.items() if s == "helpful"]
        wrong = [i for i, s in signals.items() if s == "wrong"]
        if helped and wrong:
            cases.append({"query": query, "judgments": {**dict.fromkeys(helped, 1),
                                                        **dict.fromkeys(wrong, 0)}})
        elif helped:
            cases.append({"query": query, "relevant_ids": helped})
    return cases
