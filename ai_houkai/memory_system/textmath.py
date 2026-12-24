"""Text and vector arithmetic behind ranking, packing and conflict detection.

Pure functions: tokenising, BM25, cosine similarity, negation counting, phrase
extraction and the metadata filter builder.
"""

from __future__ import annotations

import math
import operator
import re
from typing import Any, Callable, Sequence

from .models import Memory

try:  # chromadb depends on NumPy; the conflict scan's fast path uses it if present
    import numpy as _np
except ImportError:  # pragma: no cover — the pure-Python scan still works
    _np = None


_BM25_K1 = 1.5
_BM25_B  = 0.75


# CJK / Korean ranges: these scripts are written without spaces, so a run of
# them collapses into a single \w+ token. We additionally emit character bigrams
# of each run so lexical (BM25/Jaccard) matching works for non-Latin queries —
# a standard, dependency-free IR technique for CJK.
_CJK_RE = re.compile(
    r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힣]"
)


def _tokenize(text: str) -> list[str]:
    # Strip apostrophes so "don't" → "dont", "won't" → "wont", matching _NEG
    normalized = text.lower().replace("’", "").replace("'", "")
    tokens = re.findall(r"\b\w+\b", normalized)
    if not _CJK_RE.search(normalized):
        return tokens
    extra: list[str] = []
    for tok in tokens:
        chars = [c for c in tok if _CJK_RE.match(c)]
        # Bigrams of multi-char CJK runs; a single CJK char is already its own
        # \w+ token, so we don't re-emit it (avoids double-counting in tf).
        if len(chars) >= 2:
            extra.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return tokens + extra


def _bm25_score_pool(
    query: str,
    docs: list[str],
    k1: float = _BM25_K1,
    b: float  = _BM25_B,
) -> list[float]:
    """BM25 scores for each doc relative to query; normalised to [0, 1]."""
    if not docs:
        return []
    query_tokens = set(_tokenize(query))
    tokenized = [_tokenize(d) for d in docs]
    n = len(docs)
    avgdl = sum(len(t) for t in tokenized) / n

    df: dict[str, int] = {}
    for tokens in tokenized:
        for t in set(tokens):
            df[t] = df.get(t, 0) + 1

    raw: list[float] = []
    for tokens in tokenized:
        tf: dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        dl = len(tokens)
        score = 0.0
        for t in query_tokens:
            if t not in df:
                continue
            idf = math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            freq = tf.get(t, 0)
            score += idf * (freq * (k1 + 1)) / (
                freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            )
        raw.append(score)

    mx = max(raw) if raw else 0.0
    return [s / mx if mx > 0 else 0.0 for s in raw]


_NEG: frozenset[str] = frozenset({
    "not", "never", "no", "dont", "don't", "doesnt", "doesn't",
    "wont", "won't", "shouldnt", "shouldn't", "cant", "can't",
    "without", "avoid", "neither", "nor", "nothing", "nobody",
    "nowhere", "none",
})


def _count_neg(text: str) -> int:
    return sum(1 for t in _tokenize(text) if t in _NEG)


def _negation_diff(s1: str, s2: str) -> bool:
    """True when one text has an odd more negation words than the other."""
    return (_count_neg(s1) % 2) != (_count_neg(s2) % 2)


# Pairs whose fast (BLAS) cosine is this far below the threshold cannot reach
# it under the exact Python sum either; the slack only absorbs rounding.
_PREFILTER_SLACK = 1e-6
_PREFILTER_BLOCK = 512


def _similar_pair_candidates(embs: list, thr: float) -> dict[int, list[int]] | None:
    """For each row i, the ascending j > i whose cosine may reach *thr*.

    A NumPy block matrix product does the O(n²) work in native code; the
    caller still computes the exact similarity (and every other rule) for
    the few candidates, so results match the pure-Python scan bit for bit.
    Returns None when the fast path cannot be used (no NumPy, ragged or
    non-numeric vectors, or a threshold so low every pair is a candidate).
    """
    if thr <= _PREFILTER_SLACK or len(embs) < 2:
        return None
    if _np is None:
        return None
    np = _np
    try:
        m = np.asarray(embs, dtype=np.float64)
    except Exception:  # noqa: BLE001 — any failure just means the slow path
        return None
    if m.ndim != 2:
        return None
    norms = np.linalg.norm(m, axis=1)
    safe = np.where(norms > 0, norms, 1.0)
    unit = m / safe[:, None]
    unit[norms == 0] = 0.0  # _cosine_sim gives 0.0 for a zero vector
    cut = thr - _PREFILTER_SLACK
    out: dict[int, list[int]] = {}
    n = len(unit)
    for start in range(0, n, _PREFILTER_BLOCK):
        block = unit[start:start + _PREFILTER_BLOCK] @ unit.T
        for r in range(block.shape[0]):
            i = start + r
            js = np.nonzero(block[r, i + 1:] >= cut)[0]
            if js.size:
                out[i] = (js + i + 1).tolist()
    return out


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _norm(a: list[float]) -> float:
    """``_cosine_sim``'s norm, by the same expression (so the same bits)."""
    return math.sqrt(sum(x * x for x in a))


def _cosine_with_norms(a: list[float], b: list[float], na: float, nb: float) -> float:
    """``_cosine_sim`` with both norms computed once per row instead of once
    per pair. ``sum`` sees the same products in the same order, so the value
    is bit-identical."""
    return sum(map(operator.mul, a, b)) / (na * nb) if na and nb else 0.0


def _similar_to(vectors: Sequence[Sequence[float]]) -> Callable[[int], list[float]]:
    """A function giving the cosine similarity of row *i* to every row.

    For choices made one at a time among a few hundred rows: comparing the
    pairs in Python took seconds with the vectors of a real embedder.
    """
    if _np is None or not vectors:
        norms = [_norm(v) for v in vectors]
        return lambda i: [_cosine_with_norms(vectors[i], v, norms[i], n)
                          for v, n in zip(vectors, norms)]
    rows = _np.asarray(vectors, dtype=_np.float64)
    norms = _np.linalg.norm(rows, axis=1, keepdims=True)
    units = _np.divide(rows, norms, out=_np.zeros_like(rows), where=norms > 0)
    # Rounded, because the last digits can depend on where a row lies in the
    # matrix, and equal texts have to stay equally similar.
    return lambda i: _np.round(units @ units[i], 12).tolist()


def _estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free token estimate (~4 chars/token).

    A soft heuristic so token_budget stays a dependency-free ceiling.
    Callers wanting exact counts pass their own token_counter.
    """
    return max(1, round(len(text) / 4))


_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "to", "for", "of", "in", "on", "at", "by", "from", "with", "about",
    "and", "or", "but", "if", "then", "so", "as", "that", "this", "these",
    "those", "it", "its", "i", "my", "we", "our", "you", "your", "they",
    "their", "what", "how", "when", "where", "who", "which", "why", "not",
    "just", "now", "also", "than", "only", "any", "all", "each",
})


def extract_key_phrases(task: str, max_phrases: int = 3) -> list[str]:
    """Extract up to *max_phrases* key phrases from *task* without any NLP library.

    Filters stop words, then prefers bigrams (more specific) over single words.
    Used by :meth:`MemoryStore.auto_context_pack` to fan out recall over multiple
    query angles derived from the same task description.

    ``max_phrases`` must be >= 0 (0 = the task alone). A negative cap used to be
    fed straight to a list slice, so it silently dropped the *last* ``|n|``
    phrases — a different result for every task length. It is now rejected,
    like every other out-of-range scalar here.
    """
    if max_phrases < 0:
        raise ValueError(f"max_phrases must be >= 0 — got {max_phrases}")
    words = [w for w in _tokenize(task) if w not in _STOP_WORDS and len(w) > 2]
    phrases: list[str] = []
    for i in range(len(words) - 1):
        phrases.append(f"{words[i]} {words[i + 1]}")
    phrases.extend(words)
    seen: set[str] = set()
    unique: list[str] = []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique[:max_phrases]


def fanout_queries(task: str, max_phrases: int = 3) -> list[str]:
    """The queries :meth:`MemoryStore.auto_context_pack` actually fans out over.

    The task itself, then its key phrases, with duplicates dropped. A short task
    is frequently identical to its own top phrase — a one-word task always is,
    and "android client" tokenizes to exactly that bigram — so the plain
    ``[task] + extract_key_phrases(task)`` searched the same query twice: a
    wasted embed and recall per call, and a fan-out report that listed it twice.

    Matching is case-insensitive over collapsed whitespace, but the spelling
    that survives is the first one seen, so the caller's own wording leads. The
    task is always kept, even when blank, so an empty task still recalls exactly
    once rather than not at all.

    Exported so the remote surfaces report the list the packer really searched
    instead of each re-deriving it and drifting.
    """
    def key(q: str) -> str:
        return " ".join(q.split()).casefold()

    out = [task]
    seen = {key(task)}
    for phrase in extract_key_phrases(task, max_phrases):
        k = key(phrase)
        if k in seen:
            continue
        seen.add(k)
        out.append(phrase)
    return out


def _jaccard_sim(a: str, b: str) -> float:
    ta = set(_tokenize(a))
    tb = set(_tokenize(b))
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def _cluster_by_jaccard(
    candidates: list[tuple["Memory", float]],
    threshold: float,
    min_size: int,
) -> "list[list[Memory]]":
    """Greedy single-linkage clustering of truncated candidates by token-Jaccard."""
    n = len(candidates)
    used = [False] * n
    clusters: list[list[Memory]] = []
    for i in range(n):
        if used[i]:
            continue
        mem_i = candidates[i][0]
        cluster: list[Memory] = [mem_i]
        used[i] = True
        for j in range(i + 1, n):
            if used[j]:
                continue
            if _jaccard_sim(mem_i.text, candidates[j][0].text) >= threshold:
                cluster.append(candidates[j][0])
                used[j] = True
        if len(cluster) >= min_size:
            clusters.append(cluster)
    return clusters


def _compress_group(memories: "list[Memory]") -> str:
    """Extract first sentence of each memory (most-important first), join with ' | '."""
    ordered = sorted(memories, key=lambda m: m.importance, reverse=True)
    snippets = []
    for m in ordered[:3]:
        snippet = m.text.split(".")[0].strip()
        if snippet:
            snippets.append(snippet)
    summary = " | ".join(snippets)
    return f"[×{len(memories)} similar] {summary}"


def _build_where(
    type: str | None = None,
    min_importance: float | None = None,
    source: str | None = None,
    since: float | None = None,
    until: float | None = None,
) -> dict[str, Any] | None:
    """Assemble a ChromaDB ``where`` clause from metadata filters.

    Chroma rejects a multi-key clause (``{"a": 1, "b": 2}``) and a multi-
    operator expression (``{"created_at": {"$gte": x, "$lte": y}}``); every
    leaf must hold exactly one operator, and conjunctions must be expressed
    with an explicit ``$and``.  This helper produces a single-condition clause
    when only one filter is set and an ``$and`` of single-operator leaves
    otherwise — including the ``since``/``until`` range, which becomes two
    separate ``created_at`` leaves.
    """
    conditions: list[dict[str, Any]] = []
    if type:
        conditions.append({"type": type})
    if min_importance is not None:
        conditions.append({"importance": {"$gte": min_importance}})
    if source:
        conditions.append({"source": source})
    if since is not None:
        conditions.append({"created_at": {"$gte": since}})
    if until is not None:
        conditions.append({"created_at": {"$lte": until}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}
