"""Whether what a recall returned answers the question at all.

A nearest-neighbour search always finds the nearest memories, however far they
are, and a floor on the similarity alone (``min_cosine``) cannot tell "about
us, but unknown" from "about us". Two signals together can: how close the
closest result is, and how many of the question's own words the best result
contains. A question about something never recorded scores middling on the
first and low on the second; a paraphrase scores high on the first, and an
exact identifier high on the second.

The number is about the results as a whole. It says that the store seems to
hold something on the question, not which result is right.

What counts as enough depends on the embedding model, so there is a threshold
only for models it was measured on (:data:`ANSWER_THRESHOLDS`). With any other,
``answerable`` is ``None`` until one is set: ``houkai eval confidence`` finds
it from a gold set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .models import Memory
from .sanitize import sanitize_query as _sanitize
from .textmath import _STOP_WORDS, _cosine_sim, _tokenize
from .validate import encodable

__all__ = ["ANSWER_THRESHOLDS", "AnswerConfidence", "ConfidenceMixin", "check_confidence"]

# Chosen on the dev split of the eval fixture (DESIGN.md §28), by embedder.
ANSWER_THRESHOLDS = {"all-MiniLM-L6-v2": 0.5}
COVERAGE_WEIGHT = 0.5       # of the words, against 1 for the similarity


@dataclass(frozen=True)
class AnswerConfidence:
    confidence: float           # 0..1
    answerable: bool | None     # None: no threshold is known for this embedder
    threshold: float | None
    cosine: float               # of the closest result
    coverage: float             # share of the question's words in the best result

    def to_dict(self) -> dict[str, Any]:
        return {"confidence": round(self.confidence, 4), "answerable": self.answerable,
                "threshold": self.threshold, "cosine": round(self.cosine, 4),
                "coverage": round(self.coverage, 4)}


def check_confidence(value: Any, name: str) -> float:
    """*value* as a number from 0 to 1, or ValueError naming the setting."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")
    return float(value)


def _coverage(query: str, texts: Iterable[str]) -> float:
    """The largest share of the words of *query* that one of *texts* contains.
    Words like "the" and "what" are left out, unless there are no others."""
    words = set(_tokenize(query))
    words = words - _STOP_WORDS or words
    if not words:
        return 0.0
    return max((len(words.intersection(_tokenize(t))) / len(words) for t in texts), default=0.0)


class ConfidenceMixin:
    _answer_threshold: float | None

    def _init_confidence(self, threshold: float | None) -> None:
        self._answer_threshold = (
            None if threshold is None else check_confidence(threshold, "answer_threshold"))

    @property
    def answer_threshold(self) -> float | None:
        """The confidence from which a question counts as answered: the one
        this store was opened with, or the one measured for its embedder."""
        if self._answer_threshold is not None:
            return self._answer_threshold
        return ANSWER_THRESHOLDS.get(self._embedding_identity())  # type: ignore[attr-defined]

    def answer_confidence(
        self, query: str, results: Iterable[Memory | Sequence[Any]], *,
        sanitize_query: bool = False,
    ) -> AnswerConfidence:
        """How likely *results* answer *query*: memories, or the rows
        :meth:`recall` returned for it, however they were ranked.

        Give ``sanitize_query`` as it was given to the recall. Changes nothing.
        """
        if sanitize_query:
            query = _sanitize(query).clean
        encodable(query, "query")
        memories = [r if isinstance(r, Memory) else r[0] for r in results]
        threshold = self.answer_threshold
        cosine = coverage = 0.0
        if memories:
            asked = self._query_embedding(query)  # type: ignore[attr-defined]
            held = self._emb_for_ids(  # type: ignore[attr-defined]
                list({m.id for m in memories}))
            # float: a NumPy number would not go into JSON.
            cosine = float(max((_cosine_sim(asked, v) for v in held.values()), default=0.0))
            coverage = _coverage(query, (m.text for m in memories))
        score = (max(0.0, cosine) + COVERAGE_WEIGHT * coverage) / (1.0 + COVERAGE_WEIGHT)
        score = min(1.0, score)
        # Nothing found is an answer of its own, whatever the embedder.
        answerable = False if not memories else None if threshold is None else score >= threshold
        return AnswerConfidence(score, answerable, threshold, cosine, coverage)
