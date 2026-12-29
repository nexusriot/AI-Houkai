"""Search: semantic and hybrid ranking, fusion, diversity and graph expansion."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Callable, Iterable, Literal

from .confidence import check_confidence
from .context import check_context
from .entities import entity_key, idf_overlap
from .models import (
    ExpandSpec, FUSIONS, HybridWeights, LEXICAL_INDEXES, MEMORY_TYPES, Memory, MemoryType,
    RECALL_MODES, Reranker, VectorIndexError, _is_valid_at,
)
from .presets import apply_preset
from .sanitize import SanitizedQuery, sanitize_query as _sanitize
from .textmath import _bm25_score_pool, _build_where, _cosine_sim, _similar_to, _tokenize
from .trust import TRUST_LEVELS, TrustLevel, trust_rank
from .validate import encodable, finite, validate_choice as _validate_choice

# Most tokens a corpus-lexical recall will probe. Each costs one server-side
# scan in Chroma, so a long query must not turn into a long series of them; the
# longest tokens are the most selective, so they go first.
_LEXICAL_MAX_TOKENS = 4

# Chroma takes the number of rows wanted as a 32-bit integer.
_MOST_ROWS = 2**31 - 1

# The per-query lists a Chroma query returns, each wrapped one level deep (one
# row per query text). Listed explicitly because rebuilding a result dict by
# inspecting value types drops `embeddings`, which comes back as a numpy array
# rather than a list — see _union_lexical.
_QUERY_RESULT_KEYS = ("ids", "documents", "metadatas", "distances", "embeddings")


# Query-text embeddings, shared by every store in the process that uses the
# same embedder: a cross-collection search recalls each collection with the
# same text, and each recall used to have Chroma embed it again (with a hosted
# embedder that is one paid request per collection). Keyed by the embedder's
# identity and the text; the value keeps the embedder so a recycled id() can
# never serve another embedder's vector.
_QUERY_EMB_MAX = 64
_query_emb_cache: "OrderedDict[tuple[int, str], tuple[Any, list[float]]]" = OrderedDict()
_query_emb_lock = threading.Lock()


def _cached_query_embeddings(embed_fn: Any, chroma_ef: Any,
                             texts: Sequence[str]) -> list[list[float]]:
    """*texts* embedded the way Chroma embeds query_texts (``embed_query``
    when the function has it), computed once per embedder and text. What is
    not cached yet goes to the embedder in one call."""
    found: dict[str, list[float]] = {}
    with _query_emb_lock:
        for text in texts:
            hit = _query_emb_cache.get((id(embed_fn), text))
            if hit is not None and hit[0] is embed_fn:
                _query_emb_cache.move_to_end((id(embed_fn), text))
                found[text] = hit[1]
    missing = [t for t in dict.fromkeys(texts) if t not in found]
    if missing:
        embed_query = getattr(chroma_ef, "embed_query", None)
        raw = embed_query(input=missing) if embed_query is not None else chroma_ef(missing)
        found.update((t, [float(x) for x in v]) for t, v in zip(missing, raw))
        with _query_emb_lock:
            for text in missing:
                _query_emb_cache[id(embed_fn), text] = (embed_fn, found[text])
                _query_emb_cache.move_to_end((id(embed_fn), text))
            while len(_query_emb_cache) > _QUERY_EMB_MAX:
                _query_emb_cache.popitem(last=False)
    return [found[t] for t in texts]


def _cached_query_embedding(embed_fn: Any, chroma_ef: Any, text: str) -> list[float]:
    return _cached_query_embeddings(embed_fn, chroma_ef, [text])[0]


def _without_deleted(res: Any) -> Any:
    """A query result without the rows another process deleted while it ran:
    the vector index still names them, but their metadata is gone."""
    for q, metadatas in enumerate(res.get("metadatas") or ()):
        if None in metadatas:
            kept = [i for i, meta in enumerate(metadatas) if meta is not None]
            for name in ("ids", "documents", "metadatas", "distances", "embeddings"):
                if res.get(name) is not None:
                    res[name][q] = [res[name][q][i] for i in kept]
    return res


class RecallMixin:
    """Ranking and search, mixed into :class:`MemoryStore`."""

    def recall(
        self,
        query: str,
        k: int = 5,
        type: MemoryType | None = None,
        tag: str | None = None,
        min_importance: float | None = None,
        *,
        source: str | None = None,
        since: float | None = None,
        until: float | None = None,
        mode: Literal["semantic", "hybrid"] | None = None,
        weights: HybridWeights | None = None,
        fusion: Literal["weighted", "rrf"] = "weighted",
        diversity: float | None = None,
        dedup_threshold: float | None = None,
        min_cosine: float | None = None,
        overfetch: int = 4,
        expand: ExpandSpec | None = None,
        include_superseded: bool = False,
        include_expired: bool = False,
        reranker: "Reranker | None" = None,
        touch: bool = True,
        explain: bool = False,
        lexical_index: Literal["pool", "corpus"] = "pool",
        min_trust: TrustLevel | None = None,
        as_of: float | None = None,
        sanitize_query: bool = False,
        entity: str | None = None,
        context: int = 0,
        exclude_tags: Iterable[str] = (),
        min_confidence: float | None = None,
        preset: str | None = None,
    ) -> list[tuple[Memory, float]] | list[tuple[Memory, float, dict[str, Any]]]:
        """Semantic (or hybrid) search with optional metadata filters.

        ``preset`` names a set of the options below (:data:`RECALL_PRESETS`):
        ``"linked"`` also finds answers one link away from what the query
        matches, ``"confident"`` returns nothing unless the results are likely
        to answer it. It fills in only what is left out, so an option passed
        beside it wins. ``mode`` is ``"semantic"`` without either.

        ``type``/``min_importance``/``source`` match exactly (``source`` is the
        provenance string set at :meth:`remember` time); ``since``/``until`` are
        Unix timestamps bounding ``created_at`` (inclusive). ``tag`` is matched
        post-query against the memory's tag list.

        Ranking controls (hybrid mode unless noted):
          ``fusion="rrf"`` blends signals by Reciprocal Rank Fusion (scale-free)
          instead of the default weighted sum.
          ``diversity`` (0..1) re-selects results with Maximal Marginal Relevance:
          higher → more relevance, lower → more novelty. ``dedup_threshold``
          (e.g. 0.92) hard-drops a candidate whose cosine to an already-selected
          result exceeds it. Both also apply in semantic mode.
          ``min_cosine`` drops any candidate below an absolute cosine floor —
          a relevance gate that lets callers receive *nothing* rather than weak hits.

        ``touch=False`` skips the access-count / last_accessed bump (read-only
        recall — e.g. for evaluation). ``explain=True`` returns
        ``(Memory, score, breakdown)`` triples with per-signal contributions.

        ``include_expired`` keeps memories whose ``expires_at`` has passed
        (hidden by default, like superseded). ``reranker`` (per-call override of
        the store default) rescores the first-stage candidate pool with a
        stronger relevance model before the top-``k`` cut; its returned score
        replaces the blended score, and explain records the first-stage rank.

        ``min_trust`` keeps only memories whose provenance is at least that
        trusted (``"trusted"`` admits only trusted; ``"untrusted"`` admits
        everything). Old rows have no trust label and read as ``"trusted"``.

        ``lexical_index="corpus"`` (hybrid mode) also pulls candidates whose
        text contains the query's tokens into the pool before scoring — via
        Chroma's ``where_document``, so an exact-token match with a weak
        embedding is reachable at all. It costs a server-side scan per token.
        ``"pool"`` (default) scores lexical relevance only over the vector
        over-fetch pool, as before.

        ``as_of`` asks what was true at a past moment, using the memories'
        VALID-time interval (see :attr:`Memory.valid_from`). Two things follow
        from that, and both are deliberate:

        * Without ``as_of``, results are filtered to what is valid *now*, so a
          memory whose ``valid_until`` has passed drops out of ordinary recall.
          Rows that never set the fields are unbounded and so always pass.
        * With ``as_of``, superseded memories are admitted before the validity
          filter runs. A memory that has since been replaced is exactly what
          "what was true then" should return, and hiding it would make ``as_of``
          answer with today's beliefs wearing a past timestamp. Memories with no
          interval recorded are unbounded, so they still pass — this is
          best-effort over whatever validity data was actually written.

        This is valid time, not transaction time: :meth:`state_at` replays the
        journal to answer "as of when we *knew*".

        ``sanitize_query=True`` reduces an over-long query (a pasted prompt) to
        the question it contains before anything is embedded or tokenised; a
        query of 200 characters or fewer is untouched. With ``explain=True``
        the first hit's breakdown then carries a ``_query`` block saying what
        was searched for.

        ``entity`` keeps only memories recorded as mentioning that name,
        whatever its case (see :func:`~ai_houkai.memory_system.entities.entity_key`).
        ``weights=HybridWeights(entity=…)`` instead ranks up memories that share
        names with the query.

        ``context=N`` attaches up to N neighbouring chunks on each side of a hit
        that was filed by :meth:`ingest`. Results are then ``(Memory, score,
        extras)`` triples, with ``context_before``, ``context_after`` and
        ``chunk_index`` in *extras* beside any explain data. Neighbours obey the
        trust, expiry, validity and supersede filters, are not counted in ``k``
        and are not touched.

        ``exclude_tags`` drops memories with any of these tags, after they have
        served as a starting point for ``expand``.

        ``min_confidence`` (0..1) returns nothing at all when the results
        together are not that likely to answer the query, by
        :meth:`answer_confidence`. Unlike ``min_cosine`` it never drops single
        results: it is all of them or none.
        """
        if preset is not None:
            mode, expand, min_confidence = apply_preset(
                preset, mode=mode, expand=expand, min_confidence=min_confidence,
                answer_threshold=self.answer_threshold)
        mode = "semantic" if mode is None else mode
        cleaned: SanitizedQuery | None = None
        if sanitize_query:
            cleaned = _sanitize(query)
            query = cleaned.clean
        encodable(query, "query")
        encodable(source or "", "source")
        if min_importance is not None:
            finite(min_importance, "min_importance")
        _validate_choice(mode, RECALL_MODES, "mode")
        _validate_choice(fusion, FUSIONS, "fusion")
        _validate_choice(lexical_index, LEXICAL_INDEXES, "lexical_index")
        if min_trust is not None:
            _validate_choice(min_trust, TRUST_LEVELS, "min_trust")
        if as_of is not None and as_of < 0:
            raise ValueError("as_of must be >= 0")
        if type is not None:
            _validate_choice(type, MEMORY_TYPES, "type")
        if diversity is not None and not (0.0 <= diversity <= 1.0):
            raise ValueError("diversity must be in [0, 1]")
        if dedup_threshold is not None and not (0.0 <= dedup_threshold <= 1.0):
            raise ValueError("dedup_threshold must be in [0, 1]")
        if min_cosine is not None and not (-1.0 <= min_cosine <= 1.0):
            raise ValueError("min_cosine must be in [-1, 1]")
        if min_confidence is not None:
            check_confidence(min_confidence, "min_confidence")

        check_context(context)
        if expand is not None:
            _validate_choice(expand.score_by, ("hop", "query"), "expand.score_by")
        if isinstance(exclude_tags, str):
            raise ValueError("exclude_tags must be a list of tags")
        excluded = set(exclude_tags)

        t0 = time.perf_counter()
        self._metric_calls["recall"] += 1
        # Where the time went, by stage; see metrics().
        stages: dict[str, float] = {}
        lap_from = t0

        def lap(stage: str) -> None:
            nonlocal lap_from
            now = time.perf_counter()
            stages[stage] = stages.get(stage, 0.0) + (now - lap_from)
            lap_from = now

        # No count() round trip: Chroma clamps n_results to what exists and an
        # empty collection answers with no rows (the lost-index check below
        # tells that apart from a damaged index).
        if k <= 0:
            self._record_recall_latency(time.perf_counter() - t0)
            return []

        need_emb = diversity is not None or dedup_threshold is not None
        reranker = reranker if reranker is not None else self._reranker

        # The fast path (fetch exactly k) is only safe when NOTHING can drop or
        # reorder rows after the query. Every optional post-query filter has to
        # be listed here: one that is missing does not fail loudly, it silently
        # returns fewer than k results, because the rows that would have
        # replaced the dropped ones were never fetched. `min_trust` and the
        # corpus-lexical union are both post-query and both belong in this
        # guard. The validity filter cannot be listed — it is always on — so
        # the fast path re-queries with overfetch on a shortfall below, which
        # also catches any future filter this list misses.
        no_post_filter = (
            mode == "semantic" and include_superseded and include_expired
            and tag is None and not need_emb and min_cosine is None
            and reranker is None and min_trust is None
            and lexical_index == "pool" and as_of is None and entity is None
            and not excluded
        )
        n_fetch = min(k if no_post_filter else max(k * overfetch, k), _MOST_ROWS)

        # A memory replaced since T is exactly what "what was true at T" should
        # return, so as_of admits superseded rows into the pool and lets the
        # validity filter below decide. Without this, as_of would answer with
        # today's beliefs wearing a past timestamp.
        pool_superseded = include_superseded or as_of is not None

        where = _build_where(type, min_importance, source, since, until)

        include = ["documents", "metadatas", "distances"]
        if need_emb:
            include = include + ["embeddings"]
        w = weights or self._hybrid_weights or HybridWeights()

        now_ts = time.time()
        validity_ts = now_ts if as_of is None else as_of
        about = None if entity is None else entity_key(self.entity_registry().canonical(entity))

        def admissible(mem: Memory) -> bool:
            # Lifecycle and provenance: may this memory be shown at all.
            return (
                (pool_superseded or not mem.superseded_by)
                and (min_trust is None
                     or trust_rank(mem.trust) <= TRUST_LEVELS.index(min_trust))
                and _is_valid_at(mem, validity_ts)
                and (include_expired or not mem.expires_at or mem.expires_at > now_ts)
            )

        def eligible(mem: Memory) -> bool:
            # All paths into the result set, including graph expansion, obey
            # the same scope, lifecycle and provenance filters.
            return (
                (type is None or mem.type == type)
                and (tag is None or tag in mem.tags)
                and (about is None or about in map(entity_key, mem.entities))
                and (min_importance is None or mem.importance >= min_importance)
                and (source is None or mem.source == source)
                and (since is None or mem.created_at >= since)
                and (until is None or mem.created_at <= until)
                and admissible(mem)
            )

        def score_pool(res: dict, expl: dict | None) -> list[tuple[Memory, float]]:
            if mode == "hybrid":
                rank = self._rrf_score if fusion == "rrf" else self._hybrid_score
                found = rank(res, query, tag, pool_superseded, weights, min_cosine, expl)
            else:
                found = self._semantic_filter(
                    res, tag, pool_superseded, w.polarity_weight, min_cosine, expl)
            # Post-filter so legacy rows without trust/validity/expiry keys
            # retain their defaults instead of disappearing in a DB filter.
            return [(mem, s) for mem, s in found if eligible(mem)]

        while True:
            res = self._vector_query(
                query_texts=[query],
                n_results=n_fetch,
                where=where,
                include=include,
            )

            # A nearest-neighbour query over a non-empty collection has
            # neighbours to return, so zero rows means either a where-clause
            # excluded everything or the vector index no longer covers the
            # stored text. Chroma does not raise on the latter — it answers
            # from an empty index — so without this check a collection whose
            # vector segment was lost reports "nothing matches" for every
            # query, which reads as data loss rather than as the repairable
            # index problem it is.
            lap("query")
            if not (res.get("ids") or [[]])[0] and self._vector_index_lost():
                raise VectorIndexError(
                    f"collection {self.collection_name!r} holds {self.collection.count()} "
                    f"memories but its vector index returned no candidates; "
                    f"the index is missing or out of sync — call "
                    f"rebuild_vectors() to rebuild it from the stored text"
                )

            # Full-corpus lexical recall — see _lexical_candidates.
            if lexical_index == "corpus" and mode == "hybrid":
                res = self._union_lexical(res, query, n_fetch, where, include)
                lap("lexical")

            expl: dict[str, dict] | None = {} if explain else None
            scored = score_pool(res, expl)
            lap("score")

            # Fast-path shortfall: the always-on validity filter can drop rows
            # the fetch-exactly-k guard cannot anticipate. When it does — and
            # unfetched rows remain — fall back to one overfetched pass rather
            # than silently returning fewer than k.
            # A short page means the query already returned every match, so
            # only a full page can hide more rows.
            if (no_post_filter and len(scored) < k
                    and len((res.get("ids") or [[]])[0]) >= n_fetch):
                no_post_filter = False
                n_fetch = min(max(k * overfetch, k), _MOST_ROWS)
                continue
            break

        if expand is not None and expand.cap > 0 and expand.score_by == "query":
            scored = self._nominate(res, query, scored, k, expand, score_pool, eligible,
                                    expl, need_emb)
            expand = None
            lap("expand")

        # Second-stage rerank over the surviving pool, before the top-k cut.
        if reranker is not None and scored:
            scored = self._apply_reranker(reranker, query, scored, expl)
            lap("rerank")

        emb_by_id = self._emb_map(res) if need_emb else {}

        # Graph expansion with rerank=True: merge expanded neighbours into the
        # candidate pool BEFORE selection so they pass the same min_cosine gate,
        # dedup, MMR diversity and top-k cut as primary hits — rather than being
        # appended after the cut (rerank=False), where they could inject
        # near-duplicates or overflow k.
        if expand is not None and expand.cap > 0 and expand.rerank:
            # Pre-seed the visited set with the WHOLE scored pool (not just the
            # top-k frontier) so expansion never re-reaches — and clobbers the
            # explain entry of — a candidate that is already scored below k.
            # With ``lift`` only the frontier is shielded, and a pool row that is
            # reached competes with the better of its two scores.
            pool = {mem.id: score for mem, score in scored}
            reached: dict[str, dict] | None = {} if explain else None
            extra = self._collect_expansion(
                scored[:k], expand, pool_superseded, reached,
                seen_ids=None if expand.lift else set(pool), eligible=eligible)
            if extra:
                # Expanded nodes carry an absolute hop score (~spec.score) tuned
                # to the weighted [0,1] scale; RRF scores live near 1/rrf_k, so
                # a raw 0.70 would bury every primary hit. Express the hop score
                # as a fraction of the strongest primary so it competes on the
                # pool's own scale regardless of fusion mode.
                top = max((s for _, s in scored), default=1.0)
                extra = [(m, min(1.0, max(0.0, hs)) * top) for m, hs in extra]
                extra = [(m, s) for m, s in extra if m.id not in pool or s > pool[m.id]]
                raised = {m.id for m, _ in extra}
                scored = [(m, s) for m, s in scored if m.id not in raised]
                if expl is not None and reached is not None:
                    expl.update((i, {**expl.get(i, {}), **reached[i]}) for i in raised)
                if need_emb:
                    # MMR/dedup need embeddings; fetch the expanded nodes' stored
                    # vectors and drop any we can't resolve so they cannot slip
                    # past the dedup gate with a free (0.0) novelty penalty.
                    fetched = self._emb_for_ids([m.id for m, _ in extra])
                    emb_by_id.update(fetched)
                    extra = [(m, s) for m, s in extra if m.id in emb_by_id]
                if extra:
                    scored = scored + extra
                    scored.sort(key=lambda x: x[1], reverse=True)
            lap("expand")

        seeds = scored[:k]
        if excluded:
            scored = [(m, s) for m, s in scored if excluded.isdisjoint(m.tags)]

        if need_emb:
            out = self._mmr_select(
                scored, k, emb_by_id, diversity, dedup_threshold)
        else:
            out = scored[:k]
        lap("select")

        # Before the results are touched or expanded: declined ones were not used.
        if min_confidence is not None and out:
            if self.answer_confidence(query, out).confidence < min_confidence:
                out, seeds = [], []
            lap("confidence")

        if touch and out:
            self._touch_many([mem for mem, _ in out])
            self._note_corecall([mem for mem, _ in out])
            lap("touch")

        # Expand via outgoing links (rerank=False): appended after the top-k
        # cut without relevance scoring; eligibility filters still apply.
        if expand is not None and expand.cap > 0 and not expand.rerank:
            if excluded:
                extra = self._collect_expansion(
                    seeds, expand, pool_superseded, expl, eligible=eligible,
                    seen_ids={mem.id for mem, _ in out})
                out = out + [(m, s) for m, s in extra if excluded.isdisjoint(m.tags)]
            else:
                out = self._expand_links(out, expand, pool_superseded, expl,
                                         eligible=eligible)
        if expand is not None and expand.cap > 0 and not expand.rerank:
            lap("expand")
        around = (self._neighbour_context([m for m, _ in out], context, admissible)
                  if context else {})
        if context:
            lap("context")

        self._record_recall_latency(time.perf_counter() - t0, stages)
        if explain or context:
            rows = [(mem, score, {**(expl.get(mem.id, {}) if expl else {}),
                                  **around.get(mem.id, {})})
                    for mem, score in out]
            if explain and cleaned is not None and rows:
                rows[0][2]["_query"] = cleaned.to_dict()
            return rows
        return out

    def _lexical_candidates(
        self,
        query: str,
        limit: int,
        where: dict | None,
    ) -> list[str]:
        """Ids whose text contains any query token, honouring *where*.

        ``where_document`` is a substring match, not a tokenised inverted index:
        Chroma scans the collection server-side (measured ~4.5 ms at 25k rows,
        growing linearly). That is the deliberate trade for having no second
        database — the BM25 *scoring* already happens pool-relative, so all this
        stage owes is reachability. One request per token, capped, because
        Chroma's ``$contains`` takes a single string.
        """
        tokens = sorted({t for t in _tokenize(query) if len(t) >= 3},
                        key=len, reverse=True)[:_LEXICAL_MAX_TOKENS]
        if not tokens:
            return []
        seen: list[str] = []
        found: set[str] = set()
        for token in tokens:
            clause = {"$contains": token}
            try:
                res = self.collection.get(
                    where=where, where_document=clause, include=[],
                    limit=limit,
                )
            except Exception:  # noqa: BLE001 — a lexical bonus is never worth a 500
                continue
            for mid in res["ids"]:
                if mid not in found:
                    found.add(mid)
                    seen.append(mid)
            if len(seen) >= limit:
                break
        return seen[:limit]

    def _union_lexical(
        self,
        res: dict,
        query: str,
        n_fetch: int,
        where: dict | None,
        include: list[str],
    ) -> dict:
        """Merge full-corpus lexical hits into a Chroma query result.

        The vector over-fetch pool is chosen by embedding distance alone, so a
        memory carrying the query's exact tokens but embedding weakly never
        enters it — and therefore can never be surfaced by the BM25 term. This
        pulls those candidates in with Chroma's own ``where_document`` filter,
        which scans the whole collection server-side, and lets the existing
        pool-relative BM25 do the scoring.

        Candidates are appended with their *real* cosine distance, computed here
        against the query vector. Fabricating one was tempting and wrong in both
        directions: a neutral value invents vector evidence the candidate never
        earned, and a worst-case value (-1 similarity × the 0.55 cosine weight)
        buries it below anything the 0.20 lexical weight could recover, making
        the channel decorative.
        """
        existing = set(res["ids"][0])
        extra = [i for i in self._lexical_candidates(query, n_fetch, where)
                 if i not in existing]
        if not extra:
            return res

        get_include = [c for c in include if c != "distances"]
        if "embeddings" not in get_include:
            get_include = get_include + ["embeddings"]
        fetched = self.collection.get(ids=extra, include=get_include)
        if not fetched["ids"]:
            return res

        # The vector the query itself used (from the query-embedding cache),
        # so the newcomers are scored on the same scale without a second
        # embedding request.
        try:
            query_vec = list(self._query_embedding(query))
        except Exception:  # noqa: BLE001 — a lexical bonus is never worth a 500
            return res
        fetched_embs = fetched.get("embeddings")

        # Rebuilt from an explicit key list rather than by sniffing the value
        # types. Chroma hands `embeddings` back as a numpy array, not a list, so
        # an `isinstance(value[0], list)` filter silently dropped the key — and
        # with it every vector in the pool, leaving MMR and dedup with nothing
        # to compare and no error to report.
        merged: dict[str, list] = {}
        for key in _QUERY_RESULT_KEYS:
            value = res.get(key)
            if value is None or len(value) == 0:
                continue
            merged[key] = [list(value[0])]
        for pos, mid in enumerate(fetched["ids"]):
            merged["ids"][0].append(mid)
            if "documents" in merged:
                merged["documents"][0].append(fetched["documents"][pos])
            if "metadatas" in merged:
                merged["metadatas"][0].append(fetched["metadatas"][pos])
            emb = None
            if fetched_embs is not None and len(fetched_embs) > pos:
                emb = list(fetched_embs[pos])
            if "distances" in merged:
                # Chroma's cosine distance is 1 - similarity. A row with no
                # stored vector gets the neutral 1.0 rather than a fabricated
                # extreme.
                sim = _cosine_sim(query_vec, emb) if emb else 0.0
                merged["distances"][0].append(1.0 - sim)
            if "embeddings" in merged:
                merged["embeddings"][0].append(emb)
        return merged

    @staticmethod
    def _emb_map(res: dict) -> dict[str, list[float]]:
        """Build {id: embedding} from a Chroma query result (when embeddings
        were requested)."""
        raw = res.get("embeddings")
        if raw is None:
            return {}
        ids = res["ids"][0]
        embs = raw[0]
        # A row can carry no vector (the lexical union appends whatever the
        # backend hands back). Omit it rather than storing None: every consumer
        # already treats a missing id as "no embedding", while a None would turn
        # into a TypeError the moment it was measured.
        return {ids[i]: list(embs[i]) for i in range(len(ids))
                if i < len(embs) and embs[i] is not None}

    # Messages Chroma raises (unwrapped) from a nearest-neighbour query when the
    # vector segment on disk is missing or corrupted rather than merely empty.
    _INDEX_FAILURE_MARKERS = ("hnsw segment", "Nothing found on disk",
                              "Error finding id")

    def _vector_query(self, **kwargs: Any) -> dict[str, Any]:
        """``collection.query`` with an unreadable index reported as
        :class:`VectorIndexError`, like the empty-result case below. A missing
        segment ("Error creating hnsw segment reader: Nothing found on disk")
        or a truncated one ("Error finding id") used to escape as Chroma's
        internal error, which callers could only recognise by string-matching."""
        texts = kwargs.get("query_texts")
        if texts is not None and len(texts) == 1 and getattr(self, "_chroma_ef", None) is not None:
            # Embed through the shared cache instead of letting Chroma embed
            # the same text again for every collection (and every refetch).
            kwargs = dict(kwargs)
            kwargs.pop("query_texts")
            kwargs["query_embeddings"] = [self._query_embedding(texts[0])]
        self._refresh_index()
        try:
            with self._index_in_use():
                return _without_deleted(self.collection.query(**kwargs))
        except Exception as e:  # noqa: BLE001 — re-raised unless it is the index
            if any(m in str(e) for m in self._INDEX_FAILURE_MARKERS):
                raise VectorIndexError(
                    f"collection {self.collection_name!r}: its vector index is "
                    f"unreadable ({e}); call rebuild_vectors() to rebuild it "
                    f"from the stored text") from e
            raise

    def _query_embedding(self, text: str) -> list[float]:
        """The query-path embedding of *text*, cached across stores sharing
        this store's embedder."""
        return self._query_embeddings([text])[0]

    def _query_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        """:meth:`_query_embedding` for several texts, in one embedder call."""
        self._ensure_embedder_identity()
        return self._check_width(
            _cached_query_embeddings(self._embed_fn, self._chroma_ef, texts))

    def _embed_ahead(self, queries: Sequence[str]) -> None:
        """Put the vectors of *queries* in the cache. Touches nothing of the
        store, so it needs no lock; the recall itself checks them."""
        try:
            for query in queries:
                encodable(query, "query")
        except ValueError:
            return
        _cached_query_embeddings(self._embed_fn, self._chroma_ef, queries)

    def _document_vectors(self, texts: Sequence[str]) -> list[list[float]]:
        """*texts* embedded the way a write embeds them, in one call.

        For a write that also scans for conflicts: the same vectors serve both,
        so each text is paid for once.
        """
        self._ensure_embedder_identity()
        vectors = [[float(x) for x in v] for v in self._chroma_ef(input=list(texts))]
        if len(vectors) != len(texts):
            raise ValueError(f"the embedder returned {len(vectors)} vectors for "
                             f"{len(texts)} texts")
        return self._check_width(vectors)

    def _get_with_vectors(self, *, include: list[str], **kwargs: Any) -> dict[str, Any]:
        """``collection.get`` for a read that needs embeddings.

        Only the vector segment can be missing while the text is fine, so a
        failure here says something specific — the index needs rebuilding, not
        that the store is down. Raise that rather than letting Chroma's
        internal error reach the caller unlabelled.
        """
        self._refresh_index()
        try:
            with self._index_in_use():
                return self.collection.get(include=include, **kwargs)
        except Exception as exc:  # noqa: BLE001 — any backend failure here is the index
            raise VectorIndexError(
                f"could not read vectors from collection "
                f"{self.collection_name!r} ({exc}); the vector index is "
                f"missing or out of sync — call repair_vectors() if only "
                f"some memories lack one, or rebuild_vectors() to rebuild it "
                f"from the stored text"
            ) from exc

    def _emb_for_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Fetch stored embeddings for specific ids — used to run MMR / dedup
        over graph-expanded nodes that were not part of the query result and so
        carry no embedding from it."""
        if not ids:
            return {}
        res = self._get_with_vectors(ids=ids, include=["embeddings"])
        got = res.get("ids") or []
        embs = res.get("embeddings")
        if embs is None:
            return {}
        return {got[i]: list(embs[i]) for i in range(len(got)) if i < len(embs)}

    def _mmr_select(
        self,
        scored: list[tuple[Memory, float]],
        k: int,
        emb_by_id: dict[str, list[float]],
        diversity: float | None,
        dedup_threshold: float | None,
    ) -> list[tuple[Memory, float]]:
        """Re-select up to *k* results balancing relevance and novelty (MMR) and/or
        hard-dropping near-duplicates of already-selected results.

        ``diversity`` (λ): score = λ·relevance − (1−λ)·max_cosine_to_selected.
        ``dedup_threshold``: skip a candidate whose cosine to any selected
        result is ≥ the threshold. With neither set this is a plain top-k.
        """
        lam = diversity
        # Min-max normalize relevance to [0,1] so the MMR trade-off is on the
        # same scale as the cosine novelty penalty. Critical for RRF scores
        # (which live around 1/rrf_k ≈ 0.016, so without this the novelty term
        # would dominate and scramble the order); a harmless uniform rescale for
        # the already-[0,1] weighted scores.
        rel_vals = [s for _, s in scored]
        lo = min(rel_vals) if rel_vals else 0.0
        hi = max(rel_vals) if rel_vals else 1.0
        span = hi - lo

        def _rel(s: float) -> float:
            return (s - lo) / span if span > 1e-12 else 1.0

        selected: list[tuple[Memory, float]] = []
        pool = list(scored)
        # The similarity of each candidate to the nearest selected one, brought
        # up to date by one row of comparisons per selection.
        row_of: dict[str, int] = {}
        for mem, _ in pool:
            if emb_by_id.get(mem.id) is not None:
                row_of.setdefault(mem.id, len(row_of))
        similar_to = _similar_to([emb_by_id[mem_id] for mem_id in row_of])
        nearest: list[float] | None = None
        while pool and len(selected) < k:
            best_idx = -1
            best_val: float | None = None
            for idx, (mem, score) in enumerate(pool):
                row = row_of.get(mem.id)
                max_sim = nearest[row] if nearest is not None and row is not None else 0.0
                if (dedup_threshold is not None and nearest is not None and row is not None
                        and max_sim >= dedup_threshold):
                    continue
                if lam is not None:
                    val = lam * _rel(score) - (1.0 - lam) * max_sim
                else:
                    val = score
                if best_val is None or val > best_val:
                    best_val = val
                    best_idx = idx
            if best_idx < 0:
                break  # every remaining candidate was a near-duplicate
            mem, score = pool.pop(best_idx)
            selected.append((mem, score))
            row = row_of.get(mem.id)
            if row is not None and len(selected) < k:
                found = similar_to(row)
                nearest = found if nearest is None else list(map(max, nearest, found))
        return selected

    def _recency(self, mem: Memory, w: HybridWeights, now: float) -> float:
        basis = mem.created_at if w.recency_basis == "created" else mem.last_accessed
        age_d = max(0.0, (now - basis) / 86_400.0)
        return math.exp(-w.decay_rate * age_d)

    def _apply_reranker(
        self,
        reranker: "Reranker",
        query: str,
        scored: list[tuple[Memory, float]],
        explanations: dict | None,
    ) -> list[tuple[Memory, float]]:
        """Rescore the first-stage candidate pool with *reranker* and re-sort.

        The reranker returns one score per candidate (same order); that score
        replaces the blended first-stage score. In explain mode each memory's
        breakdown gains a ``rerank`` block recording the first-stage score/rank
        and the new score/rank, so the reordering stays auditable.
        """
        mems = [mem for mem, _ in scored]
        rer_scores = list(reranker(query, mems))
        if len(rer_scores) != len(mems):
            raise ValueError(
                f"reranker returned {len(rer_scores)} scores for "
                f"{len(mems)} candidate(s)"
            )
        reranked = [(mem, float(s)) for mem, s in zip(mems, rer_scores)]
        if explanations is not None:
            for first_rank, (mem, first_score) in enumerate(scored):
                entry = explanations.setdefault(mem.id, {})
                entry["rerank"] = {
                    "first_stage_score": round(first_score, 4),
                    "first_stage_rank": first_rank,
                }
        reranked.sort(key=lambda x: x[1], reverse=True)
        if explanations is not None:
            for new_rank, (mem, new_score) in enumerate(reranked):
                rr = explanations.setdefault(mem.id, {}).setdefault("rerank", {})
                rr["score"] = round(new_score, 4)
                rr["rank"] = new_rank
        return reranked

    def _semantic_filter(
        self,
        res: dict,
        tag: str | None,
        include_superseded: bool,
        polarity_weight: float = 0.0,
        min_cosine: float | None = None,
        explanations: dict | None = None,
    ) -> list[tuple[Memory, float]]:
        out: list[tuple[Memory, float]] = []
        for mid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0],
            res["metadatas"][0], res["distances"][0],
        ):
            mem = self._record(mid, doc, meta)
            if tag and tag not in mem.tags:
                continue
            if not include_superseded and mem.superseded_by:
                continue
            cosine = 1.0 - dist
            if min_cosine is not None and cosine < min_cosine:
                continue
            score = cosine + polarity_weight * mem.polarity
            if explanations is not None:
                explanations[mem.id] = {
                    "mode": "semantic", "cosine": round(cosine, 4),
                    "polarity": mem.polarity, "score": round(score, 4),
                }
            out.append((mem, score))
        if polarity_weight:
            out.sort(key=lambda x: x[1], reverse=True)
        return out

    def _hybrid_score(
        self,
        res: dict,
        query: str,
        tag: str | None,
        include_superseded: bool,
        weights: HybridWeights | None,
        min_cosine: float | None = None,
        explanations: dict | None = None,
    ) -> list[tuple[Memory, float]]:
        w = weights or self._hybrid_weights or HybridWeights()
        docs = res["documents"][0]
        bm25 = _bm25_score_pool(query, docs)
        now  = time.time()

        # When the query produces no lexical signal at all (e.g. a non-Latin or
        # all-stopword query that matches no document term), drop the lexical
        # weight and renormalise the remaining core weights so scores are not
        # artificially depressed and stay comparable.
        cw, lw, rw, iw = w.cosine, w.lexical, w.recency, w.importance
        if lw > 0 and not any(s > 0 for s in bm25):
            core = cw + lw + rw + iw
            # Only renormalise when other signals exist to absorb the lexical
            # weight; for a lexical-only config there is nothing to scale into,
            # so leave the weights untouched rather than zeroing them all.
            if core > lw:
                scale = core / (core - lw)
                cw, rw, iw, lw = cw * scale, rw * scale, iw * scale, 0.0

        candidates: list[tuple[Memory, float]] = []
        for i, (mid, doc, meta, dist) in enumerate(zip(
            res["ids"][0], res["documents"][0],
            res["metadatas"][0], res["distances"][0],
        )):
            mem = self._record(mid, doc, meta)
            if tag and tag not in mem.tags:
                continue
            if not include_superseded and mem.superseded_by:
                continue
            cosine  = 1.0 - dist
            if min_cosine is not None and cosine < min_cosine:
                continue
            lexical = bm25[i] if i < len(bm25) else 0.0
            recency = self._recency(mem, w, now)
            score   = (cw * cosine + lw * lexical
                       + rw * recency + iw * mem.importance
                       + w.polarity_weight * mem.polarity)
            if explanations is not None:
                explanations[mem.id] = {
                    "mode": "hybrid", "fusion": "weighted",
                    "cosine": round(cosine, 4), "lexical": round(lexical, 4),
                    "recency": round(recency, 4),
                    "importance": round(mem.importance, 4), "polarity": mem.polarity,
                    "weights": {"cosine": round(cw, 4), "lexical": round(lw, 4),
                                "recency": round(rw, 4), "importance": round(iw, 4),
                                "polarity": w.polarity_weight},
                    "score": round(score, 4),
                }
            candidates.append((mem, score))

        # Graph-proximity term: spread activation from the candidates' base
        # relevance over the intra-pool link graph, then add ``graph`` × the
        # normalised spread. Skipped entirely (byte-identical) when graph == 0
        # or the pool has no internal edges.
        if w.graph > 0:
            spread = self._graph_spread(candidates, damping=w.graph_damping,
                                        iters=w.graph_iters)
            if spread:
                rescored: list[tuple[Memory, float]] = []
                for mem, score in candidates:
                    g = spread.get(mem.id, 0.0)
                    new_score = score + w.graph * g
                    if explanations is not None and mem.id in explanations:
                        e = explanations[mem.id]
                        e["graph"] = round(g, 4)
                        e["weights"]["graph"] = round(w.graph, 4)
                        e["score"] = round(new_score, 4)
                    rescored.append((mem, new_score))
                candidates = rescored

        if w.entity > 0:
            overlap = self._entity_overlap(query, [mem for mem, _ in candidates])
            for i, (share, names) in enumerate(overlap):
                mem, score = candidates[i]
                candidates[i] = (mem, score + w.entity * share)
                if explanations is not None and mem.id in explanations:
                    e = explanations[mem.id]
                    e["entity"], e["entities"] = round(share, 4), names
                    e["weights"]["entity"] = round(w.entity, 4)
                    e["score"] = round(candidates[i][1], 4)

        if w.utility > 0:
            for i, (mem, score) in enumerate(candidates):
                lift = 2.0 * mem.utility - 1.0
                candidates[i] = (mem, score + w.utility * lift)
                if explanations is not None and mem.id in explanations:
                    e = explanations[mem.id]
                    e["utility"] = round(mem.utility, 4)
                    e["weights"]["utility"] = round(w.utility, 4)
                    e["score"] = round(candidates[i][1], 4)

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates

    @staticmethod
    def _utility_ranks(mems: list[Memory]) -> dict[str, tuple[int, int]]:
        """``{id: (sign, rank)}`` of the memories feedback speaks for (+1) or
        against (-1). Each side is ranked by itself, clearest first, so that
        the worst of the pool loses the most."""
        ranks: dict[str, tuple[int, int]] = {}
        for sign in (1, -1):
            lifts = {m.id: sign * (m.utility - 0.5) for m in mems}
            order = sorted((v for v in lifts.values() if v > 0), reverse=True)
            ranks.update((i, (sign, order.index(v))) for i, v in lifts.items() if v > 0)
        return ranks

    def _entity_overlap(self, query: str,
                        mems: list[Memory]) -> list[tuple[float, list[str]]]:
        """Per memory, how much of the query's names it mentions; empty when
        the query names nothing the pool mentions."""
        wanted = self._entities_of(query, query=True)
        overlap = idf_overlap(wanted, [m.entities for m in mems]) if wanted else []
        return overlap if any(share for share, _ in overlap) else []

    def _rrf_score(
        self,
        res: dict,
        query: str,
        tag: str | None,
        include_superseded: bool,
        weights: HybridWeights | None,
        min_cosine: float | None = None,
        explanations: dict | None = None,
        rrf_k: int = 60,
    ) -> list[tuple[Memory, float]]:
        """Reciprocal Rank Fusion of the hybrid signals.

        Each signal (cosine, lexical, recency, importance) ranks the candidate
        pool independently; the fused score is ``Σ weight_s / (rrf_k + rank_s)``.
        Because it consumes only ordinal ranks it is scale-free — immune to the
        BM25 pool-normalisation magnitude and the cosine-vs-lexical scale
        mismatch that the weighted blend mixes. Polarity stays a tiny additive
        nudge. (Ranks are pool-relative, so scores are comparable across queries
        only for identically-pooled fan-outs, not arbitrary recalls.)
        """
        w = weights or self._hybrid_weights or HybridWeights()
        ids   = res["ids"][0]
        docs  = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        bm25  = _bm25_score_pool(query, docs)
        now   = time.time()

        rows: list[dict[str, Any]] = []
        for i in range(len(ids)):
            mem = self._record(ids[i], docs[i], metas[i])
            if tag and tag not in mem.tags:
                continue
            if not include_superseded and mem.superseded_by:
                continue
            cosine = 1.0 - dists[i]
            if min_cosine is not None and cosine < min_cosine:
                continue
            rows.append({
                "mem": mem, "cosine": cosine,
                "lexical": bm25[i] if i < len(bm25) else 0.0,
                "recency": self._recency(mem, w, now),
                "importance": mem.importance,
            })
        if not rows:
            return []

        n = len(rows)
        # Graph-proximity signal (rank-transformed like the others so it stays
        # scale-free): spread activation over the intra-pool link graph seeded
        # by cosine relevance. Only added when graph > 0 and the pool actually
        # has internal edges.
        signals = [
            ("cosine", w.cosine), ("lexical", w.lexical),
            ("recency", w.recency), ("importance", w.importance),
        ]
        if w.graph > 0:
            spread = self._graph_spread([(r["mem"], r["cosine"]) for r in rows],
                                        damping=w.graph_damping, iters=w.graph_iters)
            for r in rows:
                r["graph"] = spread.get(r["mem"].id, 0.0)
            if any(r["graph"] > 0 for r in rows):
                signals.append(("graph", w.graph))
        if w.entity > 0:
            overlap = self._entity_overlap(query, [r["mem"] for r in rows])
            for r, (share, names) in zip(rows, overlap):
                r["entity"], r["entities"] = share, names
            if overlap:
                signals.append(("entity", w.entity))
        ranks: dict[str, list[int]] = {}
        for name, wt in signals:
            if wt <= 0:
                continue
            order = sorted(range(n), key=lambda j: rows[j][name], reverse=True)
            r = [0] * n
            for pos, j in enumerate(order):
                r[j] = pos
            ranks[name] = r

        rated = self._utility_ranks([r["mem"] for r in rows]) if w.utility > 0 else {}
        out: list[tuple[Memory, float]] = []
        for i, row in enumerate(rows):
            mem = row["mem"]
            score = 0.0
            contrib: dict[str, Any] = {}
            for name, wt in signals:
                if wt <= 0:
                    continue
                part = wt / (rrf_k + ranks[name][i])
                score += part
                contrib[name] = {"rank": ranks[name][i], "contribution": round(part, 6)}
            if mem.id in rated:
                sign, rank = rated[mem.id]
                part = sign * w.utility / (rrf_k + rank)
                score += part
                contrib["utility"] = {"rank": rank, "contribution": round(part, 6)}
            score += w.polarity_weight * mem.polarity / (rrf_k + 1)
            if explanations is not None:
                explanations[mem.id] = {
                    "mode": "hybrid", "fusion": "rrf", "rrf_k": rrf_k,
                    "polarity": mem.polarity, "signals": contrib,
                    "score": round(score, 6),
                }
            out.append((mem, score))
        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def _collect_expansion(
        self,
        out: list[tuple[Memory, float]],
        spec: ExpandSpec,
        include_superseded: bool,
        explanations: dict | None = None,
        *,
        seen_ids: set[str] | None = None,
        eligible: Callable[[Memory], bool] | None = None,
    ) -> list[tuple[Memory, float]]:
        """Breadth-first graph expansion honouring ``spec.depth`` (multi-hop) with
        a per-hop ``spec.decay`` applied to ``spec.score``. Returns only the
        newly-reached ``(memory, score)`` neighbours (not concatenated with
        *out*), so the caller decides whether to append them (``rerank=False``)
        or merge them into the scoring pool (``rerank=True``).

        ``seen_ids`` pre-populates the visited set: nodes in it are never
        re-reached (so their existing explain entries are left intact). The BFS
        still fans out from *out* — pass a superset of *out* to expand from the
        top-k while shielding the rest of an already-scored pool.
        """
        seen = set(seen_ids) if seen_ids is not None else set()
        seen |= {m.id for m, _ in out}
        extra: list[tuple[Memory, float]] = []
        added = 0
        frontier = [m for m, _ in out]
        for hop in range(1, spec.depth + 1):
            if added >= spec.cap or not frontier:
                break
            hop_score = spec.score * (spec.decay ** (hop - 1))
            next_frontier: list[Memory] = []
            targets = list(dict.fromkeys(
                lnk.to for src in frontier for lnk in src.links
                if lnk.rel in spec.rels and lnk.to not in seen))
            # Read ahead in blocks: usually one, yet a hub with a thousand links
            # is not loaded whole to keep the first few.
            block, read, near = max(4 * spec.cap, 32), 0, {}
            for src in frontier:
                if added >= spec.cap:
                    break
                for lnk in src.links:
                    if lnk.rel not in spec.rels:
                        continue
                    if lnk.to in seen:
                        continue
                    while lnk.to not in near and read < len(targets):
                        part = targets[read:read + block]
                        got = self.get_many(part)
                        near.update((i, got.get(i)) for i in part)
                        read += block
                    nb = near.get(lnk.to)
                    if nb is None:
                        continue
                    if not include_superseded and nb.superseded_by:
                        continue
                    seen.add(lnk.to)
                    if eligible is not None and not eligible(nb):
                        continue
                    extra.append((nb, hop_score))
                    if explanations is not None:
                        explanations[nb.id] = {
                            "source": "graph_expansion", "rel": lnk.rel,
                            "hop": hop, "score": round(hop_score, 4),
                        }
                    next_frontier.append(nb)
                    added += 1
                    if added >= spec.cap:
                        break
            frontier = next_frontier
        return extra

    def _nominate(
        self, res: dict, query: str, scored: list[tuple[Memory, float]], k: int,
        spec: ExpandSpec, score_pool: Callable[..., list[tuple[Memory, float]]],
        eligible: Callable[[Memory], bool], explanations: dict | None, need_emb: bool,
    ) -> list[tuple[Memory, float]]:
        """Pool plus the rows linked from its best *k*, each on its own merit.

        Linked rows join the query's result as if the vector search had
        returned them, and everything is scored together. They keep
        ``spec.score`` of what they earn (times ``spec.decay`` per further hop),
        and only the best ``spec.cap`` stay. *res* gains their rows.
        """
        found: dict[str, tuple[int, str]] = {}
        in_pool = {mem.id for mem, _ in scored}
        frontier = [mem for mem, _ in scored[:k]]
        for hop in range(1, spec.depth + 1):
            fresh = {lnk.to: lnk.rel for mem in frontier for lnk in mem.links
                     if lnk.rel in spec.rels and lnk.to not in in_pool
                     and lnk.to not in found}
            if not fresh:
                break
            got = self.collection.get(ids=list(fresh), include=["documents", "metadatas"])
            frontier = [m for m in map(self._record, got["ids"], got["documents"],
                                       got["metadatas"]) if eligible(m)]
            found.update((m.id, (hop, fresh[m.id])) for m in frontier)
        rows = self._get_with_vectors(
            ids=list(found), include=["documents", "metadatas", "embeddings"]) if found else {}
        if not rows or rows.get("embeddings") is None:
            return scored
        vectors = {mid: list(v) for mid, v in zip(rows["ids"], rows["embeddings"])
                   if v is not None}
        target = self._query_embedding(query)
        # A row the search returned but a filter dropped is already in there.
        present = set(res["ids"][0])
        for mid, doc, meta in zip(rows["ids"], rows["documents"], rows["metadatas"]):
            if mid in present or mid not in vectors:
                continue
            res["ids"][0].append(mid)
            res["documents"][0].append(doc)
            res["metadatas"][0].append(meta)
            res["distances"][0].append(1.0 - _cosine_sim(target, vectors[mid]))
            if need_emb:
                res["embeddings"][0].append(vectors[mid])
        primary, nominated = [], []
        for mem, score in score_pool(res, explanations):
            if mem.id not in found:
                primary.append((mem, score))
                continue
            hop, rel = found[mem.id]
            score *= spec.score * spec.decay ** (hop - 1)
            nominated.append((mem, score))
            if explanations is not None:
                explanations[mem.id].update(source="graph_expansion", rel=rel, hop=hop,
                                            score=round(score, 4))
        merged = primary + nominated[:spec.cap]
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged

    def _expand_links(
        self,
        out: list[tuple[Memory, float]],
        spec: ExpandSpec,
        include_superseded: bool,
        explanations: dict | None = None,
        *,
        eligible: Callable[[Memory], bool] | None = None,
    ) -> list[tuple[Memory, float]]:
        """Append graph-expanded neighbours after the top-k cut (``rerank=False``)."""
        return out + self._collect_expansion(
            out, spec, include_superseded, explanations, eligible=eligible)

    def _graph_spread(
        self,
        scored: list[tuple[Memory, float]],
        *,
        damping: float = 0.5,
        iters: int = 3,
    ) -> dict[str, float]:
        """Personalised-PageRank-lite over the links *within* the candidate pool.

        Seeds activation from each candidate's (min-max normalised) base
        relevance and spreads it across intra-pool link edges — treated as
        undirected, so both a memory's outgoing links and their reverse are
        followed. Returns ``{id: spread}`` min-max normalised to ``[0, 1]``, or
        ``{}`` when the pool has no internal edges (letting the caller skip the
        graph term). Restricting the walk to the pool keeps it O(pool·links)
        with no full-store scan and no per-node :meth:`neighbors` call.
        """
        n = len(scored)
        if n == 0:
            return {}
        idx = {mem.id: i for i, (mem, _) in enumerate(scored)}
        vals = [s for _, s in scored]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        seed = [((v - lo) / span if span > 1e-12 else 1.0) for v in vals]
        ssum = sum(seed) or 1.0
        seed = [s / ssum for s in seed]

        adj: list[set[int]] = [set() for _ in range(n)]
        for mem, _ in scored:
            i = idx[mem.id]
            for lnk in mem.links:
                j = idx.get(lnk.to)
                if j is not None and j != i:
                    adj[i].add(j)
                    adj[j].add(i)
        if not any(adj):
            return {}

        activation = list(seed)
        for _ in range(max(1, iters)):
            nxt = [(1.0 - damping) * seed[i] for i in range(n)]
            for i in range(n):
                deg = len(adj[i])
                if deg == 0:
                    # Isolated node: keep its own mass (restart to itself).
                    nxt[i] += damping * activation[i]
                    continue
                share = damping * activation[i] / deg
                for j in adj[i]:
                    nxt[j] += share
            activation = nxt

        lo2, hi2 = min(activation), max(activation)
        span2 = hi2 - lo2
        if span2 <= 1e-12:
            return {}
        return {scored[i][0].id: (activation[i] - lo2) / span2 for i in range(n)}
