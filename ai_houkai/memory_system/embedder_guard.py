"""Keeping one collection in one vector space.

Records which embedder wrote a collection, refuses to mix another one in, and
reports whether the embedder and the vector index can be used at all.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .identity import (
    EmbedderMismatchError, EmbedderRecord, delete_record, find_moved_record, load_record,
    save_record,
)
from .models import _BULK

_log = logging.getLogger(__name__)


class EmbedderGuardMixin:
    """Embedder identity and index health, mixed into :class:`MemoryStore`."""

    @property
    def embedder_name(self) -> str:
        """Human-readable label for the embedding backend actually in use.

        ``embedding_model`` only describes the *default local* model; once an
        embedding_function is injected (or AI_HOUKAI_EMBEDDER is set) that name
        is misleading, and diagnostics must report the real backend — reading
        the wrong model name off a healthy-looking `doctor` is exactly how an
        embedder swap goes unnoticed until rankings degrade.
        """
        fn = self._embed_fn
        namer = getattr(fn, "name", None)
        if callable(namer):
            try:
                label = namer()
                if isinstance(label, str) and label:
                    return label
            except Exception:  # noqa: BLE001 — a label must never break a probe
                pass
        return getattr(fn, "__name__", None) or type(fn).__name__

    def _embedding_identity(self) -> str:
        """Name of the vector space this store's embeddings live in, as written
        to and checked against export headers. The local default keeps its
        historical label (`embedding_model`) so existing archives still match;
        an injected / env-selected embedder is identified by its own name —
        comparing the constructor default there would wave through vectors
        from a different model."""
        if self._embedder_label:
            return self._embedder_label
        return self.embedding_model if self._uses_local_default else self.embedder_name

    def _stored_vector_dim(self) -> int | None:
        """Width of one stored vector: 0 for an empty collection, ``None``
        when there are rows but their vectors cannot be read."""
        try:
            with self._index_in_use():
                got = self._whole.get(limit=1, include=["embeddings"])
        except Exception:  # noqa: BLE001 — a damaged index, reported elsewhere
            return None
        if not got.get("ids"):
            return 0
        embs = got.get("embeddings")
        return len(embs[0]) if embs is not None and len(embs) else None

    def _embedder_dim(self) -> int:
        """Width the configured embedder produces (0 when unreachable).
        Probed at most once per store object: a hosted embedder bills it."""
        cached = getattr(self, "_probed_dim", 0)
        if cached:
            return cached
        probe = self.probe_embedding()
        dim = int(probe.get("dim") or 0) if probe.get("ok") else 0
        if dim:
            self._probed_dim = dim
        return dim

    def _recorded_embedder(self, stored_dim: int | None = None) -> EmbedderRecord | None:
        """This collection's embedder record, following a moved store."""
        record = load_record(self.path, self.collection_name)
        if record is not None:
            return record
        if stored_dim is None:
            stored_dim = self._stored_vector_dim()
        if not stored_dim:
            return None  # an empty collection has nothing to inherit
        moved = find_moved_record(self.path, self.collection_name)
        # A record of another width describes some other store.
        return moved if moved is not None and moved.dimension == stored_dim else None

    def _names_agree(self, record: EmbedderRecord) -> bool:
        """True when both sides carry a model name and it is the same one."""
        return (self._identity_named and record.named
                and record.identity == self._embedding_identity())

    def _names_differ(self, record: EmbedderRecord) -> bool:
        return (self._identity_named and record.named
                and record.identity != self._embedding_identity())

    def embedder_status(self) -> dict[str, Any]:
        """Compare the configured embedder with the one that wrote this
        collection, without writing anything or raising.

        ``state`` is ``match``, ``mismatch`` or ``unknown`` (an empty
        collection, or one no record exists for). ``ok`` is false only for a
        mismatch.
        """
        stored = self._stored_vector_dim()
        record = self._recorded_embedder(stored)
        configured = self._embedding_identity()
        out: dict[str, Any] = {
            "ok": True, "state": "unknown", "configured": configured,
            "recorded": record.identity if record else None,
        }
        if record is None and not stored:
            return out
        expected = record.dimension if record is not None else stored
        dim = self._embedder_dim()
        differs = (record is not None and self._names_differ(record)) or bool(
            dim and expected and dim != expected)
        if differs:
            out["ok"], out["state"] = False, "mismatch"
        elif record is not None:
            out["state"] = "match"
        return out

    def _embedder_mismatch(self, recorded: str, recorded_dim: int,
                           dim: int) -> None:
        """Raise, or log when the operator has allowed the mismatch."""
        message = (
            f"collection {self.collection_name!r} was written with embedder "
            f"{recorded!r} (dimension {recorded_dim or 'unknown'}), but this "
            f"store is configured with {self._embedding_identity()!r}"
            f"{f' (dimension {dim})' if dim else ''}; their vectors are not "
            f"comparable. Reopen with the recorded embedder, or run `houkai "
            f"rebuild-vectors` to re-embed everything with the new one"
        )
        if not self._allow_embedder_mismatch:
            raise EmbedderMismatchError(message)
        _log.warning("%s (continuing: the mismatch is allowed)", message)

    def _ensure_embedder_identity(self) -> None:
        """Refuse to embed into, or query, vectors from another model.

        Runs before the first operation that embeds, never in the
        constructor, so merely opening a store writes no sidecar.
        """
        if getattr(self, "_identity_checked", True):
            return
        record = load_record(self.path, self.collection_name)
        if record is not None and self._names_agree(record):
            # No probe: the first real embedding confirms the width.
            self._identity_record = record
            self._identity_checked = True
            return
        stored = self._stored_vector_dim()
        if record is None:
            if stored == 0:
                return  # empty: recorded after the first successful write
            record = self._recorded_embedder(stored)
            adopted = record is not None
        else:
            adopted = False
        if record is None and stored is None:
            return  # vectors unreadable: let the query path say so
        dim = self._embedder_dim()
        if record is not None:
            if self._names_differ(record) or (dim and dim != record.dimension):
                self._embedder_mismatch(record.identity, record.dimension, dim)
                self._identity_checked = True
                return
            if adopted and not self.read_only:
                save_record(self.path, self.collection_name, record)
        else:
            if dim and dim != stored:
                self._embedder_mismatch("unrecorded", stored, dim)
                self._identity_checked = True
                return
            if not dim:
                return  # embedder unreachable: the operation itself will fail
            record = EmbedderRecord(self._embedding_identity(), stored,
                                    self._identity_named)
            if self.read_only:
                self._identity_record, self._identity_checked = record, True
                return
            save_record(self.path, self.collection_name, record)
            _log.info("collection %r has no embedder record; adopted %r "
                      "(dimension %d)", self.collection_name,
                      record.identity, stored)
        self._identity_record = record
        self._identity_checked = True

    def _record_embedder_identity(self, *, rewrite: bool = False) -> None:
        """Record the configured embedder after a successful write."""
        if self._identity_checked and not rewrite:
            return
        dim = self._stored_vector_dim()
        if not dim:
            if rewrite:
                # Rebuilt empty: the old record describes nothing any more.
                delete_record(self.path, self.collection_name)
                self._identity_record, self._identity_checked = None, False
            return
        record = EmbedderRecord(self._embedding_identity(), dim,
                                self._identity_named)
        save_record(self.path, self.collection_name, record)
        self._identity_record = record
        self._identity_checked = True

    @contextmanager
    def _embeds(self) -> Iterator[None]:
        """Guard one write that produces vectors.

        Every ``collection.add``/``upsert``/``update(documents=…)`` runs
        inside this block; tests/test_embedder_identity.py enumerates them.
        """
        self._ensure_embedder_identity()
        try:
            with self._writing():
                yield
        except Exception as exc:
            record = getattr(self, "_identity_record", None)
            if (record is not None and not self._allow_embedder_mismatch
                    and "dimension" in str(exc)):
                # Same model name, different width: the model behind the name
                # changed. Only the embedding itself could reveal that.
                raise EmbedderMismatchError(
                    f"embedder {self._embedding_identity()!r} no longer "
                    f"produces the {record.dimension}-dimension vectors "
                    f"collection {self.collection_name!r} was written with "
                    f"({exc}); run `houkai rebuild-vectors`") from exc
            raise
        if getattr(self, "_identity_checked", True) is False:
            self._record_embedder_identity()

    def _store_embedding_dim(self) -> int:
        """Dimension of this store's vectors (0 when unknown).

        Read from a stored vector when there is one; otherwise from embedding
        a probe text, remembered per store — the embedder does not change
        under a store, and with a hosted embedder each probe is a paid
        request (an import into an empty store made two every time)."""
        return self._stored_vector_dim() or self._embedder_dim()

    def probe_embedding(
        self, text: str = "ai-houkai health probe"
    ) -> dict[str, Any]:
        """Actively embed a short probe string to confirm the embedding backend
        is reachable, and report its output dimension + latency.

        The embedding function is otherwise only invoked lazily on the first
        real write/recall, so a misconfigured model or unreachable provider
        would surface much later; this forces the check now.
        """
        t0 = time.perf_counter()
        try:
            vec = self._embed_fn([text])[0]
        except Exception as exc:  # noqa: BLE001 — surface any backend failure
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {
            "ok": True,
            "dim": len(vec),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def _probe_within(self, deadline: float) -> dict[str, Any]:
        """:meth:`probe_embedding`, given up on after *deadline* seconds.

        An embedder that never answers cannot be interrupted, so the probe runs
        on a thread of its own and at most one is ever in flight: while it is,
        later callers wait only for what is left of its deadline, which is
        nothing once that has passed.
        """
        with self._readiness_lock:
            inflight = self._probe_inflight
            if inflight is None or not inflight[0].is_alive():
                box: dict[str, Any] = {}
                thread = threading.Thread(
                    target=lambda: box.update(result=self.probe_embedding()),
                    name="ai-houkai-probe", daemon=True)
                inflight = self._probe_inflight = (thread, box, time.monotonic())
                thread.start()
        thread, box, started = inflight
        thread.join(max(0.0, deadline - (time.monotonic() - started)))
        if "result" in box:
            return box["result"]
        return {"ok": False,
                "error": f"TimeoutError: no answer from the embedder within {deadline:g}s"}

    def readiness(self, *, cache_ttl: float = 0.0, deadline: float | None = None,
                  failure_ttl: float = 0.0) -> dict[str, Any]:
        """Readiness probe: is the store reachable and the embedder working?

        Returns ``{"ready": bool, "checks": {...}}`` where each check carries its
        own ``ok`` flag. Unlike a liveness check this exercises the real
        dependencies (backend count + an actual embed), so orchestrators can
        distinguish "process up" from "able to serve requests".

        ``cache_ttl`` (seconds) memoises a **ready** result so a frequently
        polled readiness endpoint does not issue one embedding call per request
        (which, for a billed/rate-limited remote embedder, is a cost/DoS
        hazard). ``failure_ttl`` does the same for a not-ready result; at its
        default of 0 those are never cached, so recovery is detected on the
        very next probe.

        ``deadline`` (seconds) bounds the wait for the embedder: one that has
        not answered by then is reported as not ok instead of holding the
        caller. ``None`` waits for as long as the embedder takes.
        """
        if cache_ttl > 0 or failure_ttl > 0:
            with self._readiness_lock:
                cached = self._readiness_cache
            if cached is not None:
                ts, result = cached
                ttl = cache_ttl if result.get("ready") else failure_ttl
                if (time.time() - ts) < ttl:
                    return result
        checks: dict[str, Any] = {}
        try:
            checks["store"] = {"ok": True, "count": self.count()}
        except Exception as exc:  # noqa: BLE001
            checks["store"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        checks["embedder"] = (self.probe_embedding() if deadline is None
                              else self._probe_within(deadline))
        if checks["embedder"].get("ok"):
            self._probed_dim = int(checks["embedder"].get("dim") or 0)
        try:
            checks["embedder_identity"] = self.embedder_status()
        except Exception as exc:  # noqa: BLE001
            checks["embedder_identity"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        ready = all(bool(c.get("ok")) for c in checks.values())
        result = {"ready": ready, "checks": checks}
        if (cache_ttl > 0 and ready) or (failure_ttl > 0 and not ready):
            with self._readiness_lock:
                self._readiness_cache = (time.time(), result)
        return result

    def vector_index_ok(self) -> bool:
        """True when this collection's vector index can still answer queries.

        A collection that lost its vector segment counts and lists its
        memories exactly as before, so asking is the only cheap way to learn
        that :meth:`recall` would raise :class:`VectorIndexError` before
        putting a query to it — which is what makes a sweep over many
        collections possible without re-embedding the healthy ones. An empty
        collection is healthy: there is nothing to index.
        """
        return not self._vector_index_lost()

    def unindexed(self) -> list[str]:
        """Ids of memories whose vector is missing: no recall can find them,
        while they count and list as before.

        Earlier versions could leave rows out when several processes used one
        store at a time; so can a process killed while it saves the index.
        :meth:`repair_vectors` puts them back. Reads every vector once.
        """
        self._whole_store_only("unindexed")
        self._refresh_index()
        found: list[str] = []
        ids = self._whole.get(include=[])["ids"]
        parts = [ids[i:i + _BULK] for i in range(0, len(ids), _BULK)]
        while parts:
            part = parts.pop()
            try:
                with self._index_in_use():
                    res = self._whole.get(ids=part, include=["embeddings"])
                vectors = res["embeddings"]
                if vectors is not None and len(vectors) == len(res["ids"]):
                    continue
            except Exception:  # noqa: BLE001 — one missing vector fails the whole read
                pass
            if len(part) > 1:
                parts += [part[:len(part) // 2], part[len(part) // 2:]]
            elif self.get(part[0]) is not None:  # not deleted since
                found += part
        return found

    def _check_width(self, vectors: list[list[float]]) -> list[list[float]]:
        record = getattr(self, "_identity_record", None)
        if record is not None and not self._allow_embedder_mismatch:
            for vec in vectors:
                if len(vec) != record.dimension:
                    self._embedder_mismatch(record.identity, record.dimension, len(vec))
        return vectors

    def _vector_index_lost(self) -> bool:
        """True when the collection holds text but has no readable vectors —
        the signature of a vector segment that went missing.

        Only consulted after a query came back empty, so it costs nothing on
        the path that found results. Asking for one row's embedding is
        deliberately not a second nearest-neighbour query: it needs no
        embedding of the query text, and it distinguishes a where-clause that
        legitimately matched nothing (the row comes back) from an index that
        can no longer match anything (the read fails, or answers with no
        vector at all).
        """
        try:
            with self._index_in_use():
                probe = self._whole.get(limit=1, include=["embeddings"])
        except Exception:  # noqa: BLE001 — an unreadable vector segment is the answer
            return True
        if not probe.get("ids"):
            return False  # an empty store, not a damaged one (no count() needed)
        embeddings = probe.get("embeddings")
        return embeddings is None or len(embeddings) == 0
