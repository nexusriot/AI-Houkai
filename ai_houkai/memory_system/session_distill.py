"""Facts from each finished session, without being asked (``[hooks] distill``).

Three steps, so that a slow model never keeps anyone waiting:

1. The session-end hook queues a ``distill`` job naming the transcript.
2. A background process asks the model for facts (:func:`extract_waiting`). It
   opens no store and holds no lock a server or the drain needs, and it queues
   what it found as a ``facts`` job.
3. Whichever process owns the store files that job (:func:`file_facts`): it
   routes each fact and either writes a plan to review or applies it.

A session that is resumed ends again, so how far each one was read is kept, and
only what was said since is read the next time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection

from ai_houkai import spool
from ai_houkai.privacy import redact_pii
from ai_houkai.sidecar import exclusive_lock, write_json
from ai_houkai.transcripts import normalize_transcript

from .distill import extract_facts

if TYPE_CHECKING:
    from ai_houkai.llm import LLM

    from .store import MemoryStore

log = logging.getLogger(__name__)

READ_TTL_DAYS = 180.0        # how long it is remembered how far a session was read


@dataclass
class ExtractResult:
    sessions: int = 0        # conversations read
    facts: int = 0           # found in them, before the store has seen any
    queued: int = 0          # jobs left for the store
    failed: int = 0          # jobs given up on
    errors: list[str] = field(default_factory=list)
    skipped: bool = False    # another process is at it


def _load_read(path: Path) -> dict[str, dict[str, float]]:
    """How many turns of each session were read. Unusable means none: reading
    one again proposes what is known already, which is dropped."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cutoff = time.time() - READ_TTL_DAYS * 86400
        return {str(k): {"turns": int(v["turns"]), "at": float(v["at"])}
                for k, v in raw.items() if float(v["at"]) >= cutoff}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def extract_waiting(store_path: str | Path, collection: str, get_model: Callable[[], "LLM"], *,
                    privacy: str = "off",
                    pii_kinds: Collection[str] | None = None) -> ExtractResult:
    """Ask the model about every session that waits, and queue the facts.

    *get_model* is called once, and only when something waits; what it raises
    is the setup's fault and not a job's, so it is passed on and the queue is
    left as it was. With *privacy* ``redact`` personal data is taken out before
    the model sees the conversation.
    """
    result = ExtractResult()
    base = spool.spool_dir(store_path, collection)
    if not spool.waiting_sessions(store_path, collection):
        return result
    with exclusive_lock(base / "distill.lock", blocking=False) as held:
        if not held:
            result.skipped = True
            return result
        model = get_model()
        read_path = base / "distilled.json"
        read = _load_read(read_path)
        tried: set[str] = set()
        # Looked at again after each: a session may end while one is read.
        while job := next((j for j in spool.waiting_sessions(store_path, collection)
                           if j.path.name not in tried), None):
            tried.add(job.path.name)
            try:
                ident, turns = _extract_job(store_path, collection, job, model, read, result,
                                            privacy, pii_kinds)
            except Exception as exc:  # noqa: BLE001 — one bad session must not block the rest
                if isinstance(exc, urllib.error.URLError) \
                        and not isinstance(exc, urllib.error.HTTPError):
                    # Nothing answers at the model's address. That is not the
                    # session's fault, so it waits for the next run.
                    result.errors.append(
                        f"cannot reach the model at {model.endpoint}: {exc.reason}")
                    break
                log.warning("distilling %s failed: %s", job.payload.get("path"), exc)
                result.errors.append(f"{job.payload.get('path')}: {exc}")
                result.failed += spool.record_failure(job, f"{type(exc).__name__}: {exc}")
                continue
            read[ident] = {"turns": turns, "at": time.time()}
            write_json(read_path, read)
            job.path.unlink(missing_ok=True)
    return result


def _extract_job(store_path: str | Path, collection: str, job: spool.SpoolJob, model: "LLM",
                 read: dict[str, dict[str, float]], result: ExtractResult, privacy: str,
                 pii_kinds: Collection[str] | None) -> tuple[str, int]:
    """Queue the facts of one session; returns it and how far it was read."""
    payload = job.payload
    talk = normalize_transcript(Path(payload["path"]).read_bytes(),
                                hint=payload.get("format_hint"))
    start = int(read.get(talk.ident, {}).get("turns", 0))
    if start > len(talk.turns):
        start = 0                      # the file was rewritten
    turns = [(t.role, redact_pii(t.text, pii_kinds)[0] if privacy == "redact" else t.text)
             for t in talk.turns[start:]]
    if any(role == "user" for role, _ in turns):
        facts = extract_facts(turns, model)
        result.sessions += 1
        result.facts += len(facts)
        if facts:
            queued = spool.enqueue(store_path, collection, "facts", {
                "facts": facts, "apply": payload.get("apply") is True,
                "source": f"distill:{talk.source}", "project": payload.get("project"),
                "from_turn": start, "ended_at": job.created_at,
            }, dedupe_key=f"facts:{talk.ident}:{start}")
            result.queued += queued is not None
    return talk.ident, len(talk.turns)


def file_facts(store: "MemoryStore", payload: dict[str, Any]) -> None:
    """Route the facts of one session against the store; apply them, or leave
    a plan to review when there is anything in it to decide."""
    project = payload.get("project")
    plan = store._plan_facts(
        [str(f) for f in payload["facts"]], source=payload["source"],
        tags=[f"project:{project}"] if project else [])
    if payload.get("apply") is True:
        store.apply_distill(plan)
        return
    if plan["counts"]["noop"] == len(plan["facts"]):
        return
    plan["session"] = {"project": project, "ended_at": payload.get("ended_at")}
    name = hashlib.sha256(f"{payload['source']}:{payload.get('from_turn')}".encode())
    write_json(spool.plans_dir(store.path, store.collection_name)
               / f"{name.hexdigest()[:8]}.json", plan)
