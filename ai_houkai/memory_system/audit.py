"""How well a store is organised: read-only checks that need no vector index."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from ai_houkai import spool

from .autolinks import autolinks_path
from .cards import CARD_TAG
from .facts import load_vocabulary
from .link_index import INBOUND_CAP

if TYPE_CHECKING:
    from .store import Memory, MemoryStore

EXAMPLES = 5
COLLAPSE_SHARE = 0.6
COLLAPSE_MIN = 10
STALE_JOB_SECONDS = 86400.0


@dataclass
class AuditCheck:
    name: str
    status: str             # "ok" | "attention" | "n/a": the feature is not in use
    count: int = 0
    examples: list[str] = field(default_factory=list)
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(name: str, found: Sequence[str], fix: str, *, used: bool = True) -> AuditCheck:
    if not used:
        return AuditCheck(name, "n/a")
    if not found:
        return AuditCheck(name, "ok")
    return AuditCheck(name, "attention", len(found), list(found[:EXAMPLES]), fix)


def _one_edit_apart(a: str, b: str) -> bool:
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1 or a == b:
        return False
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        # Numbered tags are a series, not misspellings of each other.
        return a[i + 1:] == b[i + 1:] and not (a[i].isdigit() or b[i].isdigit())
    return a[i:] == b[i + 1:] and not b[i].isdigit()


def similar_tags(counts: Counter[str]) -> list[tuple[str, str]]:
    """Pairs that look like one tag spelled twice, as (rarer, more used)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for tag in counts:
        plain = tag.casefold().replace("-", "").replace("_", "")
        groups[plain[:-1] if plain.endswith("s") and len(plain) > 3 else plain].append(tag)
        # Structured tags (project:x) and short ones differ on purpose.
        if ":" not in tag and len(tag) >= 5:
            for i in range(len(tag)):
                groups[f"\0{tag[:i]}{tag[i + 1:]}"].append(tag)
            groups[f"\0{tag}"].append(tag)
    pairs = set()
    for key, tags in groups.items():
        for i, a in enumerate(tags):
            for b in tags[i + 1:]:
                if a != b and (key[:1] != "\0" or _one_edit_apart(a, b)):
                    pairs.add(tuple(sorted((a, b), key=lambda t: (counts[t], t))))
    return sorted(pairs)


def _short(mem: "Memory") -> str:
    return mem.id[:8]


def audit(store: "MemoryStore") -> list[AuditCheck]:
    """Every check, each with how many it found, examples and what fixes it."""
    res = store.collection.get(include=["documents", "metadatas"])
    mems = [store._record(i, d, m) for i, d, m in
            zip(res["ids"], res["documents"], res["metadatas"])]
    live = [m for m in mems if not m.superseded_by]
    by_id = {m.id: m for m in mems}
    counts = Counter(t for m in live for t in m.tags)
    checks = [
        _check("tag_collapse",
               [f"{t}: {n} of {len(live)} memories" for t, n in counts.most_common()
                if len(live) >= COLLAPSE_MIN and n > COLLAPSE_SHARE * len(live)],
               "houkai topics propose", used=bool(counts)),
        _check("tags_used_once", sorted(t for t, n in counts.items() if n == 1),
               "houkai tags merge <tag to keep> <other tags>", used=bool(counts)),
        _check("similar_tags", [f"{a} ~ {b}" for a, b in similar_tags(counts)],
               "houkai tags merge <tag to keep> <other tags>", used=bool(counts)),
        *_link_checks(mems, by_id),
        AuditCheck("link_index", "ok") if store.links_status()["indexed"] else _check(
            "link_index", ["incoming links are found by reading every memory"],
            "houkai links reindex", used=any(m.links for m in mems)),
        _check("widely_linked", [f"{_short(m)}: more than {INBOUND_CAP} incoming links"
                                 for m in mems if m.inbound_overflow],
               "nothing to fix: these are answered by reading every memory",
               used=any(m.links for m in mems)),
        *_source_checks(store, live, by_id),
        *_fact_checks(store),
        _check("stale_auto_links",
               [f"{e['src'][:8]} → {e['dst'][:8]}" for e in store.prune_autolinks()["stale"]],
               "houkai links prune-auto --apply",
               used=autolinks_path(store.path, store.collection_name).exists()),
        *_spool_checks(store),
    ]
    return checks


def _link_checks(mems: Iterable["Memory"], by_id: dict[str, "Memory"]) -> list[AuditCheck]:
    orphans, odd, any_link = [], [], False
    for mem in mems:
        seen = set()
        for lnk in mem.links:
            any_link = True
            line = f"{_short(mem)} → {lnk.to} ({lnk.rel})"
            if lnk.to not in by_id:
                orphans.append(line)
            if lnk.to == mem.id or (lnk.to, lnk.rel) in seen:
                odd.append(line)
            seen.add((lnk.to, lnk.rel))
    fix = "houkai unlink <from> <to>"
    return [_check("orphan_links", orphans, fix, used=any_link),
            _check("self_or_repeated_links", odd, fix, used=any_link)]


def _source_checks(store: "MemoryStore", live: Iterable["Memory"],
                   by_id: dict[str, "Memory"]) -> list[AuditCheck]:
    sources = store.list_sources()
    cards = [m for m in live if CARD_TAG in m.tags]
    broken = [f"{m.source}: {missing} missing" for m in cards
              if (missing := sum(lnk.rel == "derived_from" and lnk.to not in by_id
                                 for lnk in m.links))]
    fix = "houkai ingest <file>"
    return [_check("incomplete_sources", [s.source for s in sources if s.state != "complete"],
                   fix, used=bool(sources)),
            _check("cards_with_missing_chunks", broken, fix + " --cards on", used=bool(cards))]


def _fact_checks(store: "MemoryStore") -> list[AuditCheck]:
    facts = store._open_facts(store._fact_rows())
    vocabulary = load_vocabulary()
    used = Counter(m.fact_predicate for m in facts)
    fix = "houkai fact normalize plan"
    return [_check("fact_vocabulary",
                   [m.text for m in facts if m.fact_predicate not in vocabulary],
                   fix, used=bool(facts)),
            _check("predicates_used_once", sorted(p for p, n in used.items() if n == 1),
                   fix, used=bool(facts))]


def _spool_checks(store: "MemoryStore") -> list[AuditCheck]:
    where = (store.path, store.collection_name)
    failed, pending = spool.failed(*where), spool.pending(*where)
    old = [j for j in pending if time.time() - j.created_at > STALE_JOB_SECONDS]
    used = spool.spool_dir(*where).exists()
    return [_check("failed_hook_jobs", [f"{j.kind}: {j.error}" for j in failed],
                   "houkai spool retry-failed", used=used),
            _check("old_hook_jobs", [j.kind for j in old], "houkai spool drain", used=used)]
