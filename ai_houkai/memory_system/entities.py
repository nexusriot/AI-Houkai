"""Names a memory mentions: products, people, files, identifiers.

Pure pattern matching over a table per language
(``ai_houkai/data/entities.<lang>.json``), so the same text always gives the
same list. What makes the result usable is mostly what it leaves out: a name
every project has (``utils``, ``README``, ``app.js``) says nothing about which
memories belong together.
"""

from __future__ import annotations

import functools
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ai_houkai.data import load
from ai_houkai.sidecar import read_json, store_key, store_parent, write_json

ENTITIES_ENV = "AI_HOUKAI_AUTO_ENTITIES"

__all__ = ["EntityRegistry", "auto_entities", "entity_key", "extract_entities", "is_generic_entity"]

MAX_ENTITIES = 25
MAX_NAME_CHARS = 120
SEPARATOR = ";"

_WORD = re.compile(r"[a-z]{2,12}")
_CONSTANT = re.compile(r"[A-Z][A-Z0-9_]{2,15}")
_ONE_SEGMENT = re.compile(r"/[\w-]+/?")
_OPAQUE = re.compile(r"[A-Za-z0-9+/=_-]{24,}")
_HEX = re.compile(r"[0-9a-fA-F-]{7,}")
_IDENTIFIER = re.compile(
    r"(?<![\w./\\-])(?:"
    r"[~.]{0,2}/?(?:[\w.-]+/)+[\w.-]+\.[A-Za-z][A-Za-z0-9]{0,5}"    # a/path.ext
    r"|[A-Za-z_][\w-]*(?:\.[A-Za-z_]\w*)+"                          # dotted.name, file.ext
    r"|[A-Za-z][A-Za-z0-9]*_\w+"                                    # snake_case
    r"|[A-Za-z]*[a-z0-9][A-Z]\w*"                                   # CamelCase
    r")(?![\w/])")
_QUOTED = re.compile(r"`([^`\s]{2,80})`")
_SENTENCE_START = re.compile(r"(?:^|[.!?:;]\s+|\n)[\s>*#\-\d.)(\"'“‘\[]*$")
_MASK = " \ufffc "


def entity_key(name: str) -> str:
    """The form in which two spellings of one name are equal.

    Case and spacing do not count, and neither does the directory or the known
    extension of a source file: ``src/Main.zig`` and ``main`` are the same.
    """
    text = " ".join(unicodedata.normalize("NFC", name).casefold().split())
    leaf = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    stem, dot, ext = leaf.rpartition(".")
    if dot and stem and ext in _table("en").extensions:
        return stem
    return leaf if "/" in text and "." in leaf else text


@dataclass(frozen=True)
class _Table:
    extensions: frozenset[str]
    stoplist: frozenset[str]
    namespaces: frozenset[str]
    not_names: frozenset[str]
    proper_noun: re.Pattern[str]


@functools.lru_cache(maxsize=None)
def _table(lang: str) -> _Table:
    try:
        raw = load(f"entities.{lang}")
    except FileNotFoundError:
        raise ValueError(f"no entity patterns for language {lang!r}") from None
    return _Table(frozenset(raw["source_extensions"]), frozenset(raw["stoplist"]),
                  frozenset(raw["library_namespaces"]), frozenset(raw["not_names"]),
                  re.compile(raw["proper_noun"]))


def is_generic_entity(name: str, *, lang: str = "en") -> bool:
    """Whether *name* is one that every project has."""
    table, text = _table(lang), name.strip()
    low = text.rstrip("/").lower()
    if (len(text) < 2 or low in table.stoplist or _WORD.fullmatch(text)
            or _CONSTANT.fullmatch(text) or _ONE_SEGMENT.fullmatch(text)
            or not any(c.isalpha() for c in text)):
        return True
    if (_OPAQUE.fullmatch(text) and any(c.isdigit() for c in text)
            and not re.search(r"[A-Za-z]{4,}[_-][A-Za-z]{3,}", text)):
        return True
    if _HEX.fullmatch(text) and any(c.isdigit() for c in text):
        return True
    leaf = low.rsplit("/", 1)[-1]
    head, dot, tail = leaf.rpartition(".")
    if dot and tail in table.extensions:
        return head in table.stoplist or leaf in table.stoplist
    return bool(dot) and leaf == low and low.split(".", 1)[0] in table.namespaces


@dataclass
class EntityRegistry:
    """What a user has said about names: extra ones, spellings, exclusions."""

    people: dict[str, Any] = field(default_factory=dict)
    projects: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)    # spelling → name
    blocked: list[str] = field(default_factory=list)

    @staticmethod
    def path_for(store_path: str | Path, collection: str) -> Path:
        return store_parent(store_path) / f"entities.{store_key(store_path, collection)}.json"

    @classmethod
    def load(cls, path: Path) -> "EntityRegistry":
        raw = read_json(path) or {}
        shapes = {"people": dict, "projects": list, "aliases": dict, "blocked": list}
        for name, shape in shapes.items():
            if not isinstance(raw.get(name, shape()), shape):
                raise ValueError(f"{path}: {name!r} must be a JSON "
                                 f"{'object' if shape is dict else 'array'}")
        return cls(people=dict(raw.get("people", {})),
                   projects=[str(p) for p in raw.get("projects", [])],
                   aliases={str(k): str(v) for k, v in raw.get("aliases", {}).items()},
                   blocked=[str(b) for b in raw.get("blocked", [])])

    def save(self, path: Path) -> None:
        write_json(path, {"people": self.people, "projects": self.projects,
                          "aliases": self.aliases, "blocked": self.blocked})

    @functools.cached_property
    def _lookup(self) -> dict[str, str]:
        names = {entity_key(n): n for n in
                 [*self.people, *self.projects, *self.aliases.values()]}
        names.update({entity_key(a): n for a, n in self.aliases.items()})
        return names

    @functools.cached_property
    def _pattern(self) -> re.Pattern[str] | None:
        spellings = {*self.people, *self.projects, *self.aliases, *self.aliases.values()}
        spellings = {s.strip() for s in spellings if s.strip()}
        if not spellings:
            return None
        ordered = sorted(spellings, key=lambda s: (-len(s), s))
        return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, ordered)) + r")(?!\w)",
                          re.IGNORECASE)

    @functools.cached_property
    def _blocked(self) -> frozenset[str]:
        return frozenset(map(entity_key, self.blocked))

    def canonical(self, name: str) -> str:
        return self._lookup.get(entity_key(name), name)

    def is_blocked(self, name: str) -> bool:
        return entity_key(name) in self._blocked


def _candidates(text: str, table: _Table) -> list[str]:
    """Names found by shape alone, in order of appearance per kind."""
    found: list[str] = []

    def take(match: re.Match[str]) -> str:
        name = (match.group(1) if match.re is _QUOTED else match.group()).strip(".,;:()[]{}'\"")
        if len(name) >= (2 if match.re is _QUOTED else 4):
            found.append(name)
        return _MASK

    text = re.sub(r"\bhttps?://\S+", _MASK, text)
    text = _QUOTED.sub(take, text)
    text = _IDENTIFIER.sub(take, text)

    opening: list[str] = []         # single words that a capital may only begin
    counts: Counter[str] = Counter()
    for match in table.proper_noun.finditer(text):
        words = [re.sub(r"['’]s$", "", w).strip("-'’&+") for w in match.group().split()]
        first = bool(_SENTENCE_START.search(text, max(0, match.start() - 40), match.start()))
        while words and words[0].lower() in table.not_names:
            words.pop(0)
            first = False
        while words and words[-1].lower() in table.not_names:
            words.pop()
        name = " ".join(w for w in words if w)
        if len(name) < 2:
            continue
        counts[name] += 1
        if first and len(words) == 1:
            opening.append(name)
        else:
            found.append(name)
    found.extend(n for n in opening if counts[n] > 1)
    return found


def normalise(names: Iterable[str]) -> list[str]:
    """Deduplicated by :func:`entity_key`, first spelling kept, sorted, capped."""
    kept: dict[str, str] = {}
    for name in names:
        kept.setdefault(entity_key(name), name)
    return sorted(kept.values(), key=lambda n: (n.casefold(), n))[:MAX_ENTITIES]


def check_entities(names: Iterable[str]) -> list[str]:
    """Validate a caller's own list; ValueError names the problem."""
    if isinstance(names, str):
        raise ValueError("entities must be a list of strings")
    clean = []
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("entities must be non-empty strings")
        if SEPARATOR in name or "\n" in name:
            raise ValueError(f"entity {name!r} must not contain {SEPARATOR!r} or a newline")
        if len(name) > MAX_NAME_CHARS:
            raise ValueError(f"entity names are limited to {MAX_NAME_CHARS} characters")
        clean.append(" ".join(name.split()))
    return normalise(clean)


def extract_entities(text: str, *, registry: EntityRegistry | None = None,
                     lang: str = "en") -> list[str]:
    """The names *text* mentions, sorted, at most 25."""
    names: list[str] = []
    if registry is not None and registry._pattern is not None:
        def known(match: re.Match[str]) -> str:
            names.append(registry.canonical(match.group()))
            return _MASK
        text = registry._pattern.sub(known, text)
    for name in _candidates(text, _table(lang)):
        if registry is not None:
            name = registry.canonical(name)
        if (SEPARATOR not in name and len(name) <= MAX_NAME_CHARS
                and not is_generic_entity(name, lang=lang)):
            names.append(name)
    if registry is not None:
        names = [n for n in names if not registry.is_blocked(n)]
    return normalise(names)


def idf_overlap(query: Sequence[str], pool: Sequence[Sequence[str]],
                ) -> list[tuple[float, list[str]]]:
    """How much of the query's names each member of *pool* mentions.

    A name weighs more the fewer members mention it, counted over the pool
    itself. Returns, per member, a share between 0 and 1 and the names matched.
    """
    rows = [{entity_key(n): n for n in names} for names in pool]
    keys = list(dict.fromkeys(map(entity_key, query)))
    idf = {}
    for key in keys:
        df = sum(key in row for row in rows)
        idf[key] = math.log(1 + (len(rows) - df + 0.5) / (df + 0.5))
    total = sum(idf.values())
    if not total:
        return [(0.0, []) for _ in rows]
    return [(sum(idf[k] for k in keys if k in row) / total,
             [row[k] for k in keys if k in row]) for row in rows]


def auto_entities(configured: bool = False) -> "Callable[[str], list[str]] | None":
    """The ``entity_fn`` a front end should use: the environment decides, then
    its configuration."""
    raw = os.environ.get(ENTITIES_ENV, "").strip().lower()
    on = raw in ("1", "true", "yes", "on") if raw else configured
    return extract_entities if on else None


class EntitiesMixin:
    """The names memories mention, mixed into :class:`MemoryStore`."""

    def entity_registry(self) -> EntityRegistry:
        """The user's entity registry, re-read when its file changes."""
        path = EntityRegistry.path_for(self.path, self.collection_name)
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            return EntityRegistry()
        if self._registry is None or self._registry[0] != stamp:
            self._registry = (stamp, EntityRegistry.load(path))
        return self._registry[1]

    def _entities_of(self, text: str, *, query: bool = False) -> list[str]:
        """Names in *text*; for a stored text only when extraction is on."""
        fn = self._entity_fn or (extract_entities if query else None)
        if fn is None:
            return []
        if fn is extract_entities:
            return extract_entities(text, registry=self.entity_registry())
        return check_entities(fn(text))

    def backfill_entities(self, *, apply: bool = False) -> dict[str, Any]:
        """Record entities on memories that have none, without re-embedding.

        Returns how many would change and the most frequent names; nothing is
        written unless *apply*.
        """
        registry = self.entity_registry()
        fn = self._entity_fn if self._entity_fn not in (None, extract_entities) else None
        found, changes = {}, []
        for mem in self._get_all_memories():
            if not mem.entities:
                names = (check_entities(fn(mem.text)) if fn
                         else extract_entities(mem.text, registry=registry))
                if names:
                    found[mem.id] = names
                    changes.append((mem.to_dict(), mem))
                    mem.entities = check_entities(names)
        if apply:
            with self.as_actor("entities"):
                self._save_edits(changes)
            self._metric_calls["edit"] += len(changes)
        top = Counter(n for names in found.values() for n in names)
        return {"memories": len(found), "applied": apply,
                "top": sorted(top.items(), key=lambda p: (-p[1], p[0]))[:20]}
