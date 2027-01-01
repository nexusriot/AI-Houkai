"""Memories tied to code: the files, lines or texts a memory was written about.

An anchor says where in a repository something was seen and what it looked like,
so that :meth:`AnchorsMixin.verify_code` can tell which memories speak of code
that has changed since. An anchor names its repository by the git remote and the
file by its path in it, so it means the same in another checkout or on another
machine. What the code is like now is looked up each time and never stored.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit

from .gateway import whole
from .models import Memory
from .validate import encodable

log = logging.getLogger(__name__)

MAX_ANCHORS = 20            # per memory
MAX_PATH_CHARS = 400
MAX_FIND_CHARS = 200
MAX_FILE_BYTES = 5_000_000
_KEYS = ("repo", "path", "lines", "find", "sha256", "head", "commit")
_CACHED_FILES = 64
_MOVE_CANDIDATES = 1000     # places tried for lines that are no longer where they were

# From the least to the most worrying; a memory has the worst of its anchors'.
STATUSES = ("unchecked", "ok", "moved", "changed", "missing")
MARKS = {"changed": "code changed", "missing": "code gone"}

_HEX = re.compile(r"[0-9a-f]+")
_LINES = re.compile(r"(.+):(\d+)(?:-(\d+))?", re.S)
_GITHUB_LINES = re.compile(r"L(\d+)(?:-L?(\d+))?")
_SCP_REMOTE = re.compile(r"(?:[^@/]+@)?([^:/]+):(.+)")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def _flat(text: str) -> str:
    """*text* with every run of whitespace as one space."""
    return " ".join(text.split())


def check_anchors(value: Any) -> list[dict[str, Any]]:
    """Validate finished anchors, as an archive or another store carries them;
    ValueError names the problem."""
    if isinstance(value, (str, Mapping)) or not isinstance(value, Iterable):
        raise ValueError("anchors must be a list")
    found: dict[tuple, dict[str, Any]] = {}
    for raw in value:
        if not isinstance(raw, Mapping):
            raise ValueError("an anchor must be an object")
        if unknown := set(raw) - set(_KEYS):
            raise ValueError(f"unknown anchor field(s): {sorted(map(str, unknown))} "
                             f"(allowed: {', '.join(_KEYS)})")
        anchor = {k: raw[k] for k in _KEYS if raw.get(k) not in (None, "")}
        _check_path(anchor.get("path"))
        repo = anchor.get("repo")
        if not isinstance(repo, str) or len(repo) > 200:
            raise ValueError("an anchor needs the repo it is in, at most 200 characters")
        encodable(repo, "anchor repo")
        for name, size in (("sha256", 64), ("head", 8), ("commit", None)):
            digest = anchor.get(name)
            if digest is not None and not (
                    isinstance(digest, str) and _HEX.fullmatch(digest)
                    and (len(digest) == size if size else 7 <= len(digest) <= 64)):
                raise ValueError(f"anchor {name} must be a hex digest")
        if ("find" in anchor) == ("sha256" in anchor):
            raise ValueError("an anchor has either a text to find or the sha256 of what it covers")
        if "find" in anchor:
            _check_find(anchor["find"])
            if "lines" in anchor:
                raise ValueError("an anchor has either a text to find or lines, not both")
        if "lines" in anchor:
            anchor["lines"] = _check_lines(anchor["lines"])
        key = (repo, anchor["path"], tuple(anchor.get("lines", ())), anchor.get("find"))
        found[key] = anchor
    if len(found) > MAX_ANCHORS:
        raise ValueError(f"a memory can have at most {MAX_ANCHORS} anchors")
    return list(found.values())


def _check_path(path: Any) -> None:
    if not isinstance(path, str) or not path or len(path) > MAX_PATH_CHARS:
        raise ValueError(f"an anchor needs a path of at most {MAX_PATH_CHARS} characters")
    encodable(path, "anchor path")
    if (path.startswith("/") or "\\" in path or any(ord(c) < 32 for c in path)
            or re.match(r"[A-Za-z]:", path) or ".." in PurePosixPath(path).parts):
        raise ValueError(f"an anchor's path must be relative to its repository — got {path!r}")


def _check_find(text: Any) -> str:
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_FIND_CHARS:
        raise ValueError(f"the text an anchor looks for must be 1 to {MAX_FIND_CHARS} characters")
    return encodable(text, "anchor text")


def _check_lines(lines: Any) -> list[int]:
    if (not isinstance(lines, (list, tuple)) or len(lines) != 2
            or any(isinstance(n, bool) or not isinstance(n, int) for n in lines)
            or not 1 <= lines[0] <= lines[1] <= 10**9):
        raise ValueError(f"anchor lines must be a first and a last line — got {lines!r}")
    return list(lines)


def anchor_label(anchor: Mapping[str, Any]) -> str:
    """An anchor as it would be typed."""
    if "find" in anchor:
        return f"{anchor['path']}#{anchor['find']}"
    first, last = anchor.get("lines") or (0, 0)
    if not first:
        return str(anchor["path"])
    return f"{anchor['path']}:{first}" + (f"-{last}" if last != first else "")


def repo_name(remote: str) -> str:
    """What a git remote is called whichever way it was cloned, without any
    user name or password in it. Of a path on this machine, its last part."""
    remote = remote.strip()
    host, path = "", remote
    if "://" in remote:
        parts = urlsplit(remote)
        host, path = (parts.hostname or "") if parts.scheme != "file" else "", parts.path
    elif (match := _SCP_REMOTE.fullmatch(remote)) and len(match[1]) > 1:
        host, path = match[1], match[2]
    path = path.replace("\\", "/").strip("/").removesuffix(".git").strip("/")
    return (f"{host}/{path}" if host else path.rpartition("/")[2]).casefold()[:200]


class _File:
    """One file's content, without what differs between checkouts of it."""

    def __init__(self, data: bytes) -> None:
        self.binary = b"\0" in data
        if self.binary:
            self.lines: list[str] = []
            self.sha256 = hashlib.sha256(data).hexdigest()
            return
        text = data.decode("utf-8", "surrogateescape").replace("\r\n", "\n")
        self.lines = [line.rstrip() for line in text.rstrip().split("\n")]
        self.sha256 = _sha("\n".join(self.lines))

    def flat(self) -> str:
        return _flat("\n".join(self.lines))

    def part(self, first: int, last: int) -> str:
        return _sha("\n".join(self.lines[first - 1:last]))

    def head(self, line: int) -> str:
        return _sha(self.lines[line - 1])[:8]

    def find_moved(self, anchor: Mapping[str, Any]) -> list[int] | None:
        """Where the lines of *anchor* are now, the nearest place first."""
        first, last = anchor["lines"]
        size = last - first + 1
        starts = [i for i in range(1, len(self.lines) - size + 2)
                  if self.head(i) == anchor.get("head")]
        starts.sort(key=lambda i: abs(i - first))
        for start in starts[:_MOVE_CANDIDATES]:
            if self.part(start, start + size - 1) == anchor["sha256"]:
                return [start, start + size - 1]
        return None


class CodeRoot:
    """A checkout that anchors are made from and checked against."""

    def __init__(self, start: str | Path) -> None:
        self.base = Path(start).expanduser().resolve()
        if not self.base.is_dir():
            raise ValueError(f"the code root {str(start)!r} is not a directory")
        top = self._git("rev-parse", "--show-toplevel")
        self.in_git = bool(top)
        self.top = Path(top).resolve() if top else self.base
        # A worktree goes by the name of the repository it was made from.
        common = self._git("rev-parse", "--path-format=absolute", "--git-common-dir")
        home = Path(common).parent if Path(common).name == ".git" else self.top
        local = home.name.casefold()[:200] or "code"
        remote = repo_name(self._git("config", "--get", "remote.origin.url")) if top else ""
        self.repo = remote or local
        # A repository that had no remote when a memory was written may have one now.
        self._names = {self.repo, local}
        self._files: OrderedDict[Path, tuple[tuple[int, int], _File]] = OrderedDict()

    def _git(self, *args: str) -> str:
        try:
            done = subprocess.run(["git", "-C", str(self.base), *args], capture_output=True,
                                  text=True, timeout=5, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            return ""
        return done.stdout.strip() if done.returncode == 0 else ""

    def _inside(self, path: Path) -> Path | None:
        """*path* without symbolic links, unless they lead out of the checkout."""
        try:
            real = path.resolve()
        except (OSError, RuntimeError):
            return None
        return real if real.is_relative_to(self.top) else None

    def _read(self, path: Path) -> _File:
        stat = path.stat()
        if stat.st_size > MAX_FILE_BYTES:
            raise ValueError(f"{path.name} is too large to anchor to "
                             f"(over {MAX_FILE_BYTES // 1_000_000} MB)")
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self._files.pop(path, None)
        if cached is None or cached[0] != stamp:
            cached = (stamp, _File(path.read_bytes()))
        self._files[path] = cached
        if len(self._files) > _CACHED_FILES:
            self._files.popitem(last=False)
        return cached[1]

    def _locate(self, name: str) -> Path | None:
        """The file *name* means: seen from the starting directory, or from the
        top of the repository."""
        if not name or "\0" in name:
            return None
        for base in dict.fromkeys((self.base, self.top)):
            path = self._inside(base / name)
            try:
                if path is not None and path.is_file():
                    return path
            except OSError:     # a name too long for the file system
                continue
        return None

    def parse(self, spec: str) -> dict[str, Any]:
        """``path``, ``path:10-20``, ``path#L10-L20`` or ``path#some text``."""
        if self._locate(spec) is not None:
            return {"path": spec}
        name, mark, text = spec.partition("#")
        if mark:
            if match := _GITHUB_LINES.fullmatch(text):
                return {"path": name, "lines": [int(match[1]), int(match[2] or match[1])]}
            return {"path": name, "find": text}
        if match := _LINES.fullmatch(spec):
            return {"path": match[1], "lines": [int(match[2]), int(match[3] or match[2])]}
        return {"path": spec}

    def anchor(self, wanted: Mapping[str, Any]) -> dict[str, Any]:
        """The anchor for what *wanted* names, as the code is now."""
        name = wanted.get("path")
        if not isinstance(name, str) or (path := self._locate(name)) is None:
            raise ValueError(f"no file {name!r} in {self.top}")
        made: dict[str, Any] = {"repo": self.repo, "path": path.relative_to(self.top).as_posix()}
        code = self._read(path)
        if wanted.get("find") is not None:
            text = _check_find(wanted["find"])
            if _flat(text) not in code.flat():
                raise ValueError(f"{made['path']} does not contain {text!r}")
            made["find"] = text
        elif wanted.get("lines") is not None:
            first, last = _check_lines(wanted["lines"])
            if last > len(code.lines):
                raise ValueError(f"{made['path']} has no line {last} ({len(code.lines)} lines)")
            made.update(lines=[first, last], sha256=code.part(first, last),
                        head=code.head(first))
        else:
            made["sha256"] = code.sha256
        commit = self._git("rev-parse", "--short=12", "HEAD") if self.in_git else ""
        return {**made, **({"commit": commit} if commit else {})}

    def check(self, anchor: Mapping[str, Any]) -> tuple[str, list[int] | None]:
        """The status of *anchor* here, and where its lines went if they moved."""
        if anchor["repo"] not in self._names:
            return "unchecked", None
        path = self._inside(self.top / anchor["path"])
        try:
            if path is None or not path.is_file():
                return "missing", None
            code = self._read(path)
        except ValueError:          # it has grown too large to be what it was
            return "changed", None
        except OSError as exc:
            log.warning("cannot read %s: %s", path, exc)
            return "unchecked", None
        if "find" in anchor:
            return ("ok" if _flat(anchor["find"]) in code.flat() else "changed"), None
        if "lines" not in anchor:
            return ("ok" if code.sha256 == anchor["sha256"] else "changed"), None
        first, last = anchor["lines"]
        if last <= len(code.lines) and code.part(first, last) == anchor["sha256"]:
            return "ok", None
        moved = code.find_moved(anchor)
        return ("moved", moved) if moved else ("changed", None)


def _worst(statuses: Iterable[str]) -> str:
    return max(statuses, key=STATUSES.index, default="unchecked")


@dataclass
class CodeReport:
    """What :meth:`AnchorsMixin.verify_code` found."""
    root: str
    repo: str
    checked: int = 0                            # memories that have anchors
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STATUSES, 0))
    # The memories looked at closer: id, text, status and each anchor's.
    memories: list[dict[str, Any]] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)      # by reanchor()

    @property
    def stale(self) -> int:
        """Memories whose code changed or went."""
        return self.counts["changed"] + self.counts["missing"]

    def to_dict(self) -> dict[str, Any]:
        return {"root": self.root, "repo": self.repo, "checked": self.checked,
                "stale": self.stale, **self.counts, "memories": self.memories,
                "updated": self.updated}


class AnchorsMixin:
    """Anchors to code, mixed into :class:`MemoryStore`."""

    def _init_anchors(self, code_root: str | Path | None) -> None:
        self._code_root = code_root or None
        self._code: CodeRoot | None = None

    @property
    def code_root(self) -> str | None:
        """The checkout anchors are made from and checked against."""
        return None if self._code_root is None else str(self._code_root)

    def _checkout(self, root: str | Path | None = None) -> CodeRoot:
        if root is not None:
            return CodeRoot(root)
        if self._code_root is None:
            raise ValueError("no code root is set: give this store one "
                             "(code_root, AI_HOUKAI_CODE_ROOT)")
        if self._code is None:
            self._code = CodeRoot(self._code_root)
        return self._code

    def _anchors_of(self, wanted: "Iterable[str | Mapping[str, Any]] | None",
                    ) -> list[dict[str, Any]]:
        """The anchors to store for a caller's list. One that says what the
        code looked like is taken as it is; any other is made from the code."""
        if wanted is None:
            return []
        if isinstance(wanted, (str, Mapping)):
            raise ValueError("anchors must be a list")
        made = []
        for spec in wanted:
            if isinstance(spec, str) and spec.strip():
                spec = self._checkout().parse(spec.strip())
            elif not isinstance(spec, Mapping):
                raise ValueError("an anchor must be a non-empty string or an object")
            if "sha256" not in spec and not ("find" in spec and "repo" in spec):
                spec = self._checkout().anchor(spec)
            made.append(spec)
        anchors = check_anchors(made)
        if len(self._anchors_private(anchors)) != len(anchors):
            raise ValueError("an anchor's text holds personal data, which this store redacts")
        return anchors

    def _anchors_private(self, anchors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """*anchors* without those whose text this store would have redacted:
        altered, it would never be found."""
        return [a for a in anchors if not isinstance(text := a.get("find"), str)
                or self._as_stored(text) == text]

    def anchor_info(self, mem: Memory) -> dict[str, Any]:
        """What a front end says of *mem*'s anchors: nothing when it has none,
        and how the code is now when this store has a code root."""
        if not mem.anchors:
            return {}
        info: dict[str, Any] = {"anchors": [
            {"repo": a["repo"], "at": anchor_label(a)} for a in mem.anchors]}
        status = self.code_status(mem)
        return {**info, "code": status} if status else info

    def code_status(self, mem: Memory) -> str | None:
        """How the code *mem* is about compares with what it was: ``ok``,
        ``moved``, ``changed`` or ``missing``. ``None`` when it has no anchors
        or they cannot be checked here. Never raises: a recall goes by it."""
        if not mem.anchors or self._code_root is None:
            return None
        try:
            checkout = self._checkout()
        except ValueError as exc:
            log.warning("anchors are not checked: %s", exc)
            return None
        status = _worst(checkout.check(a)[0] for a in mem.anchors)
        return None if status == "unchecked" else status

    def verify_code(self, memory_ids: Iterable[str] | None = None, *,
                    root: str | Path | None = None) -> CodeReport:
        """Which memories are about code that has changed since.

        Looks at the memories that have anchors, all those in force or the ones
        named, and compares each anchor with the checkout at *root* (default:
        the store's ``code_root``). Reads only. Without *memory_ids* only what
        is not in order is listed.

        ``moved`` means the same lines are elsewhere in the file, ``changed``
        that they are not, ``missing`` that the file is gone or renamed, and
        ``unchecked`` that the anchor is in another repository. A memory about
        changed code may still be true: read it, then :meth:`edit` it, retire
        it, or confirm it with :meth:`reanchor`.
        """
        return self._verify(self._checkout(root), self._anchored(memory_ids),
                            every=memory_ids is not None)

    def _anchored(self, memory_ids: Iterable[str] | None) -> list[Memory]:
        if memory_ids is None:
            now = time.time()
            return [m for m in self._get_all_memories()
                    if m.anchors and not m.superseded_by
                    and not (m.expires_at and m.expires_at <= now)]
        if isinstance(memory_ids, str):
            raise ValueError("memory_ids must be a list of ids")
        ids = list(dict.fromkeys(memory_ids))
        found = self.get_many(ids)
        if gone := [mid for mid in ids if mid not in found]:
            raise KeyError(f"memory_id {gone[0]!r} not found")
        return [found[mid] for mid in ids if found[mid].anchors]

    def _verify(self, checkout: CodeRoot, mems: Sequence[Memory], *, every: bool) -> CodeReport:
        report = CodeReport(str(checkout.top), checkout.repo, checked=len(mems))
        for mem in mems:
            found = [(a, *checkout.check(a)) for a in mem.anchors]
            status = _worst(s for _, s, _ in found)
            report.counts[status] += 1
            if every or status not in ("ok", "unchecked"):
                report.memories.append({
                    "id": mem.id, "text": mem.text, "status": status,
                    "anchors": [{"repo": a["repo"], "at": anchor_label(a), "status": s,
                                 **({"now": anchor_label({**a, "lines": to})} if to else {})}
                                for a, s, to in found]})
        report.memories.sort(key=lambda m: -STATUSES.index(m["status"]))
        return report

    @whole
    def reanchor(self, memory_ids: Iterable[str] | None = None, *,
                 root: str | Path | None = None) -> CodeReport:
        """Bring anchors up to date, and say how things stand after it.

        Without *memory_ids* only anchors whose lines moved are changed, to
        where those lines are now. Naming memories says that they are still
        true: their anchors then stand for the code as it is. An anchor whose
        file, lines or text are gone stays as it was and is still reported.
        """
        checkout = self._checkout(root)
        mems = self._anchored(memory_ids)
        changes = []
        for mem in mems:
            before = mem.to_dict()
            mem.anchors = [self._renewed(checkout, a, accept=memory_ids is not None)
                           for a in mem.anchors]
            if mem.anchors != before["anchors"]:
                changes.append((before, mem))
        if changes:
            self._save_edits(changes, {"reason": "reanchor"})
            self._metric_calls["edit"] += len(changes)
        report = self._verify(checkout, mems, every=memory_ids is not None)
        report.updated = [mem.id for _, mem in changes]
        return report

    @staticmethod
    def _renewed(checkout: CodeRoot, anchor: dict[str, Any], *, accept: bool) -> dict[str, Any]:
        status, lines = checkout.check(anchor)
        if status == "moved" or accept and status == "changed" and "find" not in anchor:
            try:
                return checkout.anchor({"path": str(checkout.top / anchor["path"]),
                                        "lines": lines or anchor.get("lines")})
            except ValueError:      # fewer lines than there were
                return anchor
        return anchor
