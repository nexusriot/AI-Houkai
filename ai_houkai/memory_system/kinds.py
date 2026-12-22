"""Sort ingested chunks into decisions, preferences, milestones and problems.

Regular-expression marker tables (``data/kind_markers.json``), no model. The
result is advisory: a tag, and for decisions and preferences a better memory
type than ``episodic``. A tie or no match yields no kind.
"""

from __future__ import annotations

import functools
import re

from ai_houkai.data import load

KINDS = ("decision", "preference", "milestone", "problem")
KIND_TAG = "kind:"
TYPE_FOR_KIND = {"decision": "semantic", "preference": "feedback"}

# Below this share of letters a line is output or code, not prose.
_MIN_ALPHA = 0.4
_CODE_LINE = re.compile(
    r"\s*(?:[$#]\s\S|```|\||[-=]{3,}|[{\[]\s*[\"{\[]|[{}\[\]()]+\s*$|[A-Z_]{2,}=|"
    r"(?:import|from|def|class|return|const|let|var|function|elif|except)\s+[\w{(\"']+"
    r"(?:\s*[=({:;]|\s+import\b|$)|"
    r"(?:cd|git|pip|npm|docker|curl|sudo|python3?)\s+[\w./-]+(?:\s+-|$)|\w+(?:\.\w+)+\()")


@functools.lru_cache(maxsize=8)
def _markers(lang: str) -> dict[str, list[re.Pattern[str]]]:
    return {kind: [re.compile(p, re.IGNORECASE) for p in patterns]
            for kind, patterns in load("kind_markers")[lang].items()}


def _prose(text: str) -> str:
    kept, fenced = [], False
    for line in text.replace("’", "'").splitlines():
        body = line[2:] if line.startswith("> ") else line
        if body.lstrip().startswith("```"):
            fenced = not fenced
            continue
        stripped = body.strip()
        if fenced or not stripped or _CODE_LINE.match(body):
            continue
        if sum(c.isalpha() for c in stripped) / len(stripped) < _MIN_ALPHA:
            continue
        kept.append(stripped)
    return " ".join(kept)


def classify_kind(text: str, *, user_text: str | None = None,
                  lang: str = "en") -> str | None:
    """The kind *text* reads as, or ``None``.

    *user_text* is the part the user wrote; only that part can state a
    preference, so an assistant's "I prefer to check first" never becomes a
    rule. Leave it ``None`` when the whole text is the author's own.
    """
    table = _markers(lang)
    prose = _prose(text)
    own = prose if user_text is None else _prose(user_text)
    scores = {kind: sum(len(p.findall(own if kind == "preference" else prose))
                        for p in table[kind]) for kind in KINDS}
    best = max(scores.values())
    winners = [kind for kind, score in scores.items() if score == best]
    if best == 0:
        return None
    resolved = any(p.search(prose) for p in table["resolution"])
    if resolved and set(winners) <= {"problem", "milestone"}:
        return "milestone"  # a solved problem, however often it says "error"
    return winners[0] if len(winners) == 1 else None
