"""The verified cursor: correct counts whatever happens to the file."""

from __future__ import annotations

import json
import os

import pytest

from ai_houkai.hooks.checkpoint import FOLD_RECIPE, fold_messages
from ai_houkai.transcript_cursor import advance, load_cursor, save_cursor
from ai_houkai.transcripts import human_message, project_from_cwd


def user(text, **kw) -> bytes:
    return json.dumps({"type": "user", "sessionId": "s",
                       "message": {"role": "user", "content": text}, **kw}).encode() + b"\n"


def count(state, line):
    state["n"] = state.get("n", 0) + 1


def step(path, cursor=None, recipe="lines/1"):
    return advance(path, cursor, count, recipe=recipe)


def test_only_new_complete_lines_are_read(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_bytes(b"a\nb\npart")
    cur, outcome = step(f)
    assert (cur.state["n"], cur.offset, outcome) == (2, 4, "ok")
    with open(f, "ab") as h:
        h.write(b"ial\nd\n")
    seen = []
    cur, outcome = advance(f, cur, lambda s, line: seen.append(line), recipe="lines/1")
    assert seen == [b"partial\n", b"d\n"] and outcome == "ok"


def test_a_cursor_survives_a_round_trip(tmp_path):
    f = tmp_path / "t"
    f.write_bytes(b"x\n" * 5000)
    cur, _ = step(f)
    save_cursor(tmp_path / "c.json", cur)
    again, outcome = step(f, load_cursor(tmp_path / "c.json"))
    assert again == cur and outcome == "ok"
    (tmp_path / "c.json").write_text('{"unknown": 1}')
    assert load_cursor(tmp_path / "c.json") is None


def _truncate(f):
    f.write_bytes(f.read_bytes()[:20])


def _rewrite_tail(f):
    data = f.read_bytes()
    with open(f, "r+b") as h:
        h.seek(len(data) - 4)
        h.write(b"\nzz\n")


def _replace(f):
    data = f.read_bytes()
    other = f.with_name("new")
    other.write_bytes(data)
    os.replace(other, f)


@pytest.mark.parametrize("change,why", [
    (_truncate, "rescan_shrunk"), (_rewrite_tail, "rescan_anchor"),
    (_replace, "rescan_inode"), (None, "rescan_recipe"),
])
def test_a_changed_file_is_counted_again(tmp_path, change, why):
    f = tmp_path / "t"
    f.write_bytes(b"123456789\n" * 10)
    cur, _ = step(f)
    if change:
        change(f)
    again, outcome = step(f, cur, recipe="lines/1" if change else "lines/2")
    assert outcome == why
    assert again.state["n"] == f.read_bytes().count(b"\n")


def test_what_counts_as_a_user_message():
    typed = [user("hello"), user([{"type": "text", "text": "look"}, {"type": "image"}])]
    other = [
        user([{"type": "tool_result", "tool_use_id": "1", "content": "out"}]),
        user("<system-reminder>\nx\n</system-reminder>"),
        user("<command-name>/clear</command-name>\n<command-args></command-args>"),
        user("[Request interrupted by user]"), user("[Request interrupted by user for tool use]"),
        user("sub", isSidechain=True), user("skill", isMeta=True),
        user("summary", isCompactSummary=True), user([{"type": "image"}]), user(""),
        b'{"type": "assistant", "message": {"content": "a \\"user\\" says"}}\n',
        b'"user" not json\n', b'["user"]\n',
    ]
    assert [human_message(x) for x in typed] == ["hello", "look\n\n[image]"]
    assert [human_message(x) for x in other] == [None] * len(other)


def test_the_fold_keeps_the_latest_messages_short_and_redacted(tmp_path):
    f = tmp_path / "t"
    key = "sk-" + "abcdefghij1234567890"
    f.write_bytes(b"".join(user(f"m{i}") for i in range(12)) + user(f"use {key}\nnow " + "x" * 300))
    cur, _ = advance(f, None, fold_messages, recipe=FOLD_RECIPE)
    assert cur.state["count"] == 13 and len(cur.state["recent"]) == 10
    last = cur.state["recent"][-1]
    assert len(last) <= 160 and "\n" not in last and key not in last and "REDACTED" in last


@pytest.mark.parametrize("cwd,project", [
    ("/work/My Repo", "my-repo"), ("/work/repo/.claude/worktrees/fix", "repo"),
    ("/work/repo/.claude/worktrees/fix/src", "repo"), ("/w/repo--claude-worktrees-fix", "repo"),
    ("C:\\code\\App", "app"), ("/", None), ("", None),
])
def test_project_names(cwd, project):
    assert project_from_cwd(cwd) == project


def test_home_is_the_workstation(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    assert project_from_cwd("/home/someone") == "workstation"
