# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 221: INDEX.md stays true. The daemon runs two plain checks (lines
whose path is gone; places this turn's files live in that INDEX has no line
for, offered once) and names what it finds in the record turn and the
memory pass; the agent judges.

Fixture lines copy the SHAPES of the owner's real INDEX files (backticked
and bare paths, several paths per line joined by commas, ``+`` and `` / ``,
globs, ``{a,b}`` braces, ``YYYY-MM-DD`` placeholders, paths relative to the
line's first path, ``~`` and absolute paths, archive lines), never their
contents. A false "dead" destroys a good line (the agent is told to fix or
delete it), so every uncertain token is skipped.
"""

from __future__ import annotations

import json
import os

import pytest

from agent_os.agent import memory_editor as E
from agent_os.agent import memory_entries as M


def _touch(root, rel, text="x"):
    path = os.path.join(str(root), *rel.rstrip("/").split("/"))
    if rel.endswith("/"):
        os.makedirs(path, exist_ok=True)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _dead(root, index):
    return M.dead_index_lines(str(root), index)


# ---------------------------------------------------------------------------
# Check A — dead lines
# ---------------------------------------------------------------------------


def test_a_line_whose_path_exists_is_alive_and_a_missing_one_is_dead(tmp_path):
    _touch(tmp_path, "docs/a.md")
    index = ("# INDEX\n\n## Docs\n- `docs/a.md` — the spec\n"
             "- `docs/gone.md` — an old report\n- notes/ — scratch notes\n")
    assert _dead(tmp_path, index) == [
        ("- `docs/gone.md` — an old report", ["docs/gone.md"]),
        ("- notes/ — scratch notes", ["notes/"]),
    ]


def test_a_line_with_several_paths_names_only_the_missing_ones(tmp_path):
    _touch(tmp_path, "orbital/PROJECT_STATE.md")
    _touch(tmp_path, "orbital/LESSONS.md")
    line = ("- `orbital/PROJECT_STATE.md`, `orbital/DECISIONS.md`, "
            "`orbital/LESSONS.md` — state, decisions, lessons")
    assert _dead(tmp_path, line + "\n") == [(line, ["orbital/DECISIONS.md"])]
    bare = "- strategy/a.md, strategy/b.md — two notes"
    _touch(tmp_path, "strategy/a.md")
    assert _dead(tmp_path, bare + "\n") == [(bare, ["strategy/b.md"])]


def test_plus_and_slash_joined_paths_resolve_like_the_line_means_them(tmp_path):
    """``a/b/TEMPLATE.md + README.md`` and ``scripts/ + video-samples/``
    name siblings of the first path; ``x.toml / y.ini`` are root files."""
    _touch(tmp_path, "content/briefings/TEMPLATE.md")
    _touch(tmp_path, "content/briefings/README.md")
    _touch(tmp_path, "content/research/scripts/")
    _touch(tmp_path, "content/research/video-samples/")
    _touch(tmp_path, "pyproject.toml")
    _touch(tmp_path, "pytest.ini")
    index = (
        "- `content/briefings/TEMPLATE.md` + `README.md` — format and workflow\n"
        "- `content/research/scripts/` + `video-samples/` — analysis scripts and data\n"
        "- pyproject.toml / pytest.ini / conftest.py — package and test config\n"
    )
    assert _dead(tmp_path, index) == [
        ("- pyproject.toml / pytest.ini / conftest.py — package and test config",
         ["conftest.py"]),
    ]


def test_a_path_that_lives_one_folder_down_is_not_reported(tmp_path):
    """A line under a "src/pkg/" heading that names ``member.py``, or
    ``concepts/orbit/`` after ``prototypes/dash/concepts/rings/``: the line
    is imprecise, not dead."""
    _touch(tmp_path, "src/pkg/member.py")
    _touch(tmp_path, "prototypes/dash/concepts/rings/")
    _touch(tmp_path, "prototypes/dash/concepts/orbit/")
    index = (
        "## Runtime (src/pkg/)\n- member.py / adapter.py — state machine\n"
        "- `prototypes/dash/concepts/rings/`, `concepts/orbit/` — earlier concepts\n"
    )
    assert _dead(tmp_path, index) == [
        ("- member.py / adapter.py — state machine", ["adapter.py"]),
    ]


def test_globs_are_alive_when_they_match_anything(tmp_path):
    _touch(tmp_path, "BACKLOG/items/BACKLOG-12.md")
    index = ("- `BACKLOG/items/BACKLOG-*.md` — one filing per item\n"
             "- `demo/*-talking-head.mp4` — raw takes\n")
    assert _dead(tmp_path, index) == [
        ("- `demo/*-talking-head.mp4` — raw takes", ["demo/*-talking-head.mp4"]),
    ]


@pytest.mark.parametrize("line", [
    "- orbital/instructions/{project_goals,user_directives}.md — goals and directives",
    "- `content/briefings/YYYY-MM-DD-briefing.md` — one briefing a day",
    "- `docs/<name>.md` — one page per topic",
    "- `docs/31～38-*.md` — install and run guides",
    "- `specs/SPEC-00…09.md` — the specs",
    "- ~/.config/tool/config.toml — CLI credentials, outside the workspace",
    "- /etc/hosts — the hosts file",
    "- https://example.com/docs — upstream docs",
    "- `*dreaming*.md|html` — explainers",
    "- Workspace root — research deliverables, flat",
    "- Overview — what this project is",
    "- `my notes/draft.md` — a path with a space that does not exist",
    "- `../sibling/x.md` — outside the folder",
    "- `docs/**/old.md` — a recursive glob",
    "- [the guide](docs/guide.md) — a link",
    "- 参照账号 @someone：信息中转型；差异点见 docs/relay/workflow.md",
])
def test_uncertain_tokens_are_never_reported(tmp_path, line):
    assert _dead(tmp_path, line + "\n") == []


def test_archive_lines_headings_comments_and_prose_are_never_reported(tmp_path):
    index = (
        "<!--format INDEX is a navigation map ONLY: '- path — one sentence' bullets-->\n"
        "# INDEX\n"
        "## PROJECT_STATE.md — Current status\n"
        "Navigation map for `gone/` — prose, not a bullet.\n"
        "- orbital/PROJECT_STATE_ARCHIVE.md — 3 archived entries: x. Contents table at the top; grep id:<id>.\n"
        "- `orbital/DECISIONS_ARCHIVE.md` — to be described\n"
        "[... older content trimmed from this view — read the file on disk for the full text ...]\n"
        "```\n- gone/ — inside a code fence\n```\n"
    )
    assert _dead(tmp_path, index) == []


def test_a_missing_relative_dot_path_and_a_backslash_path_are_checked(tmp_path):
    _touch(tmp_path, "docs/win.md")
    index = "- ./jobs/ — run output\n- docs\\win.md — written on Windows\n"
    assert _dead(tmp_path, index) == [("- ./jobs/ — run output", ["./jobs/"])]


def test_an_absolute_path_inside_the_workspace_is_checked(tmp_path):
    _touch(tmp_path, "docs/a.md")
    root = str(tmp_path).replace(os.sep, "/")
    index = f"- {root}/docs/a.md — alive\n- {root}/docs/b.md — gone\n"
    assert _dead(tmp_path, index) == [(f"- {root}/docs/b.md — gone", [f"{root}/docs/b.md"])]


def test_indented_numbered_and_star_bullets_count(tmp_path):
    index = "  - `a/` — sub\n1. `b.md` — numbered\n* `c.md` — star\n"
    assert [line for line, _ in _dead(tmp_path, index)] == [
        "  - `a/` — sub", "1. `b.md` — numbered", "* `c.md` — star"]


def test_no_index_empty_index_or_no_parseable_line_reports_nothing(tmp_path):
    assert _dead(tmp_path, None) == []
    assert _dead(tmp_path, "") == []
    assert _dead(tmp_path, "# INDEX\n\nNothing listed yet.\n") == []


def test_a_search_that_hits_its_bound_reports_nothing_it_could_not_settle(tmp_path, monkeypatch):
    """Bounded work: when the folder walk stops early, a path that is not
    at the root counts as unknown, never dead."""
    _touch(tmp_path, "a/b/c/")
    monkeypatch.setattr(M, "INDEX_WALK_MAX_DIRS", 1)
    assert _dead(tmp_path, "- `gone.md` — x\n") == []


def test_an_unreadable_workspace_reports_nothing(tmp_path):
    assert _dead(tmp_path / "nope", "- `gone.md` — x\n") == []


# ---------------------------------------------------------------------------
# Check B — unlisted places
# ---------------------------------------------------------------------------


def _places(index, paths, workspace="/ws", offered=()):
    return M.unlisted_places(workspace, index, paths, offered=offered)


def test_the_spec_examples():
    listed = "- `orbital/` — memory\n"
    assert _places(listed, ["reports/2026/q4/a.md"]) == ["reports/"]
    docs = "- `docs/verification/` — runbooks\n"
    assert _places(docs, ["docs/i18n/x.md"]) == ["docs/i18n/"]
    assert _places(docs, ["notes.md"]) == ["notes.md"]
    # docs/ contains a listed folder, and the file sits directly in it.
    assert _places(docs, ["docs/new.md"]) == ["docs/new.md"]


def test_a_file_is_covered_by_its_own_line_an_ancestor_or_a_glob():
    index = (
        "- `src/` — code\n"
        "- docs/spec.md — the spec\n"
        "- `BACKLOG/items/BACKLOG-*.md` — filings\n"
        "- `briefings/YYYY-MM-DD-briefing.md` — one a day\n"
        "- content/{drafts/,published/} — the pipeline\n"
        "- `docs/<topic>/README.md` — topic readmes\n"
    )
    paths = ["src/a/b.py", "docs/spec.md", "BACKLOG/items/BACKLOG-9.md",
             "briefings/2026-12-15-briefing.md", "content/drafts/x.md",
             "docs/api/README.md"]
    assert _places(index, paths) == []


def test_never_offered_orbital_dot_dependency_and_instruction_files():
    index = "- `docs/` — docs\n"
    paths = ["orbital/x.md", "ORBITAL/y.md", ".github/ci.yml", "a/.cache/z",
             "node_modules/p/i.js", "web/node_modules/p/i.js", "x/__pycache__/m.pyc",
             "CLAUDE.md", "AGENTS.md", ".claude/settings.json"]
    assert _places(index, paths) == []


def test_paths_outside_the_workspace_are_ignored_and_absolute_ones_inside_are_mapped(tmp_path):
    ws = str(tmp_path)
    index = "- `docs/` — docs\n"
    paths = ["../elsewhere/a.md", "/tmp/other/x.md", os.path.join(ws, "reports", "r.md"),
             "./notes/n.md"]
    assert M.unlisted_places(ws, index, paths) == ["reports/", "notes/"]


def test_offered_places_are_never_offered_again_and_duplicates_collapse():
    index = "- `docs/` — docs\n"
    paths = ["reports/a.md", "reports/b.md", "notes/c.md"]
    assert _places(index, paths, offered=["reports/"]) == ["notes/"]


def test_no_index_empty_index_or_no_parseable_line_offers_nothing():
    for index in (None, "", "# INDEX\n\nNothing yet.\n"):
        assert _places(index, ["reports/a.md"]) == []


@pytest.mark.skipif(os.name != "nt" and not os.path.exists("/System"),
                    reason="case-insensitive comparison applies on macOS and Windows")
def test_case_differences_do_not_make_a_place_unlisted_on_case_insensitive_systems():
    assert _places("- `Docs/` — docs\n", ["docs/a.md"]) == []


def test_top_level_catch_up_lists_uncovered_entries_folders_first(tmp_path):
    for rel in ("docs/verification/", "reports/", "assets/", "node_modules/x/",
                ".git/", "orbital/", "README.md", "CLAUDE.md", "build.py", "zeta/"):
        _touch(tmp_path, rel)
    index = "- `docs/verification/` — runbooks\n- `assets/` — logos\n"
    assert M.unlisted_top_level(str(tmp_path), index) == [
        "reports/", "zeta/", "build.py", "README.md"]
    assert M.unlisted_top_level(str(tmp_path), index, offered=["reports/", "README.md"]) == [
        "zeta/", "build.py"]


def test_top_level_catch_up_is_bounded_and_safe(tmp_path, monkeypatch):
    for i in range(30):
        _touch(tmp_path, f"f{i:02d}/")
    index = "- `docs/` — docs\n"
    monkeypatch.setattr(M, "INDEX_SCAN_MAX_ENTRIES", 10)
    assert len(M.unlisted_top_level(str(tmp_path), index)) == 10
    assert M.unlisted_top_level(str(tmp_path / "missing"), index) == []
    assert M.unlisted_top_level(str(tmp_path), None) == []


# ---------------------------------------------------------------------------
# Offered-once memory in orbital/.memory_cleanup.json
# ---------------------------------------------------------------------------


def _orb(tmp_path):
    orb = os.path.join(str(tmp_path), "orbital")
    os.makedirs(orb, exist_ok=True)
    return orb


def test_offered_places_round_trip_and_keep_every_other_key(tmp_path):
    orb = _orb(tmp_path)
    with open(os.path.join(orb, ".memory_cleanup.json"), "w", encoding="utf-8") as fh:
        json.dump({"state": 1, "editor_last_run": "2026-12-01T00:00:00+00:00",
                   "editor_last_outcome": "edited", "future_key": [1]}, fh)
    E.mark_offered(orb, ["reports/", "notes.md"])
    E.mark_offered(orb, ["reports/", "zeta/"])
    data = E.read_marker(orb)
    assert data["index_offered"] == ["reports/", "notes.md", "zeta/"]
    assert data["state"] == 1 and data["future_key"] == [1]
    assert data["editor_last_outcome"] == "edited"
    assert E.offered_places(orb) == ["reports/", "notes.md", "zeta/"]


def test_a_pass_marker_write_keeps_the_offered_list(tmp_path):
    orb = _orb(tmp_path)
    E.mark_offered(orb, ["reports/"])
    E.write_marker(orb, editor_ran_at=None)
    assert E.offered_places(orb) == ["reports/"]


def test_the_offered_list_is_capped_oldest_first(tmp_path, monkeypatch):
    orb = _orb(tmp_path)
    monkeypatch.setattr(E, "INDEX_OFFERED_MAX", 3)
    E.mark_offered(orb, ["a/", "b/", "c/", "d/"])
    assert E.offered_places(orb) == ["b/", "c/", "d/"]


def test_a_marker_holding_only_the_offered_list_is_not_a_past_pass(tmp_path):
    orb = _orb(tmp_path)
    _touch(tmp_path, "orbital/PROJECT_STATE.md")
    E.mark_offered(orb, ["reports/"])
    assert E.has_delta(orb) is True
    assert E.watermark(orb) is None


def test_the_readers_an_older_daemon_has_ignore_the_new_key(tmp_path):
    """has_delta / watermark / grown_since_no_change / auto_run_due are the
    readers older daemons ship (unchanged here for a marker written by a
    pass): the new key changes none of their answers."""
    orb = _orb(tmp_path)
    _touch(tmp_path, "orbital/PROJECT_STATE.md", "x" * 100)
    E.write_marker(orb, editor_ran_at=None)
    before = (E.has_delta(orb), E.watermark(orb), E.grown_since_no_change(orb, ["state"]),
              E.auto_run_due(orb))
    E.mark_offered(orb, ["reports/"])
    after = (E.has_delta(orb), E.watermark(orb), E.grown_since_no_change(orb, ["state"]),
             E.auto_run_due(orb))
    assert before == after


def test_a_marker_that_cannot_be_written_never_raises(tmp_path):
    E.mark_offered(os.path.join(str(tmp_path), "no", "such", "dir\x00"), ["a/"])


# ---------------------------------------------------------------------------
# The record rows (§4.2): unchanged bytes when nothing is found, the blocks
# when something is.
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402

from agent_os.agent import loop as L  # noqa: E402
from agent_os.agent.loop import (  # noqa: E402
    build_memory_record_text, build_worker_memory_record_text,
)

# The wording the build changed on purpose (spec 221 §4.2), as it was before.
_OLD_MANAGER_INDEX_CLAUSE = (
    "LESSONS.md. Only if the set of important files changed (a new artifact, a key\n"
    "file, a renamed path), add a line to INDEX.md: 'path — what it is', for a\n"
    "folder or topic; never a decision, status or lesson there.\n")
_OLD_MANAGER_TIDY = (
    "it that is no longer true. Do not tidy DECISIONS.md, LESSONS.md or INDEX.md.\n")
_OLD_WORKER_LESSON = "if this turn settled a decision or taught a non-obvious lesson.\n"
_OLD_WORKER_EDIT_ONLY = (
    "Edit only those files and write only what you already know,\n"
    "then stop without further reply.\n")

# sha256 of each text as the base (batch/1214 @ 5a092f51) built it, for the
# scenarios in ``_golden_texts`` (run/1215-index/golden.py made them).
_GOLDEN = {
    "manager_plain": "1a798795a3a2fa565507ff8a4264503062503c38ceb402c833c4fda487989ace",
    "manager_compaction_unrecorded": "d2390847e40442e33e4d799c5873f5c09a2b21f0da0d187d44e73cab395e4f2c",
    "manager_empty": "34e567232955c24b2f62332b9fddd6b9789fa112cd3629203d5617d99c4c1211",
    "worker_plain": "7437b2f6245c342b058731b74ceb6c4081f5d9a0e479a102990abe57a4c49a33",
    "worker_goals_worktree": "179f54702aa6a4a6d1902a55f71478f5e62be0f37717009ea3b039c14934b75d",
}


def _seed_golden(ws):
    files = {
        "orbital/PROJECT_STATE.md": "# Project State\n- current focus: launch page\n- next: write copy\n",
        "orbital/DECISIONS.md": "# Decisions\n- chose Vite\n",
        "orbital/LESSONS.md": "# Lessons\n- never trust a green local build\n",
        "orbital/INDEX.md": "# Index\n- docs/ — design notes\n",
        "orbital/instructions/project_goals.md": "# Goals\nShip it.\n",
    }
    for rel, text in files.items():
        _touch(ws, rel, text)
    _touch(ws, "docs/")


def _golden_texts(tmp_path, *, notes=None):
    ws = tmp_path / "ws"
    _seed_golden(ws)
    empty = tmp_path / "empty"
    empty.mkdir()
    return {
        "manager_plain": build_memory_record_text(
            str(ws), ["docs/a.md"], ["codex (completed)"], index_notes=notes),
        "manager_compaction_unrecorded": build_memory_record_text(
            str(ws), ["docs/b.md"], [], trigger="compaction", unrecorded_files=["docs/a.md"],
            index_notes=notes),
        "manager_empty": build_memory_record_text(str(empty), [], [], index_notes=notes),
        "worker_plain": build_worker_memory_record_text(["docs/a.md"], index_notes=notes),
        "worker_goals_worktree": build_worker_memory_record_text(
            ["docs/a.md"], goals_missing=True, memory_dir="/proj/orbital", index_notes=notes),
    }


def _undo_deliberate_wording(name, text):
    if name.startswith("manager"):
        assert L._MANAGER_INDEX_CLAUSE in text and L._MANAGER_TIDY in text
        return (text.replace(L._MANAGER_INDEX_CLAUSE, _OLD_MANAGER_INDEX_CLAUSE)
                .replace(L._MANAGER_TIDY, _OLD_MANAGER_TIDY))
    rule = L.INDEX_LINE_RULE
    edit_only = L._WORKER_EDIT_ONLY
    if name == "worker_goals_worktree":
        rule = rule.replace("orbital/", "/proj/orbital/")
        edit_only = edit_only.replace("orbital/", "/proj/orbital/")
    assert _OLD_WORKER_LESSON + rule in text and edit_only in text
    return (text.replace(_OLD_WORKER_LESSON + rule, _OLD_WORKER_LESSON)
            .replace(edit_only, _OLD_WORKER_EDIT_ONLY))


@pytest.mark.parametrize("notes", [None, "empty"])
def test_when_nothing_is_found_the_rows_are_the_old_bytes_but_for_the_new_wording(tmp_path, notes):
    found = E.IndexNotes() if notes == "empty" else None
    for name, text in _golden_texts(tmp_path, notes=found).items():
        old = _undo_deliberate_wording(name, text)
        assert hashlib.sha256(old.encode("utf-8")).hexdigest() == _GOLDEN[name], name


def test_the_definition_is_one_text_shared_by_both_rows_and_the_memory_pass(tmp_path):
    rule = L.INDEX_LINE_RULE
    for phrase in ("one line for the folder, not one per file",
                   "the source of truth for something",
                   "a convention the\nname does not tell",
                   "No\ncounts or ranges in a line"):
        assert phrase in rule
    assert rule in build_memory_record_text(str(tmp_path), [], [])
    assert rule in build_worker_memory_record_text([])
    task = E.build_task_message(
        sizes={k: (1, 2, 3) for k in E.LIVE_KEYS}, folded=[], over=[], forced=False,
        pointer_paths=[], last_pass=None, sessions=[], today="2026-12-15", tool_cap=12,
        unlisted=["reports/"])
    assert " ".join(rule.split()) in " ".join(task.split())


def _notes():
    return E.IndexNotes(
        dead=[("- `docs/gone.md` — an old report", ["docs/gone.md"]),
              ("- `orbital/x/`, `a/{b}.md` — two", ["orbital/x/"])],
        places=["reports/", "notes.md"])


def test_the_manager_row_quotes_dead_lines_verbatim_and_names_unlisted_places(tmp_path):
    _seed_golden(tmp_path)
    text = build_memory_record_text(str(tmp_path), ["reports/r.md"], [], index_notes=_notes())
    assert ("These orbital/INDEX.md lines name a path that no longer exists. Fix the\n"
            "path, or delete the line, even if nothing else is worth recording:\n"
            "- `docs/gone.md` — an old report\n  (missing: docs/gone.md)\n"
            "- `orbital/x/`, `a/{b}.md` — two\n  (missing: orbital/x/)\n") in text
    assert ("The changed files live in places orbital/INDEX.md has no line for: reports/, notes.md.\n"
            "Give one a line only if it belongs under the INDEX rule in this message;\n"
            "skipping is a valid answer.\n") in text
    # In the head, before the standing instructions and the file excerpts.
    assert text.index("no longer exists") < text.index("If so, update orbital/PROJECT_STATE.md")


def test_the_worker_row_carries_the_blocks_and_still_ends_on_nothing_to_record():
    text = build_worker_memory_record_text(["reports/r.md"], index_notes=_notes())
    assert "- `docs/gone.md` — an old report\n  (missing: docs/gone.md)\n" in text
    assert "no line for: reports/, notes.md.\n" in text
    assert text.endswith("If nothing durable happened, reply exactly: nothing to record")
    assert text.index("no longer exists") < text.index("If so, update orbital/PROJECT_STATE.md")


def test_in_a_session_worktree_quoted_lines_stay_verbatim_and_paths_go_absolute():
    text = build_worker_memory_record_text(
        ["reports/r.md"], memory_dir="/proj/orbital", index_notes=_notes())
    # The quoted line is the file's exact text (the worker edits with it).
    assert "- `orbital/x/`, `a/{b}.md` — two\n  (missing: orbital/x/)\n" in text
    # Every instruction names the project's own memory, not the worktree's.
    assert "These /proj/orbital/INDEX.md lines name a path" in text
    assert "places /proj/orbital/INDEX.md has no line for" in text
    assert "update /proj/orbital/PROJECT_STATE.md" in text
    assert "A line belongs in /proj/orbital/INDEX.md" in text


# ---------------------------------------------------------------------------
# The manager's record turn, through a real AgentLoop.run()
# ---------------------------------------------------------------------------

from tests.unit.test_memory_record_turn import (  # noqa: E402
    _memory_rows, _reply, _rig, _ScriptedLLM, _tool_calls,
)

_ARCHIVE_LINE = ("- orbital/PROJECT_STATE_ARCHIVE.md — 2 archived entries, 2026-12-01 to "
                 "2026-12-02: old state. Contents table at the top; grep id:<id>.")
_INDEX = ("# INDEX\n"
          "- `docs/` — design notes\n"
          "- `old/report.md` — the launch report\n"
          + _ARCHIVE_LINE + "\n")


def _seed_index(tmp_path, index=_INDEX):
    _touch(tmp_path, "docs/")
    _touch(tmp_path, "orbital/PROJECT_STATE_ARCHIVE.md", "# Archive\n")
    _touch(tmp_path, "orbital/INDEX.md", index)


def _read(tmp_path, rel):
    with open(os.path.join(str(tmp_path), rel), encoding="utf-8") as fh:
        return fh.read()


@pytest.mark.asyncio
async def test_the_manager_row_names_both_findings_and_the_offer_is_remembered(tmp_path):
    llm = _ScriptedLLM([
        _tool_calls(("tc1", "write", {"path": "reports/q4/summary.md", "content": "sum"})),
        _reply("Report written."),
        # The record turn edits INDEX: replaces the dead line with the new
        # place and (a model slip) takes the archive line with it.
        _tool_calls(("tc2", "edit", {
            "path": "orbital/INDEX.md",
            "old_text": "- `old/report.md` — the launch report\n" + _ARCHIVE_LINE,
            "new_text": "- `reports/` — quarterly reports"})),
        _reply("Recorded."),
    ])
    session, _tools, loop = _rig(tmp_path, llm)
    _seed_index(tmp_path)
    await loop.run()

    row = _memory_rows(session)[0]["content"]
    assert "- `old/report.md` — the launch report\n  (missing: old/report.md)\n" in row
    assert "has no line for: reports/.\n" in row
    assert E.offered_places(os.path.join(str(tmp_path), "orbital")) == ["reports/"]
    index = _read(tmp_path, "orbital/INDEX.md")
    assert "- `reports/` — quarterly reports" in index
    assert "old/report.md" not in index
    # §4.5: the archive line the edit dropped is back, verbatim.
    assert _ARCHIVE_LINE in index


@pytest.mark.asyncio
async def test_a_place_offered_once_is_not_offered_by_the_next_turn(tmp_path):
    llm = _ScriptedLLM([
        _tool_calls(("tc1", "write", {"path": "reports/a.md", "content": "a"})),
        _reply("Done."),
        _reply("nothing to record"),
        _tool_calls(("tc3", "write", {"path": "reports/b.md", "content": "b"})),
        _reply("Done again."),
        _reply("nothing to record"),
    ])
    session, _tools, loop = _rig(tmp_path, llm)
    _seed_index(tmp_path, "# INDEX\n- `docs/` — design notes\n")
    await loop.run()
    from agent_os.agent.session import persist_user_row
    persist_user_row(session, "One more report.")
    await loop.run()
    first, second = [r["content"] for r in _memory_rows(session)]
    assert "has no line for: reports/." in first
    assert "has no line for" not in second


@pytest.mark.asyncio
async def test_a_failing_check_leaves_the_row_as_it_was_and_the_turn_runs(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("check exploded")

    monkeypatch.setattr(M, "dead_index_lines", boom)
    monkeypatch.setattr(M, "unlisted_places", boom)
    llm = _ScriptedLLM([
        _tool_calls(("tc1", "write", {"path": "reports/a.md", "content": "a"})),
        _reply("Done."),
        _reply("nothing to record"),
    ])
    session, _tools, loop = _rig(tmp_path, llm)
    _seed_index(tmp_path)
    await loop.run()
    row = _memory_rows(session)[0]["content"]
    assert "no longer exists" not in row and "has no line for" not in row
    assert llm.calls == 3


@pytest.mark.asyncio
async def test_a_hanging_check_never_holds_the_record_turn(tmp_path, monkeypatch):
    import time as _time

    def slow(*_a, **_k):
        _time.sleep(1.0)
        return E.IndexNotes(places=["late/"])

    monkeypatch.setattr(E, "index_notes", slow)
    monkeypatch.setattr(E, "INDEX_NOTES_TIMEOUT_S", 0.05)
    llm = _ScriptedLLM([_reply("Done."), _reply("nothing to record")])
    session, _tools, loop = _rig(tmp_path, llm)
    started = _time.monotonic()
    await loop.run()
    assert _time.monotonic() - started < 0.9
    assert "late/" not in _memory_rows(session)[0]["content"]
    assert E.offered_places(os.path.join(str(tmp_path), "orbital")) == []


# ---------------------------------------------------------------------------
# The pinned worker's [Orbital memory] message
# ---------------------------------------------------------------------------

from tests.unit import test_worker_memory_record as W  # noqa: E402


async def _until(cond, timeout=3.0):
    import asyncio
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


@pytest.mark.asyncio
async def test_the_pinned_worker_is_asked_with_both_blocks_and_its_index_edit_keeps_archives(tmp_path):
    _seed_index(tmp_path)
    _touch(tmp_path, "src/api/routes.py")
    _touch(tmp_path, "tests/test_routes.py")
    mgr, sub = W._manager(tmp_path)
    session = W._plant_session(mgr, tmp_path)
    await mgr.inject_system_message(W.PROJECT, "[Sub-agent] codex completed. Summary: Done.",
                                    session_id=W.SID, meta=W._completed_meta())
    await _until(lambda: sub.send.await_count == 1)
    text = sub.send.call_args.args[2]
    assert "- `old/report.md` — the launch report\n  (missing: old/report.md)\n" in text
    # Spec 224 B3: the free slots carry the catch-up (here the worker's
    # transcript file at the top level), offered with the turn's places.
    assert ("has no line for: src/, tests/.\n"
            "orbital/INDEX.md also has no line for: codex.jsonl.\n") in text
    assert text.endswith("If nothing durable happened, reply exactly: nothing to record")
    await _until(lambda: E.offered_places(os.path.join(str(tmp_path), "orbital"))
                 == ["src/", "tests/", "codex.jsonl"])

    # The worker edits INDEX with its own tools and drops the archive line.
    _touch(tmp_path, "orbital/INDEX.md", "# INDEX\n- `docs/` — design notes\n- `src/` — the API\n")
    dispatch_id = sub.send.call_args.kwargs["dispatch_id"]
    await mgr.inject_system_message(
        W.PROJECT, f'[Sub-agent] Message sent to {W.HANDLE}: "[Orbital memory] …".',
        session_id=W.SID, meta={"dispatch_id": dispatch_id, "handle": W.HANDLE,
                                "suppress_wake": True})
    await mgr.inject_system_message(
        W.PROJECT, "[Sub-agent] codex completed. Summary: recorded.",
        session_id=W.SID, meta=W._completed_meta(reply="recorded"))
    await W._settle(mgr)
    index = _read(tmp_path, "orbital/INDEX.md")
    assert "- `src/` — the API" in index and _ARCHIVE_LINE in index

    # The next reminder names neither place again.
    await mgr.inject_system_message(W.PROJECT, "[Sub-agent] codex completed. Summary: more.",
                                    session_id=W.SID, meta=W._completed_meta())
    await _until(lambda: sub.send.await_count == 2)
    assert "has no line for" not in sub.send.call_args.args[2]


@pytest.mark.asyncio
async def test_a_failed_reminder_send_offers_nothing_and_keeps_no_snapshot(tmp_path):
    _seed_index(tmp_path)
    _touch(tmp_path, "src/api/routes.py")
    mgr, sub = W._manager(tmp_path)
    sub.send.return_value = "Error: worker gone"
    W._plant_session(mgr, tmp_path)
    await mgr.inject_system_message(W.PROJECT, "[Sub-agent] codex completed. Summary: Done.",
                                    session_id=W.SID, meta=W._completed_meta())
    await _until(lambda: sub.send.await_count == 1)
    await W._settle(mgr)
    assert E.offered_places(os.path.join(str(tmp_path), "orbital")) == []
    assert mgr._worker_index_before == {}


# ---------------------------------------------------------------------------
# Catch-up through the memory pass (§4.4)
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

from agent_os.agent.workspace_files import WorkspaceFileManager, run_session_end_routine  # noqa: E402


def test_the_task_message_names_the_unlisted_entries_with_the_rule():
    task = E.build_task_message(
        sizes={k: (1, 2, 3) for k in E.LIVE_KEYS}, folded=[], over=[], forced=False,
        pointer_paths=[], last_pass=None, sessions=[], today="2026-12-15", tool_cap=12,
        unlisted=["reports/", "notes.md"])
    assert ("1. INDEX.md has no line for these top-level entries, and they were never offered:\n"
            "   reports/, notes.md\n") in task
    assert "   A line belongs in orbital/INDEX.md ('path — what it is') only when a session\n" in task
    # Bounded looking: the first live pass spent its 12 calls reading files.
    assert "do not open the files inside. Add the lines in one edit." in task
    assert "2. If nothing is finished or superseded, say so and stop." in task
    without = E.build_task_message(
        sizes={k: (1, 2, 3) for k in E.LIVE_KEYS}, folded=[], over=[], forced=False,
        pointer_paths=[], last_pass=None, sessions=[], today="2026-12-15", tool_cap=12)
    assert "top-level entries" not in without


class _Turn:
    def __init__(self):
        self.tasks = []

    async def __call__(self, task_text):
        self.tasks.append(task_text)
        return E.TurnResult(mode="disk", llm_calls=1)


def _catchup_ws(tmp_path, n=3):
    # Spec 224 B3: an entry is offered only when it holds a tracked file, and
    # the most recently changed comes first (area00 is the newest here).
    import time as _time
    for i in range(n):
        _touch(tmp_path, f"area{i:02d}/notes.md")
        t = _time.time() - 100 * (i + 1)
        os.utime(os.path.join(str(tmp_path), f"area{i:02d}", "notes.md"), (t, t))
        os.utime(os.path.join(str(tmp_path), f"area{i:02d}"), (t, t))
    _touch(tmp_path, "docs/")
    wf = WorkspaceFileManager(str(tmp_path))
    wf.write("index", "# INDEX\n- `docs/` — design notes\n")
    wf.write("state", "# Project State\n- now: x\n")
    return wf


async def _pass(wf, run_turn, uuid="s1"):
    return await run_session_end_routine(
        MagicMock(), MagicMock(), wf, session_uuid=uuid, bypass_idempotency=True,
        project_id="p", list_sessions=lambda: [], run_turn=run_turn)


@pytest.mark.asyncio
async def test_unlisted_entries_make_the_pass_due_and_are_named_once(tmp_path, monkeypatch):
    E._RUNNING.clear()
    monkeypatch.setattr(E, "INDEX_CATCHUP_PER_PASS", 2)
    wf = _catchup_ws(tmp_path, n=3)
    turn = _Turn()
    assert await _pass(wf, turn) == "no_change"
    assert "area00/, area01/" in turn.tasks[0]
    # The rest wait for a later pass (a live file changed since).
    from datetime import datetime, timedelta, timezone
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(hours=4))
    wf.write("state", "# Project State\n- now: y\n")
    await _pass(wf, turn)
    assert "area02/" in turn.tasks[1] and "area00/" not in turn.tasks[1]
    # Everything offered: nothing over budget, so no pass at all.
    wf.write("state", "# Project State\n- now: z\n")
    assert await _pass(wf, turn) == "not_needed"
    assert len(turn.tasks) == 2
    assert E.offered_places(wf.dir) == ["area00/", "area01/", "area02/"]


@pytest.mark.asyncio
async def test_without_a_memory_turn_the_catch_up_is_no_reason(tmp_path):
    E._RUNNING.clear()
    wf = _catchup_ws(tmp_path)
    assert await _pass(wf, None) == "not_needed"
    assert E.offered_places(wf.dir) == []


@pytest.mark.asyncio
async def test_a_declined_memory_turn_offers_nothing(tmp_path):
    E._RUNNING.clear()
    wf = _catchup_ws(tmp_path)

    async def declined(_text):
        return None

    await _pass(wf, declined)
    assert E.offered_places(wf.dir) == []


def _catchup_loop(tmp_path, calls, *, scratch=False):
    from agent_os.agent import loop as loop_mod

    async def refresh(trigger):
        calls.append(trigger)
        return "no_change"

    session = MagicMock()
    session.session_uuid = "sess"
    session.origin = "chat"
    session.source = None
    session.is_stopped.return_value = False
    cm = MagicMock()
    cm._base_ctx = SimpleNamespace(workspace=str(tmp_path), is_scratch=scratch)
    loop_mod._PROJECT_REFRESH.clear()
    return loop_mod.AgentLoop(
        session=session, provider=MagicMock(), tool_registry=MagicMock(),
        context_manager=cm, on_session_end_refresh=refresh, project_dir=str(tmp_path))


@pytest.mark.asyncio
async def test_a_run_start_schedules_the_catch_up_under_the_existing_gates(tmp_path):
    from datetime import datetime, timedelta, timezone
    E._RUNNING.clear()
    wf = _catchup_ws(tmp_path)
    calls = []
    lp = _catchup_loop(tmp_path, calls)
    # The last pass ran a minute ago: not due, however many entries wait.
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(minutes=1))
    wf.write("state", "# Project State\n- now: changed\n")
    assert lp._maybe_schedule_index_catchup() is False
    # Old enough and changed since: due.
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(hours=4))
    wf.write("state", "# Project State\n- now: changed again\n")
    assert lp._maybe_schedule_index_catchup() is True
    await lp.drain_refresh()
    assert calls == ["index_catchup"]
    # Debounced right after.
    assert lp._maybe_schedule_index_catchup() is False


def test_no_catch_up_without_unlisted_entries_in_quick_tasks_or_in_the_memory_session(tmp_path):
    E._RUNNING.clear()
    wf = _catchup_ws(tmp_path, n=0)
    assert _catchup_loop(tmp_path, [])._maybe_schedule_index_catchup() is False
    _touch(tmp_path, "new-area/")
    assert _catchup_loop(tmp_path, [], scratch=True)._maybe_schedule_index_catchup() is False
    lp = _catchup_loop(tmp_path, [])
    lp._session.origin = "memory"
    assert lp._maybe_schedule_index_catchup() is False
    del wf


# ---------------------------------------------------------------------------
# The pinned worker's standing instructions (§4.3)
# ---------------------------------------------------------------------------


def test_the_pinned_prompt_lets_the_worker_add_or_fix_an_index_line_and_nothing_more(tmp_path):
    from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
    ws = str(tmp_path)
    flat = " ".join(render_sub_agent_prompt(ws, None, "codex", ["codex"], pinned=True).split())
    index = os.path.join(ws, "orbital", "INDEX.md")
    assert "NEVER touch" not in flat
    assert (f"When an \"[Orbital memory]\" message asks, you may add a line to {index} "
            "or fix a line it names.") in flat
    assert ("NEVER reorganize, dedupe, trim, or rewrite these files or "
            f"{index}") in flat
    # Dispatched (non-pinned) workers still never write memory files.
    plain = render_sub_agent_prompt(ws, None, "codex", ["codex"])
    assert "Do NOT modify these orbital-managed files: PROJECT_STATE.md, DECISIONS.md, LESSONS.md, INDEX.md" in plain
