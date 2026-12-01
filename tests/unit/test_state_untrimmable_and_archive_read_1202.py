# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1202 follow-ups to 1130 item 2 (PROJECT_STATE kept at its budget by rule).

D1. Some PROJECT_STATE shapes give the rule nothing to move: one long entry
    per section (each section's newest stays), prose with no list entries,
    all-pinned entries, one entry bigger than the whole budget. The file
    stays past its hard cap, the prompt shows only its head, and since 1130
    nobody was told. The agent is told again, only in that case; a file the
    rule can trim still raises no flag and still buys no model run.

D2. An archive that exists but cannot be read is not "no archive": the
    move is skipped and the archive is left as it is, instead of being
    replaced by a fresh one holding only the new section.

D4. An entry already in the archive word for word is not appended again
    when a retried or stale write makes the rule move it a second time.
"""

from __future__ import annotations

import builtins
import collections
import os
import re

import pytest

from agent_os.agent import memory_entries as M
from agent_os.agent import state_blocks
from agent_os.agent import workspace_files as WF
from agent_os.agent.tools.write import WriteTool
from agent_os.agent.workspace_files import WorkspaceFileManager
from agent_os.utils import text_io

TODAY = "2026-12-02"
HARD = M.FILE_BUDGETS["state"]["hard"]
EN = "Competitor scan finished and the report was written to the reports folder for review"
ZH = "竞品动态扫描已跑完，报告已写入目录，等待负责人审阅并给出下一步意见"

UNTRIMMABLE = {
    "one_entry_per_section": "\n".join(
        f"## Section {i}\n- only entry of section {i} {EN}\n" for i in range(300)),
    "prose_no_bullets": "\n\n".join(f"Paragraph {i}. {EN}." for i in range(400)),
    "all_pinned": "## Now\n" + "\n".join(
        f"- P{i} {EN}\n  <!--mem id:p{i:04d} created:2026-01-01 touched:2026-01-01 tag:pinned-->"
        for i in range(200)),
    "one_giant_entry": "- GIANT " + (EN + " ") * 400,
}


def _ws(tmp_path) -> WorkspaceFileManager:
    wf = WorkspaceFileManager(str(tmp_path))
    wf.ensure_dir()
    return wf


def _ids(text: str | None) -> set[str]:
    return {b.id for b in state_blocks.parse(text or "")[1] if b.id}


def _trimmable(n: int = 120, prefix: str = "old") -> str:
    return "\n".join(["## Now"] + [f"- {prefix}{i} {ZH}" for i in range(n)])


def _write_tool(tmp_path, content: str):
    return WriteTool(str(tmp_path)).execute(path="orbital/PROJECT_STATE.md", content=content)


def _deny_reads_of(monkeypatch, path: str):
    """``path`` exists but every read of it fails (a sharing violation, a
    permission error); writes and every other file are untouched."""
    real_open = builtins.open
    target = os.path.normcase(os.path.realpath(path))

    def fake_open(file, mode="r", *a, **kw):
        if ("r" in mode and "+" not in mode and isinstance(file, (str, os.PathLike))
                and os.path.normcase(os.path.realpath(file)) == target):
            raise PermissionError(13, "simulated: archive cannot be read", str(file))
        return real_open(file, mode, *a, **kw)

    monkeypatch.setattr(text_io, "open", fake_open, raising=False)


# ---------------------------------------------------------------------------
# D1: what the rule cannot trim is not silent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", sorted(UNTRIMMABLE))
def test_untrimmable_state_past_the_hard_cap_tells_the_agent(tmp_path, shape):
    wf = _ws(tmp_path)
    _write_tool(tmp_path, UNTRIMMABLE[shape])
    live = wf.read("state")
    # the rule had nothing to move and the prompt shows only part of the file
    assert not wf.read("state_archive")
    assert M.split_state_to_view(live, HARD)[1] == []
    assert M.over_hard_budget(live, "state")
    flag = M.soft_flag(live, "state")
    assert flag, "PROJECT_STATE is past its hard cap, cannot be trimmed, and the agent is told nothing"
    assert "PROJECT_STATE" in flag and str(HARD) in flag


def test_a_state_the_rule_can_trim_still_raises_no_flag(tmp_path):
    wf = _ws(tmp_path)
    big = _trimmable(300)
    # before the rule ran (written outside the tools): the next write trims it
    assert M.soft_flag(big, "state") is None
    _write_tool(tmp_path, big)
    live = wf.read("state")
    assert M.archive_ids(wf.read("state_archive"))
    assert M.soft_flag(live, "state") is None


def test_a_small_state_and_a_detail_heavy_one_raise_no_flag():
    assert M.soft_flag("## Now\n- one line\n", "state") is None
    # indented detail is folded by the view, never counted: not "stuck"
    heavy = "\n".join(f"- D{i} short bullet\n  " + "detail " * 2000 for i in range(12))
    assert M.soft_flag(heavy, "state") is None


def test_untrimmable_state_still_buys_no_model_run():
    assert "state" not in M.MODEL_TIDY_KEYS


# ---------------------------------------------------------------------------
# D2: an unreadable archive is not a missing archive
# ---------------------------------------------------------------------------

def _seed_archive(tmp_path) -> tuple[WorkspaceFileManager, str, bytes]:
    wf = _ws(tmp_path)
    _write_tool(tmp_path, _trimmable(120))
    path = wf._file_path("state_archive")
    with open(path, "rb") as f:
        before = f.read()
    assert M.archive_ids(wf.read("state_archive"))
    return wf, path, before


def test_trim_with_an_unreadable_archive_moves_nothing_and_keeps_the_archive(tmp_path, monkeypatch):
    wf, path, before = _seed_archive(tmp_path)
    live = wf.read("state")
    more = live + "\n" + "\n".join(f"- more{i} {ZH}" for i in range(60))
    _deny_reads_of(monkeypatch, path)
    result = _write_tool(tmp_path, more)
    monkeypatch.undo()

    assert "Error" not in result.content
    with open(path, "rb") as f:
        assert f.read() == before, "the archive was rewritten although it could not be read"
    after = wf.read("state")
    assert all(f"- more{i} " in after for i in range(60))      # nothing left the live file
    assert _ids(live) <= _ids(after)
    assert not os.path.exists(path + ".tmp")


def test_keep_state_at_budget_returns_the_text_unchanged_when_the_archive_is_unreadable(tmp_path, monkeypatch):
    wf, path, before = _seed_archive(tmp_path)
    text = wf.read("state") + "\n" + "\n".join(f"- more{i} {ZH}" for i in range(60))
    _deny_reads_of(monkeypatch, path)
    kept, moved, warnings = M.keep_state_at_budget(wf.dir, text, today=TODAY)
    monkeypatch.undo()
    assert (kept, moved, warnings) == (text, [], [])
    with open(path, "rb") as f:
        assert f.read() == before


def test_a_missing_archive_is_still_created(tmp_path):
    wf = _ws(tmp_path)
    kept, moved, _ = M.keep_state_at_budget(wf.dir, _trimmable(120), today=TODAY)
    archive = wf.read("state_archive")
    assert archive.startswith("# PROJECT_STATE_ARCHIVE.md")
    assert f"## [trimmed {TODAY}]" in archive and "- old0 " in archive
    assert "- old0 " not in kept and moved == []          # unstamped text: no ids to report


def test_the_prepass_keeps_an_unreadable_archive(tmp_path, monkeypatch):
    wf, path, before = _seed_archive(tmp_path)
    grown = wf.read("state") + "\n" + "\n".join(f"- more{i} {ZH}" for i in range(60))
    with open(wf._file_path("state"), "w", encoding="utf-8") as f:
        f.write(grown)
    _deny_reads_of(monkeypatch, path)
    WF.prepass(wf, today=TODAY)
    monkeypatch.undo()
    with open(path, "rb") as f:
        assert f.read() == before
    assert all(f"- more{i} " in wf.read("state") for i in range(60))


def test_a_memory_runs_removal_stays_live_when_the_archive_is_unreadable(tmp_path, monkeypatch):
    wf = _ws(tmp_path)
    tool = WriteTool(str(tmp_path))
    tool.execute(path="orbital/DECISIONS.md",
                 content="\n".join(f"- decision {i}: always do thing {i}" for i in range(6)))
    path = wf._file_path("decisions_archive")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# DECISIONS_ARCHIVE.md\n\n## [archived 2026-11-01]\n\n- an old decision\n"
                "  <!--mem id:abc123 created:2026-10-01 touched:2026-10-01-->\n")
    with open(path, "rb") as f:
        before = f.read()
    ids = _ids(wf.read("decisions"))
    _deny_reads_of(monkeypatch, path)
    token = M.bind_writer(memory_session=True)
    try:
        tool.execute(path="orbital/DECISIONS.md", content="- decision 0: always do thing 0")
    finally:
        M.unbind_writer(token)
        monkeypatch.undo()
    with open(path, "rb") as f:
        assert f.read() == before
    assert _ids(wf.read("decisions")) == ids            # every entry is still live


def test_the_daemon_side_archive_append_raises_on_an_unreadable_archive(tmp_path, monkeypatch):
    wf, path, before = _seed_archive(tmp_path)
    _deny_reads_of(monkeypatch, path)
    with pytest.raises(OSError):
        WF._append_archive_section(wf, "state_archive", f"## [archived {TODAY}]", "- x")
    monkeypatch.undo()
    with open(path, "rb") as f:
        assert f.read() == before


# ---------------------------------------------------------------------------
# D4: a retried or stale write does not append the same entries again
# ---------------------------------------------------------------------------

def test_a_stale_full_rewrite_does_not_duplicate_archived_entries(tmp_path):
    wf = _ws(tmp_path)
    rows = ["## Now"]
    for i in range(120):
        day = f"2026-{6 + i // 28:02d}-{1 + i % 28:02d}"
        rows.append(f"- entry {i:03d} {ZH}\n  <!--mem id:u{i:05d} created:{day} touched:{day}-->")
    stale = "\n".join(rows) + "\n"
    _write_tool(tmp_path, stale)
    first = wf.read("state_archive")
    archived = M.archive_ids(first)
    assert archived
    for _ in range(2):                                  # the agent rewrites from its stale copy
        _write_tool(tmp_path, stale)
    again = wf.read("state_archive")
    body = again.split(M.CONTENTS_CLOSE)[-1]
    counts = collections.Counter(re.findall(r"id:(u\d{5})", body))
    assert {i for i, n in counts.items() if n > 1} == set()
    assert M.archive_ids(again) == archived
    assert _ids(wf.read("state")) | archived == {f"u{i:05d}" for i in range(120)}


def test_an_archived_entry_whose_text_changed_is_archived_again(tmp_path):
    wf = _ws(tmp_path)
    old = "- old wording\n  <!--mem id:aaa111 created:2026-01-01 touched:2026-01-01-->"
    archive = M.append_archive_section(None, "PROJECT_STATE_ARCHIVE.md", "## [trimmed 2026-11-30]", old)
    with open(wf._file_path("state_archive"), "w", encoding="utf-8") as f:
        f.write(archive)
    changed = "- new wording " + ZH + "\n  <!--mem id:aaa111 created:2026-01-01 touched:2026-01-02-->"
    newer = "\n".join(
        f"- n{i} {ZH}\n  <!--mem id:n{i:05d} created:2026-06-01 touched:2026-06-{1 + i % 28:02d}-->"
        for i in range(120))
    kept, moved, _ = M.keep_state_at_budget(wf.dir, "## Now\n" + changed + "\n" + newer, today=TODAY)
    assert "aaa111" in moved
    text = wf.read("state_archive")
    assert "- old wording" in text and "- new wording" in text
