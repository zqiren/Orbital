# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1130 item 2: PROJECT_STATE is kept at its budget by the daemon, no model.

A file's budget measures only what is injected. After a write to
PROJECT_STATE.md through the write path, and in the tidy prepass, every
entry whose bullet line the injected view (at the hard budget) does not show
moves intact (bullet, mem comment, detail) to PROJECT_STATE_ARCHIVE.md under
``## [trimmed DATE]``: archive first, then the live file. Pinned entries and
each section's newest entry stay (the view keeps them). The file on disk then
holds exactly what the agent is shown. Before the first such move in a
project, and before any single move of more than a handful of entries, the
live files are copied into the rolling backup. PROJECT_STATE no longer buys
a model cleanup run for being over budget.
"""

from __future__ import annotations

import json
import os

import pytest

from agent_os.agent import memory_editor as E
from agent_os.agent import memory_entries as M
from agent_os.agent import state_blocks
from agent_os.agent import workspace_files as WF
from agent_os.agent.tools.write import WriteTool
from agent_os.agent.workspace_files import WorkspaceFileManager, run_session_end_routine

TODAY = "2026-11-30"
HARD = M.FILE_BUDGETS["state"]["hard"]


def _entry(eid: str, text: str, day: str, *, tag: str = "", detail: str = "") -> str:
    tagtxt = f" tag:{tag}" if tag else ""
    out = f"- {text}\n  <!--mem id:{eid} created:{day} touched:{day}{tagtxt}-->"
    if detail:
        out += f"\n  {detail}"
    return out


def _big_state(n_per_section: int = 40, sections=("品牌资产", "增长", "Next steps")) -> str:
    """Three sections of long Chinese state lines, dated oldest first."""
    parts = [M.FORMAT_HEADERS["state"], ""]
    k = 0
    for s_idx, name in enumerate(sections):
        parts.append(f"## {name}")
        for i in range(n_per_section):
            k += 1
            day = f"2026-{9 + (k % 3):02d}-{1 + (k % 28):02d}"
            parts.append(_entry(f"s{k:03d}", f"第{k}条 竞品动态扫描已跑完，报告已写入目录。" * 3,
                                day, detail=f"细节 {k}"))
        parts.append("")
    return "\n".join(parts)


def _ids(text: str | None) -> set[str]:
    return {b.id for b in state_blocks.parse(text or "")[1] if b.id}


def _ws(tmp_path) -> WorkspaceFileManager:
    wf = WorkspaceFileManager(str(tmp_path))
    wf.ensure_dir()
    return wf


def _write_state_raw(wf, text):
    with open(wf._file_path("state"), "w", encoding="utf-8") as f:
        f.write(text)


def _backups(wf) -> list[str]:
    root = os.path.join(wf.dir, E.BACKUP_DIRNAME)
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if d.startswith(E.BACKUP_PREFIX))


# ---------------------------------------------------------------------------
# the write path
# ---------------------------------------------------------------------------

def test_a_write_over_budget_leaves_exactly_what_the_view_shows(tmp_path):
    wf = _ws(tmp_path)
    big = _big_state()
    _write_state_raw(wf, big)
    before = _ids(big)
    path = wf._file_path("state")
    merged, warnings = M.process_on_write(str(tmp_path), path, big, today=TODAY)

    live_ids = _ids(merged)
    archive = wf.read("state_archive")
    assert 0 < len(live_ids) < len(before)
    # every id that was there is live or archived; none is in both
    assert before == live_ids | M.archive_ids(archive)
    assert not (live_ids & M.archive_ids(archive))
    # the file on disk is exactly what the agent sees: nothing folds
    view = M.inject_view(merged, "state", HARD)
    assert "not shown" not in view
    assert [ln for ln in view.split("\n") if ln.startswith("- ")] == \
        [b.content_lines[0] for b in state_blocks.parse(merged)[1]]
    # moved intact under a dated trimmed section, with its contents table
    assert f"## [trimmed {TODAY}]" in archive
    moved = sorted(before - live_ids)
    one = moved[0]
    block = [b for b in state_blocks.parse(big)[1] if b.id == one][0]
    assert block.raw in archive                       # bullet + mem comment + detail
    assert f"- id:{one} · trimmed {TODAY}" in archive
    # each section kept at least one entry; the kept ones are the newest
    for name in ("品牌资产", "增长", "Next steps"):
        assert f"## {name}" in merged
    sec = merged.split("## 增长")[1].split("## Next steps")[0]
    assert "- 第" in sec
    # the agent is told, so its next exact-match edit is against the new file
    assert any("PROJECT_STATE_ARCHIVE.md" in w and "moved" in w for w in warnings)


def test_the_move_is_idempotent_and_conserves_every_id(tmp_path):
    wf = _ws(tmp_path)
    big = _big_state()
    _write_state_raw(wf, big)
    path = wf._file_path("state")
    merged, _ = M.process_on_write(str(tmp_path), path, big, today=TODAY)
    with open(path, "w", encoding="utf-8") as f:
        f.write(merged)
    archive_once = wf.read("state_archive")
    again, warnings = M.process_on_write(str(tmp_path), path, merged, today=TODAY)
    assert again == merged
    assert wf.read("state_archive") == archive_once
    assert not any("moved" in w for w in warnings)
    # and the pure step on its own
    kept, moved = M.split_state_to_view(merged, HARD)
    assert kept == merged and moved == []


def test_pinned_entries_and_each_sections_newest_stay(tmp_path):
    wf = _ws(tmp_path)
    big = _big_state()
    # an old pinned entry, and a tiny section whose only entry is old
    big = big.replace(
        "## 增长\n",
        "## 增长\n" + _entry("pin001", "长期规则：所有对外消息都由用户本人发送。" * 3, "2026-01-01",
                             tag="pinned", detail="置顶细节") + "\n",
    )
    big += "\n## 旧板块\n" + _entry("lone01", "唯一一条旧状态", "2026-01-02") + "\n"
    _write_state_raw(wf, big)
    merged, _ = M.process_on_write(str(tmp_path), wf._file_path("state"), big, today=TODAY)
    assert "id:pin001" in merged and "置顶细节" in merged
    assert "id:lone01" in merged
    assert "pin001" not in M.archive_ids(wf.read("state_archive"))


def test_archive_is_written_before_the_live_file_and_a_failed_archive_moves_nothing(tmp_path, monkeypatch):
    wf = _ws(tmp_path)
    big = _big_state()
    _write_state_raw(wf, big)
    order = []
    real = M._atomic_write

    def spy(path, text):
        order.append(os.path.basename(path))
        return real(path, text)
    monkeypatch.setattr(M, "_atomic_write", spy)
    out = WriteTool(str(tmp_path)).execute(path="orbital/PROJECT_STATE.md", content=big)
    assert '"status": "success"' in out.content
    assert "PROJECT_STATE_ARCHIVE.md" in order        # written by the write path itself
    assert _ids(wf.read("state")) | M.archive_ids(wf.read("state_archive")) == _ids(big)

    # a failing archive write: the live text keeps every entry
    wf2 = _ws(tmp_path / "other")
    _write_state_raw(wf2, big)

    def boom(path, text):
        if path.endswith("PROJECT_STATE_ARCHIVE.md"):
            raise OSError("disk full")
        return real(path, text)
    monkeypatch.setattr(M, "_atomic_write", boom)
    merged, _ = M.process_on_write(str(tmp_path / "other"), wf2._file_path("state"), big, today=TODAY)
    assert _ids(merged) == _ids(big)


def test_a_small_file_moves_nothing_and_creates_no_archive(tmp_path):
    wf = _ws(tmp_path)
    small = "## Now\n" + _entry("a1", "focus: launch", TODAY) + "\n"
    merged, warnings = M.process_on_write(str(tmp_path), wf._file_path("state"), small, today=TODAY)
    assert _ids(merged) == {"a1"}
    assert wf.read("state_archive") is None
    assert _backups(wf) == []


# ---------------------------------------------------------------------------
# upgrade safety: backup before the first move and before a large one
# ---------------------------------------------------------------------------

def test_backup_before_the_first_move_and_before_a_large_one(tmp_path):
    wf = _ws(tmp_path)
    wf.write("decisions", "# D\n- keep\n")
    big = _big_state()
    _write_state_raw(wf, big)
    path = wf._file_path("state")
    merged, _ = M.process_on_write(str(tmp_path), path, big, today=TODAY)
    dirs = _backups(wf)
    assert len(dirs) == 1
    first = os.path.join(wf.dir, E.BACKUP_DIRNAME, dirs[0])
    # the live files as they were BEFORE the move
    with open(os.path.join(first, "PROJECT_STATE.md"), encoding="utf-8") as f:
        assert _ids(f.read()) == _ids(big)
    assert os.path.isfile(os.path.join(first, "DECISIONS.md"))
    with open(os.path.join(first, M.STATE_TRIM_RECORD), encoding="utf-8") as f:
        record = json.load(f)
    assert record["moved"] == len(_ids(big) - _ids(merged)) and record["reason"] == "first"
    with open(path, "w", encoding="utf-8") as f:
        f.write(merged)

    # small later moves (each new entry pushes an old one out): no new backup
    merged2, small_moves = merged, 0
    for i in range(6):
        newest = _entry(f"new{i:03d}", f"第{900 + i}条 新的竞品动态扫描已跑完。" * 3, TODAY)
        grown = merged2.replace("## 品牌资产\n", "## 品牌资产\n" + newest + "\n")
        merged2, _ = M.process_on_write(str(tmp_path), path, grown, today=TODAY)
        left = len(_ids(grown) - _ids(merged2))
        assert left <= M.STATE_TRIM_BACKUP_OVER
        small_moves += bool(left)
        with open(path, "w", encoding="utf-8") as f:
            f.write(merged2)
    assert small_moves >= 1
    assert len(_backups(wf)) == 1

    # a large later move (many new entries at once): backed up first
    many = "\n".join(_entry(f"n{i:03d}", f"第{i}条 批量写入的新状态行。" * 3, TODAY) for i in range(30))
    flood = merged2.replace("## 增长\n", "## 增长\n" + many + "\n")
    merged3, _ = M.process_on_write(str(tmp_path), path, flood, today=TODAY)
    assert len(_ids(flood) - _ids(merged3)) > M.STATE_TRIM_BACKUP_OVER
    dirs = _backups(wf)
    assert len(dirs) == 2
    with open(os.path.join(wf.dir, E.BACKUP_DIRNAME, dirs[-1], M.STATE_TRIM_RECORD), encoding="utf-8") as f:
        assert json.load(f)["reason"] == "large"


# ---------------------------------------------------------------------------
# the prepass, and no model run for PROJECT_STATE
# ---------------------------------------------------------------------------

def test_the_prepass_keeps_state_at_its_budget(tmp_path):
    wf = _ws(tmp_path)
    big = _big_state()
    _write_state_raw(wf, big)
    res = WF.prepass(wf, today=TODAY)
    assert "state" in res.touched
    live = wf.read("state")
    assert "not shown" not in M.inject_view(live, "state", HARD)
    assert _ids(live) | M.archive_ids(wf.read("state_archive")) == _ids(big)
    # idempotent
    assert "state" not in WF.prepass(wf, today=TODAY).touched


@pytest.mark.asyncio
async def test_state_over_budget_no_longer_buys_a_model_run(tmp_path):
    E._RUNNING.clear()
    wf = _ws(tmp_path)
    big = _big_state()
    _write_state_raw(wf, big)                      # an external writer: no trim yet
    assert M.over_soft_budget(big, "state")
    calls = []

    async def run_turn(text):
        calls.append(text)
    out = await run_session_end_routine(None, None, wf, session_uuid="s", bypass_idempotency=True,
                                        run_turn=run_turn, trigger="over_budget")
    assert out == "trimmed" and calls == []        # the rule did it, on the spot
    assert not M.state_trim_due(wf.read("state"))
    # nor does the hygiene flag ask the agent about it
    assert M.soft_flag(big, "state") is None


def test_prepare_does_not_report_state_as_over_budget(tmp_path):
    from agent_os.agent.context import ContextManager
    from agent_os.agent.prompt_builder import Autonomy, PromptContext
    from agent_os.agent.session import Session

    class _B:
        def build(self, ctx):
            return ("p", "s", "d")
    wf = _ws(tmp_path)
    _write_state_raw(wf, _big_state())
    session = Session.new("s-1130", str(tmp_path))
    ctx = PromptContext(workspace=str(tmp_path), model="m", autonomy=Autonomy.HANDS_OFF,
                        enabled_agents=[], tool_names=[], os_type="linux",
                        datetime_now="2026-01-01T00:00:00", context_usage_pct=0.0)
    cm = ContextManager(session, _B(), ctx, model_context_limit=200_000)
    seen = []
    cm._on_memory_over_budget = seen.append
    cm.prepare()
    assert seen == []
