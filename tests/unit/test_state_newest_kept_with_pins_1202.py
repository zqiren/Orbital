# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1202: state can still be recorded when pinned entries fill the budget.

The rule that keeps PROJECT_STATE at its budget (1130 item 2) never moves a
section's newest entry. The folded view broke that when the section already
showed a pinned entry: the newest unpinned entry was not kept, so in a
project whose pinned entries alone pass the budget every entry the agent
recorded was moved to the archive in the same write, and the tool note
called it "older". Now:

- the newest unpinned entry of each section is kept whatever is pinned there;
- an entry the write itself added is never moved by that write;
- the note only ever names entries that were in the file before the write;
- the file then stays past its hard cap, and the stuck-over-budget flag
  (``state_stuck_over_budget``) is what tells the agent.
"""

from __future__ import annotations

from agent_os.agent import memory_entries as M
from agent_os.agent import state_blocks
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.write import WriteTool
from agent_os.agent.workspace_files import WorkspaceFileManager, prepass

TODAY = "2026-12-02"
HARD = M.FILE_BUDGETS["state"]["hard"]
EN = "Competitor scan batch {i} finished; report written to reports/scan-{i}.md and reviewed by the owner"


def _entry(text: str, eid: str, day: str = "2026-10-01", tag: str = "") -> str:
    t = f" tag:{tag}" if tag else ""
    return f"- {text}\n  <!--mem id:{eid} created:{day} touched:{day}{t}-->"


def _pinned(n: int, prefix: str = "p") -> list[str]:
    return [_entry(EN.format(i=i), f"{prefix}{i:05d}", tag="pinned") for i in range(n)]


def _ws(tmp_path) -> WorkspaceFileManager:
    wf = WorkspaceFileManager(str(tmp_path))
    wf.ensure_dir()
    return wf


def _seed(wf, text: str) -> str:
    with open(wf._file_path("state"), "w", encoding="utf-8") as f:
        f.write(M.ensure_format_header(text, "state"))
    return wf.read("state")


def _blocks(text: str | None) -> dict[str, state_blocks.Block]:
    return {b.id: b for b in state_blocks.parse(text or "")[1] if b.id}


def _find(text: str, needle: str) -> state_blocks.Block | None:
    return next((b for b in state_blocks.parse(text or "")[1] if needle in b.content_lines[0]), None)


# ---------------------------------------------------------------------------
# an all-pinned project can still record state
# ---------------------------------------------------------------------------

def test_a_new_entry_in_an_all_pinned_over_budget_file_stays_live(tmp_path):
    wf = _ws(tmp_path)
    live = _seed(wf, "## Now\n" + "\n".join(_pinned(90)) + "\n")
    assert M.state_stuck_over_budget(live)
    result = WriteTool(str(tmp_path)).execute(
        path="orbital/PROJECT_STATE.md",
        content=live.rstrip("\n") + "\n- Batch 900 finished and reviewed; report is reports/scan-900.md\n")
    after = wf.read("state")
    new = _find(after, "Batch 900 finished")
    assert new is not None, "the entry this write added was moved out of PROJECT_STATE.md"
    assert not wf.read("state_archive")
    assert "moved to" not in result.content and "older PROJECT_STATE" not in result.content
    # the file is past its cap and nothing can move: the flag tells the agent
    assert M.soft_flag(after, "state")


def test_the_same_through_the_edit_tool_twice(tmp_path):
    wf = _ws(tmp_path)
    live = _seed(wf, "## Now\n" + "\n".join(_pinned(90)) + "\n")
    last = live.rstrip("\n").split("\n")[-2]                          # the last pinned bullet line
    tool = EditTool(str(tmp_path))
    for n in (900, 901):
        cur = wf.read("state")
        anchor = cur.rstrip("\n").split("\n")[-1]                     # last line of the file
        result = tool.execute(path="orbital/PROJECT_STATE.md", old_text=anchor,
                              new_text=anchor + f"\n- Batch {n} finished and reviewed")
        assert "older PROJECT_STATE" not in result.content or f"Batch {n}" not in result.content
        assert _find(wf.read("state"), f"Batch {n} finished") is not None
    # the earlier one may leave on a later write (it is then older than the
    # section's newest); it is never lost
    both = (wf.read("state") or "") + (wf.read("state_archive") or "")
    assert "Batch 900 finished" in both and "Batch 901 finished" in both
    assert last in wf.read("state")
    assert len([b for b in _blocks(wf.read("state")).values() if b.fields.get("tag") == "pinned"]) == 90


def test_several_entries_added_in_one_write_all_stay_in_that_write(tmp_path):
    wf = _ws(tmp_path)
    live = _seed(wf, "## Now\n" + "\n".join(_pinned(90)) + "\n")
    added = "".join(f"- Batch {n} finished and reviewed\n" for n in (900, 901, 902))
    result = WriteTool(str(tmp_path)).execute(
        path="orbital/PROJECT_STATE.md", content=live.rstrip("\n") + "\n" + added)
    after = wf.read("state")
    for n in (900, 901, 902):
        assert _find(after, f"Batch {n} finished") is not None
    assert not wf.read("state_archive")
    assert "older PROJECT_STATE" not in result.content


def test_the_note_names_only_entries_that_were_there_before_the_write(tmp_path):
    wf = _ws(tmp_path)
    old = [_entry(f"old fact {i}: " + EN.format(i=i), f"o{i:05d}", day=f"2026-09-{1 + i % 28:02d}") for i in range(40)]
    live = _seed(wf, "## Now\n" + "\n".join(_pinned(70) + old) + "\n")
    before = set(_blocks(live))
    result = WriteTool(str(tmp_path)).execute(
        path="orbital/PROJECT_STATE.md",
        content=live.rstrip("\n") + "\n- Batch 900 finished and reviewed\n")
    after = wf.read("state")
    new = _find(after, "Batch 900 finished")
    assert new is not None
    moved = M.archive_ids(wf.read("state_archive"))
    assert moved and moved <= before                                 # only pre-existing entries left
    assert new.id not in moved
    assert "older PROJECT_STATE entr" in result.content and f"id:{new.id}" not in result.content


# ---------------------------------------------------------------------------
# each section's newest unpinned entry is kept, pinned or not
# ---------------------------------------------------------------------------

def _pins_and_a_mixed_section() -> str:
    mixed = [_entry("a pinned rule for the mixed section", "mixpin", tag="pinned")]
    mixed += [_entry(f"mixed fact {i}: " + EN.format(i=i), f"m{i:05d}", day=f"2026-11-{1 + i:02d}") for i in range(5)]
    return "## Rules\n" + "\n".join(_pinned(90)) + "\n\n## Mixed\n" + "\n".join(mixed) + "\n"


def test_the_newest_unpinned_entry_of_a_section_with_a_pin_is_shown_and_kept(tmp_path):
    text = M.ensure_format_header(_pins_and_a_mixed_section(), "state")
    view = M.inject_view(text, "state", HARD)
    assert M.split_state_to_view(text, HARD)[1], "the older mixed facts can move"
    kept, moved = M.split_state_to_view(text, HARD)
    assert "m00004" in _blocks(kept)                                 # touched last: the section's newest
    assert "m00004" not in {b.id for b in moved}
    assert "mixpin" in _blocks(kept)
    assert kept.count("tag:pinned") == 91
    # fixed point
    assert M.split_state_to_view(kept, HARD)[1] == []
    assert view is not None


def test_the_prepass_keeps_that_entry_too(tmp_path):
    wf = _ws(tmp_path)
    _seed(wf, _pins_and_a_mixed_section())
    prepass(wf, today=TODAY)
    assert "m00004" in _blocks(wf.read("state"))
    assert "m00004" not in M.archive_ids(wf.read("state_archive"))


# ---------------------------------------------------------------------------
# the ordinary case is as it was
# ---------------------------------------------------------------------------

def test_a_bulk_write_bigger_than_the_budget_is_still_trimmed_and_not_called_older(tmp_path):
    """A file written from scratch whose new lines alone pass the budget is
    kept at the budget as before; what moved was written by this write, so
    the note does not say "older"."""
    wf = _ws(tmp_path)
    bulk = "## Now\n" + "\n".join(f"- fresh fact {i}: " + EN.format(i=i) for i in range(300)) + "\n"
    result = WriteTool(str(tmp_path)).execute(path="orbital/PROJECT_STATE.md", content=bulk)
    after = wf.read("state")
    archive = wf.read("state_archive") or ""
    assert M.archive_ids(archive)
    assert "not shown" not in M.inject_view(after, "state", HARD)
    assert all(f"fresh fact {i}:" in after + archive for i in range(300))
    assert "PROJECT_STATE entries moved to" in result.content and "older PROJECT_STATE" not in result.content


def test_without_pins_a_new_entry_stays_and_older_ones_move(tmp_path):
    wf = _ws(tmp_path)
    old = [_entry(f"old fact {i}: " + EN.format(i=i), f"o{i:05d}", day=f"2026-09-{1 + i % 28:02d}") for i in range(120)]
    live = _seed(wf, "## Now\n" + "\n".join(old) + "\n")
    result = WriteTool(str(tmp_path)).execute(
        path="orbital/PROJECT_STATE.md",
        content=live.rstrip("\n") + "\n- Batch 900 finished and reviewed\n")
    after = wf.read("state")
    assert _find(after, "Batch 900 finished") is not None
    assert M.archive_ids(wf.read("state_archive"))
    assert "older PROJECT_STATE entr" in result.content
    view = M.inject_view(after, "state", HARD)
    assert "not shown" not in view and M.soft_flag(after, "state") is None
