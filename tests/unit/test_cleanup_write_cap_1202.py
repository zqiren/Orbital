# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1202: a cleanup run cannot empty a memory file in one write; CRLF; temp files.

Cap. Since 1130 the Memory session edits the live file and the daemon moves
what it removed to the archive. One bad write (a fragment written over the
whole file) therefore moved every standing decision or lesson out of the
prompt. A Memory-session write that would remove more than half of the
entries the file had before it is refused: the file is left as it was,
nothing is archived, and the tool result says how many entries the write
tried to remove and the limit. Files with fewer than
``CLEANUP_WRITE_MIN_ENTRIES`` entries are exempt, pinned entries come back
as before and are not counted, and a working agent's write is unchanged
(dropped entries are restored).

CRLF. Content that arrives with ``\\r\\n`` line endings is normalised to
``\\n`` on the write path, so nothing reaches the disk as ``\\r\\r\\n`` and
no ``\\r`` is carried into an archive.

Temp files. ``_atomic_write`` uses a temp name of its own, removes it when
the write fails, and retries a ``PermissionError`` briefly on Windows.
"""

from __future__ import annotations

import os

import pytest

from agent_os.agent import memory_entries as M
from agent_os.agent import state_blocks
from agent_os.agent import workspace_files as WF
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.write import WriteTool
from agent_os.agent.workspace_files import WorkspaceFileManager

TODAY = "2026-12-02"


def _bullet(text, eid, tag=""):
    t = f" tag:{tag}" if tag else ""
    return f"- {text}\n  <!--mem id:{eid} created:2026-09-01 touched:2026-09-01{t}-->"


def _file(n: int, *, pinned: int = 0) -> str:
    rows = [_bullet(f"pinned rule {i}: never do thing {i}", f"p{i:03d}", tag="pinned") for i in range(pinned)]
    rows += [_bullet(f"decision {i}: always do thing {i}", f"d{i:03d}") for i in range(n)]
    return "# DECISIONS\n\n" + "\n".join(rows) + "\n"


def _keep(text: str, drop: set[str]) -> str:
    lines, blocks = state_blocks.parse(text)
    gone: set[int] = set()
    for b in blocks:
        if b.id in drop:
            gone.update(range(b.start, b.end + 1))
    return "\n".join(ln for i, ln in enumerate(lines) if i not in gone)


def _ids(text: str | None) -> set[str]:
    return {b.id for b in state_blocks.parse(text or "")[1] if b.id}


@pytest.fixture
def wf(tmp_path):
    w = WorkspaceFileManager(str(tmp_path))
    w.ensure_dir()
    return w


def _seed(wf, key: str, text: str) -> bytes:
    wf.write(key, text)
    with open(wf._file_path(key), "rb") as f:
        return f.read()


def _as_memory_session(fn):
    token = M.bind_writer(memory_session=True)
    try:
        return fn()
    finally:
        M.unbind_writer(token)


# ---------------------------------------------------------------------------
# the cap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key,name", [("decisions", "DECISIONS.md"), ("lessons", "LESSONS.md")])
def test_a_cleanup_write_removing_more_than_half_is_refused(wf, key, name):
    before = _seed(wf, key, _file(20))
    live = wf.read(key)
    fragment = _keep(live, {f"d{i:03d}" for i in range(1, 20)})        # keeps 1 of 20
    result = _as_memory_session(
        lambda: WriteTool(wf.workspace).execute(path=f"orbital/{name}", content=fragment))
    assert result.content.startswith("Error")
    assert "19 of 20" in result.content and "10" in result.content      # tried, and the limit
    assert "unchanged" in result.content
    with open(wf._file_path(key), "rb") as f:
        assert f.read() == before                                       # exactly as it was
    assert wf.read(M.ARCHIVE_OF[key]) is None                           # nothing archived


def test_the_edit_tool_is_refused_the_same_way(wf):
    before = _seed(wf, "decisions", _file(20))
    live = wf.read("decisions")
    start = live.index("- decision 3:")
    old = live[start:]
    result = _as_memory_session(
        lambda: EditTool(wf.workspace).execute(path="orbital/DECISIONS.md", old_text=old, new_text=""))
    assert result.content.startswith("Error") and "17 of 20" in result.content
    with open(wf._file_path("decisions"), "rb") as f:
        assert f.read() == before
    assert wf.read("decisions_archive") is None


def test_ordinary_tidying_is_not_refused(wf):
    _seed(wf, "decisions", _file(20))
    live = wf.read("decisions")
    drop = {f"d{i:03d}" for i in range(10)}                             # exactly half: allowed
    result = _as_memory_session(
        lambda: WriteTool(wf.workspace).execute(path="orbital/DECISIONS.md", content=_keep(live, drop)))
    assert "Error" not in result.content
    assert _ids(wf.read("decisions")) == {f"d{i:03d}" for i in range(10, 20)}
    assert M.archive_ids(wf.read("decisions_archive")) == drop


def test_a_small_file_is_exempt(wf):
    n = M.CLEANUP_WRITE_MIN_ENTRIES - 1
    _seed(wf, "decisions", _file(n))
    live = wf.read("decisions")
    drop = {f"d{i:03d}" for i in range(1, n)}                           # all but one
    result = _as_memory_session(
        lambda: WriteTool(wf.workspace).execute(path="orbital/DECISIONS.md", content=_keep(live, drop)))
    assert "Error" not in result.content
    assert M.archive_ids(wf.read("decisions_archive")) == drop


def test_pinned_entries_come_back_and_are_not_counted(wf):
    _seed(wf, "decisions", _file(8, pinned=12))                         # 20 entries, 12 pinned
    live = wf.read("decisions")
    drop = {f"p{i:03d}" for i in range(12)} | {f"d{i:03d}" for i in range(4)}    # 16 dropped, 4 really leave
    result = _as_memory_session(
        lambda: WriteTool(wf.workspace).execute(path="orbital/DECISIONS.md", content=_keep(live, drop)))
    assert "Error" not in result.content
    after = _ids(wf.read("decisions"))
    assert {f"p{i:03d}" for i in range(12)} <= after                    # every pinned entry is back
    assert M.archive_ids(wf.read("decisions_archive")) == {f"d{i:03d}" for i in range(4)}


def test_a_merge_that_supersedes_more_than_half_is_refused_too(wf):
    before = _seed(wf, "decisions", _file(10))
    live = wf.read("decisions")
    olds = [b for b in state_blocks.parse(live)[1] if b.id and b.id <= "d005"]   # 6 of 10
    merged = "- merged decision: always do things 0 to 5\n" + "\n".join(
        f"  supersedes: {b.content_lines[0]}" for b in olds)
    result = _as_memory_session(
        lambda: WriteTool(wf.workspace).execute(
            path="orbital/DECISIONS.md", content=live.rstrip("\n") + "\n" + merged + "\n"))
    assert result.content.startswith("Error") and "6 of 10" in result.content
    with open(wf._file_path("decisions"), "rb") as f:
        assert f.read() == before
    assert wf.read("decisions_archive") is None


def test_a_working_agents_truncating_write_is_still_restored(wf):
    _seed(wf, "decisions", _file(20))
    live = wf.read("decisions")
    fragment = _keep(live, {f"d{i:03d}" for i in range(1, 20)})
    result = WriteTool(wf.workspace).execute(path="orbital/DECISIONS.md", content=fragment)
    assert "Error" not in result.content
    assert _ids(wf.read("decisions")) == {f"d{i:03d}" for i in range(20)}
    assert wf.read("decisions_archive") is None


def test_the_cap_is_a_named_constant():
    assert M.CLEANUP_WRITE_MAX_REMOVED_FRACTION == 0.5
    assert M.CLEANUP_WRITE_MIN_ENTRIES == 8
    assert M.cleanup_write_limit(20) == 10
    assert M.cleanup_write_limit(M.CLEANUP_WRITE_MIN_ENTRIES - 1) is None


def test_the_postpass_puts_back_a_removal_past_the_cap(wf):
    """Entries a run removed outside the write path (so nothing counted them)
    are archived by the postpass; past the cap they are put back instead."""
    _seed(wf, "decisions", _file(20))
    snapshot = {"decisions": wf.read("decisions")}
    fragment = _keep(snapshot["decisions"], {f"d{i:03d}" for i in range(1, 20)})
    with open(wf._file_path("decisions"), "w", encoding="utf-8") as f:
        f.write(fragment)
    restored = WF.postpass_conservation(wf, snapshot, ["decisions"], archive_removed=True, today=TODAY)
    assert len(restored) == 19
    assert _ids(wf.read("decisions")) == {f"d{i:03d}" for i in range(20)}
    assert wf.read("decisions_archive") is None


def test_the_postpass_still_archives_an_ordinary_removal(wf):
    _seed(wf, "decisions", _file(20))
    snapshot = {"decisions": wf.read("decisions")}
    with open(wf._file_path("decisions"), "w", encoding="utf-8") as f:
        f.write(_keep(snapshot["decisions"], {"d000", "d001"}))
    restored = WF.postpass_conservation(wf, snapshot, ["decisions"], archive_removed=True, today=TODAY)
    assert restored == []
    assert M.archive_ids(wf.read("decisions_archive")) == {"d000", "d001"}


# ---------------------------------------------------------------------------
# CRLF
# ---------------------------------------------------------------------------

EN = "Competitor scan finished and the report was written to the reports folder for review"


def test_crlf_content_is_written_with_plain_newlines_and_keeps_its_ids(wf):
    tool = WriteTool(wf.workspace)
    content = "\r\n".join(["## Now"] + [f"- C{i} {EN}" for i in range(5)]) + "\r\n"
    tool.execute(path="orbital/PROJECT_STATE.md", content=content)
    with open(wf._file_path("state"), "rb") as f:
        raw = f.read()
    assert b"\r\r\n" not in raw and b"\r" not in raw.replace(b"\r\n", b"\n")
    first = wf.read("state")
    ids = [b.id for b in state_blocks.parse(first)[1]]
    assert all(ids) and len(ids) == 5
    tool.execute(path="orbital/PROJECT_STATE.md", content=first)
    assert [b.id for b in state_blocks.parse(wf.read("state"))[1]] == ids


def test_crlf_content_carries_no_cr_into_the_archive(wf):
    content = "\r\n".join(["## Now"] + [
        f"- C{i} {EN} {i}\r\n  <!--mem id:c{i:04d} created:2026-06-01 touched:2026-06-01-->" for i in range(300)]) + "\r\n"
    merged, _ = M.process_on_write(wf.workspace, wf._file_path("state"), content, today=TODAY)
    assert "\r" not in merged
    with open(wf._file_path("state_archive"), "rb") as f:
        raw = f.read()
    assert b"\r\r\n" not in raw and b"\r" not in raw.replace(b"\r\n", b"\n")
    archive = wf.read("state_archive")
    # every archived bullet is directly followed by its mem comment
    lines = archive.split("\n")
    body = lines[lines.index(f"## [trimmed {TODAY}]"):]
    for i, ln in enumerate(body):
        if ln.startswith("- C"):
            assert body[i + 1].lstrip().startswith("<!--mem id:")


def test_a_lone_cr_is_a_newline_too():
    merged, _ = M.process_on_write(
        os.path.join("ws"), os.path.join("ws", "orbital", "DECISIONS.md"), "- a decision\r- another one\r")
    assert "\r" not in merged and merged.count("\n- ") + merged.startswith("- ") >= 1
    assert len(state_blocks.parse(merged)[1]) == 2


# ---------------------------------------------------------------------------
# temp files
# ---------------------------------------------------------------------------

def test_atomic_write_leaves_no_temp_file_and_no_fixed_name(tmp_path, monkeypatch):
    target = str(tmp_path / "X_ARCHIVE.md")
    seen: list[str] = []
    real = os.replace

    def spy(src, dst):
        seen.append(os.path.basename(src))
        return real(src, dst)

    monkeypatch.setattr(M.os, "replace", spy)
    M._atomic_write(target, "one")
    M._atomic_write(target, "two")
    with open(target, encoding="utf-8") as f:
        assert f.read() == "two"
    assert len(set(seen)) == 2 and "X_ARCHIVE.md.tmp" not in seen       # a name of its own each time
    assert os.listdir(tmp_path) == ["X_ARCHIVE.md"]


def test_atomic_write_removes_its_temp_file_when_the_replace_fails(tmp_path, monkeypatch):
    target = str(tmp_path / "X_ARCHIVE.md")
    with open(target, "w", encoding="utf-8") as f:
        f.write("kept")

    def boom(src, dst):
        raise PermissionError(13, "simulated: target is open elsewhere")

    monkeypatch.setattr(M.os, "replace", boom)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    with pytest.raises(OSError):
        M._atomic_write(target, "new")
    assert os.listdir(tmp_path) == ["X_ARCHIVE.md"]
    with open(target, encoding="utf-8") as f:
        assert f.read() == "kept"


def test_atomic_write_retries_a_brief_permission_error_on_windows(tmp_path, monkeypatch):
    target = str(tmp_path / "X_ARCHIVE.md")
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "simulated: briefly open")
        return real(src, dst)

    monkeypatch.setattr(M, "_IS_WINDOWS", True)
    monkeypatch.setattr(M.os, "replace", flaky)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    M._atomic_write(target, "new")
    assert calls["n"] == 3
    with open(target, encoding="utf-8") as f:
        assert f.read() == "new"
    assert os.listdir(tmp_path) == ["X_ARCHIVE.md"]
