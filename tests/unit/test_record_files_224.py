# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 224 Part B: what the end-of-turn record message says changed.

The files come from the version-history log (changes attributed to the
session inside the turn's window), unioned with today's tool-call list; at
most 10 are named (created / modified / deleted), past that one count line
with folders. Hidden paths and ``orbital/`` never appear. A change credited
to more than one session makes the line say another session was running.
Anything wrong with the log → today's tool-call list.
"""

from __future__ import annotations

import asyncio
import os
import time

import pytest

from agent_os.agent import record_files as R
from agent_os.history import views
from agent_os.history.store import epoch_to_iso

SID = "proj_s1"
OTHER = "proj_s2"
T0 = 1_800_000_000.0


def _v(path, *, t, prev=None, sha="s", kind=None, sessions=(SID,), attrib_kind="running", v=None):
    kind = kind or ("create" if prev is None and sha else "delete" if sha is None else "modify")
    attrib = {"kind": attrib_kind}
    if sessions:
        attrib["sessions"] = [{"session_id": s, "agents": ["orbital"]} for s in sessions]
        if len(sessions) > 1:
            attrib["ambiguous"] = True
    return {"v": v, "ts": epoch_to_iso(t), "path": path, "sha": sha, "prev_sha": prev,
            "kind": kind, "attrib": attrib}


# ---------------------------------------------------------------------------
# B1: the log, read for one session and one window
# ---------------------------------------------------------------------------


def test_the_window_and_the_session_pick_the_changes():
    recs = [
        _v("before.md", t=T0 - 5),                      # before the turn
        _v("a.md", t=T0 + 1),                           # created in the turn
        _v("b.md", t=T0 + 2, prev="b0", sha="b1"),      # modified
        _v("c.md", t=T0 + 3, prev="c0", sha=None),      # deleted
        _v("theirs.md", t=T0 + 4, sessions=(OTHER,)),   # another session's
        _v("after.md", t=T0 + 50),                      # after the turn
        _v("base.md", t=T0 + 1, kind="baseline", sessions=()),
        _v("user.md", t=T0 + 1, sessions=(), attrib_kind="outside"),
    ]
    got = views.session_changes(recs, [], SID, T0, T0 + 10)
    assert got["entries"] == [("a.md", "created"), ("b.md", "modified"), ("c.md", "deleted")]
    assert got["ambiguous"] is False


def test_created_then_deleted_in_the_turn_is_left_out_and_net_status_wins():
    recs = [
        _v("tmp.md", t=T0 + 1),
        _v("tmp.md", t=T0 + 2, prev="s", sha=None),
        _v("new.md", t=T0 + 1),
        _v("new.md", t=T0 + 2, prev="s", sha="s2"),          # created, then edited
        _v("back.md", t=T0 + 1, prev="x0", sha="x1"),
        _v("back.md", t=T0 + 2, prev="x1", sha="x0"),        # changed and changed back
        _v("gone.md", t=T0 + 1, prev="g0", sha="g1"),
        _v("gone.md", t=T0 + 2, prev="g1", sha=None),        # edited, then deleted
    ]
    got = views.session_changes(recs, [], SID, T0, T0 + 10)
    assert got["entries"] == [("new.md", "created"), ("gone.md", "deleted")]


def test_a_change_credited_to_two_sessions_makes_the_turn_ambiguous():
    recs = [_v("a.md", t=T0 + 1), _v("b.md", t=T0 + 2, sessions=(SID, OTHER))]
    got = views.session_changes(recs, [], SID, T0, T0 + 10)
    assert got["entries"] == [("a.md", "created"), ("b.md", "created")]
    assert got["ambiguous"] is True


def test_files_without_history_count_seen_as_created_and_skips_as_changed():
    seen = [_v("pic.png", t=T0 + 1, kind="seen"), _v("old.png", t=T0 - 9, kind="seen")]
    skips = [{"ts": epoch_to_iso(T0 + 2), "path": "video.mov", "reason": "size",
              "attrib": {"kind": "running", "sessions": [{"session_id": SID}]}},
             {"ts": epoch_to_iso(T0 + 2), "path": "pic.png", "reason": "binary",
              "attrib": {"kind": "running", "sessions": [{"session_id": SID}]}}]
    got = views.session_changes([], seen, SID, T0, T0 + 10, skip_events=skips,
                                exists=lambda p: True)
    assert got["entries"] == [("pic.png", "created"), ("video.mov", None)]
    gone = views.session_changes([], seen, SID, T0, T0 + 10, exists=lambda p: False)
    assert gone["entries"] == []


# ---------------------------------------------------------------------------
# B2: the size rule
# ---------------------------------------------------------------------------


def _files(entries, ambiguous=False):
    return R.RecordFiles(entries=list(entries), ambiguous=ambiguous, source="history")


def test_up_to_ten_files_are_named_with_their_status():
    f = _files([("src/a.py", "created"), ("docs/b.md", "modified"), ("old.txt", "deleted"),
                ("notes.log", None)])
    assert R.files_line(f, "turn") == (
        "Files this turn changed: src/a.py (created), docs/b.md (modified), "
        "old.txt (deleted), notes.log")
    ten = _files([(f"f{i}.md", "modified") for i in range(10)])
    assert R.files_line(ten, "run").count("(modified)") == 10


def test_past_ten_files_one_count_line_with_folders_largest_first():
    entries = ([(f"web/{i}.ts", "created") for i in range(475)]
               + [(f"tests/{i}.py", "modified") for i in range(351)]
               + [(f"agent_os/{i}.py", "modified") for i in range(194)]
               + [("README.md", "modified")] * 1
               + [(f"d{k}/x{i}.md", "created") for k in range(14) for i in range(2)])
    line = R.files_line(_files(entries), "turn")
    assert line == (
        "Files this turn changed: 1,049 files in 18 folders: web/ 475, tests/ 351, "
        "agent_os/ 194, d0/ 2, d1/ 2, d10/ 2, d11/ 2, d12/ 2, and 10 more folders")
    assert "(created)" not in line


def test_everything_under_one_folder_goes_down_until_it_splits():
    entries = ([(f"asset-library/img/{i}.png", "created") for i in range(1490)]
               + [(f"asset-library/clips/{i}.mp4", "created") for i in range(10)]
               + [("asset-library/README.md", "modified")])
    assert R.files_line(_files(entries), "turn") == (
        "Files this turn changed: 1,501 files in 3 folders: asset-library/img/ 1,490, "
        "asset-library/clips/ 10, asset-library/ 1")
    one = [(f"a/b/c/{i}.png", "created") for i in range(12)]
    assert R.files_line(_files(one), "turn") == "Files this turn changed: 12 files in a/b/c/"


def test_top_level_files_count_as_their_own_place():
    entries = [(f"{i}.md", "created") for i in range(6)] + [(f"src/{i}.py", "created") for i in range(6)]
    assert R.files_line(_files(entries), "turn") == (
        "Files this turn changed: 12 files in 2 folders: ./ 6, src/ 6")
    only_root = [(f"{i}.md", "created") for i in range(11)]
    assert R.files_line(_files(only_root), "turn") == (
        "Files this turn changed: 11 files at the top level")


def test_hidden_paths_and_orbital_are_left_out_of_both_forms_and_the_total():
    entries = ([(".claude/worktrees/x/a.py", "created")] * 3
               + [("src/.cache/b", "modified"), (".env", "modified"),
                  ("orbital/PROJECT_STATE.md", "modified"), ("orbital/history/x", "created")]
               + [(f"src/{i}.py", "modified") for i in range(10)])
    line = R.files_line(_files(entries), "turn")
    assert line.startswith("Files this turn changed: src/0.py (modified)")
    assert ".claude" not in line and ".env" not in line and "orbital/" not in line
    assert line.count("(modified)") == 10
    hidden_only = _files([(".github/ci.yml", "modified")])
    assert R.files_line(hidden_only, "turn") is None


def test_the_head_says_so_when_another_session_was_running():
    f = _files([("a.md", "created")], ambiguous=True)
    assert R.files_line(f, "turn") == (
        "Files changed in the project during this turn (another session was also running): "
        "a.md (created)")
    assert R.files_line(f, "run").startswith(
        "Files changed in the project during this run (another session was also running): ")
    assert R.files_line(f, "since").startswith(
        "Files changed in the project since the last record (another session was also running): ")
    assert R.files_line(_files([("a.md", None)]), "since") == (
        "Files changed since the last record: a.md")


def test_the_tool_list_alone_renders_as_today():
    f = R.RecordFiles.from_tools(["src/api/routes.py", "tests/test_routes.py"])
    assert R.files_line(f, "turn") == (
        "Files this turn changed: src/api/routes.py, tests/test_routes.py")
    assert R.files_line(R.RecordFiles.from_tools([]), "turn") is None


# ---------------------------------------------------------------------------
# B1: the collector — union, fallbacks, bound
# ---------------------------------------------------------------------------


class _FakeHistory:
    def __init__(self, result=None, *, raises=None, delay=0.0, pending=0):
        self.result, self.raises, self.delay, self.pending = result, raises, delay, pending
        self.calls = []

    def session_changes(self, workspace, session_id, since, until):
        self.calls.append((workspace, session_id, since, until))
        if self.delay:
            time.sleep(self.delay)
        if self.raises:
            raise self.raises
        return self.result

    def has_pending(self, workspace, session_id, until):
        if self.pending:
            self.pending -= 1
            return True
        return False


def test_the_log_is_unioned_with_the_tool_list(tmp_path):
    hist = _FakeHistory({"entries": [("src/a.py", "created"), ("orbital/INDEX.md", "modified"),
                                     ("build.sh", "modified")], "ambiguous": False})
    got = R.collect(str(tmp_path), SID, T0, T0 + 10, ["./build.sh", "ignored/out.log"],
                    history=hist)
    assert got.source == "history"
    assert got.entries == [("src/a.py", "created"), ("build.sh", "modified"),
                           ("ignored/out.log", None)]
    assert got.paths == ["src/a.py", "build.sh", "ignored/out.log"]
    assert got.created == ["src/a.py"]


@pytest.mark.parametrize("hist", [None, _FakeHistory(None), _FakeHistory(raises=RuntimeError("x"))])
def test_no_history_means_todays_tool_list(tmp_path, hist):
    got = R.collect(str(tmp_path), SID, T0, T0 + 10, ["a.py", "b.py"], history=hist,
                    no_active=True)
    assert got.source == "tools"
    assert got.entries == [("a.py", None), ("b.py", None)]


def test_no_session_or_no_window_means_todays_tool_list(tmp_path):
    hist = _FakeHistory({"entries": [("x.md", "created")], "ambiguous": False})
    assert R.collect(str(tmp_path), None, T0, T0 + 1, ["a.py"], history=hist).source == "tools"
    assert R.collect(str(tmp_path), SID, None, T0 + 1, ["a.py"], history=hist).source == "tools"
    assert hist.calls == []


async def test_the_async_collector_is_bounded_and_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RECORD_FILES_TIMEOUT_S", 0.05)
    hist = _FakeHistory({"entries": [("x.md", "created")], "ambiguous": False}, delay=1.0)
    started = time.monotonic()
    got = await R.collect_async(str(tmp_path), SID, T0, T0 + 1, ["a.py"], history=hist)
    assert time.monotonic() - started < 0.8
    assert got.source == "tools" and got.entries == [("a.py", None)]


async def test_the_async_collector_waits_briefly_for_the_watcher_to_settle(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PENDING_POLL_S", 0.01)
    hist = _FakeHistory({"entries": [("x.md", "created")], "ambiguous": False}, pending=3)
    got = await R.collect_async(str(tmp_path), SID, T0, T0 + 1, [], history=hist)
    assert hist.pending == 0
    assert got.entries == [("x.md", "created")]


async def test_a_watcher_that_never_settles_does_not_hold_the_record(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PENDING_POLL_S", 0.01)
    monkeypatch.setattr(R, "PENDING_WAIT_S", 0.05)
    hist = _FakeHistory({"entries": [("x.md", "created")], "ambiguous": False}, pending=10**6)
    started = time.monotonic()
    got = await R.collect_async(str(tmp_path), SID, T0, T0 + 1, [], history=hist)
    assert time.monotonic() - started < 0.5
    assert got.entries == [("x.md", "created")]


# ---------------------------------------------------------------------------
# B1 against the real watcher: a shell-made file, attributed to the session
# ---------------------------------------------------------------------------

from tests.unit.test_history_service import FakeProjects, Running, until  # noqa: E402

from agent_os.history.service import FileHistory  # noqa: E402


async def test_the_real_watcher_reports_a_shell_made_file_for_the_running_session(tmp_path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "old.py").write_text("old\n", encoding="utf-8")
    (ws / "keep.md").write_text("keep\n", encoding="utf-8")
    (ws / ".gitignore").write_text("build/\n", encoding="utf-8")
    running = Running()
    svc = FileHistory(FakeProjects(p1=ws), running, quiet=0.3, max_wait=3.0, reconcile_every=0)
    await svc.start()
    try:
        await svc.wait_ready("p1")
        since = time.time()
        running.now["p1"] = [(SID, ["claude-code"])]
        (ws / "src" / "new.py").write_text("new\n", encoding="utf-8")         # shell-made
        (ws / "keep.md").write_text("keep 2\n", encoding="utf-8")
        os.remove(ws / "src" / "old.py")
        (ws / "build").mkdir()
        (ws / "build" / "out.js").write_text("x\n", encoding="utf-8")         # git-ignored
        assert await until(lambda: svc.has_pending(str(ws), SID, time.time()))
        got = await R.collect_async(str(ws), SID, since, time.time(), [], history=svc)
        assert sorted(got.entries) == [("keep.md", "modified"), ("src/new.py", "created"),
                                       ("src/old.py", "deleted")]
        assert not svc.has_pending(str(ws), SID, time.time())
        # Another session's window sees none of it.
        assert svc.session_changes(str(ws), OTHER, since, time.time())["entries"] == []
        # An unwatched folder has no answer (the caller keeps the tool list).
        assert svc.session_changes(str(tmp_path / "elsewhere"), SID, since, time.time()) is None
    finally:
        await svc.stop()


# ---------------------------------------------------------------------------
# Both record messages carry the line; nothing else in them moves
# ---------------------------------------------------------------------------

from agent_os.agent.loop import (  # noqa: E402
    build_memory_record_text, build_worker_memory_record_text,
)


def test_the_worker_message_takes_the_line_in_place_of_todays_list():
    rf = _files([("src/new.py", "created"), ("old.py", "deleted")], ambiguous=True)
    text = build_worker_memory_record_text(["ignored.py"], record_files=rf)
    assert text.startswith(
        "[Orbital memory] Your last turn is ending. Decide whether anything durable\n"
        "happened in it. Files changed in the project during this turn (another session "
        "was also running): src/new.py (created), old.py (deleted)\n")
    plain = build_worker_memory_record_text(["a.py"])
    same = build_worker_memory_record_text(["x.py"], record_files=R.RecordFiles.from_tools(["a.py"]))
    assert same == plain
    none = build_worker_memory_record_text([], record_files=_files([(".env", "modified")]))
    assert "happened in it. Files this turn changed: none\n" in none
    # The rest of the message is the same bytes whatever the line says.
    assert text.split("\n", 2)[2] == plain.split("\n", 2)[2]


def test_the_worker_line_in_a_session_worktree_keeps_its_paths(tmp_path):
    rf = _files([("orbital-notes/a.md", "created")])
    text = build_worker_memory_record_text([], record_files=rf, memory_dir="/proj/orbital")
    assert "Files this turn changed: orbital-notes/a.md (created)\n" in text


def test_the_manager_row_takes_the_line_for_this_run_or_since_the_last_record(tmp_path):
    many = _files([(f"assets/{i}.png", "created") for i in range(1500)])
    text = build_memory_record_text(str(tmp_path), ["x.md"], [], record_files=many)
    assert "\nFiles this run changed: 1,500 files in assets/\n" in text
    owed = build_memory_record_text(str(tmp_path), ["x.md"], [], unrecorded_files=["y.md"],
                                    record_files=_files([("a.md", "modified")], ambiguous=True))
    assert ("\nFiles changed in the project since the last record (another session was "
            "also running): a.md (modified)\n") in owed
    nothing = build_memory_record_text(str(tmp_path), ["x.md"], [], record_files=_files([]))
    assert "Files this run changed" not in nothing
    plain = build_memory_record_text(str(tmp_path), ["x.md", "y.md"], [])
    assert plain == build_memory_record_text(
        str(tmp_path), ["q.md"], [], record_files=R.RecordFiles.from_tools(["x.md", "y.md"]))


def test_eleven_tool_files_are_counted_not_named():
    text = build_worker_memory_record_text([f"src/{i}.py" for i in range(11)])
    assert "happened in it. Files this turn changed: 11 files in src/\n" in text


# ---------------------------------------------------------------------------
# The manager's record turn reads the log for its session and window
# ---------------------------------------------------------------------------

from agent_os.agent.session import persist_user_row  # noqa: E402
from tests.unit.test_memory_record_turn import (  # noqa: E402
    _memory_rows, _reply, _rig, _ScriptedLLM, _tool_calls,
)


class _LogHistory:
    """A fake FileHistory: answers every window with ``entries``."""

    def __init__(self, entries=(), ambiguous=False):
        self.entries, self.ambiguous = list(entries), ambiguous
        self.windows = []

    def session_changes(self, workspace, session_id, since, until):
        self.windows.append((session_id, since, until))
        return {"entries": list(self.entries), "ambiguous": self.ambiguous}

    def has_pending(self, *_a):
        return False


def _with_history(monkeypatch, hist):
    monkeypatch.setattr(R, "_active_history", lambda: hist)
    return hist


async def test_the_manager_row_names_what_the_log_credits_to_its_session(tmp_path, monkeypatch):
    hist = _with_history(monkeypatch, _LogHistory([("out/report.md", "created"),
                                                   ("data.csv", "modified")]))
    llm = _ScriptedLLM([
        _tool_calls(("t1", "shell", {"command": "python make_report.py"})),
        _reply("Report made."),
        _reply("nothing to record"),
    ])
    session, _tools, loop = _rig(tmp_path, llm)
    loop.history_session_id = SID
    before = time.time()
    await loop.run()
    row = _memory_rows(session)[0]["content"]
    assert "\nFiles this run changed: out/report.md (created), data.csv (modified)\n" in row
    [(sid, since, until)] = hist.windows
    assert sid == SID and before - 1 <= since <= until <= time.time()


async def test_without_a_session_id_the_row_is_todays_tool_list(tmp_path, monkeypatch):
    hist = _with_history(monkeypatch, _LogHistory([("x.md", "created")]))
    llm = _ScriptedLLM([
        _tool_calls(("t1", "write", {"path": "docs/a.md", "content": "a"})),
        _reply("Done."), _reply("nothing to record"),
    ])
    session, _tools, loop = _rig(tmp_path, llm)
    await loop.run()
    assert "\nFiles this run changed: docs/a.md\n" in _memory_rows(session)[0]["content"]
    assert hist.windows == []


async def test_the_next_window_starts_where_the_last_record_ended(tmp_path, monkeypatch):
    """A worker the run dispatched writes after the run ended; the run its
    result wakes names those files (the window runs from the last record)."""
    hist = _with_history(monkeypatch, _LogHistory([("w.md", "created")]))
    llm = _ScriptedLLM([_reply("Dispatched."), _reply("nothing to record"),
                        _reply("Worker done."), _reply("nothing to record")])
    session, _tools, loop = _rig(tmp_path, llm)
    loop.history_session_id = SID
    await loop.run()
    persist_user_row(session, "[Sub-agent] codex completed.")
    await loop.run()
    (_, s1, u1), (_, s2, u2) = hist.windows
    assert s2 == u1 and u2 >= s2


async def test_a_run_that_recorded_itself_moves_the_window_on(tmp_path, monkeypatch):
    hist = _with_history(monkeypatch, _LogHistory([("w.md", "created")]))
    llm = _ScriptedLLM([
        _tool_calls(("t1", "edit", {"path": "orbital/PROJECT_STATE.md",
                                    "old_text": "- next: write copy", "new_text": "- next: ship"})),
        _reply("Noted."),
        _reply("Second."), _reply("nothing to record"),
    ])
    session, _tools, loop = _rig(tmp_path, llm)
    loop.history_session_id = SID
    await loop.run()
    assert _memory_rows(session) == []
    ended = time.time()
    persist_user_row(session, "next")
    await loop.run()
    [(_, since, _u)] = hist.windows
    assert since <= ended and since >= ended - 2


async def test_an_unrecorded_run_keeps_the_window_open(tmp_path, monkeypatch):
    hist = _with_history(monkeypatch, _LogHistory([("a.md", "created")], ambiguous=True))
    llm = _ScriptedLLM([
        _reply("first reply"),                      # run 1 (gated)
        _reply("second reply"), _reply("nothing to record"),
    ], gate_call=0)
    session, _tools, loop = _rig(tmp_path, llm)
    loop.history_session_id = SID
    start = time.time()
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.in_flight.wait(), timeout=2)
    session.queue_message("next", nonce="n1")
    llm.release.set()
    await asyncio.wait_for(task, timeout=5)
    await asyncio.wait_for(loop.run(), timeout=5)
    [row] = _memory_rows(session)
    assert ("\nFiles changed in the project since the last record (another session was "
            "also running): a.md (created)\n") in row["content"]
    [(_, since, _u)] = hist.windows
    assert start - 1 <= since <= start + 1


async def test_a_record_cancelled_by_a_message_hands_its_window_to_the_next(tmp_path, monkeypatch):
    hist = _with_history(monkeypatch, _LogHistory([("a.md", "created")]))
    llm = _ScriptedLLM([
        _reply("first reply"),
        _reply("nothing to record"),               # run 1's record (gated)
        _reply("second reply"), _reply("nothing to record"),
    ], gate_call=1)
    session, _tools, loop = _rig(tmp_path, llm)
    loop.history_session_id = SID
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.in_flight.wait(), timeout=2)
    session.queue_message("one more thing", nonce="n1")
    assert loop.yield_memory_record() is True
    await asyncio.wait_for(task, timeout=5)
    await asyncio.wait_for(loop.run(), timeout=5)
    (_, s1, _u1), (_, s2, _u2) = hist.windows
    assert s2 == s1


# ---------------------------------------------------------------------------
# The pinned worker's message reads the log for its turn
# ---------------------------------------------------------------------------

from agent_os.agent.loop import MEMORY_RECORD_KIND  # noqa: E402
from agent_os.daemon_v2.agent_manager import worker_record_since  # noqa: E402
from tests.unit import test_worker_memory_record as W  # noqa: E402


def test_the_worker_window_starts_at_its_last_record_or_its_first_message():
    def row(t, **kw):
        return {"role": "user", "timestamp": epoch_to_iso(t), "content": "x", **kw}
    rows = [row(T0 - 100), row(T0 - 90, target="codex"), row(T0 - 50, target="claude-code"),
            row(T0 - 40, target="codex", source="daemon", _kind=MEMORY_RECORD_KIND),
            row(T0 - 30, target="codex"),
            {"role": "system", "timestamp": epoch_to_iso(T0 - 20), "content": "y"}]
    assert worker_record_since(rows, "codex") == pytest.approx(T0 - 40)
    assert worker_record_since(rows, "claude-code") == pytest.approx(T0 - 50)
    assert worker_record_since(rows[:2], "codex") == pytest.approx(T0 - 90)
    assert worker_record_since(rows, "pi") is None
    assert worker_record_since([], "codex") is None


async def _until_sent(sub, n=1, timeout=3.0):
    for _ in range(int(timeout / 0.01)):
        if sub.send.await_count >= n:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("not sent")


async def test_the_pinned_worker_is_told_what_the_log_credits_to_its_session(tmp_path, monkeypatch):
    hist = _with_history(monkeypatch, _LogHistory(
        [(f"assets/{i}.png", "created") for i in range(1500)], ambiguous=False))
    mgr, sub = W._manager(tmp_path)
    session = W._plant_session(mgr, tmp_path)
    sent_at = time.time()
    session.append({"role": "user", "content": "copy the assets", "target": W.HANDLE,
                    "timestamp": epoch_to_iso(sent_at)})
    await mgr.inject_system_message(W.PROJECT, "[Sub-agent] codex completed. Summary: Done.",
                                    session_id=W.SID, meta=W._completed_meta())
    await _until_sent(sub)
    text = sub.send.call_args.args[2]
    # The log's files and the tool list's (src/, tests/) together.
    assert ("happened in it. Files this turn changed: 1,502 files in 3 folders: "
            "assets/ 1,500, src/ 1, tests/ 1\n") in text
    [(sid, since, until_)] = hist.windows
    assert sid == W.SID and since == pytest.approx(sent_at) and until_ >= since


async def test_without_history_the_pinned_worker_gets_todays_tool_list(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_active_history", lambda: None)
    mgr, sub = W._manager(tmp_path)
    session = W._plant_session(mgr, tmp_path)
    session.append({"role": "user", "content": "fix it", "target": W.HANDLE,
                    "timestamp": epoch_to_iso(time.time())})
    await mgr.inject_system_message(W.PROJECT, "[Sub-agent] codex completed. Summary: Done.",
                                    session_id=W.SID, meta=W._completed_meta())
    await _until_sent(sub)
    assert ("Files this turn changed: src/api/routes.py, tests/test_routes.py\n"
            in sub.send.call_args.args[2])
