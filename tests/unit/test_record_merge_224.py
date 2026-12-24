# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 224, where Part A (the record on a fork) meets Part B (the changed
files from the version history, INDEX catch-up).

- The pinned agent's files window starts when the first UNRECORDED turn
  began (Part A's "last recorded" marker), on both send paths: after a
  missed or failed record the line covers every unrecorded turn, and a
  fork's record (which leaves no row in the session) never makes the next
  window reach back to the session's first message.
- A record that waited for the session's previous fork starts its window
  after what that fork recorded.
- INDEX on the fork path: the history's created files reach the re-offer
  rule, the catch-up fill is named and marked offered, archive lines a fork
  dropped come back; a failed fork marks nothing offered.
"""

from __future__ import annotations

import asyncio
import os
import time
from unittest.mock import AsyncMock

import pytest

from agent_os.agent import memory_editor
from agent_os.agent import record_files as R
from agent_os.agent.session import Session
from agent_os.daemon_v2 import record_fork
from agent_os.history.store import epoch_to_iso
from tests.unit.test_record_fork_224 import (
    HANDLE, PROJECT, SID, _by_tools, _marker, _rig, _write_transcript,  # noqa: F401
)

T0 = time.time() - 3600


class _TimedHistory:
    """A fake FileHistory that answers a window with the changes inside it."""

    def __init__(self, changes):
        self.changes = list(changes)            # (path, kind, epoch)
        self.windows = []

    def session_changes(self, workspace, session_id, since, until):
        self.windows.append((session_id, since, until))
        return {"entries": [(p, k) for p, k, t in self.changes
                            if since <= t and (until is None or t <= until)],
                "ambiguous": False}

    def has_pending(self, *_a):
        return False


def _history(monkeypatch, changes):
    hist = _TimedHistory(changes)
    monkeypatch.setattr(R, "_active_history", lambda: hist)
    return hist


def _turn_rows(session, dispatch_id, text, t):
    """The rows a pinned send leaves: the user's row, then the dispatch marker."""
    session.append({"role": "user", "content": text, "target": HANDLE,
                    "timestamp": epoch_to_iso(t)})
    session.append(_marker(dispatch_id, text, ts=epoch_to_iso(t + 0.05)))


async def _terminal(mgr, tmp_path, turns):
    _write_transcript(str(tmp_path / "t.jsonl"), turns)
    display = f"[Sub-agent] {HANDLE} completed. Summary: Done. Transcript: t.jsonl."
    await mgr.inject_system_message(
        PROJECT, display, session_id=SID,
        meta={"event": "sub_agent_terminal", "kind": "completed", "display_content": display,
              "reply": "Done", "suppress_wake": True})
    for _ in range(300):                              # the checks run in threads
        if mgr._sub_agent_manager.run_record_fork.await_count or \
                mgr._sub_agent_manager.send.await_count:
            break
        await asyncio.sleep(0.01)
    for _ in range(20):
        await asyncio.sleep(0.01)


def _skey():
    return record_fork.session_key(PROJECT, SID, HANDLE)


# ---------------------------------------------------------------------------
# The window starts at the first unrecorded turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_after_a_missed_record_the_fork_names_every_unrecorded_turns_files(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path)
    hist = _history(monkeypatch, [("a.txt", "created", T0 + 1),
                                  ("b.txt", "created", T0 + 101),
                                  ("c.txt", "created", T0 + 201)])
    _turn_rows(session, "d1", "make a", T0)
    _turn_rows(session, "d2", "make b", T0 + 100)     # its record was missed
    _turn_rows(session, "d3", "make c", T0 + 200)
    store.set_recorded(_skey(), "d1")                 # a fork recorded turn 1
    await _terminal(mgr, tmp_path, [("d1", []), ("d2", []), ("d3", [])])

    sub.send.assert_not_awaited()
    text = sub.run_record_fork.call_args.args[3]
    assert "Files this turn changed: b.txt (created), c.txt (created)\n" in text
    assert 'The turns since the user\'s message that starts: "make b" are not recorded yet' in text
    [(sid, since, _until)] = hist.windows
    assert sid == SID and since == pytest.approx(T0 + 100.05)


@pytest.mark.asyncio
async def test_a_record_that_waited_for_the_previous_fork_starts_after_what_it_recorded(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path)
    hist = _history(monkeypatch, [("a.txt", "created", T0 + 1)])
    release = asyncio.Event()
    texts = []

    async def fork(*args, **kwargs):
        texts.append(args[3])
        if len(texts) == 1:
            await release.wait()
        return record_fork.ForkOutcome(True)
    sub.run_record_fork = AsyncMock(side_effect=fork)

    _turn_rows(session, "d1", "make a", T0)
    await _terminal(mgr, tmp_path, [("d1", [])])
    assert len(texts) == 1                            # turn 1's fork is running
    t2 = time.time()
    _turn_rows(session, "d2", "make b", t2)
    hist.changes.append(("b.txt", "created", t2 + 0.06))
    await asyncio.sleep(0.1)
    await _terminal(mgr, tmp_path, [("d1", []), ("d2", [])])
    assert len(texts) == 1                            # turn 2's record waits for the lock
    release.set()
    for _ in range(200):
        if len(texts) == 2:
            break
        await asyncio.sleep(0.01)

    assert "Files this turn changed: a.txt (created)\n" in texts[0]
    assert "Files this turn changed: b.txt (created)\n" in texts[1]
    assert 'This turn began with the user\'s message that starts: "make b".' in texts[1]
    assert hist.windows[0][1] == pytest.approx(T0 + 0.05)
    assert hist.windows[1][1] == pytest.approx(t2 + 0.05)


@pytest.mark.asyncio
async def test_after_falling_back_the_in_session_record_covers_the_failed_forks_turn(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path)
    hist = _history(monkeypatch, [("a.txt", "created", T0 + 1),
                                  ("b.txt", "created", T0 + 101),
                                  ("c.txt", "created", T0 + 201)])
    _turn_rows(session, "d1", "make a", T0)
    _turn_rows(session, "d2", "make b", T0 + 100)
    _turn_rows(session, "d3", "make c", T0 + 200)
    store.set_recorded(_skey(), "d1")                 # a fork recorded turn 1
    store.set_fork_off(_skey(), "the fork's turn ended error")   # turn 2's fork failed
    await _terminal(mgr, tmp_path, [("d1", []), ("d2", []), ("d3", [])])

    sub.run_record_fork.assert_not_awaited()
    sub.send.assert_awaited_once()
    text = sub.send.call_args.args[2]
    assert "Files this turn changed: b.txt (created), c.txt (created)\n" in text
    assert 'The turns since the user\'s message that starts: "make b"' in text
    assert hist.windows[0][1] == pytest.approx(T0 + 100.05)


@pytest.mark.asyncio
async def test_with_no_unrecorded_turn_named_the_fork_reads_no_window(tmp_path, monkeypatch):
    """A terminal whose turn is already recorded (e.g. a turn the agent
    started itself): no window at all, never the session's first message."""
    mgr, sub, session, ws, store = _rig(tmp_path)
    hist = _history(monkeypatch, [("a.txt", "created", T0 + 1)])
    _turn_rows(session, "d1", "make a", T0)
    store.set_recorded(_skey(), "d1")
    await _terminal(mgr, tmp_path, [("d1", [])])

    assert hist.windows == []
    text = sub.run_record_fork.call_args.args[3]
    assert "a.txt" not in text and "Files this turn changed: none\n" in text


def test_the_in_session_fallback_rule_is_kept_only_for_sessions_no_fork_recorded(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path)
    session.append({"role": "user", "content": "x", "target": HANDLE,
                    "timestamp": epoch_to_iso(T0)})
    start = mgr._record_window_start(PROJECT, SID, HANDLE, session, None, fork=False)
    assert start == pytest.approx(T0)
    assert mgr._record_window_start(PROJECT, SID, HANDLE, session, None, fork=True) is None
    store.set_recorded(_skey(), "d1")
    assert mgr._record_window_start(PROJECT, SID, HANDLE, session, None, fork=False) is None


# ---------------------------------------------------------------------------
# INDEX on the fork path, with the real checks
# ---------------------------------------------------------------------------

_ARCHIVE_LINE = "- `orbital/DECISIONS_ARCHIVE.md` — decisions that left DECISIONS.md"
_INDEX = "# INDEX\n- `docs/` — design notes\n" + _ARCHIVE_LINE + "\n"


def _index_project(ws):
    for rel, text in (("orbital/INDEX.md", _INDEX), ("orbital/DECISIONS_ARCHIVE.md", "# A\n"),
                      ("docs/a.md", "x"), ("fresh/f.md", "x"), ("reports/new.md", "x")):
        path = os.path.join(str(ws), *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)


@pytest.mark.asyncio
async def test_a_fork_record_reoffers_created_places_fills_catch_up_and_keeps_archive_lines(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path)
    _index_project(ws)
    orbital = os.path.join(str(ws), "orbital")
    memory_editor.mark_offered(orbital, ["reports/"])  # offered before, under the new rule
    _history(monkeypatch, [("reports/new.md", "created", T0 + 1)])

    async def fork(*args, **kwargs):
        # The fork rewrites INDEX: adds a line, drops the archive line.
        with open(os.path.join(orbital, "INDEX.md"), "w", encoding="utf-8") as fh:
            fh.write("# INDEX\n- `docs/` — design notes\n- `reports/` — quarterly reports\n")
        return record_fork.ForkOutcome(True)
    sub.run_record_fork = AsyncMock(side_effect=fork)

    _turn_rows(session, "d1", "write the report", T0)
    await _terminal(mgr, tmp_path, [("d1", [])])

    text = sub.run_record_fork.call_args.args[3]
    assert "Files this turn changed: reports/new.md (created)\n" in text
    assert "The changed files live in places orbital/INDEX.md has no line for: reports/.\n" in text
    assert "orbital/INDEX.md also has no line for: fresh/.\n" in text
    with open(os.path.join(orbital, "INDEX.md"), encoding="utf-8") as fh:
        index = fh.read()
    assert "- `reports/` — quarterly reports" in index and _ARCHIVE_LINE in index
    assert set(memory_editor.offered_places(orbital)) == {"reports/", "fresh/"}


@pytest.mark.asyncio
async def test_a_failed_fork_marks_nothing_offered(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path, outcome=False)
    _index_project(ws)
    orbital = os.path.join(str(ws), "orbital")
    _history(monkeypatch, [("reports/new.md", "created", T0 + 1)])
    _turn_rows(session, "d1", "write the report", T0)
    await _terminal(mgr, tmp_path, [("d1", [])])

    assert "reports/" in sub.run_record_fork.call_args.args[3]
    assert memory_editor.offered_places(orbital) == []
    assert store.fork_off(_skey())
