# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 066 phase 2 — the rebuildable session index.

The session list used to open and parse every idle session log after each
daemon restart (the in-memory cache is cold on start). The index is a SQLite
file next to the logs holding each file's list row, keyed by the file's
mtime + size. JSONL stays the file of record: the index can be deleted or
corrupted at any time and is rebuilt from the logs, producing the identical
list. Until the (background) build finishes, the list falls back to the scan.
"""

from __future__ import annotations

import builtins
import json
import os
import time
from unittest.mock import MagicMock

import pytest

from agent_os.daemon_v2 import session_index as si
from agent_os.daemon_v2.agent_manager import AgentManager


def _make_manager(tmp_path, project_store):
    mgr = AgentManager(
        project_store=project_store,
        ws_manager=MagicMock(),
        sub_agent_manager=MagicMock(),
        activity_translator=MagicMock(),
        process_manager=MagicMock(),
        platform_provider=None,
        registry=MagicMock(),
        setup_engine=MagicMock(),
        settings_store=None,
        credential_store=None,
    )
    mgr._state_file = tmp_path / "daemon-state.json"
    return mgr


def _write(sessions_dir, uuid, rows):
    p = sessions_dir / f"{uuid}.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                 encoding="utf-8")
    return p


def _chat(uuid, text, ts, **meta):
    return [
        {"role": "meta", "event": "session_start", "session_id": uuid,
         "session_uuid": uuid, "origin": "chat", **meta},
        {"role": "user", "content": text, "timestamp": ts},
        {"role": "assistant", "content": "ok", "timestamp": ts},
    ]


@pytest.fixture
def project(tmp_path):
    ws = tmp_path / "ws"
    sessions = ws / "orbital" / "sessions"
    sessions.mkdir(parents=True)
    _write(sessions, "p_aaaaaaaa", _chat("p_aaaaaaaa", "first chat", "2026-09-01T00:00:00+00:00"))
    _write(sessions, "p_bbbbbbbb", _chat("p_bbbbbbbb", "[Triggered by schedule 'Daily' (9am)]\n\nrun",
                                         "2026-09-02T00:00:00+00:00"))
    _write(sessions, "p_cccccccc", _chat("p_cccccccc", "renamed one", "2026-09-03T00:00:00+00:00",
                                         name="My name", pinned=True))
    _write(sessions, "p_dddddddd", [
        {"role": "meta", "event": "session_start", "origin": "queue"},
        {"role": "user", "content": "[QUEUE ITEM | id=x | attempt=1]\nYou are working on a queue item.",
         "timestamp": "2026-09-04T00:00:00+00:00"},
    ])
    _write(sessions, "p_eeeeeeee", [{"role": "meta", "event": "session_start"}])  # meta-only
    _write(sessions, "p_ffffffff", [
        {"role": "meta", "event": "session_start"},
        {"role": "meta", "event": "session_kind", "kind": "worker"},
        {"role": "user", "content": "worker task", "timestamp": "2026-09-05T00:00:00+00:00"},
    ])
    (sessions / "p_gggggggg.jsonl").write_text('{"role": "user", "content": "x", "timestamp": "t"}\n{broken\n',
                                              encoding="utf-8")
    ps = MagicMock()
    ps.get_project.return_value = {"project_id": "proj", "workspace": str(ws)}
    ps.list_projects.return_value = [{"project_id": "proj", "workspace": str(ws)}]
    return ws, sessions, ps


class _JsonlOpenCounter:
    def __init__(self, monkeypatch, root):
        self.root = os.path.realpath(str(root))
        self.paths: list[str] = []
        real_open = builtins.open

        def counting_open(file, *args, **kwargs):
            try:
                p = os.path.realpath(str(file))
                if p.startswith(self.root) and p.endswith(".jsonl"):
                    self.paths.append(os.path.basename(p))
            except (TypeError, ValueError):
                pass
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", counting_open)


def _dump(entries):
    return json.dumps(entries, sort_keys=False)


def test_index_list_is_identical_to_the_scan(project, tmp_path):
    ws, sessions, ps = project
    scanned = _make_manager(tmp_path, ps).list_sessions("proj")

    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    assert mgr.session_index_ready(str(ws))
    assert _dump(mgr.list_sessions("proj")) == _dump(scanned)


def test_after_restart_the_list_opens_no_session_log(project, tmp_path, monkeypatch):
    """Spec 066 §9 criterion 1: the list renders from the index alone."""
    ws, sessions, ps = project
    first = _make_manager(tmp_path, ps)
    first.build_session_index(str(ws))
    before = first.list_sessions("proj")

    counter = _JsonlOpenCounter(monkeypatch, sessions)
    restarted = _make_manager(tmp_path, ps)  # cold in-memory state
    restarted.build_session_index(str(ws))
    after = restarted.list_sessions("proj")

    assert counter.paths == [], f"session logs opened after restart: {counter.paths}"
    assert _dump(after) == _dump(before)


def test_deleting_the_index_rebuilds_an_identical_list(project, tmp_path):
    """Spec 066 §9 criterion 3."""
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    before = mgr.list_sessions("proj")

    os.remove(si.index_path(str(sessions)))
    restarted = _make_manager(tmp_path, ps)
    restarted.build_session_index(str(ws))
    assert os.path.isfile(si.index_path(str(sessions)))
    assert _dump(restarted.list_sessions("proj")) == _dump(before)


def test_corrupt_index_is_rebuilt_silently(project, tmp_path):
    ws, sessions, ps = project
    expected = _make_manager(tmp_path, ps).list_sessions("proj")
    with open(si.index_path(str(sessions)), "wb") as f:
        f.write(b"this is not a sqlite database" * 100)

    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    assert mgr.session_index_ready(str(ws))
    assert _dump(mgr.list_sessions("proj")) == _dump(expected)


def test_changed_log_is_reparsed_and_persisted(project, tmp_path, monkeypatch):
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    mgr.list_sessions("proj")

    path = sessions / "p_aaaaaaaa.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"role": "assistant", "content": "later",
                            "timestamp": "2026-09-10T00:00:00+00:00"}) + "\n")

    counter = _JsonlOpenCounter(monkeypatch, sessions)
    entries = {e["session_id"]: e for e in mgr.list_sessions("proj")}
    assert counter.paths == ["p_aaaaaaaa.jsonl"]
    assert entries["p_aaaaaaaa"]["last_activity_at"] == "2026-09-10T00:00:00+00:00"

    counter.paths.clear()
    restarted = _make_manager(tmp_path, ps)
    restarted.build_session_index(str(ws))
    entries = {e["session_id"]: e for e in restarted.list_sessions("proj")}
    assert counter.paths == [], "the reparsed row was written through to the index"
    assert entries["p_aaaaaaaa"]["last_activity_at"] == "2026-09-10T00:00:00+00:00"


def test_deleted_log_leaves_the_list_and_the_index(project, tmp_path):
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    os.remove(sessions / "p_aaaaaaaa.jsonl")
    ids = {e["session_id"] for e in mgr.list_sessions("proj")}
    assert "p_aaaaaaaa" not in ids
    assert "p_aaaaaaaa.jsonl" not in si.SessionIndex(str(sessions)).load_rows()


def test_version_mismatch_rebuilds(project, tmp_path, monkeypatch):
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    monkeypatch.setattr(si, "INDEX_VERSION", si.INDEX_VERSION + "-next")

    counter = _JsonlOpenCounter(monkeypatch, sessions)
    restarted = _make_manager(tmp_path, ps)
    restarted.build_session_index(str(ws))
    assert counter.paths, "a different deriver version must reparse the logs"


def test_list_falls_back_to_the_scan_until_ready(project, tmp_path):
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    assert not mgr.session_index_ready(str(ws))
    entries = mgr.list_sessions("proj")
    assert {e["session_id"] for e in entries} == {
        "p_aaaaaaaa", "p_bbbbbbbb", "p_cccccccc", "p_dddddddd", "p_gggggggg",
    }
    assert not os.path.exists(si.index_path(str(sessions))), (
        "without a started build the list never creates the index"
    )


def test_background_build_does_not_block_and_becomes_ready(project, tmp_path):
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    t0 = time.monotonic()
    mgr.start_session_index_builds()
    assert time.monotonic() - t0 < 0.5
    deadline = time.monotonic() + 10
    while not mgr.session_index_ready(str(ws)) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert mgr.session_index_ready(str(ws))


def test_trigger_type_is_listed(project, tmp_path):
    ws, sessions, ps = project
    entries = {e["session_id"]: e for e in _make_manager(tmp_path, ps).list_sessions("proj")}
    assert entries["p_bbbbbbbb"]["trigger_type"] == "schedule"
    assert entries["p_aaaaaaaa"]["trigger_type"] is None
    assert entries["p_dddddddd"]["origin"] == "queue"


def test_derive_disk_entry_skips_meta_only_and_worker_logs(project):
    ws, sessions, ps = project
    assert si.derive_disk_entry(str(sessions / "p_eeeeeeee.jsonl"), "p_eeeeeeee") is None
    assert si.derive_disk_entry(str(sessions / "p_ffffffff.jsonl"), "p_ffffffff") is None
    entry = si.derive_disk_entry(str(sessions / "p_cccccccc.jsonl"), "p_cccccccc")
    assert entry["name"] == "My name" and entry["pinned"] is True


def test_index_deleted_while_running_is_recreated_on_the_next_write(project, tmp_path):
    """The user deletes the index while the daemon runs: the list keeps
    working from memory and the next write-through recreates a sound file."""
    import sqlite3
    ws, sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    mgr.build_session_index(str(ws))
    before = mgr.list_sessions("proj")
    os.remove(si.index_path(str(sessions)))

    path = sessions / "p_aaaaaaaa.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"role": "assistant", "content": "more",
                            "timestamp": "2026-09-11T00:00:00+00:00"}) + "\n")
    after = {e["session_id"]: e for e in mgr.list_sessions("proj")}

    assert len(after) == len(before)
    assert after["p_aaaaaaaa"]["last_activity_at"] == "2026-09-11T00:00:00+00:00"
    conn = sqlite3.connect(si.index_path(str(sessions)))
    try:
        (n,) = conn.execute("SELECT count(*) FROM sessions WHERE fname = 'p_aaaaaaaa.jsonl'").fetchone()
    finally:
        conn.close()
    assert n == 1


def test_an_index_without_the_thread_ids_column_keeps_its_rows(project, tmp_path, monkeypatch):
    """2026-11-24: the index gained a nullable ``thread_ids`` column (the
    session-import dedup's worker thread ids). An index written by the
    previous build is not rebuilt: the column is added, every row stays, and
    no session log is reopened."""
    import sqlite3
    ws, sessions, ps = project
    _make_manager(tmp_path, ps).build_session_index(str(ws))
    path = si.index_path(str(sessions))
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE sessions DROP COLUMN thread_ids")  # the v0.24.1 shape
    conn.commit()
    conn.close()

    counter = _JsonlOpenCounter(monkeypatch, sessions)
    restarted = _make_manager(tmp_path, ps)
    restarted.build_session_index(str(ws))
    assert counter.paths == []
    conn = sqlite3.connect(path)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)")]
        rows = conn.execute("SELECT count(*), count(thread_ids) FROM sessions").fetchone()
    finally:
        conn.close()
    assert "thread_ids" in cols
    assert rows == (7, 0)  # all rows kept; ids unknown until read


# ---------------------------------------------------------------------------
# Spec 108 — who spoke last: ``last_user_at`` / ``last_reply_at`` on every row
# ---------------------------------------------------------------------------

_T = "2026-10-01T00:00:0{}+00:00"


def _row(i, **fields):
    return {"timestamp": _T.format(i), **fields}


@pytest.mark.parametrize("rec, expected", [
    # The agent's final text answers the user; a mid-turn tool step does not.
    ({"role": "assistant", "content": "done", "source": "management"}, True),
    ({"role": "assistant", "content": "", "source": "management",
      "tool_calls": [{"id": "c1", "function": {"name": "shell"}}]}, False),
    # A worker's terminal marker (any kind) and a worker question are replies.
    ({"role": "system", "source": "daemon", "content": "[Sub-agent] claude-code completed.",
      "_meta": {"event": "sub_agent_terminal", "kind": "completed"}}, True),
    ({"role": "system", "source": "daemon", "content": "[Sub-agent] codex stopped with error",
      "_meta": {"event": "sub_agent_terminal", "kind": "error"}}, True),
    ({"role": "system", "source": "daemon", "content": "[Sub-agent] codex needs input",
      "_meta": {"event": "interaction_required"}}, True),
    # Spec 134 Part B: a background job group's join answers the user; its
    # check-in, start and stop notes do not.
    ({"role": "system", "source": "daemon", "content": "[Background jobs grp_1] ...",
      "_meta": {"event": "job_terminal", "kind": "job_join"}}, True),
    ({"role": "system", "source": "daemon", "content": "[Background jobs grp_1] Check-in",
      "_meta": {"event": "job_checkin"}}, False),
    ({"role": "system", "source": "daemon", "content": "Background job job_1 was stopped",
      "_meta": {"event": "job_note", "suppress_wake": True}}, False),
    # A send whose agent could not start (2026-11-09): the manager's
    # start-failure row and a pinned worker's dispatch failure answer the
    # user, so the session counts as unread and gets a Workbench card.
    ({"role": "system", "source": "daemon",
      "content": "[The agent could not be started for this message — ...]",
      "_meta": {"event": "start_failed"}}, True),
    ({"role": "system", "source": "daemon",
      "content": "[Sub-agent] codebuddy could not start: Error: not signed in",
      "_meta": {"event": "sub_agent_dispatch_failed", "handle": "codebuddy",
                "dispatch_id": "d1", "suppress_wake": True}}, True),
    # The same text with no event (rows written before) is still not a reply.
    ({"role": "system", "source": "daemon",
      "content": "[The agent could not be started for this message — ...]"}, False),
    # The dispatch ack / started rows carry no event: not a reply.
    ({"role": "system", "source": "daemon", "content": "[Sub-agent] Message sent to codex",
      "_meta": {"dispatch_id": "d1"}}, False),
    ({"role": "system", "source": "daemon", "content": "[Sub-agent] codex started"}, False),
    # Queue signal and LLM-error rows end the turn with something for the user.
    ({"role": "system", "source": "queue_signal", "content": "Task completed: x",
      "signal": "complete"}, True),
    ({"role": "system", "source": "management",
      "content": "LLM error after 3 retries: Error code: 404"}, True),
    # Never the user's own row, never a tool result, never meta.
    ({"role": "user", "content": "hi", "source": "user"}, False),
    ({"role": "user", "content": "hi", "target": "claude-code"}, False),
    ({"role": "tool", "content": "out", "source": "management", "tool_call_id": "c1"}, False),
    ({"role": "meta", "event": "session_start"}, False),
    ({}, False),
])
def test_is_reply_row(rec, expected):
    assert si.is_reply_row(rec) is expected


def _derive(tmp_path, rows):
    sessions = tmp_path / "ws" / "orbital" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    p = _write(sessions, "p_tail0001", [{"role": "meta", "event": "session_start"}, *rows])
    return si.derive_disk_entry(str(p), "p_tail0001")


def test_derive_tail_assistant_final_row(tmp_path):
    e = _derive(tmp_path, [
        _row(1, role="user", content="go", source="user"),
        _row(2, role="assistant", content="", source="management", tool_calls=[{"id": "c"}]),
        _row(3, role="tool", content="out", source="management", tool_call_id="c"),
        _row(4, role="assistant", content="done", source="management"),
    ])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] == _T.format(4)
    assert e["last_activity_at"] == _T.format(4)


def test_derive_tail_queue_signal(tmp_path):
    e = _derive(tmp_path, [
        _row(1, role="user", content="[QUEUE ITEM | id=x]", source="user"),
        _row(2, role="assistant", content="working", source="management"),
        _row(3, role="system", content="Task completed: x", source="queue_signal", signal="complete"),
    ])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] == _T.format(3)


def test_derive_tail_llm_error(tmp_path):
    e = _derive(tmp_path, [
        _row(1, role="user", content="go", source="user"),
        _row(2, role="system", content="LLM error after 3 retries: 404", source="management"),
    ])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] == _T.format(2)


def test_derive_tail_pinned_worker_completed(tmp_path):
    e = _derive(tmp_path, [
        _row(1, role="user", content="do it", target="claude-code"),
        _row(2, role="system", content="[Sub-agent] Message sent to claude-code", source="daemon",
             _meta={"dispatch_id": "d1"}),
        _row(3, role="system", content="[Sub-agent] claude-code started", source="daemon"),
        _row(4, role="system", content="[Sub-agent] claude-code completed. Summary: ok",
             source="daemon", _meta={"event": "sub_agent_terminal", "kind": "completed"}),
    ])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] == _T.format(4)


def test_derive_tail_pinned_worker_in_flight_has_no_reply(tmp_path):
    # User row + ack row only: the ack is not a reply.
    e = _derive(tmp_path, [
        _row(1, role="user", content="do it", target="claude-code"),
        _row(2, role="system", content="[Sub-agent] Message sent to claude-code", source="daemon",
             _meta={"dispatch_id": "d1"}),
    ])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] is None
    assert e["last_activity_at"] == _T.format(2)


def test_derive_tail_tool_row_keeps_the_earlier_reply(tmp_path):
    # Interrupted mid-turn after an earlier full exchange: the reply is the
    # earlier final answer, which the later user row outranks on the client.
    e = _derive(tmp_path, [
        _row(1, role="user", content="one", source="user"),
        _row(2, role="assistant", content="answer one", source="management"),
        _row(3, role="user", content="two", source="user"),
        _row(4, role="assistant", content="", source="management", tool_calls=[{"id": "c"}]),
        _row(5, role="tool", content="out", source="management", tool_call_id="c"),
    ])
    assert e["last_user_at"] == _T.format(3)
    assert e["last_reply_at"] == _T.format(2)


def test_derive_tail_bare_user_row(tmp_path):
    e = _derive(tmp_path, [_row(1, role="user", content="hello", source="user")])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] is None


def test_derive_tail_legacy_rows_without_timestamps(tmp_path):
    # Old logs may lack timestamps: the fields are present and null, never
    # missing, so the index row and the scan row stay identical.
    e = _derive(tmp_path, [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ])
    assert "last_user_at" in e and e["last_user_at"] is None
    assert "last_reply_at" in e and e["last_reply_at"] is None


def test_index_version_is_bumped_for_the_reply_fields():
    # An index written under "1" (v0.15.0) has rows without the two fields;
    # the version mismatch empties it and the background build re-derives.
    # "3" (session import, 2026-10-21) added imported_from / imported.
    # "4" (spec 154 §5.3): bookkeeping rows never set last_user_at; ask_ids.
    # "5" (spec 180): routed_by.
    # "6" (spec 193): a pin to a retired slug reads as its successor.
    # "7" (2026-12-03): worktree on a session that works in a git worktree.
    # "8" (spec 222 §5.4): _turn_end, how the last ended turn ended.
    # "9" (spec 228): first_reply_at.
    # "10": supervisor (the composer toggle), names without its line.
    assert si.INDEX_VERSION == "10"


_FIXTURES = os.path.join(os.path.dirname(__file__), "..", "..", "web", "src", "utils",
                         "replyRowFixtures.json")


def test_is_reply_row_matches_the_clients_twin():
    """One file, read here and by chatTransform.replyAt.test.ts: a rule that
    drifts would leave a mark nothing in the chat can clear."""
    with open(_FIXTURES, encoding="utf-8") as fh:
        for case in json.load(fh):
            assert si.is_reply_row(case["row"]) is case["reply"], case["name"]


_FIRST_REPLY_CASES = {
    "nothing answered": ([("user",)], None),
    "one answer": ([("user",), ("tool",), ("reply",)], 3),
    "two answers to one message": ([("user",), ("reply",), ("reply",)], 2),
    "starts again after each message": ([("user",), ("reply",), ("user",), ("tool",), ("reply",), ("reply",)], 5),
    "the user spoke last": ([("user",), ("reply",), ("user",)], None),
    "a session with no user message": ([("reply",), ("reply",)], 1),
    "the record turn's own rows do not count": (
        [("user",), ("reply",), ("record_ask",), ("record_text",)], 2),
}


@pytest.mark.parametrize("name", list(_FIRST_REPLY_CASES))
def test_first_reply_at_is_the_same_from_disk_and_from_memory(tmp_path, name):
    kinds, want = _FIRST_REPLY_CASES[name]
    shape = {
        "user": {"role": "user", "content": "go", "source": "user"},
        "tool": {"role": "assistant", "content": "", "source": "management", "tool_calls": [{"id": "c"}]},
        "reply": {"role": "assistant", "content": "done", "source": "management"},
        "record_ask": {"role": "user", "content": "[MEMORY]", "_kind": "memory_record"},
        "record_text": {"role": "assistant", "content": "nothing", "_kind": "memory_record"},
    }
    rows = [_row(i, **shape[k]) for i, (k,) in enumerate(kinds, 1)]
    expected = _T.format(want) if want else None
    assert _derive(tmp_path, rows)["first_reply_at"] == expected

    store = MagicMock()
    store.get_project.return_value = {"workspace": str(tmp_path / "none"), "is_scratch": True}
    mgr = _make_manager(tmp_path, store)
    session = MagicMock(_messages=rows, session_uuid="live", _paused_for_approval=False, worktree=None)
    session.is_stopped.return_value = False
    mgr._handles[("proj", "live")] = MagicMock(session=session, task=None)
    live = {e["session_id"]: e for e in mgr.list_sessions("proj")}["live"]
    assert live["first_reply_at"] == expected


def test_worktree_rides_the_row_only_when_present(tmp_path):
    plain = _derive(tmp_path, [{"role": "user", "content": "hello"}])
    assert "worktree" not in plain
    p = tmp_path / "wt.jsonl"
    rows = [
        {"role": "meta", "event": "session_start", "session_id": "wt",
         "worktree": {"path": "/x/wt", "branch": "orbital/fix", "orbital": True, "base": "abc"}},
        {"role": "user", "content": "fix it", "timestamp": "2026-12-03T00:00:00Z"},
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    e = si.derive_disk_entry(str(p), "wt")
    assert e["worktree"] == {"path": "/x/wt", "branch": "orbital/fix"}


# ── Spec 154 §5.3: bookkeeping rows and ask_ids ──────────────────────────

def _record_turn(i):
    """The end-of-run memory record turn: a daemon ``user`` row asking for
    the record, then the model's closing text, both tagged memory_record."""
    return [
        _row(i, role="user", content="[MEMORY] record what changed", source="daemon",
             _kind="memory_record"),
        _row(i + 1, role="assistant", content="Recorded.", source="management",
             _kind="memory_record"),
    ]


def test_derive_record_turn_does_not_move_last_user_at(tmp_path):
    # A worker reply then the record turn: the agent spoke last, so the
    # session reads as unread (the §3 bug: the record row used to win).
    e = _derive(tmp_path, [
        _row(1, role="user", content="do it", target="codex"),
        _row(2, role="system", content="[Sub-agent] codex completed. Summary: ok",
             source="daemon", _meta={"event": "sub_agent_terminal", "kind": "completed",
                                     "reply": "ok"}),
        *_record_turn(3),
    ])
    assert e["last_user_at"] == _T.format(1)
    assert e["last_reply_at"] == _T.format(2)


def test_derive_tidy_and_ask_card_rows_do_not_move_last_user_at(tmp_path):
    e = _derive(tmp_path, [
        _row(1, role="user", content="go", source="user"),
        _row(2, role="assistant", content="done", source="management"),
        _row(3, role="user", content="tidy", source="daemon", _kind="memory_tidy"),
        _row(4, role="user", content="x", source="daemon", _kind="ask_card"),
    ])
    assert e["last_user_at"] == _T.format(1)


def test_derive_ask_ids_in_order_and_absent_when_none(tmp_path):
    def card(i, ask_id):
        return _row(i, role="system", content="q", source="daemon", _kind="ask_card",
                    _meta={"event": "ask_opened", "ask_id": ask_id, "due": None})
    e = _derive(tmp_path, [
        _row(1, role="user", content="go", source="user"),
        card(2, "a1b2c3"),
        _row(3, role="assistant", content="asked", source="management"),
        card(4, "d4e5f6"),
        card(5, "a1b2c3"),  # a repeat never lists twice
    ])
    assert e["ask_ids"] == ["a1b2c3", "d4e5f6"]
    plain = _derive(tmp_path / "other", [_row(1, role="user", content="go", source="user")])
    assert "ask_ids" not in plain


def test_live_branch_skips_bookkeeping_rows_and_lists_ask_ids(project, tmp_path):
    ws, _sessions, ps = project
    mgr = _make_manager(tmp_path, ps)
    handle = MagicMock()
    handle.session.is_stopped.return_value = False
    handle.session._paused_for_approval = False
    handle.task = None
    handle.session.session_uuid = "p_live0001"
    handle.session.origin = "chat"
    handle.session.trigger_type = None
    handle.session.name = "live"
    handle.session.pinned = False
    handle.session.pinned_target = None
    handle.session._messages = [
        _row(1, role="user", content="go", source="user"),
        _row(2, role="system", content="q", source="daemon", _kind="ask_card",
             _meta={"event": "ask_opened", "ask_id": "a1b2c3"}),
        _row(3, role="assistant", content="answer", source="management"),
        *_record_turn(4),
    ]
    mgr._handles[("proj", "p_live0001")] = handle
    rows = [s for s in mgr.list_sessions("proj") if s["session_id"] == "p_live0001"]
    assert rows and rows[0]["last_user_at"] == _T.format(1)
    assert rows[0]["last_reply_at"] == _T.format(3)
    assert rows[0]["ask_ids"] == ["a1b2c3"]
