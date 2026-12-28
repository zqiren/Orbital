# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 222: the session list says what a session needs.

Every list entry and Workbench feed row carries ``needs_you``, ``plan``,
``turn_started_at`` and ``last_turn`` (contract §9a), each from a fact the
daemon observes: the live pending structures (approval, worker permission,
user-answered question, connector write, open ask), the worker's plan rows,
the run / worker turn start, and the session's last turn-end row plus the
quota store. These tests pin each state and each way it clears.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from agent_os.agent import asks
from agent_os.agent.transports.plan_row import plan_row_event
from agent_os.daemon_v2 import session_live as sl
from agent_os.daemon_v2.activity_translator import ActivityTranslator
from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.quota_store import QuotaStore
from agent_os.daemon_v2.session_index import INDEX_VERSION, SessionIndex, derive_disk_entry
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

P, S, H = "proj_222", "sess_222", "claude-code"
T0 = "2026-12-15T08:00:00+00:00"
T1 = "2026-12-15T08:05:00+00:00"
T2 = "2026-12-15T08:10:00+00:00"


# --------------------------------------------------------------------------
# Rows a session log holds
# --------------------------------------------------------------------------

def _user(ts=T0, text="do it"):
    return {"role": "user", "content": text, "timestamp": ts}


def _dispatch(handle=H, ts=T0):
    return {"role": "system", "source": "daemon", "timestamp": ts,
            "content": f"[Sub-agent] Message sent to {handle}",
            "_meta": {"dispatch_id": "d1", "handle": handle}}


def _terminal(kind, ts=T1, **meta):
    return {"role": "system", "source": "daemon", "timestamp": ts,
            "content": f"[Sub-agent] {H} {kind}",
            "_meta": {"event": "sub_agent_terminal", "kind": kind, **meta}}


def _reply(ts=T1, text="Done."):
    return {"role": "assistant", "content": text, "timestamp": ts}


def _llm_error(ts=T1):
    return {"role": "system", "source": "management", "timestamp": ts,
            "content": "LLM error (non-recoverable): 401 bad key. Stopping."}


def _cancel(ts=T1):
    return {"role": "system", "source": "management", "timestamp": ts,
            "content": "[cancelled by user]"}


def _store(limited_until: str | None = "2099-01-01T00:00:00+00:00", key=H, *, limited=True):
    store = QuotaStore(None)
    if limited:
        store.mark_limited(key, limited_until)
    return store


def _lt(rows, *, working=False, store=None, pinned=None, event=None):
    end = sl.merge_manager_event(sl.last_turn_end(rows), event)
    return sl.last_turn(end, working=working, pinned_target=pinned, quota_store=store)


# --------------------------------------------------------------------------
# last_turn: failed / limited, and every clear path
# --------------------------------------------------------------------------

class TestLastTurn:
    def test_success_is_null(self):
        assert _lt([_user(), _reply()]) is None
        assert _lt([_user(), _dispatch(), _terminal("completed")]) is None

    def test_worker_error_is_failed(self):
        assert _lt([_user(), _dispatch(), _terminal("error")]) == {
            "kind": "failed", "resets_at": None}

    def test_worker_failed_and_dead_self_turn_are_failed(self):
        assert _lt([_user(), _dispatch(), _terminal("failed")])["kind"] == "failed"
        assert _lt([_terminal("continued", cause="error")])["kind"] == "failed"
        assert _lt([_terminal("continued", cause="success")]) is None

    def test_manager_loop_error_row_is_failed(self):
        assert _lt([_user(), _llm_error()]) == {"kind": "failed", "resets_at": None}

    def test_agent_that_could_not_start_is_failed(self):
        row = {"role": "system", "source": "daemon", "timestamp": T1,
               "content": "could not start", "_meta": {"event": "start_failed"}}
        assert _lt([_user(), row])["kind"] == "failed"
        row["_meta"]["event"] = "sub_agent_dispatch_failed"
        assert _lt([_user(), row])["kind"] == "failed"

    def test_next_successful_turn_clears(self):
        rows = [_user(T0), _dispatch(), _terminal("error", T1),
                _user(T2), _dispatch(ts=T2), _terminal("completed", "2026-12-15T08:20:00+00:00")]
        assert _lt(rows) is None
        rows = [_user(T0), _llm_error(T1), _user(T2), _reply("2026-12-15T08:20:00+00:00")]
        assert _lt(rows) is None

    def test_a_second_failure_stays_failed(self):
        rows = [_user(T0), _dispatch(), _terminal("error", T1),
                _user(T2), _dispatch(ts=T2), _terminal("error", "2026-12-15T08:20:00+00:00")]
        assert _lt(rows)["kind"] == "failed"

    def test_cancel_is_never_failed_and_clears_a_failure(self):
        assert _lt([_user(), _cancel()]) is None
        assert _lt([_user(), _dispatch(), _terminal("stopped")]) is None
        assert _lt([_user(), _dispatch(), _terminal("interrupted")]) is None
        rows = [_user(T0), _dispatch(), _terminal("error", T1), _user(T2), _cancel(T2)]
        assert _lt(rows) is None

    def test_mark_task_complete_ends_a_turn_well(self):
        done = {"role": "assistant", "content": "", "timestamp": T2,
                "tool_calls": [{"id": "c1", "function": {"name": "mark_task_complete",
                                                         "arguments": "{}"}}]}
        assert _lt([_user(), _llm_error(T1), _user(T1), done]) is None

    def test_bookkeeping_and_tool_steps_end_no_turn(self):
        record = {"role": "assistant", "_kind": "memory_record", "content": "ok",
                  "timestamp": T2}
        step = {"role": "assistant", "content": "", "timestamp": T2,
                "tool_calls": [{"id": "c1", "function": {"name": "shell", "arguments": "{}"}}]}
        rows = [_user(), _dispatch(), _terminal("error", T1), record, step]
        assert _lt(rows)["kind"] == "failed"

    def test_hidden_while_working(self):
        rows = [_user(), _dispatch(), _terminal("error")]
        assert _lt(rows, working=True) is None

    def test_limited_reads_the_store_with_its_reset(self):
        rows = [_user(), _dispatch(), _terminal("error", reason="usage_limit")]
        store = _store("2099-01-01T00:00:00+00:00")
        assert _lt(rows, store=store) == {"kind": "limited",
                                          "resets_at": "2099-01-01T00:00:00+00:00"}

    def test_limited_without_a_known_reset_shows_none(self):
        """Only the text-match fallback fired: Limited, no invented time."""
        rows = [_user(), _dispatch(), _terminal("error", reason="usage_limit")]
        assert _lt(rows, store=_store(None)) == {"kind": "limited", "resets_at": None}

    def test_limited_clears_when_the_store_clears(self):
        rows = [_user(), _dispatch(), _terminal("error", reason="usage_limit")]
        store = _store("2099-01-01T00:00:00+00:00")
        store.clear_limit(H)  # note_turn_success / a fresh not-limited reading
        assert _lt(rows, store=store) is None
        # A reset that has passed is void on read.
        past = _store("2000-01-01T00:00:00+00:00")
        assert _lt(rows, store=past) is None
        assert _lt(rows, store=None) is None

    def test_limited_reads_the_added_account(self):
        rows = [_user(), _dispatch(), _terminal("error", reason="usage_limit",
                                               account_id="acc2")]
        assert _lt(rows, store=_store(None, key=H)) is None
        assert _lt(rows, store=_store(None, key=f"{H}@acc2"))["kind"] == "limited"

    def test_limit_handle_falls_back_to_the_pin(self):
        rows = [_user(), _terminal("error", reason="usage_limit")]
        assert _lt(rows, store=_store(None, key="codex"), pinned="codex")["kind"] == "limited"

    def test_manager_event_newer_than_the_row_wins(self):
        rows = [_user(T0), _reply(T1)]
        err = {"type": "error", "timestamp": T2, "details": "boom"}
        assert _lt(rows, event=err)["kind"] == "failed"
        stopped = {"type": "stopped", "timestamp": T2}
        assert _lt([_user(T0), _llm_error(T1)], event=stopped) is None
        old = {"type": "error", "timestamp": T0}
        assert _lt([_user(T0), _reply(T1)], event=old) is None
        assert _lt([_user(T0), _reply(T1)], event={"type": "new_session", "timestamp": T2}) is None


class TestWorkbenchStop:
    def test_stop_agrees_with_last_turn_on_the_limit(self):
        limited = {"kind": "limited", "resets_at": "2099-01-01T00:00:00+00:00"}
        assert sl.workbench_stop({"cause": "usage_limit", "resets_at": None}, limited) == {
            "cause": "usage_limit", "resets_at": "2099-01-01T00:00:00+00:00"}
        # The store cleared it: not a limit any more.
        assert sl.workbench_stop({"cause": "usage_limit", "resets_at": None},
                                 {"kind": "failed", "resets_at": None}) == {
            "cause": "interrupted", "resets_at": None}
        assert sl.workbench_stop({"cause": "usage_limit", "resets_at": None}, None) == {
            "cause": "interrupted", "resets_at": None}
        # Other causes are untouched.
        other = {"cause": "network_auth", "resets_at": None}
        assert sl.workbench_stop(other, {"kind": "failed", "resets_at": None}) is other
        assert sl.workbench_stop(None, limited)["cause"] == "usage_limit"


# --------------------------------------------------------------------------
# Failed survives a restart: the session index keeps the turn end
# --------------------------------------------------------------------------

def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"role": "meta", "event": "session_start", "session_id": "x"}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestRestart:
    def test_disk_entry_carries_the_turn_end(self, tmp_path):
        path = str(tmp_path / "s1.jsonl")
        _write(path, [_user(), _dispatch(), _terminal("error", reason="usage_limit")])
        entry = derive_disk_entry(path, "s1")
        assert entry["_turn_end"]["outcome"] == "failed"
        assert entry["_turn_end"]["limit"] is True
        assert entry["_turn_end"]["handle"] == H
        # A session that never ended a turn keeps today's exact shape.
        _write(path, [_user()])
        assert "_turn_end" not in derive_disk_entry(path, "s1")

    def test_index_round_trip_keeps_it_and_an_older_index_is_rebuilt(self, tmp_path):
        import sqlite3
        sessions = tmp_path / "sessions"
        sessions.mkdir()
        path = sessions / "s1.jsonl"
        _write(str(path), [_user(), _dispatch(), _terminal("error")])
        st = os.stat(path)
        index = SessionIndex(str(sessions))
        index.load_rows()
        index.put("s1.jsonl", st, derive_disk_entry(str(path), "s1"))
        # A daemon restart: a fresh index object reads the file.
        again = SessionIndex(str(sessions))
        again.load_rows()
        hit, entry = again.get("s1.jsonl", st)
        assert hit and entry["_turn_end"]["outcome"] == "failed"
        assert sl.last_turn(entry["_turn_end"], working=False) == {
            "kind": "failed", "resets_at": None}
        # An index written by an older build (version 7) is emptied, so a
        # row without the turn end is never served.
        conn = sqlite3.connect(again.path)
        conn.execute("UPDATE index_meta SET value='7' WHERE key='version'")
        conn.commit()
        conn.close()
        third = SessionIndex(str(sessions))
        assert third.load_rows() == {}
        assert INDEX_VERSION == "10"


# --------------------------------------------------------------------------
# needs_you: the text of each kind
# --------------------------------------------------------------------------

class TestNeedsText:
    def test_manager_approval_shows_the_command(self):
        card = {"tool_name": "shell", "tool_args": {"command": "git push origin main"},
                "what": "Run command: git push origin main"}
        assert sl.needs_from_card(card, "manager") == {
            "kind": "approval", "text": "git push origin main", "source": "manager"}

    def test_unsandboxed_run_shows_its_command(self):
        card = {"tool_name": "shell", "tool_args": {"command": "make"},
                "kind": "unsandboxed_run", "command": "make install"}
        assert sl.needs_from_card(card, "manager")["text"] == "make install"

    def test_worker_permission_shows_command_path_or_tool(self):
        assert sl.needs_from_card({"tool_name": "Bash", "tool_args": {"command": "rm -rf x"},
                                   "source": H}, "manager") == {
            "kind": "approval", "text": "rm -rf x", "source": H}
        assert sl.needs_from_card({"tool_name": "Write",
                                   "tool_args": {"file_path": "/w/a.py"}, "source": H},
                                  "manager")["text"] == "/w/a.py"
        assert sl.needs_from_card({"tool_name": "gmail_send", "tool_args": {},
                                   "source": H}, "manager")["text"] == "gmail_send"

    def test_question_shows_its_first_question(self):
        card = {"kind": "question", "tool_name": "question", "source": H,
                "tool_args": {"prompt": "颜色",
                              "form": {"title": "t", "fields": [
                                  {"id": "q1", "label": "用哪种颜色？", "type": "choice"}]}}}
        assert sl.needs_from_card(card, "manager") == {
            "kind": "question", "text": "用哪种颜色？", "source": H}
        card["tool_args"] = {"prompt": "Proceed?"}
        assert sl.needs_from_card(card, "manager")["text"] == "Proceed?"

    def test_text_is_one_trimmed_line(self):
        text = sl.one_line("a\n  b " + "x" * 300)
        assert "\n" not in text and len(text) == sl.TEXT_MAX and text.endswith("…")


class TestAskNeeds:
    def test_open_ask_lights_the_row_and_closing_it_clears(self, tmp_path):
        ws = tmp_path / "ws"
        (ws / "orbital").mkdir(parents=True)
        path = ws / "orbital" / "ASKS.md"
        path.write_text("\n".join([asks.FORMAT_HEADER,
                                   "- open a1b2c3 2026-12-15 Pick the launch date", ""]),
                        encoding="utf-8")
        rows = [{"session_id": "s1", "ask_ids": ["a1b2c3"], "pinned_target": None},
                {"session_id": "s2"}]
        sl.attach_ask_needs(str(ws), rows)
        assert rows[0]["_ask_need"] == {"kind": "ask", "text": "Pick the launch date",
                                        "source": "manager"}
        assert "_ask_need" not in rows[1]
        asks.append_event(str(ws / "orbital"), "done", "a1b2c3", "", "user",
                          today="2026-12-15")
        rows = [{"session_id": "s1", "ask_ids": ["a1b2c3"]}]
        sl.attach_ask_needs(str(ws), rows)
        assert "_ask_need" not in rows[0]

    def test_no_ask_ids_reads_nothing(self, tmp_path, monkeypatch):
        called = []
        monkeypatch.setattr(sl, "open_ask_texts", lambda ws: called.append(ws) or {})
        sl.attach_ask_needs(str(tmp_path), [{"session_id": "s1"}])
        assert called == []


# --------------------------------------------------------------------------
# needs_you from the live worker structures, and its clear paths
# --------------------------------------------------------------------------

def _manager():
    pm = MagicMock()
    registry = MagicMock(spec=BackgroundWorkRegistry)
    registry.three_state_supported = True
    registry.has_live.return_value = False
    pm.background_work = registry
    return SubAgentManager(process_manager=pm)


class _Transport:
    supports_background_status = False

    def __init__(self):
        self._pending_approvals: dict = {}
        self._pending_approval_data: dict = {}
        self._pending_interactions: dict = {}


class _Adapter:
    def __init__(self, transport, *, alive=True, idle=False):
        self._transport = transport
        self.alive = alive
        self.idle = idle
        self.display_name = "Claude Code"

    def is_alive(self):
        return self.alive

    def is_idle(self):
        return self.idle


def _plant(mgr, adapter, sid=S, handle=H):
    mgr._adapters.setdefault(make_session_key(P, sid), {})[handle] = adapter


@pytest.mark.asyncio
class TestWorkerWaits:
    async def test_permission_then_answered_declined_stopped(self):
        mgr = _manager()
        t = _Transport()
        adapter = _Adapter(t)
        _plant(mgr, adapter)
        assert mgr.user_waits(P) == {}
        fut = asyncio.get_running_loop().create_future()
        t._pending_approvals["r1"] = fut
        t._pending_approval_data["r1"] = {"request_id": "r1", "tool_name": "Bash",
                                          "tool_input": {"command": "rm -rf build"}}
        waits = mgr.user_waits(P)
        assert sl.needs_from_card(waits[S], "manager") == {
            "kind": "approval", "text": "rm -rf build", "source": H}
        # Answered (approve or decline): the transport resolves the future.
        fut.set_result(True)
        assert mgr.user_waits(P) == {}
        # A fresh request, then the worker stops.
        t._pending_approvals["r2"] = asyncio.get_running_loop().create_future()
        assert S in mgr.user_waits(P)
        adapter.alive = False
        assert mgr.user_waits(P) == {}

    async def test_a_request_outliving_its_turn_still_waits(self):
        """A background agent of the worker asked, then the main turn ended:
        the adapter is idle, the request is still open and the chat still
        shows its card, so the row must not read as resting."""
        mgr = _manager()
        t = _Transport()
        _plant(mgr, _Adapter(t, idle=True))
        assert mgr.user_waits(P) == {}
        assert mgr.running_session_ids(P, published=True) == set()
        fut = asyncio.get_running_loop().create_future()
        t._pending_approvals["r1"] = fut
        t._pending_approval_data["r1"] = {"request_id": "r1", "tool_name": "Bash",
                                          "tool_input": {"command": "ls"}}
        assert sl.needs_from_card(mgr.user_waits(P)[S], "manager") == {
            "kind": "approval", "text": "ls", "source": H}
        [entry] = mgr.list_active(P, session_id=S, published=True)
        assert (entry["status"], entry["awaiting_approval"]) == ("running", True)
        # The daemon's own busy logic keeps the real state.
        [entry] = mgr.list_active(P, session_id=S)
        assert entry["status"] == "idle"
        fut.set_result(True)
        assert mgr.user_waits(P) == {}

    async def test_a_codex_request_left_by_an_ended_turn_is_not_waiting(self):
        """Codex keeps a plain record, not a future, and nothing withdraws it
        when the turn ends: on an idle worker it is a leftover."""
        mgr = _manager()
        t = _Transport()
        adapter = _Adapter(t)
        _plant(mgr, adapter)
        t._pending_approvals["r1"] = {"rpc_id": 1, "method": "m"}
        assert S in mgr.user_waits(P)
        adapter.idle = True
        assert mgr.user_waits(P) == {}

    async def test_approve_all_bypass_is_not_waiting(self):
        import time
        mgr = _manager()
        t = _Transport()
        _plant(mgr, _Adapter(t))
        t._pending_approvals["r1"] = asyncio.get_running_loop().create_future()
        mgr._permission_bypass_until[(P, S, H)] = time.monotonic() + 60
        assert mgr.user_waits(P) == {}

    async def test_user_question_waits_then_clears_when_answered(self):
        mgr = _manager()
        observer = LifecycleObserver(MagicMock(), MagicMock())
        mgr._lifecycle_observer = observer
        t = _Transport()
        _plant(mgr, _Adapter(t))
        fut = asyncio.get_running_loop().create_future()
        t._pending_interactions["i1"] = {"future": fut}
        observer._user_questions["i1"] = {"key": (P, S, H), "card": {
            "type": "approval.request", "project_id": P, "session_id": S,
            "kind": "question", "tool_name": "question", "tool_call_id": "i1",
            "tool_args": {"prompt": "Which DB?"}, "source": H}}
        assert sl.needs_from_card(mgr.user_waits(P)[S], "manager") == {
            "kind": "question", "text": "Which DB?", "source": H}
        fut.set_result({"answer": "pg"})
        assert mgr.user_waits(P) == {}

    async def test_question_orbital_answers_is_not_needs_you(self):
        """The default path: the question woke Orbital's own agent, so no
        user-question entry exists and the transport's interaction alone is
        not a wait on the user."""
        mgr = _manager()
        mgr._lifecycle_observer = LifecycleObserver(MagicMock(), MagicMock())
        t = _Transport()
        _plant(mgr, _Adapter(t))
        t._pending_interactions["i1"] = {"future": asyncio.get_running_loop().create_future()}
        assert mgr.user_waits(P) == {}

    async def test_connector_write_waits(self):
        mgr = _manager()
        _plant(mgr, _Adapter(_Transport()))
        fut = asyncio.get_running_loop().create_future()
        mgr._connector_approvals["c1"] = {"key": (P, S, H), "future": fut,
                                          "tool_name": "gmail_send", "tool_input": {}}
        assert sl.needs_from_card(mgr.user_waits(P)[S], "manager") == {
            "kind": "approval", "text": "gmail_send", "source": H}
        fut.set_result(False)
        assert mgr.user_waits(P) == {}


# --------------------------------------------------------------------------
# turn_started_at
# --------------------------------------------------------------------------

class TestTurnStarts:
    def test_worker_start_is_kept_while_it_works_and_dropped_at_rest(self):
        mgr = _manager()
        key = (P, S, H)
        mgr._note_turn_state(key, "running")
        first = mgr.turn_starts(P)[S]
        mgr._note_turn_state(key, "running")           # an approval flip: same turn
        assert mgr.turn_starts(P)[S] == first
        mgr._note_turn_state(key, "background-running")
        assert mgr.turn_starts(P)[S] == first
        mgr._note_turn_state(key, "idle")
        assert mgr.turn_starts(P) == {}
        mgr._note_turn_state(key, "running")
        mgr._note_turn_state(key, "stopped")
        assert mgr.turn_starts(P) == {}

    def test_published_status_records_the_start(self):
        mgr = _manager()
        t = _Transport()
        adapter = _Adapter(t, idle=False)
        _plant(mgr, adapter)
        mgr._publish_status(P, S, H)
        assert S in mgr.turn_starts(P)
        adapter.idle = True
        mgr._publish_status(P, S, H)
        assert mgr.turn_starts(P) == {}

    def test_manager_run_start_survives_an_approval_pause_only(self):
        from agent_os.daemon_v2.agent_manager import AgentManager
        am = AgentManager.__new__(AgentManager)
        am._last_terminal_events = {}
        sk = make_session_key(P, S)
        am._mark_turn_start(sk, fresh=True)
        first = am.turn_starts(P)[S]
        am._mark_turn_start(sk)                       # resume after the answer
        assert am.turn_starts(P)[S] == first
        am._set_last_terminal_event(P, S, "stopped")  # a stop ends the run
        assert am.turn_starts(P) == {}


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

class _WS:
    def __init__(self):
        self.events = []

    def broadcast(self, pid, payload):
        self.events.append(payload)


ENTRIES = [{"content": "Read", "status": "completed"},
           {"content": "Write tests", "status": "in_progress"},
           {"content": "Run", "status": "pending"}]


class TestPlan:
    def test_plan_row_and_todowrite_give_one_shape(self):
        ev = plan_row_event(ENTRIES, "plan-1")
        plan = sl.plan_of_chunk("tool_result", ev.data)
        assert plan == {"done": 1, "total": 3, "current": "Write tests",
                        "entries": [{"content": "Read", "status": "completed"},
                                    {"content": "Write tests", "status": "in_progress"},
                                    {"content": "Run", "status": "pending"}]}
        todo = {"tool_name": "TodoWrite", "tool_input": {"todos": [
            {"content": "Read", "status": "completed", "activeForm": "Reading"},
            {"content": "Write tests", "status": "in_progress"},
            {"content": "Run", "status": "pending"}]}}
        assert sl.plan_of_chunk("tool_activity", todo) == plan
        assert sl.plan_of_chunk("tool_activity", {"tool_name": "Bash"}) is None

    def test_plan_is_capped_at_twenty_entries(self):
        many = [{"content": f"s{i}", "status": "pending"} for i in range(30)]
        plan = sl.plan_summary(many)
        assert plan["total"] == 30 and len(plan["entries"]) == 20

    def test_translator_keeps_it_stamps_the_event_and_clears_at_turn_end(self):
        ws = _WS()
        tr = ActivityTranslator(ws)
        ev = plan_row_event(ENTRIES, "plan-1")
        from agent_os.daemon_v2.activity_translator import worker_display_meta
        display = worker_display_meta("tool_result", ev.data)
        assert "plan_entries" not in display   # never written to the transcript
        plan = sl.plan_of_chunk("tool_result", ev.data)
        tr.on_worker_chunk("tool_result", display, "", P, session_id=S, handle=H, plan=plan)
        assert tr.plans_for(P) == {S: plan}
        stamped = [e for e in ws.events if e.get("type") == "agent.activity"]
        assert stamped and all(e.get("plan") == plan for e in stamped)
        assert stamped[0]["tool_name"] == "Plan"
        # Another worker's turn ending leaves this plan alone.
        tr.on_worker_turn_closed(P, session_id=S, handle="codex")
        assert tr.plans_for(P) == {S: plan}
        tr.on_worker_turn_closed(P, session_id=S, handle=H)
        assert tr.plans_for(P) == {}

    def test_an_ordinary_tool_carries_no_plan(self):
        ws = _WS()
        tr = ActivityTranslator(ws)
        tr.on_worker_chunk("tool_activity", {"tool_name": "Bash", "tool_call_id": "t1",
                                             "arguments": {"command": "ls"}},
                           "", P, session_id=S, handle=H)
        assert "plan" not in ws.events[-1] and tr.plans_for(P) == {}


# --------------------------------------------------------------------------
# annotate: the four facts on every row
# --------------------------------------------------------------------------

class _AM:
    def __init__(self, pending=None, starts=None, plans=None):
        self._pending = pending
        self._starts = starts or {}
        tr = MagicMock()
        tr.plans_for = lambda pid: plans or {}
        self._activity_translator = tr

    def get_pending_approval(self, pid, *, session_id=None):
        return self._pending

    def turn_starts(self, pid):
        return dict(self._starts)


class _SAM:
    def __init__(self, waits=None, starts=None):
        self._waits = waits or {}
        self._starts = starts or {}

    def user_waits(self, pid):
        return dict(self._waits)

    def turn_starts(self, pid):
        return dict(self._starts)


class TestAnnotate:
    def test_every_row_gets_all_four_keys(self):
        rows = [{"session_id": "a", "status": "idle"},
                {"session_id": "b", "status": "idle", "origin": "imported"}]
        sl.annotate(P, rows, agent_manager=_AM(), sub_agent_manager=None,
                    quota_store=QuotaStore(None))
        for row in rows:
            assert {k: row[k] for k in ("needs_you", "plan", "turn_started_at", "last_turn")} == {
                "needs_you": None, "plan": None, "turn_started_at": None, "last_turn": None}

    def test_states(self):
        plan = sl.plan_summary(ENTRIES)
        rows = [
            {"session_id": "work_plan", "status": "idle", "worker_running": True},
            {"session_id": "work_mgr", "status": "running", "worker_running": False},
            {"session_id": "approval", "status": "pending_approval"},
            {"session_id": "question", "status": "idle", "worker_running": True},
            {"session_id": "ask", "status": "idle",
             "_ask_need": {"kind": "ask", "text": "Pick", "source": "manager"}},
            {"session_id": "failed", "status": "idle",
             "_turn_end": sl.last_turn_end([_user(), _dispatch(), _terminal("error")])},
            {"session_id": "limited", "status": "idle",
             "_turn_end": sl.last_turn_end([_user(), _dispatch(),
                                            _terminal("error", reason="usage_limit")])},
            {"session_id": "idle", "status": "idle"},
        ]
        am = _AM(pending={"tool_name": "shell", "tool_args": {"command": "git push"}},
                 starts={"work_mgr": T1}, plans={"work_plan": plan, "idle": plan})
        sam = _SAM(waits={"question": {"kind": "question", "source": H,
                                       "tool_args": {"prompt": "Which DB?"}}},
                   starts={"work_plan": T0, "question": T0})
        sl.annotate(P, rows, agent_manager=am, sub_agent_manager=sam,
                    quota_store=_store("2099-01-01T00:00:00+00:00"))
        by = {r["session_id"]: r for r in rows}
        assert by["work_plan"]["plan"] == plan and by["work_plan"]["turn_started_at"] == T0
        assert by["work_mgr"]["plan"] is None and by["work_mgr"]["turn_started_at"] == T1
        assert by["approval"]["needs_you"] == {"kind": "approval", "text": "git push",
                                               "source": "manager"}
        assert by["question"]["needs_you"]["kind"] == "question"
        assert by["ask"]["needs_you"]["kind"] == "ask"
        assert by["failed"]["last_turn"] == {"kind": "failed", "resets_at": None}
        assert by["limited"]["last_turn"] == {"kind": "limited",
                                              "resets_at": "2099-01-01T00:00:00+00:00"}
        # Resting rows carry no plan or start, whatever is held in memory.
        assert by["idle"] == {"session_id": "idle", "status": "idle", "needs_you": None,
                              "plan": None, "turn_started_at": None, "last_turn": None}
        # Internal keys never reach the wire.
        assert not any("_turn_end" in r or "_ask_need" in r for r in rows)

    def test_worker_wait_beats_an_ask(self):
        rows = [{"session_id": "s", "status": "idle", "worker_running": True,
                 "_ask_need": {"kind": "ask", "text": "x", "source": "manager"}}]
        sl.annotate(P, rows, agent_manager=_AM(),
                    sub_agent_manager=_SAM(waits={"s": {"tool_name": "Bash",
                                                        "tool_args": {"command": "ls"},
                                                        "source": H}}),
                    quota_store=None)
        assert rows[0]["needs_you"]["kind"] == "approval"

    def test_earliest_start_wins(self):
        rows = [{"session_id": "s", "status": "running", "worker_running": True}]
        sl.annotate(P, rows, agent_manager=_AM(starts={"s": T1}),
                    sub_agent_manager=_SAM(starts={"s": T0}), quota_store=None)
        assert rows[0]["turn_started_at"] == T0


# --------------------------------------------------------------------------
# Through the real app: the list route and the Workbench feed agree
# --------------------------------------------------------------------------

@pytest.fixture
async def app_env(tmp_path, monkeypatch):
    import httpx
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    os.makedirs(str(tmp_path / "home"), exist_ok=True)
    from agent_os.api.app import create_app
    from agent_os.api.routes import agents_v2 as routes
    app = create_app(data_dir=str(tmp_path / "data"))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    ws = tmp_path / "ws"
    ws.mkdir()
    resp = await client.post("/api/v2/projects", json={
        "name": "p222", "workspace": str(ws), "model": "gpt-4", "api_key": "test-key"})
    assert resp.status_code == 201, resp.text
    pid = resp.json()["project_id"]
    yield client, routes, pid, ws
    await client.aclose()


@pytest.mark.asyncio
async def test_a_managers_card_is_not_served_without_a_session(app_env, monkeypatch):
    """The manager's own lookup reads no session as "the running one": the
    route must not hand that session's card to a chat that has none."""
    client, routes, pid, _ws = app_env
    monkeypatch.setattr(routes._agent_manager, "get_pending_approval",
                        lambda p, *, session_id=None: {"tool_call_id": "m1", "tool_name": "shell"})
    url = f"/api/v2/agents/{pid}/pending-approval"
    assert (await client.get(url)).json() == {"pending": False}
    card = (await client.get(url, params={"session_id": "s9"})).json()
    assert card["tool_call_id"] == "m1" and card["session_id"] == "s9"


@pytest.mark.asyncio
async def test_list_and_feed_carry_a_waiting_worker_and_a_failure(app_env):
    client, routes, pid, ws = app_env
    sessions = ws / "orbital" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    t_user = (now - timedelta(minutes=5)).isoformat()
    t_end = (now - timedelta(minutes=4)).isoformat()
    _write(str(sessions / "failed1.jsonl"),
           [_user(t_user), _dispatch(ts=t_user), _terminal("error", t_end)])
    _write(str(sessions / "waiting1.jsonl"), [_user(t_user), _dispatch(ts=t_user)])
    sam = routes._sub_agent_manager
    t = _Transport()
    sam._adapters[make_session_key(pid, "waiting1")] = {H: _Adapter(t, idle=False)}
    t._pending_approvals["r1"] = asyncio.get_running_loop().create_future()
    t._pending_approval_data["r1"] = {"request_id": "r1", "tool_name": "Bash",
                                      "tool_input": {"command": "npm test"}}

    r = await client.get(f"/api/v2/projects/{pid}/sessions")
    assert r.status_code == 200
    by = {s["session_id"]: s for s in r.json()["sessions"]}
    assert by["failed1"]["last_turn"] == {"kind": "failed", "resets_at": None}
    assert by["failed1"]["needs_you"] is None and "_turn_end" not in by["failed1"]
    assert by["waiting1"]["worker_running"] is True
    assert by["waiting1"]["needs_you"] == {"kind": "approval", "text": "npm test",
                                           "source": H}

    r = await client.get("/api/v2/workbench/feed")
    rows = {row["session_id"]: row for row in r.json()["rows"] if row["project_id"] == pid}
    assert rows["waiting1"]["needs_you"] == by["waiting1"]["needs_you"]
    for key in ("needs_you", "plan", "turn_started_at", "last_turn"):
        assert all(key in row for row in rows.values())

    # The card itself is the owner's alone: a new chat (no session yet) and
    # every other chat of the project get nothing.
    url = f"/api/v2/agents/{pid}/pending-approval"
    assert (await client.get(url)).json() == {"pending": False}
    assert (await client.get(url, params={"session_id": ""})).json() == {"pending": False}
    assert (await client.get(url, params={"session_id": "failed1"})).json() == {"pending": False}
    card = (await client.get(url, params={"session_id": "waiting1"})).json()
    assert card["pending"] is True and card["tool_call_id"] == "r1"
    assert card["session_id"] == "waiting1"

    # Answered: the next list call shows it gone.
    t._pending_approvals["r1"].set_result(True)
    r = await client.get(f"/api/v2/projects/{pid}/sessions")
    by = {s["session_id"]: s for s in r.json()["sessions"]}
    assert by["waiting1"]["needs_you"] is None


# --------------------------------------------------------------------------
# Plan through the real ProcessManager consumer (Codex/ACP plan row and
# Claude Code TodoWrite), held while the turn runs, gone at its end
# --------------------------------------------------------------------------

class _Chunk:
    def __init__(self, text, chunk_type, metadata=None):
        self.text = text
        self.chunk_type = chunk_type
        self.timestamp = ""
        self.metadata = metadata or {}


class _GatedAdapter:
    def __init__(self, chunks, gate):
        self._chunks = chunks
        self._gate = gate
        self._transport = None

    async def read_stream(self):
        for chunk in self._chunks:
            if chunk == "GATE":
                await self._gate.wait()
                continue
            yield chunk


class _Life:
    async def on_completed(self, *a, **k):
        pass

    async def on_error(self, *a, **k):
        pass

    async def on_thread_update(self, *a, **k):
        pass


@pytest.mark.parametrize("source", ["plan_row", "todowrite"])
def test_plan_rides_the_worker_stream_and_ends_with_the_turn(tmp_path, source):
    from agent_os.agent.transports.base import TransportEvent, transport_event_to_chunk
    from agent_os.daemon_v2.process_manager import ProcessManager
    from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript
    ws = _WS()
    tr = ActivityTranslator(ws)
    pm = ProcessManager(ws, tr, _Life())
    transcript = SubAgentTranscript(str(tmp_path), H, "t1")
    if source == "plan_row":
        first = transport_event_to_chunk(plan_row_event(ENTRIES, "plan-1"))
    else:
        first = transport_event_to_chunk(TransportEvent("tool_use", {
            "tool_name": "TodoWrite", "tool_id": "tu1",
            "tool_input": {"todos": ENTRIES}}, "[Using tool: TodoWrite]"))
    gate = asyncio.Event()
    chunks = [first, "GATE", _Chunk("done", "response"),
              _Chunk("", "turn_complete", {"cause": "success"})]

    async def run():
        await pm.start(P, H, _GatedAdapter(chunks, gate), transcript=transcript, session_id=S)
        await asyncio.sleep(0.05)
        during = tr.plans_for(P)
        gate.set()
        await pm._tasks[pm._key(P, S, H)]
        return during

    during = asyncio.run(run())
    assert during == {S: sl.plan_summary(ENTRIES)}
    assert tr.plans_for(P) == {}
    stamped = [e for e in ws.events if e.get("type") == "agent.activity" and "plan" in e]
    assert stamped and stamped[0]["plan"]["done"] == 1 and stamped[0]["session_id"] == S
    # The worker transcript keeps its display slice only (nothing new on disk).
    with open(transcript.filepath, encoding="utf-8") as f:
        assert "plan_entries" not in f.read()
