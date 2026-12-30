# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 241: an agent Claude Code starts itself (its Agent tool) is a card.

The invariant (commit e5697a57): an own agent's messages never become the
worker's reply, never close its dispatch and never change its model or token
figures. Message shapes are those of the live captures (CLI 2.1.358,
2026-12-30): ``task_started`` → messages labelled with the Agent call's id →
a terminal ``task_updated`` and then ``task_notification``; frames can follow.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent.adapters.cli_adapter import CLIAdapter
from agent_os.agent.transports.sdk_transport import HAS_SDK, SDKTransport
from agent_os.daemon_v2.activity_translator import ActivityTranslator
from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
from agent_os.daemon_v2.process_manager import ProcessManager
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript
from tests.unit.test_sdk_background_agents import (
    _WS, _assistant, _drain, _result, _settle, _stop, _task_notification, _tcs, _text,
    _thinking, _tool_result_msg, _tool_use, _transport, _until,
)

pytestmark = [pytest.mark.asyncio,
              pytest.mark.skipif(not HAS_SDK, reason="claude-agent-sdk not installed")]

P, S, H = "proj_241", "proj_241_sess0001", "claude-code"
A, B = "toolu_A", "toolu_B"


def _agent_call(call_id, title, model=None):
    return _assistant(_tool_use(call_id, "Agent", {
        "description": title, "prompt": f"brief of {title}",
        "subagent_type": "general-purpose", **({"model": model} if model else {})}))


def _started(task_id, call_id, title="Read the note", *, depth=1,
             task_type="local_agent", **extra):
    from claude_agent_sdk.types import TaskStartedMessage
    data = {"spawn_depth": depth, "subagent_type": "general-purpose",
            "prompt": f"brief of {title}", **extra}
    return TaskStartedMessage(
        subtype="task_started", data=data, task_id=task_id, description=title,
        uuid="u", session_id="sdk", tool_use_id=call_id, task_type=task_type)


def _updated(task_id, status, **patch):
    from claude_agent_sdk.types import TaskUpdatedMessage
    return TaskUpdatedMessage(subtype="task_updated", data={}, task_id=task_id,
                              patch={"status": status, **patch}, status=status)


def _own(call_id, *blocks):
    return _assistant(*blocks, parent=call_id, model="claude-haiku-sub",
                      usage={"input_tokens": 99999, "output_tokens": 1})


def _own_run(call_id, n, report):
    return [_own(call_id, _tool_use(f"toolu_{n}", "Read", {"file_path": f"/{n}.txt"})),
            _tool_result_msg(f"toolu_{n}", f"text of {n}", parent=call_id),
            _own(call_id, _thinking(f"thinking {n}")),
            _own(call_id, _text(report))]


def _ops(events):
    return [(e.data["op"], e.data["task_id"]) for e in events if e.event_type == "own_agent"]


# ── the transport ────────────────────────────────────────────────────────────

async def test_own_agent_messages_give_only_own_agent_events():
    transport = SDKTransport()
    main = _assistant(_text("main"), usage={"input_tokens": 10, "output_tokens": 2})
    main.uuid = "main-entry"
    transport._message_to_events(main)
    transport._message_to_events(_agent_call(A, "Read the note", model="haiku"))
    [start] = transport._message_to_events(_started("a1", A))
    assert start.event_type == "own_agent"
    assert start.data == {
        "op": "started", "task_id": "a1", "call_id": A, "description": "Read the note",
        "prompt": "brief of Read the note", "agent_type": "general-purpose", "model": "haiku"}
    events = [e for m in _own_run(A, "n1", "the report") for e in transport._message_to_events(m)]
    assert {e.event_type for e in events} == {"own_agent"}
    assert [e.data["event"].event_type for e in events] == [
        "tool_use", "tool_result", "thinking", "message"]
    assert transport._last_model == "claude-main"
    assert transport._last_request_tokens == 12
    assert transport._last_entry_uuid == "main-entry"
    # A message of an agent with no run gives nothing.
    assert transport._message_to_events(_own("toolu_x", _text("who"))) == []


async def test_the_workers_result_closes_the_dispatch_and_a_runs_end_does_not(tmp_path):
    transport, client = _transport(str(tmp_path))
    try:
        await transport.dispatch("go")
        client.feed(_agent_call(A, "one"), _started("a1", A), *_own_run(A, "n1", "report one"),
                    _updated("a1", "completed"))
        await _settle()
        events = _drain(transport)
        assert _tcs(events) == []
        assert transport.dispatch_pending is True
        assert "report one" not in transport._dispatch_text
        client.feed(_agent_call(B, "two"), _started("b1", B), _assistant(_text("mine")), _result())
        await _settle()
        assert _tcs(_drain(transport)) == [("dispatch", "success")]
        client.feed(_updated("b1", "completed"))
        await _settle()
        events = _drain(transport)
        assert _ops(events) == [("ended", "b1")]
        assert _tcs(events) == []
    finally:
        await _stop(transport)


@pytest.mark.parametrize("status, card", [
    ("completed", "completed"), ("failed", "error"), ("killed", "stopped")])
async def test_the_first_terminal_frame_ends_a_run_and_later_frames_are_dropped(status, card):
    transport = SDKTransport()
    transport._message_to_events(_started("a1", A))
    [end] = transport._message_to_events(_updated("a1", status))
    assert end.data == {"op": "ended", "task_id": "a1", "status": card, "error": ""}
    assert transport._message_to_events(_task_notification("a1", tool_use_id=A)) == []
    assert transport._message_to_events(_tool_result_msg("t", "late", parent=A)) == []


async def test_an_agent_of_an_own_agent_and_a_shell_open_no_run():
    transport = SDKTransport()
    assert transport._message_to_events(_started("a2", B, depth=2)) == []
    assert transport._message_to_events(_started("b1", B, task_type="local_bash")) == []


async def test_the_cli_going_away_ends_its_runs(tmp_path):
    transport, client = _transport(str(tmp_path))
    await transport.dispatch("go")
    client.feed(_started("a1", A))
    await _settle()
    client.end()
    await _settle()
    ends = [e.data for e in _drain(transport)
            if e.event_type == "own_agent" and e.data["op"] == "ended"]
    assert [(e["task_id"], e["status"]) for e in ends] == [("a1", "stopped")]
    await _stop(transport)


async def test_stop_own_agent_stops_that_task_only(tmp_path):
    transport, client = _transport(str(tmp_path))
    try:
        client.stop_task = AsyncMock()
        transport._message_to_events(_started("a1", A))
        transport._message_to_events(_started("b1", B))
        assert await transport.stop_own_agent("a1") is True
        client.stop_task.assert_awaited_once_with("a1")
        assert await transport.stop_own_agent("gone") is False
        client.stop_task.side_effect = RuntimeError("unknown request")
        with pytest.raises(RuntimeError):
            await transport.stop_own_agent("b1")

        async def _hangs(_task_id):
            await asyncio.sleep(5)

        client.stop_task.side_effect = _hangs
        transport.STOP_OWN_AGENT_TIMEOUT_S = 0.01
        with pytest.raises(asyncio.TimeoutError):
            await transport.stop_own_agent("b1")
        assert transport._own_agents_running == {"a1", "b1"}
    finally:
        await _stop(transport)


# ── the consume loop, the status and Stop ────────────────────────────────────

class _Manager:
    """The AgentManager seam the observer writes session rows through."""

    def __init__(self):
        self.rows: list[dict] = []

    async def inject_system_message(self, project_id, content, *, session_id=None,
                                    meta=None, kind=None):
        self.rows.append({"role": "system", "source": "daemon", "content": content,
                          "timestamp": "2026-12-30T09:00:00+00:00",
                          "_meta": meta, **({"_kind": kind} if kind else {})})

    def record_sub_agent_thread(self, *args, **kwargs):
        pass


class Rig:
    async def open(self, tmp_path, initiator="user_pinned", hidden=False):
        self.ws, self.agents = _WS(), _Manager()
        self.observer = LifecycleObserver(self.agents, self.ws)
        self.pm = ProcessManager(self.ws, ActivityTranslator(self.ws), self.observer)
        self.mgr = SubAgentManager(process_manager=self.pm)
        self.transport, self.client = _transport(str(tmp_path))
        self.adapter = CLIAdapter(handle=H, display_name="Claude Code", transport=self.transport)
        self.adapter._idle = True
        self.mgr._adapters[(P, S)] = {H: self.adapter}
        self.mgr._wire_status(self.adapter, P, S, H)
        self.transcript = SubAgentTranscript.open_for_handle(str(tmp_path), H)
        await self.pm.start(P, H, self.adapter, self.transcript, session_id=S)
        self.observer.set_dispatch_initiator(P, H, initiator, session_id=S, hidden=hidden)
        self.pm.set_active_dispatch(P, H, "d1", session_id=S)
        if hidden:
            self.pm.mark_hidden_dispatch("d1")
        self.adapter._idle = False
        await self.transport.dispatch("go")
        return self

    async def feed(self, *messages):
        self.client.feed(*messages)
        await _settle(60)

    @property
    def cards(self):
        return [r for r in self.agents.rows if r.get("_kind") == "own_agent"]

    def events(self, *types):
        return [e for e in self.ws.events if e.get("type") in types]

    async def close(self):
        await self.pm.stop(P, H, session_id=S)
        await _stop(self.transport)


@pytest.fixture
async def rig(tmp_path):
    r = await Rig().open(tmp_path)
    yield r
    await r.close()


def _rows(card):
    with open(card["_meta"]["transcript_path"], encoding="utf-8") as f:
        return [json.loads(line) for line in f]


async def test_the_workers_reply_and_transcript_are_its_own(rig):
    await rig.feed(_agent_call(A, "one", model="haiku"), _started("a1", A, "one"),
                   *_own_run(A, "n1", "the agent's report"), _updated("a1", "completed"),
                   _assistant(_text("the worker's answer")),
                   _started("b1", B, "two"), _own(B, _text("still talking")), _result())
    completed = [e for e in rig.events("sub_agent.completed") if e["handle"] == H]
    assert [e["summary"] for e in completed] == ["the worker's answer"]
    worker_rows = SubAgentTranscript.read(rig.transcript.filepath)
    text = json.dumps(worker_rows)
    assert "the agent's report" not in text and "still talking" not in text
    assert [r["content"] for r in worker_rows if r["chunk_type"] == "response"] == [
        "the worker's answer"]


async def test_one_card_row_and_the_live_events(rig):
    await rig.feed(_agent_call(A, "one", model="haiku"), _started("a1", A, "one"),
                   *_own_run(A, "n1", "report"), _updated("a1", "completed"))
    [card] = rig.cards
    meta = card["_meta"]
    assert meta["handle"] == "claude-code:a1"
    assert meta["initiator"] == "worker:claude-code"
    assert meta["suppress_wake"] is True
    assert meta["model"] == "general-purpose · haiku"
    assert "prompt" not in meta  # the brief is the transcript's opening row
    assert card["content"].startswith('[Sub-agent] Message sent to claude-code:a1: "one".')
    rows = _rows(card)
    assert [r["chunk_type"] for r in rows] == [
        "brief", "tool_activity", "tool_result", "thinking", "response", "turn_complete"]
    assert rows[0]["content"] == "brief of one"
    assert rows[-1]["status"] == "completed"
    assert {r["dispatch_id"] for r in rows} == {meta["dispatch_id"]}
    [sent] = [e for e in rig.events("sub_agent.dispatched")]
    assert (sent["handle"], sent["prompt"], sent["preview"]) == (
        "claude-code:a1", "brief of one", "one")
    [said] = rig.events("chat.sub_agent_message")
    assert (said["source"], said["content"], said["dispatch_id"], said["initiator"]) == (
        "claude-code:a1", "report", meta["dispatch_id"], "worker:claude-code")
    tools = [e for e in rig.events("agent.activity") if e.get("worker_event")]
    assert [(e["worker_event"], e["source"]) for e in tools if e["source"] != H] == [
        ("tool_call", "claude-code:a1"), ("tool_result", "claude-code:a1")]
    [end] = rig.events("sub_agent.completed")
    assert end["handle"] == "claude-code:a1" and not end.get("pinned")


async def test_two_agents_do_not_mix(rig):
    one, two = _own_run(A, "n1", "report one"), _own_run(B, "n2", "report two")
    await rig.feed(_started("a1", A, "one"), _started("b1", B, "two"),
                   *[m for pair in zip(one, two) for m in pair],
                   _updated("b1", "completed"), _updated("a1", "failed", error="it broke"))
    cards = {c["_meta"]["handle"]: _rows(c) for c in rig.cards}
    assert list(cards) == ["claude-code:a1", "claude-code:b1"]
    assert "n2" not in json.dumps(cards["claude-code:a1"])
    assert "n1" not in json.dumps(cards["claude-code:b1"])
    # A failure's reason is the last line in the panel.
    assert [r["content"] for r in cards["claude-code:a1"] if r["chunk_type"] == "response"] == [
        "report one", "it broke"]
    assert cards["claude-code:a1"][-1]["status"] == "error"
    assert [e["handle"] for e in rig.events("sub_agent.error")] == ["claude-code:a1"]


async def test_a_second_run_of_an_agent_is_a_second_card(rig):
    """The main agent continues a finished agent with SendMessage (captured
    2026-12-30): a new task_started for the same task, whose tool_use_id is
    the SendMessage call; its messages keep the first Agent call's id."""
    await rig.feed(_started("a1", A), _own(A, _text("FIRST")), _updated("a1", "completed"),
                   _started("a1", B), _own(A, _text("SECOND")), _updated("a1", "completed"))
    first, second = rig.cards
    said = [[r["content"] for r in _rows(rig.cards[0]) if r["chunk_type"] == "response"
             and r["dispatch_id"] == c["_meta"]["dispatch_id"]] for c in (first, second)]
    assert said == [["FIRST"], ["SECOND"]]
    assert first["_meta"]["handle"] == second["_meta"]["handle"]
    assert first["_meta"]["dispatch_id"] != second["_meta"]["dispatch_id"]


async def test_stopping_the_worker_closes_open_cards_as_stopped(rig):
    await rig.feed(_started("a1", A), _own(A, _text("so far")))
    assert rig.mgr.own_agents_running() == {rig.cards[0]["_meta"]["dispatch_id"]}
    await rig.pm.stop(P, H, session_id=S)
    assert _rows(rig.cards[0])[-1]["status"] == "stopped"
    assert [e["handle"] for e in rig.events("sub_agent.stopped")] == ["claude-code:a1"]
    assert rig.mgr.own_agents_running() == set()


@pytest.mark.parametrize("initiator, hidden", [
    ("management_agent", False), ("worker:codex", False), ("user_pinned", True)])
async def test_no_card_inside_a_card_or_a_hidden_turn(tmp_path, initiator, hidden):
    rig = await Rig().open(tmp_path, initiator, hidden)
    try:
        await rig.feed(_started("a1", A), *_own_run(A, "n1", "report"), _updated("a1", "completed"))
        assert rig.cards == []
        assert not [e for e in rig.ws.events if str(e.get("handle") or e.get("source")).startswith(H + ":")]
    finally:
        await rig.close()


async def test_background_uncarded_counts_what_no_running_card_shows(rig):
    def last():
        e = rig.ws.statuses()[-1]
        return e["status"], e["background_uncarded"]

    await rig.feed(_agent_call(A, "one"), _started("a1", A, "one"), _result())
    assert last() == ("background-running", 0)
    # A shell inside the carded agent: still covered.
    await rig.feed(_own(A, _tool_use("toolu_sh", "Bash", {"command": "sleep 9"})),
                   _started("sh1", "toolu_sh", "sleep 9", task_type="local_bash",
                            owned_by_subagent=True))
    assert last() == ("background-running", 0)
    # The main agent's own shell is not.
    await rig.feed(_started("sh2", "toolu_main", "npm run dev", task_type="local_bash",
                            is_backgrounded=True))
    assert last() == ("background-running", 1)
    # The agent ended and its shell lives on: no card shows it.
    await rig.feed(_updated("a1", "completed"))
    assert last() == ("background-running", 2)
    assert rig.mgr.background_uncarded(P, S, H) == 2


async def test_stop_of_one_own_agent_never_stops_the_worker(rig):
    rig.client.stop_task = AsyncMock()
    rig.adapter.stop = AsyncMock()
    await rig.feed(_started("a1", A), _started("b1", B))
    out = await rig.mgr.stop_own_agent(P, "claude-code:a1", session_id=S)
    assert out == {"handle": "claude-code:a1", "status": "stopped"}
    rig.client.stop_task.assert_awaited_once_with("a1")
    await rig.feed(_updated("a1", "killed"))
    out = await rig.mgr.stop_own_agent(P, "claude-code:a1", session_id=S)
    assert out["status"] == "not_running"
    rig.adapter.stop.assert_not_awaited()
    assert [e["handle"] for e in rig.events("sub_agent.stopped")] == ["claude-code:a1"]


async def test_the_stop_route(monkeypatch):
    from fastapi import HTTPException

    from agent_os.api.routes import agents_v2
    mgr = MagicMock()
    mgr.stop_own_agent = AsyncMock(return_value={"handle": "claude-code:a1", "status": "stopped"})
    mgr.stop_for_user = AsyncMock()
    monkeypatch.setattr(agents_v2, "_sub_agent_manager", mgr)
    out = await agents_v2.stop_sub_agent(P, "claude-code:a1", session_id=S)
    assert out["status"] == "stopped"
    mgr.stop_own_agent.side_effect = asyncio.TimeoutError()
    with pytest.raises(HTTPException) as err:
        await agents_v2.stop_sub_agent(P, "claude-code:a1", session_id=S)
    assert err.value.status_code == 502
    mgr.stop_for_user.assert_not_awaited()
    for bad in ("claude-code:a/1", "a:b:c", "claude-code:"):
        with pytest.raises(HTTPException) as err:
            await agents_v2.stop_sub_agent(P, bad, session_id=S)
        assert err.value.status_code == 400


# ── /chat ────────────────────────────────────────────────────────────────────

def _chat(rows, running=frozenset()):
    from agent_os.api.routes.agents_v2 import _interleave_sub_agent_summaries
    return _interleave_sub_agent_summaries(rows, running)


async def test_chat_gives_status_brief_and_steps(rig):
    await rig.feed(_started("a1", A, "one"), *_own_run(A, "n1", "report"))
    [row] = rig.cards
    card, run = _chat([row], rig.mgr.own_agents_running())
    assert card["_meta"]["status"] == "running" and card["_meta"]["prompt"] == "brief of one"
    assert run["sub_agent_in_flight"] is True
    # The daemon died under it: no closing row and not live.
    card, run = _chat([row])
    assert card["_meta"]["status"] == "stopped"
    assert "sub_agent_in_flight" not in run
    assert [r["kind"] for r in run["sub_agent_stream"]] == ["tool", "thinking", "message"]
    await rig.feed(_updated("a1", "completed"))
    card, run = _chat([row], rig.mgr.own_agents_running())
    assert card["_meta"]["status"] == "completed" and card["_meta"]["ended_at"]
    assert run["content"] == "report"
    assert "status" not in row["_meta"], "the stored row is not touched"


async def test_a_stopped_agent_with_no_text_keeps_its_steps(rig):
    await rig.feed(_started("a1", A), _own(A, _tool_use("t1", "Bash", {"command": "sleep 9"})),
                   _updated("a1", "killed"))
    card, run = _chat(rig.cards)
    assert card["_meta"]["status"] == "stopped"
    assert [r["name"] for r in run["sub_agent_tool_rows"]] == ["Bash"]


async def test_a_dispatch_card_gets_its_brief_from_the_transcript(tmp_path):
    """Orbital's dispatch to an agent: the full brief once, in the agent's
    transcript; the turn's summary does not change for it."""
    from agent_os.daemon_v2.sub_agent_transcript import read_sub_agent_summary
    t = SubAgentTranscript.open_for_handle(str(tmp_path), "codex")
    t.append({"source": "codex", "content": "x" * 300, "chunk_type": "brief", "dispatch_id": "d9"})
    marker = {"role": "system", "content": '[Sub-agent] Message sent to codex: "xx". Transcript: t',
              "_meta": {"dispatch_id": "d9", "handle": "codex", "transcript_path": t.filepath,
                        "initiator": "management_agent"}}
    [only] = _chat([marker])
    assert only["_meta"]["prompt"] == "x" * 300 and "status" not in only["_meta"]
    t.append({"source": "codex", "content": "done", "chunk_type": "response", "dispatch_id": "d9"})
    t.append({"source": "codex", "content": "", "chunk_type": "turn_complete", "dispatch_id": "d9"})
    [turn] = read_sub_agent_summary(t.filepath)
    assert (turn["chunk_count"], turn["response"]) == (1, "done")


@pytest.mark.parametrize("initiator, stored", [
    ("management_agent", True), ("worker:claude-code", True), ("user_pinned", False)])
async def test_a_dispatch_stores_its_brief_for_a_card_only(tmp_path, initiator, stored):
    rig = await Rig().open(tmp_path)
    try:
        await rig.feed(_result())
        rig.mgr._lifecycle_observer = rig.observer
        rig.mgr._transcripts[(P, S, H)] = rig.transcript
        brief = "Review the change.\n" + "y" * 400
        out = await rig.mgr.send(P, H, brief, session_id=S, initiator=initiator)
        assert out.startswith("Message sent"), out
        briefs = [r for r in SubAgentTranscript.read(rig.transcript.filepath)
                  if r["chunk_type"] == "brief"]
        assert [b["content"] for b in briefs] == ([brief] if stored else [])
        [sent] = rig.events("sub_agent.dispatched")
        assert sent.get("prompt") == (brief if stored else None)
        if stored:
            assert briefs[0]["dispatch_id"] == sent["dispatch_id"]
    finally:
        await rig.close()


# ── nobody but the chat reads the row ────────────────────────────────────────

async def test_the_row_is_bookkeeping_everywhere(rig, tmp_path):
    from agent_os.agent.context import WINDOW_EXCLUDED_KINDS
    from agent_os.daemon_v2 import recap, session_index, session_live
    from agent_os.onboarding import left_off
    await rig.feed(_started("a1", A))
    [row] = rig.cards
    assert "own_agent" in WINDOW_EXCLUDED_KINDS
    assert recap._dispatch_marker_paths([row]) == {}
    assert recap._visible_line(row, "codex", fresh=True) is None
    assert session_index.is_reply_row(row) is False
    assert session_live.turn_end_of(row) is None
    for kinds in (recap.BOOKKEEPING_KINDS, session_index.BOOKKEEPING_KINDS,
                  session_live._BOOKKEEPING_KINDS, left_off._BOOKKEEPING_KINDS):
        assert "own_agent" in kinds


async def test_the_row_lands_in_the_session_without_a_wake(tmp_path):
    """Through the real AgentManager: kept in place on a rewrite, tagged,
    and no loop starts."""
    from agent_os.agent.session import Session
    from agent_os.daemon_v2.agent_manager import AgentManager
    session = Session.new(S, str(tmp_path))
    session.append({"role": "user", "content": "hi", "source": "user"})
    am = AgentManager.__new__(AgentManager)
    handle = MagicMock(session=session, task=None)
    am._handles = {(P, S): handle}
    am._worker_memory_records = set()
    am.move_redirect = AsyncMock(return_value=None)
    am._maybe_schedule_worker_memory_record = MagicMock()
    am._start_loop = AsyncMock()
    out = await am.inject_system_message(
        P, "[Sub-agent] Message sent to claude-code:a1", session_id=S,
        meta={"dispatch_id": "x", "handle": "claude-code:a1", "suppress_wake": True},
        kind="own_agent")
    assert out == "suppressed"
    am._start_loop.assert_not_awaited()
    assert session.get_messages()[-1]["_kind"] == "own_agent"
