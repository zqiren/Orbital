# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The pinned worker's hidden memory record turn reads not-running (1214 C).

After a pinned worker's visible reply the daemon sends it a hidden
"[Orbital memory]" turn. It used to flip ``sub_agent.status`` back to
running for ~10 s and broadcast its "Recorded." reply into the chat, so the
phone and the desktop showed the session running after the reply was on
screen. Now:

- the record turn publishes no ``running`` (the worker reads the status it
  had without it) on the status push, the status list, the session/project
  running sets the UI reads, and broadcasts none of its output live;
- inside the daemon the worker is still busy: a user message sent during
  the record turn queues behind it and goes out when it ends, exactly as
  before; the real ``list_active`` / ``running_session_ids`` still say
  running for the daemon's own checks (updater, history candidates, steer);
- a hidden turn that stops on an approval does show (the user must answer).

Real ProcessManager consumer, real CLIAdapter, real SubAgentManager.send;
the transport is a minimal fake.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent.adapters.cli_adapter import CLIAdapter
from agent_os.agent.context import MEMORY_RECORD_KIND, WORKER_RESULT_KIND
from agent_os.daemon_v2.process_manager import ProcessManager
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

from tests.unit.test_sub_agent_status_push import _FakeTransport, _WS, _until

P, S, H = "proj_hidden", "proj_hidden_sess0001", "claude-code"


class _Transcript:
    filepath = "/tmp/hidden-record-transcript.jsonl"

    def __init__(self):
        self.rows: list[dict] = []

    def append(self, entry):
        self.rows.append(dict(entry))


class _Transport(_FakeTransport):
    """Records every prompt the worker was given."""

    def __init__(self):
        super().__init__()
        self.prompts: list[str] = []

    async def dispatch(self, message, **_kw):
        self.prompts.append(message)
        await super().dispatch(message, **_kw)


async def _rig():
    ws = _WS()
    translator = MagicMock()
    pm = ProcessManager(ws, translator)
    mgr = SubAgentManager(process_manager=pm)
    transport = _Transport()
    adapter = CLIAdapter(handle=H, display_name="Claude Code", transport=transport)
    adapter._idle = True
    mgr._adapters[(P, S)] = {H: adapter}
    transcript = _Transcript()
    mgr._transcripts[(P, S, H)] = transcript
    mgr._wire_status(adapter, P, S, H)
    await pm.start(P, H, adapter, transcript, session_id=S)
    return ws, pm, mgr, adapter, transport, translator, transcript


def _statuses(ws) -> list[str]:
    return [e["status"] for e in ws.statuses()]


def _chat_texts(ws) -> list[str]:
    return [e["content"] for e in ws.events if e.get("type") == "chat.sub_agent_message"]


async def _visible_turn(mgr, transport, ws, text="the visible reply"):
    await mgr.send(P, H, "fix the route", session_id=S, dispatch_id=f"{S}:vis",
                   initiator="user_pinned")
    transport.push("message", text=text)
    transport.push("turn_complete", cause="success")
    await _until(lambda: _statuses(ws)[-1] == "idle")
    await _until(lambda: (P, S, H) not in mgr._prompt_active)


@pytest.mark.asyncio
async def test_record_turn_publishes_no_running_and_no_chat_text():
    ws, pm, mgr, adapter, transport, translator, transcript = await _rig()
    await _visible_turn(mgr, transport, ws)
    assert _statuses(ws) == ["idle", "running", "idle"]
    assert _chat_texts(ws) == ["the visible reply"]

    await mgr.send(P, H, "[Orbital memory] record", session_id=S,
                   dispatch_id=f"{S}:rec", initiator="user_pinned",
                   daemon_turn=True, hidden=True)
    # The worker really is on a turn ...
    assert adapter.is_idle() is False
    assert transport.prompts[-1].endswith("[Orbital memory] record")
    # ... but nothing user-facing says so.
    assert _statuses(ws) == ["idle", "running", "idle"]
    assert mgr.list_active(P, session_id=S, published=True)[0]["status"] == "idle"
    assert mgr.running_session_ids(P, published=True) == set()
    assert mgr.has_running_sub_agents(P, published=True) is False
    # The daemon's own view stays honest.
    assert mgr.list_active(P, session_id=S)[0]["status"] == "running"
    assert mgr.running_session_ids(P) == {S}
    assert mgr.has_running_sub_agents(P) is True

    translator.on_worker_chunk.reset_mock()
    translator.on_message.reset_mock()
    transport.push("tool_activity", text="[Tool: Edit]",
                   tool_name="Edit", tool_call_id="t1",
                   tool_input={"file_path": "orbital/PROJECT_STATE.md"})
    transport.push("message", text="Recorded.")
    transport.push("turn_complete", cause="success")
    await _until(lambda: (P, S, H) not in mgr._prompt_active)
    await _until(lambda: adapter.is_idle())

    # No "Recorded." bubble, no live capsule row, no running flip at all.
    assert _chat_texts(ws) == ["the visible reply"]
    translator.on_worker_chunk.assert_not_called()
    translator.on_message.assert_not_called()
    assert _statuses(ws) == ["idle", "running", "idle"]
    # Still in the transcript (the record turn's rows are its record).
    assert any(r.get("content") == "Recorded." for r in transcript.rows)
    # The id is consumed with the turn: nothing stays hidden after it.
    assert pm._hidden_dispatches == set()
    await pm.stop(P, H, session_id=S)


@pytest.mark.asyncio
async def test_user_message_during_record_turn_queues_and_is_delivered_after():
    ws, pm, mgr, adapter, transport, _translator, _t = await _rig()
    await _visible_turn(mgr, transport, ws)
    await mgr.send(P, H, "[Orbital memory] record", session_id=S,
                   dispatch_id=f"{S}:rec", initiator="user_pinned",
                   daemon_turn=True, hidden=True)

    # The user sends while the record turn runs: it waits behind it.
    result = await mgr.send(P, H, "and one more thing", session_id=S,
                            dispatch_id=f"{S}:u2", initiator="user_pinned")
    assert result.startswith("Message queued for claude-code")
    assert mgr.queued_position(P, S, H, f"{S}:u2") == 1
    assert not transport.prompts[-1].endswith("and one more thing")
    # Not steerable into the record turn (it is not the user's own turn).
    assert mgr.steers_now(P, S, H) is False

    transport.push("message", text="Recorded.")
    transport.push("turn_complete", cause="success")
    # The record turn ends, the queued message goes out as the next turn
    # and the worker reads running again (a visible turn).
    await _until(lambda: transport.prompts[-1].endswith("and one more thing"))
    await _until(lambda: _statuses(ws)[-1] == "running")
    assert mgr.queued_position(P, S, H, f"{S}:u2") is None
    assert mgr.list_active(P, session_id=S, published=True)[0]["status"] == "running"
    transport.push("message", text="the second reply")
    transport.push("turn_complete", cause="success")
    await _until(lambda: _statuses(ws)[-1] == "idle")
    assert _chat_texts(ws) == ["the visible reply", "the second reply"]
    assert _statuses(ws) == ["idle", "running", "idle", "running", "idle"]
    await pm.stop(P, H, session_id=S)


@pytest.mark.asyncio
async def test_a_hidden_turn_waiting_on_an_approval_does_show():
    ws, pm, mgr, adapter, transport, _translator, _t = await _rig()
    await mgr.send(P, H, "[Orbital memory] record", session_id=S,
                   dispatch_id=f"{S}:rec", initiator="user_pinned",
                   daemon_turn=True, hidden=True)
    assert _statuses(ws) == ["idle"]
    transport._pending_approvals["req1"] = asyncio.get_running_loop().create_future()
    mgr._publish_status(P, S, H)
    assert ws.statuses()[-1]["status"] == "running"
    assert ws.statuses()[-1]["awaiting_approval"] is True
    await pm.stop(P, H, session_id=S)


@pytest.mark.asyncio
async def test_an_ordinary_daemon_turn_still_shows():
    """Spec 161's worker-result turn is a daemon turn whose reply is
    visible: it is not hidden."""
    ws, pm, mgr, _adapter, transport, _translator, _t = await _rig()
    await mgr.send(P, H, "[worker result] ...", session_id=S,
                   dispatch_id=f"{S}:wr", initiator="user_pinned",
                   daemon_turn=True)
    assert _statuses(ws) == ["idle", "running"]
    transport.push("message", text="I read the result")
    await _until(lambda: _chat_texts(ws) == ["I read the result"])
    transport.push("turn_complete", cause="success")
    await _until(lambda: _statuses(ws)[-1] == "idle")
    await pm.stop(P, H, session_id=S)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,hidden", [(MEMORY_RECORD_KIND, True), (WORKER_RESULT_KIND, False)])
async def test_agent_manager_hides_only_the_memory_record_turn(tmp_path, kind, hidden):
    from agent_os.daemon_v2.agent_manager import AgentManager

    mgr = AgentManager.__new__(AgentManager)
    mgr._worker_memory_records = set()
    mgr._worker_goals_drafts = set()
    mgr.persist_mention_message = AsyncMock(return_value=S)
    sam = MagicMock()
    sam.send = AsyncMock(return_value="Message sent to claude-code. Transcript: t")
    mgr._sub_agent_manager = sam
    await mgr._send_worker_daemon_turn(P, S, H, "text", kind=kind, initiator="user_pinned")
    kwargs = sam.send.call_args.kwargs
    assert kwargs["daemon_turn"] is True
    assert kwargs.get("hidden", False) is hidden


@pytest.mark.asyncio
async def test_the_record_turns_end_does_not_buzz_the_phone():
    """The phone buzzes on the end of the user's own pinned turn
    (``sub_agent.completed`` stamped ``pinned``). The hidden record turn
    that follows ends with "Recorded.": that end carries no stamp, and the
    user's next turn is stamped again."""
    from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
    from agent_os.phone_push.choice import EventChoice

    ws, pm, mgr, adapter, transport, _translator, _t = await _rig()
    am = MagicMock()
    am.inject_system_message = AsyncMock(return_value="suppressed")
    am.has_running_children = MagicMock(return_value=False)
    obs = LifecycleObserver(am, ws)
    mgr._lifecycle_observer = obs
    pm._lifecycle = obs

    def _ends():
        return [e for e in ws.events if e.get("type") == "sub_agent.completed"]

    await _visible_turn(mgr, transport, ws)
    await _until(lambda: len(_ends()) == 1)
    assert _ends()[0]["pinned"] is True

    await mgr.send(P, H, "[Orbital memory] record", session_id=S,
                   dispatch_id=f"{S}:rec", initiator="user_pinned",
                   daemon_turn=True, hidden=True)
    transport.push("message", text="Recorded.")
    transport.push("turn_complete", cause="success")
    await _until(lambda: len(_ends()) == 2)
    assert _ends()[1]["summary"] == "Recorded."
    assert "pinned" not in _ends()[1]
    assert EventChoice().choose(P, _ends()[1]) is None
    await _until(lambda: (P, S, H) not in mgr._prompt_active)

    await mgr.send(P, H, "and the tests", session_id=S, dispatch_id=f"{S}:vis2",
                   initiator="user_pinned")
    transport.push("message", text="tests pass")
    transport.push("turn_complete", cause="success")
    await _until(lambda: len(_ends()) == 3)
    assert _ends()[2]["pinned"] is True
    assert EventChoice().choose(P, _ends()[2])["title"] == "Task completed"
    await pm.stop(P, H, session_id=S)
