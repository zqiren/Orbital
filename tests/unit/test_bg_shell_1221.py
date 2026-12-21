# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two chained Claude Code bugs (field report 2026-12-21, v0.28.0, pinned chat).

1. A ``run_in_background`` shell that started 7-9 s after its Bash call (the
   psutil anchor capture gives up after 6 s) read as finished: the worker
   showed idle, and ten minutes later the idle sweep stopped it, killing the
   shell. The CLI itself reports the shell (live probe 2026-12-21, claude
   2.1.351, SDK 0.2.160): ``task_started`` with ``task_type='local_bash'``
   and ``data.is_backgrounded=True`` when the shell really starts, then
   ``task_updated`` (terminal status) and ``task_notification`` when it ends.
   Those events now carry the shell's status. A foreground Bash call also
   gets a ``local_bash`` task (``is_backgrounded=False``); it is not
   background work.

2. Resumed after that kill, the CLI first runs the leftover
   ``<task-notification>`` (status ``stopped``) as a turn of its own with no
   model call, and its ``ResultMessage`` arrives before the user's prompt
   is taken in (live probe: ``origin={"kind": "task-notification"}``,
   ``num_turns=0``, ``duration_api_ms=0``, ``result=""``, then ``init``, the
   prompt's echo, the reply and the prompt's own result with no origin).
   That stray result closed the dispatch: the user got "(no output)" and the
   real reply landed under the next dispatch. A result of a turn that is
   not the prompt's (non-human origin) no longer closes a dispatch whose
   prompt the CLI has not echoed; a bounded wait keeps the dispatch from
   staying open for ever.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import MagicMock

import pytest

from agent_os.agent.transports.sdk_transport import HAS_SDK, SDKTransport
from tests.unit.test_worker_steer import (
    _assistant, _drain, _sdk, _sdk_stop, _settle, _turn_completes, _user_echo,
)

pytestmark = [pytest.mark.asyncio,
              pytest.mark.skipif(not HAS_SDK, reason="claude-agent-sdk not installed")]

SHELL_CALL = "toolu_main_bash"


# ---------------------------------------------------------------------------
# SDK message builders (shapes from the 2026-12-21 live probe)
# ---------------------------------------------------------------------------

def _result(*, is_error=False, origin=None, num_turns=1, result=None):
    from claude_agent_sdk.types import ResultMessage
    return ResultMessage(
        subtype="error" if is_error else "success", duration_ms=1,
        duration_api_ms=0 if num_turns == 0 else 1, is_error=is_error,
        num_turns=num_turns, session_id="sdk-1", total_cost_usd=0.0, usage={},
        result=result, structured_output=None, origin=origin)


NOTICE = {"kind": "task-notification"}


def _init():
    from claude_agent_sdk.types import SystemMessage
    return SystemMessage(subtype="init", data={"session_id": "sdk-1"})


def _task_started(task_id, *, description="Sleep for 15 minutes in background",
                  tool_use_id=SHELL_CALL, backgrounded=True, task_type="local_bash"):
    from claude_agent_sdk.types import TaskStartedMessage
    data = {"task_id": task_id, "task_type": task_type, "tool_use_id": tool_use_id,
            "description": description}
    if backgrounded is not None:
        data["is_backgrounded"] = backgrounded
    return TaskStartedMessage(
        subtype="task_started", data=data, task_id=task_id,
        description=description, uuid="u-" + task_id, session_id="sdk-1",
        tool_use_id=tool_use_id, task_type=task_type)


def _task_notification(task_id, *, status="completed", tool_use_id=SHELL_CALL):
    from claude_agent_sdk.types import TaskNotificationMessage
    return TaskNotificationMessage(
        subtype="task_notification", data={}, task_id=task_id, status=status,
        output_file="", summary="", uuid="n-" + task_id, session_id="sdk-1",
        tool_use_id=tool_use_id, usage=None)


def _task_updated(task_id, status):
    from claude_agent_sdk.types import TaskUpdatedMessage
    return TaskUpdatedMessage(
        subtype="task_updated", data={"task_id": task_id, "patch": {"status": status}},
        task_id=task_id, patch={"status": status}, status=status,
        session_id="sdk-1", uuid="up-" + task_id)


def _bash_call(command="sleep 900", tool_id=SHELL_CALL):
    from claude_agent_sdk.types import AssistantMessage, ToolUseBlock
    return AssistantMessage(
        content=[ToolUseBlock(id=tool_id, name="Bash", input={
            "command": command, "description": "Sleep for 15 minutes in background",
            "run_in_background": True})],
        model="claude-x", parent_tool_use_id=None, error=None)


def _bash_ack(task_id, tool_id=SHELL_CALL):
    from claude_agent_sdk.types import ToolResultBlock, UserMessage
    return UserMessage(content=[ToolResultBlock(
        tool_use_id=tool_id, is_error=False,
        content=f"Command running in background with ID: {task_id}.")])


def _ends(events):
    return [(e.data["origin"], e.data["cause"]) for e in _turn_completes(events)]


# ===========================================================================
# Bug 1 — the CLI's own task events carry the main agent's background shell
# ===========================================================================

async def test_main_agents_background_shell_is_tracked_from_start_to_notification(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("start it", prompt_uuid="p-1")
        client.feed(_user_echo("start it", "p-1"), _bash_call(),
                    _task_started("bsh1"), _bash_ack("bsh1"),
                    _assistant("started"), _result())
        await _settle()
        # The dispatch still closes at the main agent's own result.
        assert _ends(_drain(t)) == [("dispatch", "success")]
        assert t.background_agents == ["Sleep for 15 minutes in background"]
        client.feed(_task_updated("bsh1", "completed"), _task_notification("bsh1"))
        await _settle()
        assert t.background_agents == []
    finally:
        await _sdk_stop(t)


async def test_terminal_task_update_alone_ends_the_shell(tmp_path):
    """TaskStop reports ``killed`` on ``task_updated``; the SDK documents that
    the matching notification is sometimes suppressed."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("start it", prompt_uuid="p-1")
        client.feed(_user_echo("start it", "p-1"), _task_started("bsh1"), _result())
        await _settle()
        assert t.background_agents
        client.feed(_task_updated("bsh1", "killed"))
        await _settle()
        assert t.background_agents == []
    finally:
        await _sdk_stop(t)


async def test_running_task_update_does_not_end_the_shell(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("start it", prompt_uuid="p-1")
        client.feed(_task_started("bsh1"), _task_updated("bsh1", "running"), _result())
        await _settle()
        assert t.background_agents == ["Sleep for 15 minutes in background"]
    finally:
        await _sdk_stop(t)


@pytest.mark.parametrize("backgrounded", [False, None])
async def test_foreground_or_unmarked_local_bash_is_not_background_work(tmp_path, backgrounded):
    """A foreground Bash call gets a ``local_bash`` task too (live probe:
    ``is_backgrounded=False``, notification at its end). An older CLI that
    does not mark it stays with the BackgroundWorkRegistry alone."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("go", prompt_uuid="p-1")
        client.feed(_task_started("bfg1", description="Sleep 3 seconds",
                                  backgrounded=backgrounded), _result())
        await _settle()
        assert t.background_agents == []
    finally:
        await _sdk_stop(t)


# --- the manager: status, chip, eviction ----------------------------------

class _WS:
    def __init__(self):
        self.events: list[dict] = []

    def broadcast(self, project_id, payload):
        self.events.append(dict(payload))

    def statuses(self):
        return [e for e in self.events if e.get("type") == "sub_agent.status"]


P, S, H = "proj_bg", "proj_bg_sess0001", "claude-code"


async def _until(pred, timeout=3.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        if loop.time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


async def _rig(tmp_path):
    from agent_os.agent.adapters.cli_adapter import CLIAdapter
    from agent_os.daemon_v2.process_manager import ProcessManager
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

    ws = _WS()
    pm = ProcessManager(ws, MagicMock())
    mgr = SubAgentManager(process_manager=pm)
    t, client = await _sdk(tmp_path)
    adapter = CLIAdapter(handle=H, display_name="Claude Code", transport=t)
    adapter._idle = True
    mgr._adapters[(P, S)] = {H: adapter}
    mgr._wire_status(adapter, P, S, H)
    await pm.start(P, H, adapter, session_id=S)
    return ws, pm, mgr, t, client


def _evictor(mgr):
    from agent_os.daemon_v2.agent_manager import AgentManager
    am = AgentManager.__new__(AgentManager)
    am._sub_agent_manager = mgr
    return am


async def test_unanchored_shell_reads_background_running_and_blocks_eviction(tmp_path):
    """The field case: the registry's anchor capture found no shell (here:
    no process handle at all, as when the shell starts after the window),
    yet the CLI says the shell runs. The worker reads background-running,
    the idle sweep may not stop it, and it reads idle once the shell ends."""
    ws, pm, mgr, t, client = await _rig(tmp_path)
    try:
        sent = await mgr.send(P, H, "start a long job", session_id=S)
        assert sent.startswith("Message sent")
        client.feed(_bash_call(), _task_started("bsh1"), _bash_ack("bsh1"),
                    _assistant("started"), _result())
        await _until(lambda: ws.statuses()
                     and ws.statuses()[-1]["status"] == "background-running")
        # The registry has no live anchor for it (its record went dead).
        assert not pm.background_work.has_live(P, S, H)
        assert mgr.status(P, H, session_id=S) == "background-running"
        assert _evictor(mgr)._sub_agents_block_eviction(P, S) is True
        assert mgr.background_commands(P, S, H) == ["Sleep for 15 minutes in background"]

        client.feed(_task_updated("bsh1", "completed"), _task_notification("bsh1"),
                    _assistant("The job finished."), _result(origin=NOTICE))
        await _until(lambda: ws.statuses()[-1]["status"] == "idle")
        assert mgr.status(P, H, session_id=S) == "idle"
        # The status gate is open again (the sweep's other gate, the clock
        # since the last background activity, is unchanged and still runs).
        assert [a["status"] for a in mgr.list_active(P, session_id=S)] == ["idle"]
    finally:
        await pm.stop(P, H, session_id=S)
        await _sdk_stop(t)


async def test_anchored_shell_is_listed_once(tmp_path):
    """When the registry did anchor the shell, the chip shows its command
    once, not the command and the CLI's description side by side."""
    import subprocess
    import sys

    import psutil
    from agent_os.daemon_v2.background_work import BackgroundWorkRecord

    ws, pm, mgr, t, client = await _rig(tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        rec = BackgroundWorkRecord(command="sleep 900", registered_at=0.0,
                                   tool_use_id=SHELL_CALL)
        rec.anchor = psutil.Process(proc.pid)
        pm.background_work._records[(P, S, H)] = [rec]
        await t.dispatch("go", prompt_uuid="p-1")
        client.feed(_task_started("bsh1"), _task_started(
            "bsh2", description="Second job", tool_use_id="toolu_other"), _result())
        await _settle()
        assert mgr.background_commands(P, S, H) == ["sleep 900", "Second job"]
    finally:
        proc.kill()
        proc.wait()
        await pm.stop(P, H, session_id=S)
        await _sdk_stop(t)


async def test_process_manager_registers_the_tool_use_id(tmp_path):
    ws, pm, mgr, t, client = await _rig(tmp_path)
    seen: list = []
    real = pm.background_work.register

    def spy(*a, **k):
        rec = real(*a, **k)
        seen.append(rec)
        return rec

    pm.background_work.register = spy
    try:
        await mgr.send(P, H, "start a long job", session_id=S)
        client.feed(_bash_call(), _result())
        await _until(lambda: bool(seen))
        [rec] = seen
        assert rec.tool_use_id == SHELL_CALL
    finally:
        await pm.stop(P, H, session_id=S)
        await _sdk_stop(t)


# ===========================================================================
# Bug 2 — a result that is not the prompt's does not close its dispatch
# ===========================================================================

def _leftover_notice_turn():
    """What ``--resume`` after a kill with a live shell produces before the
    prompt's turn (live probe 2026-12-21, in order)."""
    return [_task_notification("basva3aqd", status="stopped"), _init(),
            _result(origin=NOTICE, num_turns=0, result="")]


async def test_leftover_notification_result_does_not_close_the_dispatch(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("how is it going?", prompt_uuid="p-1")
        client.feed(*_leftover_notice_turn())
        await _settle()
        assert _ends(_drain(t)) == []
        assert t.dispatch_pending is True
        client.feed(_init(), _user_echo("how is it going?", "p-1"),
                    _assistant("It was stopped; restarting it."), _result())
        await _settle()
        events = _drain(t)
        assert [e.raw_text for e in events if e.event_type == "message"] == [
            "It was stopped; restarting it."]
        assert _ends(events) == [("dispatch", "success")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


async def test_blocking_send_with_uuid_gets_the_real_reply(tmp_path):
    """The reply text collected for the dispatch is the prompt's turn's."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q", prompt_uuid="p-1")
        done = t._dispatch_done
        client.feed(*_leftover_notice_turn())
        await _settle()
        assert not done.done()
        client.feed(_user_echo("q", "p-1"), _assistant("real answer"), _result())
        await _settle()
        assert done.done() and done.result() == "success"
    finally:
        await _sdk_stop(t)


async def test_prompt_taken_into_a_notification_turn_ends_with_that_turn(tmp_path):
    """The CLI merged the prompt into the notification turn it was running
    (its echo came first): that turn's result is the prompt's answer."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q", prompt_uuid="p-1")
        client.feed(_user_echo("q", "p-1"), _assistant("answer"),
                    _result(origin=NOTICE))
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


async def test_dispatch_without_prompt_uuid_still_closes_at_the_next_turns_result(tmp_path):
    """No uuid, no echo to wait for: the next result of a turn that ran
    closes it, as before. Only the empty notification result (no turn at
    all, never a prompt's answer) is passed over."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q")
        client.feed(_result(origin=NOTICE, num_turns=0, result=""))
        await _settle()
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        client.feed(_assistant("a"), _result(origin=NOTICE))
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


async def test_own_error_result_without_echo_still_closes(tmp_path):
    """The prompt's own turn failed before any output (no echo): its result
    carries no origin, so it ends the dispatch as before."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q", prompt_uuid="p-1")
        client.feed(*_leftover_notice_turn(), _init(),
                    _result(is_error=True, result="API Error: 500"))
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "error")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


async def test_prompt_that_never_starts_ends_after_the_timeout(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(SDKTransport, "PROMPT_START_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q", prompt_uuid="p-1")
        with caplog.at_level(logging.WARNING, logger="agent_os.agent.transports.sdk_transport"):
            client.feed(_task_notification("b1", status="stopped"),
                        _result(origin=NOTICE, num_turns=0, result=""))
            await _settle()
            assert _ends(_drain(t)) == [] and t.dispatch_pending is True
            await asyncio.sleep(0.2)
        assert _ends(_drain(t)) == [("dispatch", "success")]
        assert t.dispatch_pending is False
        assert any("never" in r.getMessage() for r in caplog.records)
        await asyncio.sleep(0.15)
        assert _ends(_drain(t)) == []
    finally:
        await _sdk_stop(t)


async def test_init_after_the_stray_result_stops_the_clock(tmp_path, monkeypatch):
    """The prompt's turn opened (its ``init``); the model may think for long
    before the echo comes with its first output. No timeout meanwhile."""
    monkeypatch.setattr(SDKTransport, "PROMPT_START_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q", prompt_uuid="p-1")
        client.feed(*_leftover_notice_turn(), _init())
        await _settle()
        await asyncio.sleep(0.2)
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        client.feed(_user_echo("q", "p-1"), _assistant("a"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


async def test_stop_after_a_stray_result_closes_as_stopped(tmp_path):
    t, client = await _sdk(tmp_path)
    await t.dispatch("q", prompt_uuid="p-1")
    client.feed(*_leftover_notice_turn())
    await _settle()
    await _sdk_stop(t)
    assert _ends(_drain(t)) == [("dispatch", "stopped")]


async def test_steer_after_a_stray_result_still_ends_once(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("q", prompt_uuid="p-1")
        client.feed(*_leftover_notice_turn())
        await _settle()
        assert await t.steer("also BANANA") is True
        steer_uuid = client.writes[-1]["uuid"]
        client.feed(_init(), _user_echo("q", "p-1"), _user_echo("also BANANA", steer_uuid),
                    _assistant("answer BANANA"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


async def test_zero_turn_notification_result_between_dispatches_is_not_a_turn(tmp_path):
    """The leftover notification can also be processed before the dispatch
    is written: nothing ran, so there is no worker turn to report."""
    t, client = await _sdk(tmp_path)
    try:
        client.feed(*_leftover_notice_turn())
        await _settle()
        assert _ends(_drain(t)) == []
        # A notification turn that did run is still the worker's own turn.
        client.feed(_assistant("The job finished."), _result(origin=NOTICE))
        await _settle()
        assert _ends(_drain(t)) == [("self", "success")]
    finally:
        await _sdk_stop(t)


async def test_manager_reply_is_the_real_answer_on_the_first_try(tmp_path):
    """End to end through ProcessManager: the user's message after the kill
    gets the real reply as its dispatch's reply, and no other turn."""
    ws, pm, mgr, t, client = await _rig(tmp_path)
    try:
        sent = await mgr.send(P, H, "how is it going?", session_id=S)
        assert sent.startswith("Message sent")
        prompt_uuid = client.writes[-1]["uuid"]
        client.feed(*_leftover_notice_turn())
        await _settle(40)
        client.feed(_init(), _user_echo("how is it going?", prompt_uuid),
                    _assistant("It was stopped; restarting it."), _result())
        await _until(lambda: ws.statuses() and ws.statuses()[-1]["status"] == "idle")
        replies = [e["content"] for e in ws.events
                   if e.get("type") == "chat.sub_agent_message"]
        assert replies == ["It was stopped; restarting it."]
    finally:
        await pm.stop(P, H, session_id=S)
        await _sdk_stop(t)
