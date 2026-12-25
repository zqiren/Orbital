# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Send now on a message queued behind Orbital's own agent (2026-12-25).

It interrupts the step in progress and the same run carries on with that
message: the reply written so far is kept, finished work is kept, nothing is
marked as cancelled by the user, and the workers this session dispatched keep
working (the Stop button's path does none of that).
"""

from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent.providers.types import StreamChunk
from agent_os.agent.tools.base import ToolResult
from agent_os.agent.tools.shell import ShellTool
from agent_os.daemon_v2.models import make_session_key
from agent_os.platform import proc_runner
from tests.unit.test_memory_record_turn import _reply, _rig, _tool_calls

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
pytestmark = pytest.mark.asyncio


class _SlowLLM:
    """The first call streams ``partial`` and then hangs; later ones answer
    from ``then``."""

    provider, model, sdk = "test", "test-model", "openai"

    def __init__(self, partial, then):
        self._partial, self._then = partial, then
        self.calls, self.sent = 0, []
        self.hanging = asyncio.Event()

    async def stream(self, messages, tools=None):
        self.sent.append(list(messages))
        self.calls += 1
        if self.calls == 1 and self._partial is not None:
            for chunk in self._partial:
                yield chunk
            self.hanging.set()
            await asyncio.Event().wait()
        for chunk in self._then[min(self.calls - (2 if self._partial is not None else 1),
                                    len(self._then) - 1)]:
            yield chunk


def _rows(session):
    return [(m["role"], m.get("content")) for m in session.get_messages()
            if m["role"] in ("user", "assistant", "tool", "system")]


async def _finish(task):
    await asyncio.wait_for(task, 10)


# ---- during a model reply ----

async def test_the_reply_so_far_is_kept_and_the_run_goes_on_with_the_message(tmp_path):
    llm = _SlowLLM([StreamChunk(reasoning_content="hm"), StreamChunk(text="Half of the ans")],
                   [_reply("Now about that.")])
    session, _tools, loop = _rig(tmp_path, llm, enabled=False)
    streamed = []
    session.on_stream = streamed.append
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.hanging.wait(), 5)
    session.queue_message("first", nonce="a")
    session.queue_message("second", nonce="b")
    session.move_queued_to_front("b")
    drained = []
    session.on_queue_drained = drained.append
    loop.interject()
    await _finish(task)
    rows = _rows(session)
    assert rows == [("user", "Please do the thing."), ("assistant", "Half of the ans"),
                    ("user", "second"), ("user", "first"), ("assistant", "Now about that.")]
    assert drained == [["b", "a"]]
    partial = [m for m in session.get_messages() if m.get("content") == "Half of the ans"][0]
    assert partial["source"] == "management" and partial["reasoning_content"] == "hm"
    assert loop._exit_reason == "text" and loop.last_llm_error is None
    # The model reads its own half reply, then the message.
    assert [m["role"] for m in llm.sent[1][-3:]] == ["assistant", "user", "user"]


async def test_a_reply_that_had_said_nothing_yet_leaves_no_empty_row(tmp_path):
    llm = _SlowLLM([StreamChunk(reasoning_content="thinking")], [_reply("ok")])
    session, _tools, loop = _rig(tmp_path, llm, enabled=False)
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.hanging.wait(), 5)
    session.queue_message("go", nonce="a")
    loop.interject()
    await _finish(task)
    assert _rows(session)[1:] == [("user", "go"), ("assistant", "ok")]


async def test_a_half_written_tool_call_is_dropped_not_stored(tmp_path):
    half = _tool_calls(("t1", "shell", {"command": "rm x"}))[0]
    llm = _SlowLLM([StreamChunk(text="Let me check."), half], [_reply("ok")])
    session, tools, loop = _rig(tmp_path, llm, enabled=False)
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.hanging.wait(), 5)
    session.queue_message("wait", nonce="a")
    loop.interject()
    await _finish(task)
    row = [m for m in session.get_messages() if m.get("content") == "Let me check."][0]
    assert "tool_calls" not in row and tools.executed == []
    assert not session.pending_tool_calls


async def test_stop_wins_over_send_now(tmp_path):
    llm = _SlowLLM([StreamChunk(text="Half")], [_reply("never")])
    session, _tools, loop = _rig(tmp_path, llm, enabled=False)
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.hanging.wait(), 5)
    session.queue_message("go", nonce="a")
    loop.interject()
    await loop.cancel_turn()
    await _finish(task)
    assert loop._loop_exit_path == "cancel" and llm.calls == 1
    assert [c for r, c in _rows(session) if r == "system"] == ["[cancelled by user]"]


async def test_two_presses_interrupt_one_step(tmp_path):
    llm = _SlowLLM([StreamChunk(text="Half")], [_reply("done")])
    session, _tools, loop = _rig(tmp_path, llm, enabled=False)
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(llm.hanging.wait(), 5)
    session.queue_message("go", nonce="a")
    loop.interject()
    loop.interject()
    await _finish(task)
    assert llm.calls == 2 and _rows(session)[-1] == ("assistant", "done")


# ---- during tool calls ----

def _shell_rig(tmp_path, llm, **kw):
    session, tools, loop = _rig(tmp_path, llm, enabled=False, **kw)
    shell = ShellTool(str(tmp_path), "macos")
    ran = []
    started = asyncio.Event()
    main = asyncio.get_running_loop()

    def execute(name, args):
        ran.append(name)
        main.call_soon_threadsafe(started.set)
        return shell.execute(**args) if name == "shell" else ToolResult(content="read it")

    tools.execute = execute
    return session, loop, ran, started


@posix_only
async def test_a_long_command_is_stopped_and_its_output_kept(tmp_path):
    llm = _SlowLLM(None, [
        _tool_calls(("t1", "shell", {"command": "echo step one; sleep 60"}), ("t2", "read", {"path": "a"})),
        _reply("On it.")])
    session, loop, ran, started = _shell_rig(tmp_path, llm)
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.sleep(0.5)
    session.queue_message("look at this instead", nonce="a")
    t0 = time.monotonic()
    loop.interject()
    await _finish(task)
    assert time.monotonic() - t0 < 5
    tool_rows = [(m["tool_call_id"], m["content"]) for m in session.get_messages() if m["role"] == "tool"]
    assert [i for i, _ in tool_rows] == ["t1", "t2"]
    assert "step one" in tool_rows[0][1] and "timed out" not in tool_rows[0][1]
    assert "sent a message" in tool_rows[0][1] and "sent a message" in tool_rows[1][1]
    assert ran == ["shell"]  # the call after it never started
    assert _rows(session)[-2:] == [("user", "look at this instead"), ("assistant", "On it.")]
    assert not session.pending_tool_calls


async def test_a_quick_tool_finishes_and_keeps_its_result(tmp_path):
    llm = _SlowLLM(None, [_tool_calls(("t1", "read", {"path": "a"}), ("t2", "read", {"path": "b"})),
                          _reply("ok")])
    session, tools, loop = _rig(tmp_path, llm, enabled=False)

    def execute(name, args):
        loop.interject()
        return ToolResult(content="read it")

    tools.execute = execute
    session.queue_message("go", nonce="a")
    await _finish(asyncio.create_task(loop.run()))
    got = {m["tool_call_id"]: m["content"] for m in session.get_messages() if m["role"] == "tool"}
    assert got["t1"] == "read it" and got["t2"].startswith("CANCELLED")


@posix_only
async def test_an_approved_command_is_stopped_the_same_way(tmp_path):
    """The user approved it, so it runs outside the loop's own task."""
    _session, _tools, loop = _rig(tmp_path, _SlowLLM(None, [_reply("x")]), enabled=False)
    shell = ShellTool(str(tmp_path), "macos")
    assert loop.approved_call_running is False

    async def approved():
        with loop.running_approved_call("shell", {"command": "sleep 60"}):
            return await asyncio.to_thread(shell.execute, command="sleep 60")

    task = asyncio.create_task(approved())
    await asyncio.sleep(0.5)
    assert loop.approved_call_running is True
    loop.interject()
    result = await asyncio.wait_for(task, 5)
    assert "sent a message" in result.content and loop.approved_call_running is False


@posix_only
async def test_the_runner_kills_the_whole_tree_on_interrupt(tmp_path):
    interrupt = proc_runner.CommandInterrupt()
    asyncio.get_running_loop().call_later(0.4, interrupt.set)

    def run():
        with proc_runner.interruptible(interrupt):
            return proc_runner.run_foreground(
                ["/bin/sh", "-c", "echo hi; sleep 60 & wait"], cwd=str(tmp_path), timeout=30)

    out = await asyncio.wait_for(asyncio.to_thread(run), 5)
    assert interrupt.killed and out.output.text == "hi\n"


@posix_only
async def test_a_command_that_ends_by_itself_is_not_reported_stopped(tmp_path):
    interrupt = proc_runner.CommandInterrupt()
    with proc_runner.interruptible(interrupt):
        out = proc_runner.run_foreground(["/bin/sh", "-c", "exit 3"], cwd=str(tmp_path), timeout=30)
    assert (out.exit_code, out.timed_out, interrupt.killed) == (3, False, False)


# ---- the manager ----

P, S = "p1", "s1"


def _manager(tmp_path, *, running, approved=False, paused=False):
    from tests.unit.test_composer_queue_1124 import _agent_manager
    mgr, session = _agent_manager(tmp_path, running=running)
    handle = mgr._handles[make_session_key(P, S)]
    handle.loop = SimpleNamespace(interject=MagicMock(), approved_call_running=approved)
    session._paused_for_approval = paused
    mgr.cancel_message = AsyncMock()
    mgr._start_loop = AsyncMock()
    mgr.inject_message = AsyncMock(return_value="delivered")
    mgr._clear_last_terminal_event = MagicMock()
    for n in ("a", "b", "c"):
        session.queue_message(f"msg {n}", nonce=n)
    return mgr, session, handle


async def test_send_now_while_an_approved_command_runs_interrupts_it(tmp_path):
    mgr, session, handle = _manager(tmp_path, running=False, approved=True, paused=True)
    assert await mgr.send_queued_now(P, S, nonce="b") == {"status": "sent", "sent": True}
    handle.loop.interject.assert_called_once_with()
    assert [n for _c, n in session.list_queued()] == ["b", "a", "c"]
    mgr.inject_message.assert_not_awaited()
    mgr._start_loop.assert_not_awaited()


async def test_past_an_approval_card_the_queue_is_written_and_announced_in_order(tmp_path):
    mgr, session, handle = _manager(tmp_path, running=False, paused=True)
    del mgr.inject_message
    handle.interceptor = None
    handle.last_activity = 0
    assert (await mgr.send_queued_now(P, S, nonce="b"))["sent"] is True
    assert [m["content"] for m in session.get_messages() if m["role"] == "user"] == [
        "msg b", "msg a", "msg c"]
    told = [b["nonce"] for b in mgr._broadcasts if b["type"] == "chat.pending_dispatched"]
    assert told == ["b", "a", "c"]
    mgr._start_loop.assert_awaited_once()


async def test_send_now_past_an_approval_card_dismisses_it_and_goes_first(tmp_path):
    mgr, _session, handle = _manager(tmp_path, running=False, paused=True)
    assert (await mgr.send_queued_now(P, S, nonce="b"))["sent"] is True
    mgr.inject_message.assert_awaited_once_with(
        P, "msg b", nonce="b", session_id=S, before_queued=True)
    handle.loop.interject.assert_not_called()
