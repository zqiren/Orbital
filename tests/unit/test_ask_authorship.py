# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""An ask belongs to the session that wrote it. ``orbital/ASKS.md`` is shared
by the project, so a session that merely runs while another one writes an ask
must not get its card row, whoever notices the file first."""

import asyncio
import os
import subprocess

import pytest

from agent_os.agent import asks, record_reply
from agent_os.agent.context import ASK_CARD_KIND
from agent_os.agent.tools.base import ToolResult
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.write import WriteTool
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.process_manager import ProcessManager
from tests.unit import test_worker_memory_record as wmr
from tests.unit.test_memory_record_turn import (
    _ScriptedLLM, _reply, _rig, _tool_calls,
)

ASKS = "orbital/ASKS.md"


def _orbital(tmp_path):
    return os.path.join(str(tmp_path), "orbital")


def _asked(session):
    return [m["content"] for m in session.get_messages() if m.get("_kind") == ASK_CARD_KIND]


def _seed_asks(tmp_path):
    os.makedirs(_orbital(tmp_path), exist_ok=True)
    asks.open_ask(_orbital(tmp_path), "An old one")


def _loop(tmp_path, name, *calls, during=None):
    """A built-in session whose run makes ``calls`` with the real edit/write
    tools and a real shell; ``during(call name)`` runs inside each call."""
    llm = _ScriptedLLM([*[_tool_calls(c) for c in calls], _reply("done"),
                        _reply("nothing to record")])
    session, tools, loop = _rig(tmp_path, llm, enabled=False)
    real = {"edit": EditTool(str(tmp_path)), "write": WriteTool(str(tmp_path))}

    def execute(tool, args):
        if tool in real:
            out = real[tool].execute(**args)
            assert not out.content.startswith("Error"), out.content
        elif tool == "shell":
            subprocess.run(["sh", "-c", args["command"]], check=True, cwd=str(tmp_path))
            out = ToolResult(content="")
        else:
            out = ToolResult(content="read")
        if during is not None:
            during(tool)
        return out

    tools.execute = execute
    return session, loop


def _last_line(tmp_path):
    with open(asks.asks_path(_orbital(tmp_path)), encoding="utf-8") as f:
        return f.read().rstrip("\n").split("\n")[-1]


# ---- the built-in agent ----

@pytest.mark.asyncio
async def test_a_bystander_never_claims_another_writers_ask(tmp_path):
    _seed_asks(tmp_path)
    session, loop = _loop(
        tmp_path, "a", ("t1", "read", {"path": "x"}),
        during=lambda _t: asks.open_ask(_orbital(tmp_path), "Ship on Tuesday?"))
    heard = []
    session.on_asks_changed = lambda: heard.append(1)
    await loop.run()
    assert _asked(session) == []
    assert heard  # the live views still refresh


@pytest.mark.asyncio
async def test_two_sessions_running_at_once_each_keep_their_own(tmp_path):
    """A notices B's ask before B does: A's batch ends first."""
    _seed_asks(tmp_path)
    line = _last_line(tmp_path)
    a, loop_a = _loop(tmp_path, "a", ("t1", "read", {"path": "x"}), ("t2", "read", {"path": "y"}))
    a_loop_running = asyncio.Event()
    b_wrote = asyncio.Event()
    main = asyncio.get_running_loop()

    def b_during(_tool):
        main.call_soon_threadsafe(b_wrote.set)
        # B's own batch ends only after A finished its whole run.
        asyncio.run_coroutine_threadsafe(a_done.wait(), main).result(5)

    a_done = asyncio.Event()
    b, loop_b = _loop(tmp_path, "b", ("t1", "edit", {
        "path": ASKS, "old_text": line, "new_text": line + "\n- open Ship on Tuesday?"}),
        during=b_during)

    real_a = loop_a._tool_registry.execute

    def a_execute(tool, args):
        main.call_soon_threadsafe(a_loop_running.set)
        asyncio.run_coroutine_threadsafe(b_wrote.wait(), main).result(5)
        return real_a(tool, args)

    loop_a._tool_registry.execute = a_execute

    async def run_a():
        await loop_a.run()
        a_done.set()

    async def run_b():
        await a_loop_running.wait()
        await loop_b.run()

    await asyncio.wait_for(asyncio.gather(run_a(), run_b()), 20)
    assert _asked(a) == []
    assert _asked(b) == ["Ship on Tuesday?"]


@pytest.mark.asyncio
@pytest.mark.parametrize("calls", [
    [("t1", "write", {"path": ASKS, "content": "- open Ship on Tuesday?\n"})],
    [("t1", "shell", {"command": "cat >> orbital/ASKS.md <<'EOF'\n- open due:2026-12-30 Ship on "
                                 "Tuesday?\n  why it matters\n  options: Yes | No\nEOF"})],
    [("t1", "shell", {"command": "cd orbital && printf '%s\\n' \"- open Ship on Tuesday?\" >> ASKS.md"})],
    [("t1", "write", {"path": "add.sh", "content": "echo '- open Ship on Tuesday?' >> orbital/ASKS.md\n"}),
     ("t2", "shell", {"command": "sh add.sh"})],
    [("t1", "write", {"path": "orbital/PROJECT_STATE.md", "content": "- [user] Ship on Tuesday?\n"})],
], ids=["write", "heredoc", "printf", "script", "legacy-flag"])
async def test_every_way_the_session_itself_writes_one_counts(tmp_path, calls):
    session, loop = _loop(tmp_path, "a", *calls)
    await loop.run()
    assert _asked(session) == ["Ship on Tuesday?"]


@pytest.mark.asyncio
async def test_quoting_anothers_ask_does_not_claim_it(tmp_path):
    """A appends below the other session's line, so its edit and its shell
    command both carry that line's text."""
    _seed_asks(tmp_path)
    calls = [("t1", "read", {"path": "x"}), ("t2", "edit", {}), ("t3", "shell", {})]

    def during(tool):
        if tool == "read":
            asks.open_ask(_orbital(tmp_path), "Theirs: ship on Tuesday?")

    session, loop = _loop(tmp_path, "a", *calls, during=during)
    real = loop._tool_registry.execute

    def execute(tool, args):
        line = _last_line(tmp_path)
        if tool == "edit":
            args = {"path": ASKS, "old_text": line, "new_text": line + "\n- open Mine"}
        return real(tool, args)

    loop._tool_registry.execute = execute
    # The shell call the model makes quotes the other session's ask.
    calls[2][2]["command"] = "grep 'Theirs: ship on Tuesday?' orbital/ASKS.md"
    loop._provider = _ScriptedLLM([_tool_calls(c) for c in calls] + [_reply("done")])
    await loop.run()
    assert _asked(session) == ["Mine"]


@pytest.mark.asyncio
async def test_a_call_the_user_approved_between_runs_counts(tmp_path):
    session, loop = _loop(tmp_path, "a", ("t1", "read", {"path": "x"}))
    await loop.run()
    tool = WriteTool(str(tmp_path))
    args = {"path": ASKS, "content": "- open Ship on Tuesday?\n"}
    with loop.running_approved_call("write", args):
        await asyncio.to_thread(tool.execute, **args)
    loop._provider = _ScriptedLLM([_reply("done")])
    await loop.run()
    assert _asked(session) == ["Ship on Tuesday?"]


# ---- pinned workers ----

def _pinned(mgr, tmp_path, sid):
    from agent_os.agent.session import Session, persist_user_row
    from agent_os.daemon_v2.agent_manager import ProjectHandle
    from unittest.mock import MagicMock
    session = Session.new(sid, str(tmp_path))
    session.pinned_target = wmr.HANDLE
    persist_user_row(session, "go")
    mgr._handles[make_session_key(wmr.PROJECT, sid)] = ProjectHandle(
        session=session, loop=MagicMock(), provider=MagicMock(), registry=MagicMock(),
        context_manager=MagicMock(), interceptor=None, task=None)
    mgr.note_worker_asks_baseline(wmr.PROJECT, sid, str(tmp_path))
    return session


async def _ends(mgr, sid):
    await mgr.inject_system_message(wmr.PROJECT, "[Sub-agent] codex completed. Summary: Done.",
                                    session_id=sid, meta=wmr._completed_meta())
    await wmr._settle(mgr)


SHAPES = {
    "bash": {"command": "cat >> orbital/ASKS.md <<'EOF'\n" + "x" * 1500 + "\n- open Ship on Tuesday?\nEOF"},
    "edit": {"file_path": "/p/orbital/ASKS.md", "old_string": "- done", "new_string": "- done\n- open Ship on Tuesday?"},
    "write": {"file_path": "/p/orbital/ASKS.md", "content": "# Asks\n- open Ship on Tuesday?\n"},
    "codex": {"changes": [{"path": "/p/orbital/ASKS.md", "kind": {"type": "update"},
                           "diff": "@@ -1 +1,2 @@\n - done\n+- open Ship on Tuesday?\n"}]},
    "patch": {"input": "*** Update File: orbital/ASKS.md\n+- open Ship on Tuesday?\n"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("args", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("written_before_the_event", [False, True])
async def test_two_pinned_sessions_only_the_writer_gets_the_ask(
        tmp_path, args, written_before_the_event):
    _seed_asks(tmp_path)
    mgr, _sub = wmr._manager(tmp_path)
    a, b = _pinned(mgr, tmp_path, "sess-a"), _pinned(mgr, tmp_path, "sess-b")
    heard = []
    a.on_asks_changed = lambda: heard.append(1)
    mgr._note_worker_ask_call(wmr.PROJECT, "sess-a", {"command": "cat orbital/ASKS.md"})
    if not written_before_the_event:
        mgr._note_worker_ask_call(wmr.PROJECT, "sess-b", args)
    asks.open_ask(_orbital(tmp_path), "Ship on Tuesday?")
    if written_before_the_event:
        mgr._note_worker_ask_call(wmr.PROJECT, "sess-b", args)
    # A's next tool result comes in, and A ends first; then it quotes the line.
    mgr._note_worker_ask_call(wmr.PROJECT, "sess-a", None)
    mgr._note_worker_ask_call(wmr.PROJECT, "sess-a", args)
    await _ends(mgr, "sess-a")
    await _ends(mgr, "sess-b")
    assert _asked(a) == [] and heard
    assert _asked(b) == ["Ship on Tuesday?"]


@pytest.mark.asyncio
async def test_a_send_behind_the_running_turn_keeps_what_it_wrote(tmp_path):
    _seed_asks(tmp_path)
    mgr, _sub = wmr._manager(tmp_path)
    session = _pinned(mgr, tmp_path, "sess-a")
    mgr._note_worker_ask_call(wmr.PROJECT, "sess-a", SHAPES["edit"])
    asks.open_ask(_orbital(tmp_path), "Ship on Tuesday?")
    mgr.note_worker_asks_baseline(wmr.PROJECT, "sess-a", str(tmp_path))
    await _ends(mgr, "sess-a")
    assert _asked(session) == ["Ship on Tuesday?"]


@pytest.mark.asyncio
async def test_the_workers_stream_reports_full_arguments_per_session():
    """The transcript row is cut at 1,000 characters; the evidence is not."""
    from tests.unit.test_process_manager_turn_boundary import _Adapter, _Transcript
    from agent_os.agent.adapters.base import OutputChunk
    from unittest.mock import MagicMock
    pm = ProcessManager(MagicMock(), MagicMock())
    heard = []
    pm.on_worker_tool = lambda *a: heard.append(a)
    long = SHAPES["bash"]
    await pm.start("p", "claude-code", _Adapter([
        OutputChunk(text="", chunk_type="tool_activity", timestamp="", metadata={
            "tool_name": "Bash", "tool_id": "1", "tool_input": long}),
        OutputChunk(text="", chunk_type="tool_result", timestamp="", metadata={
            "tool_id": "1", "content": "ok"}),
    ]), _Transcript(), session_id="s1")
    for _ in range(20):
        await asyncio.sleep(0)
    assert heard[:2] == [("p", "s1", long), ("p", "s1", None)]


@pytest.mark.asyncio
async def test_an_ask_from_the_memory_record_belongs_to_the_recorded_session(tmp_path):
    """Both record forms of a fork: applied from the reply, and the fork's own
    edits heard through ``on_write``."""
    _seed_asks(tmp_path)
    mgr, _sub = wmr._manager(tmp_path)
    a, b = _pinned(mgr, tmp_path, "sess-a"), _pinned(mgr, tmp_path, "sess-b")
    token = asks.bind_author(mgr._worker_ask_authors[(wmr.PROJECT, "sess-a")])
    try:
        line = _last_line(tmp_path)
        await asyncio.to_thread(
            record_reply._write, str(tmp_path), ASKS, line + "\n- open From the record\n", {"kind": "orbital"})
    finally:
        asks.unbind_author(token)
    await mgr._after_fork_record(wmr.PROJECT, "sess-b", str(tmp_path), goals_draft=False)
    await mgr._after_fork_record(wmr.PROJECT, "sess-a", str(tmp_path), goals_draft=False)
    assert _asked(a) == ["From the record"] and _asked(b) == []
