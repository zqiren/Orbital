# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1130 item 4: an automation's record turn replaces what its previous run
wrote.

Decidable from data the daemon stamps: a PROJECT_STATE entry written by a
run that an automation (trigger) started carries ``trigger:<id>`` in its mem
comment. The record turn of the same trigger's next run names those entries
and asks the agent to replace them instead of adding another dated reading.
No wording is inferred.
"""

from __future__ import annotations

import json
import os

import pytest

from agent_os.agent import memory_entries as M
from agent_os.agent import state_blocks
from agent_os.agent.context import ContextManager
from agent_os.agent.loop import AgentLoop, build_memory_record_text
from agent_os.agent.prompt_builder import Autonomy, PromptContext
from agent_os.agent.providers.types import LLMResponse, StreamChunk, TokenUsage
from agent_os.agent.session import Session, persist_user_row
from agent_os.agent.tools.base import ToolResult
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.write import WriteTool

TODAY = "2026-11-30"


def _seed(ws: str, state: str) -> str:
    orb = os.path.join(ws, "orbital")
    os.makedirs(os.path.join(orb, "instructions"), exist_ok=True)
    files = {"PROJECT_STATE.md": state, "DECISIONS.md": "# Decisions\n- Vite\n",
             "LESSONS.md": "# Lessons\n- grep first\n", "INDEX.md": "# Index\n- docs/ — notes\n"}
    for name, text in files.items():
        with open(os.path.join(orb, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    with open(os.path.join(orb, "instructions", "project_goals.md"), "w", encoding="utf-8") as fh:
        fh.write("# Goals\nWatch the competitors.\n")
    return os.path.join(orb, "PROJECT_STATE.md")


def _fields(text: str) -> dict[str, dict]:
    return {b.content_lines[0]: b.fields for b in state_blocks.parse(text)[1]}


# ---------------------------------------------------------------------------
# the stamp
# ---------------------------------------------------------------------------

def test_entries_a_triggered_run_writes_carry_its_trigger_id(tmp_path):
    ws = str(tmp_path)
    path = _seed(ws, "## Now\n- focus: launch\n  <!--mem id:a1 created:2026-11-01 touched:2026-11-01-->\n")
    token = M.bind_writer(trigger_id="trg_5fa48552")
    try:
        merged, _ = M.process_on_write(
            ws, path, M.FORMAT_HEADERS["state"] + "\n## Now\n- focus: launch\n"
            "- competitor scan 11-30: two new launches\n", today=TODAY)
    finally:
        M.unbind_writer(token)
    f = _fields(merged)
    assert f["- competitor scan 11-30: two new launches"]["trigger"] == "trg_5fa48552"
    assert "trigger" not in f["- focus: launch"]               # not written by this run
    assert "trigger:trg_5fa48552" in merged
    # a write with no automation behind it stamps nothing
    merged2, _ = M.process_on_write(ws, path, merged + "- user note\n", today=TODAY)
    assert "trigger" not in _fields(merged2)["- user note"]
    assert _fields(merged2)["- competitor scan 11-30: two new launches"]["trigger"] == "trg_5fa48552"


# ---------------------------------------------------------------------------
# the record row
# ---------------------------------------------------------------------------

STATE = (
    "## Now\n"
    "- competitor scan 11-27: nothing new\n"
    "  <!--mem id:c27 created:2026-11-27 touched:2026-11-27 trigger:trg_scan-->\n"
    "- competitor scan 11-24: one launch\n"
    "  <!--mem id:c24 created:2026-11-24 touched:2026-11-24 trigger:trg_scan-->\n"
    "- telemetry 11-29: 41 installs\n"
    "  <!--mem id:t29 created:2026-11-29 touched:2026-11-29 trigger:trg_tele-->\n"
    "- focus: launch\n"
    "  <!--mem id:a1 created:2026-11-01 touched:2026-11-01-->\n"
)


def test_the_record_row_names_this_triggers_entries_and_asks_to_replace_them(tmp_path):
    ws = str(tmp_path)
    _seed(ws, STATE)
    text = build_memory_record_text(ws, [], [], trigger_id="trg_scan")
    assert "- competitor scan 11-27: nothing new\n" in text.split("--- orbital/PROJECT_STATE.md")[0]
    assert "- competitor scan 11-24: one launch\n" in text.split("--- orbital/PROJECT_STATE.md")[0]
    head = text.split("--- orbital/PROJECT_STATE.md")[0]
    assert "telemetry" not in head and "focus: launch" not in head
    assert "automation" in head and "replace" in head.lower()
    # without a trigger, or with one that wrote nothing, the row is as before
    plain = build_memory_record_text(ws, [], [])
    assert build_memory_record_text(ws, [], [], trigger_id="trg_none") == plain
    assert "automation" not in plain


# ---------------------------------------------------------------------------
# end to end: two fires of one automation, through the real loop and tools
# ---------------------------------------------------------------------------

class _PB:
    def build(self, context):
        return ("cached-system-prefix", "semi-stable-suffix", "dynamic-runtime")


_USAGE = TokenUsage(input_tokens=10, output_tokens=5)


def _reply(text):
    return [StreamChunk(text=text), StreamChunk(is_final=True, usage=_USAGE, finish_reason="stop")]


def _call(name, args, cid="tc1"):
    return [StreamChunk(tool_calls_delta=[{"index": 0, "id": cid, "type": "function",
                                           "function": {"name": name, "arguments": json.dumps(args)}}]),
            StreamChunk(is_final=True, usage=_USAGE, finish_reason="tool_calls")]


class _LLM:
    provider, model, sdk = "test", "test-model", "openai"

    def __init__(self, script):
        self.script, self.sent = script, []

    async def stream(self, messages, tools=None):
        self.sent.append([dict(m) for m in messages])
        for chunk in self.script[min(len(self.sent) - 1, len(self.script) - 1)]:
            yield chunk

    async def complete(self, messages, tools=None):
        return LLMResponse(raw_message={"role": "assistant", "content": "x"}, text="x",
                           tool_calls=[], usage=_USAGE)


class _Tools:
    def __init__(self, ws):
        self._t = {"edit": EditTool(ws), "write": WriteTool(ws)}

    def schemas(self):
        return [{"type": "function", "function": {"name": n, "description": n,
                 "parameters": {"type": "object", "properties": {}}}} for n in ("read", "edit", "write")]

    def tool_names(self):
        return ["read", "edit", "write"]

    def is_async(self, name):
        return False

    def reset_run_state(self):
        pass

    def execute(self, name, arguments):
        tool = self._t.get(name)
        return tool.execute(**arguments) if tool else ToolResult(content="ok")


def _loop(ws, llm, *, trigger_id=None, sid="sess-trg-0001"):
    session = Session.new(sid, ws)
    ctx = PromptContext(workspace=ws, model="m", autonomy=Autonomy.HANDS_OFF, enabled_agents=[],
                        tool_names=["read", "edit", "write"], os_type="linux",
                        datetime_now="2026-01-01T00:00:00", context_usage_pct=0.0)
    cm = ContextManager(session, _PB(), ctx, model_context_limit=200_000)
    loop = AgentLoop(session, llm, _Tools(ws), cm, project_dir=ws, max_iterations=10)
    loop.trigger_id = trigger_id
    return session, loop


def _memory_row(session):
    return [m for m in session.get_messages()
            if (m.get("_meta") or {}).get("event") == "memory_record"][-1]["content"]


@pytest.mark.asyncio
async def test_the_next_fire_replaces_the_previous_fires_entry(tmp_path):
    ws = str(tmp_path)
    path = _seed(ws, "## Now\n- focus: launch\n  <!--mem id:a1 created:2026-11-01 touched:2026-11-01-->\n")

    # fire 1: the record turn adds a dated reading
    llm = _LLM([_reply("Scan done."),
                _call("edit", {"path": "orbital/PROJECT_STATE.md", "old_text": "- focus: launch",
                               "new_text": "- focus: launch\n- competitor scan 11-27: nothing new"}),
                _reply("recorded")])
    session, loop = _loop(ws, llm, trigger_id="trg_scan", sid="sess-trg-0001")
    persist_user_row(session, "[Triggered by schedule 'scan']\n\nScan.")
    await loop.run()
    state = open(path, encoding="utf-8").read()
    assert _fields(state)["- competitor scan 11-27: nothing new"]["trigger"] == "trg_scan"
    assert "automation" not in _memory_row(session).split("--- orbital/PROJECT_STATE.md")[0]

    # a user follow-up in that same session is not the automation's run
    llm.script = [_reply("Sure."), _call("edit", {"path": "orbital/PROJECT_STATE.md",
                                                  "old_text": "- focus: launch",
                                                  "new_text": "- focus: launch page"}), _reply("ok")]
    llm.sent.clear()
    persist_user_row(session, "also note the launch page")
    await loop.run()
    state = open(path, encoding="utf-8").read()
    assert "trigger" not in _fields(state)["- focus: launch page"]

    # fire 2 (a fresh session, same trigger): the row names fire 1's entry
    llm2 = _LLM([_reply("Scan done."),
                 _call("edit", {"path": "orbital/PROJECT_STATE.md",
                                "old_text": "- competitor scan 11-27: nothing new",
                                "new_text": "- competitor scan 11-30: two new launches"}),
                 _reply("recorded")])
    session2, loop2 = _loop(ws, llm2, trigger_id="trg_scan", sid="sess-trg-0002")
    persist_user_row(session2, "[Triggered by schedule 'scan']\n\nScan.")
    await loop2.run()
    head = _memory_row(session2).split("--- orbital/PROJECT_STATE.md")[0]
    assert "- competitor scan 11-27: nothing new" in head and "replace" in head.lower()
    state = open(path, encoding="utf-8").read()
    f = _fields(state)
    assert "- competitor scan 11-27: nothing new" not in f          # replaced, not added to
    assert f["- competitor scan 11-30: two new launches"]["trigger"] == "trg_scan"


# ---------------------------------------------------------------------------
# wiring: the trigger manager hands the id to start_agent, which sets it on
# the loop of a trigger-started (manager) session only
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_trigger_manager_passes_the_trigger_id():
    from unittest.mock import AsyncMock, MagicMock
    from tests.unit.test_triggers import _make_project_store
    from agent_os.daemon_v2.trigger_manager import TriggerManager

    triggers = [{"id": "trg_aaa", "name": "Scan", "type": "schedule", "enabled": True,
                 "schedule": {"cron": "0 7 * * *"}, "task": "Scan", "trigger_count": 0,
                 "last_triggered": None}]
    store, pid = _make_project_store(triggers=triggers)
    mgr = MagicMock()
    mgr.is_running = MagicMock(return_value=False)
    mgr.start_agent = AsyncMock()
    await TriggerManager(store, mgr)._fire_trigger(pid, "trg_aaa")
    assert mgr.start_agent.call_args.kwargs["trigger_id"] == "trg_aaa"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,expected", [("schedule", "trg_aaa"), (None, None)])
async def test_start_agent_sets_the_trigger_on_the_loop(tmp_path, source, expected):
    from unittest.mock import AsyncMock, MagicMock, patch
    from tests.unit.test_memory_session import _manager
    from agent_os.daemon_v2.models import AgentConfig

    mgr = _manager(tmp_path)
    config = AgentConfig(workspace=str(tmp_path), model="gpt-4", api_key="sk-test")
    with patch("agent_os.daemon_v2.agent_manager.LLMProvider"), \
         patch("agent_os.daemon_v2.agent_manager.ToolRegistry") as MockReg, \
         patch("agent_os.daemon_v2.agent_manager.PromptBuilder"), \
         patch("agent_os.daemon_v2.agent_manager.ContextManager"), \
         patch("agent_os.daemon_v2.agent_manager.AgentLoop") as MockLoop, \
         patch("agent_os.daemon_v2.agent_manager.AutonomyInterceptor"):
        reg = MagicMock()
        reg.tool_names.return_value = ["read", "write", "edit"]
        MockReg.return_value = reg
        loop = MagicMock()
        loop.run = AsyncMock()
        loop.trigger_id = None
        MockLoop.return_value = loop
        await mgr.start_agent("p1", config, initial_message="go", trigger_source=source,
                              trigger_name="Scan" if source else None, trigger_id="trg_aaa")
    assert loop.trigger_id == expected
