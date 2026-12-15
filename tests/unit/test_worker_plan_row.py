# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A worker's plan is one row in its activity, the same for every agent.

ACP ``plan`` updates (declared since the ACP transport landed, shown nowhere:
they became a ``status`` event nothing drew), Cursor's ``update_todos``,
Codex's ``turn/plan/updated`` and Claude Code's TodoWrite all feed the one
surface the worker's activity already has: a tool row. The plan row is named
Plan, says how far along it is and which step is current, and its result is
the checklist; each update rewrites the same row (same tool_call_id).
"""

from __future__ import annotations

from acp.schema import AgentPlanUpdate, PlanEntry

from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
from agent_os.agent.transports.plan_row import checklist, plan_row_event
from agent_os.agent.transports.sdk_transport import SDKTransport
from tests.unit.test_codex_transport import _drain, _wired

ENTRIES = [{"content": "Read the schema", "status": "completed"},
           {"content": "Ask the user", "status": "in_progress"},
           {"content": "Write the config", "status": "pending"}]


def test_the_plan_row():
    ev = plan_row_event(ENTRIES, "plan-1")
    assert ev.event_type == "tool_result"
    assert ev.data == {"tool_call_id": "plan-1", "tool_name": "Plan", "status": "completed",
                       "tool_input": {"description": "1/3 · Ask the user"},
                       "content": "✓ Read the schema\n▸ Ask the user\n○ Write the config",
                       "is_error": False,
                       # Spec 222 §5.2: the list itself, for the session row.
                       "plan_entries": [
                           {"content": "Read the schema", "status": "completed"},
                           {"content": "Ask the user", "status": "in_progress"},
                           {"content": "Write the config", "status": "pending"}]}
    assert checklist([]) == ""


async def test_acp_plan_updates_rewrite_one_row_per_turn():
    t = ACPSDKTransport()
    t._session_id = "s"
    t._turn_open = True
    t._turn_seq = 4
    update = AgentPlanUpdate(session_update="plan", entries=[
        PlanEntry(content=e["content"], priority="medium", status=e["status"]) for e in ENTRIES])
    ev = t._session_update_to_event(update)
    assert ev.event_type == "tool_result" and ev.data["tool_call_id"] == "plan-4"
    assert ev.data["content"].splitlines()[1] == "▸ Ask the user"


async def test_codex_turn_plan_is_the_plan_row():
    t, _stdin = _wired()
    await t._route_server_message({"jsonrpc": "2.0", "method": "turn/plan/updated", "params": {
        "threadId": "T1", "turnId": "U9", "explanation": None,
        "plan": [{"step": "Read the schema", "status": "completed"},
                 {"step": "Ask the user", "status": "inProgress"}]}})
    [ev] = _drain(t)
    assert ev.event_type == "tool_result"
    assert ev.data["tool_call_id"] == "plan-U9"
    assert ev.data["content"] == "✓ Read the schema\n▸ Ask the user"


def test_claude_code_todowrite_result_is_its_checklist():
    from claude_agent_sdk.types import AssistantMessage, ToolResultBlock, ToolUseBlock, UserMessage
    t = SDKTransport()
    todos = [{"content": "Read the schema", "status": "completed", "activeForm": "Reading"},
             {"content": "Ask the user", "status": "in_progress", "activeForm": "Asking"}]
    t._message_to_events(AssistantMessage(content=[ToolUseBlock(
        id="tw1", name="TodoWrite", input={"todos": todos})], model="m"))
    [ev] = t._message_to_events(UserMessage(content=[ToolResultBlock(
        tool_use_id="tw1", content="Todos have been modified successfully.", is_error=False)]))
    assert ev.event_type == "tool_result"
    assert ev.data["content"] == "✓ Read the schema\n▸ Ask the user"
