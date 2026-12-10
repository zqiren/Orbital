# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Claude Code's AskUserQuestion is a question, not a permission.

It reaches ``can_use_tool`` like any tool. Before this it was decided by the
autonomy filter (hands-off allowed it with no answers, so the user never saw
it) or drawn as an allow/deny card with no way to choose. Now it is
recognised first, always becomes the one form (``user_form``), and the
answers go back the way the Agent SDK documents: allow, with an updated
input carrying ``questions`` and ``answers`` keyed by question text, a
multi-select's labels joined with ", ".
"""

from __future__ import annotations

import asyncio

import pytest
from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

from agent_os.agent.transports.sdk_transport import SDKTransport

QUESTIONS = {"questions": [
    {"question": "How should I format the output?", "header": "Format",
     "options": [{"label": "Summary", "description": "Brief overview"},
                 {"label": "Detailed", "description": "Full explanation"}],
     "multiSelect": False},
    {"question": "Which sections should I include?", "header": "Sections",
     "options": [{"label": "Introduction", "description": "Opening context"},
                 {"label": "Conclusion", "description": "Final summary"}],
     "multiSelect": True},
]}


async def _ask(transport, tool_input=QUESTIONS):
    task = asyncio.create_task(
        transport._handle_permission("AskUserQuestion", tool_input, None))
    event = await asyncio.wait_for(transport._event_queue.get(), timeout=2)
    return task, event


@pytest.mark.parametrize("mode", ["bypassPermissions", "auto", "acceptEdits", "plan",
                                  "default", None])
async def test_the_question_becomes_a_form_under_every_permission_mode(mode):
    # Claude Code itself calls can_use_tool for AskUserQuestion even under
    # Bypass Permissions (live 2026-12-09); the transport always shows it.
    transport = SDKTransport(permission_mode=mode)
    transport.permission_mode = mode
    task, event = await _ask(transport)
    assert event.event_type == "interaction_required"
    assert transport._pending_approvals == {}
    form = event.data["form"]
    assert form["title"] == ""
    assert form["fields"] == [
        {"id": "q0", "label": "How should I format the output?", "header": "Format",
         "type": "choice", "required": True, "other": True,
         "options": [{"id": "Summary", "label": "Summary", "description": "Brief overview"},
                     {"id": "Detailed", "label": "Detailed", "description": "Full explanation"}]},
        {"id": "q1", "label": "Which sections should I include?", "header": "Sections",
         "type": "multi", "required": True, "other": True,
         "options": [{"id": "Introduction", "label": "Introduction", "description": "Opening context"},
                     {"id": "Conclusion", "label": "Conclusion", "description": "Final summary"}]},
    ]
    assert event.data["kind"] == "question"
    iid = event.data["interaction_id"]
    assert iid in transport._pending_interactions
    assert not task.done()
    task.cancel()


async def test_answers_go_back_keyed_by_question_text():
    transport = SDKTransport(permission_mode="bypassPermissions")
    task, event = await _ask(transport)
    await transport.respond_to_interaction(event.data["interaction_id"], answers={
        "q0": "Summary", "q1": ["Introduction", "Conclusion"]})
    result = await asyncio.wait_for(task, timeout=2)
    assert isinstance(result, PermissionResultAllow)
    assert result.updated_input == {
        "questions": QUESTIONS["questions"],
        "answers": {"How should I format the output?": "Summary",
                    "Which sections should I include?": "Introduction, Conclusion"},
    }
    assert transport._pending_interactions == {}


async def test_typed_other_text_is_the_answer():
    transport = SDKTransport()
    task, event = await _ask(transport)
    await transport.respond_to_interaction(event.data["interaction_id"], answers={
        "q0": "A table, please", "q1": ["Conclusion", "Appendix"]})
    result = await asyncio.wait_for(task, timeout=2)
    assert result.updated_input["answers"] == {
        "How should I format the output?": "A table, please",
        "Which sections should I include?": "Conclusion, Appendix"}


async def test_a_partial_answer_is_refused_and_the_question_stays_open():
    transport = SDKTransport()
    task, event = await _ask(transport)
    iid = event.data["interaction_id"]
    with pytest.raises(ValueError, match="Which sections"):
        await transport.respond_to_interaction(iid, selection={"q0": "Detailed"})
    assert not task.done() and iid in transport._pending_interactions
    # The management agent may name a field by its question text.
    await transport.respond_to_interaction(iid, selection={
        "q0": "Detailed", "Which sections should I include?": ["Introduction"]})
    result = await asyncio.wait_for(task, timeout=2)
    assert result.updated_input["answers"]["Which sections should I include?"] == "Introduction"


async def test_declining_denies_the_tool_with_a_reason():
    transport = SDKTransport()
    task, event = await _ask(transport)
    await transport.respond_to_interaction(event.data["interaction_id"], accepted=False)
    result = await asyncio.wait_for(task, timeout=2)
    assert isinstance(result, PermissionResultDeny)
    assert "declined" in result.message


async def test_stop_releases_an_open_question():
    transport = SDKTransport()
    task, event = await _ask(transport)
    await transport.stop()
    result = await asyncio.wait_for(task, timeout=2)
    assert isinstance(result, PermissionResultDeny)
    assert transport._pending_interactions == {}


async def test_other_tools_the_mode_asks_for_reach_the_card():
    # Orbital never answers a permission for the user (2026-12-09): what
    # Claude Code's own mode asks is a permission card.
    transport = SDKTransport(permission_mode="default")
    task = asyncio.create_task(transport._handle_permission("Bash", {"command": "ls"}, None))
    event = await asyncio.wait_for(transport._event_queue.get(), timeout=2)
    assert event.event_type == "permission_request"
    await transport.respond_to_permission(event.data["request_id"], True)
    assert isinstance(await task, PermissionResultAllow)
