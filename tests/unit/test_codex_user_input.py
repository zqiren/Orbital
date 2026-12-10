# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Codex asks its user in two server requests; both become the one form.

``item/tool/requestUserInput`` (questions with id, header, question,
options {label, description}, isOther, isSecret; the reply is
``{"answers": {question id: {"answers": [string]}}}``) and
``mcpServer/elicitation/request`` (an MCP server's form or URL elicitation;
the reply is ``{"action", "content"}``). Shapes from
``codex app-server generate-json-schema`` (codex-cli 0.157.1). Before, both
hit the unknown-surface branch: -32601 plus an error in chat.
"""

from __future__ import annotations

import pytest

from agent_os.agent.prompt_builder import Autonomy
from tests.unit.test_codex_transport import _drain, _wired

USER_INPUT = {"jsonrpc": "2.0", "id": 11, "method": "item/tool/requestUserInput", "params": {
    "threadId": "T1", "turnId": "U1", "itemId": "call_Q", "isBlocking": True,
    "questions": [
        {"id": "stack", "header": "Stack", "question": "Which stack?", "isOther": True,
         "options": [{"label": "React", "description": "SPA"},
                     {"label": "Svelte", "description": "Smaller"}]},
        {"id": "token", "header": "Token", "question": "API token?", "isSecret": True},
        {"id": "name", "header": "Name", "question": "Project name?"},
    ]}}

ELICIT = {"jsonrpc": "2.0", "id": 12, "method": "mcpServer/elicitation/request", "params": {
    "serverName": "github", "threadId": "T1", "turnId": "U1",
    "message": "Pick a repo", "mode": "form",
    "requestedSchema": {"type": "object", "required": ["repo"], "properties": {
        "repo": {"type": "string", "title": "Repository", "enum": ["a/x", "b/y"]},
        "private": {"type": "boolean", "title": "Private?"}}}}}


@pytest.mark.parametrize("mode", ["read-only", "workspace", "auto-review", "full", None])
async def test_request_user_input_is_a_form_under_every_permission_mode(mode):
    t, stdin = _wired(permission_mode=mode)
    await t._route_server_message(dict(USER_INPUT))
    [event] = _drain(t)
    assert event.event_type == "interaction_required"
    assert stdin.frames == []  # waits for the answer; nothing auto-picked
    form = event.data["form"]
    assert form["title"] == ""
    assert form["fields"] == [
        {"id": "stack", "label": "Which stack?", "header": "Stack", "type": "choice",
         "required": True, "other": True,
         "options": [{"id": "React", "label": "React", "description": "SPA"},
                     {"id": "Svelte", "label": "Svelte", "description": "Smaller"}]},
        {"id": "token", "label": "API token?", "header": "Token", "type": "secret", "required": True},
        {"id": "name", "label": "Project name?", "header": "Name", "type": "text", "required": True},
    ]
    assert event.data["interaction_id"] in t._pending_interactions


async def test_request_user_input_answers_go_back_by_question_id():
    t, stdin = _wired()
    await t._route_server_message(dict(USER_INPUT))
    iid = _drain(t)[0].data["interaction_id"]
    with pytest.raises(ValueError, match="API token"):
        await t.respond_to_interaction(iid, answers={"stack": "React", "name": "x"})
    assert stdin.frames == []
    await t.respond_to_interaction(iid, answers={
        "stack": "Vue, actually", "token": "s3cret", "name": "orbit"})
    assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 11, "result": {"answers": {
        "stack": {"answers": ["Vue, actually"]},
        "token": {"answers": ["s3cret"]},
        "name": {"answers": ["orbit"]}}}}
    assert t._pending_interactions == {}


async def test_declining_request_user_input_answers_nothing():
    t, stdin = _wired()
    await t._route_server_message(dict(USER_INPUT))
    iid = _drain(t)[0].data["interaction_id"]
    await t.respond_to_interaction(iid, accepted=False)
    assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 11, "result": {"answers": {}}}


async def test_mcp_elicitation_form_accepts_with_content():
    t, stdin = _wired()
    await t._route_server_message(dict(ELICIT))
    [event] = _drain(t)
    form = event.data["form"]
    assert form["title"] == "Pick a repo"
    assert [f["id"] for f in form["fields"]] == ["repo", "private"]
    assert form["fields"][0]["options"] == [{"id": "a/x", "label": "a/x"}, {"id": "b/y", "label": "b/y"}]
    await t.respond_to_interaction(event.data["interaction_id"],
                                   answers={"repo": "b/y", "private": True})
    assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 12, "result": {
        "action": "accept", "content": {"repo": "b/y", "private": True}}}


async def test_mcp_elicitation_decline_and_url_mode():
    t, stdin = _wired()
    await t._route_server_message(dict(ELICIT))
    iid = _drain(t)[0].data["interaction_id"]
    await t.respond_to_interaction(iid, accepted=False)
    assert stdin.frames[-1]["result"] == {"action": "decline"}

    url = {"jsonrpc": "2.0", "id": 13, "method": "mcpServer/elicitation/request", "params": {
        "serverName": "linear", "threadId": "T1", "turnId": None, "mode": "url",
        "message": "Authorize Linear", "url": "https://linear.app/oauth", "elicitationId": "e1"}}
    await t._route_server_message(url)
    [event] = _drain(t)
    assert event.data["form"] == {"title": "Authorize Linear", "fields": [],
                                  "url": "https://linear.app/oauth"}
    await t.respond_to_interaction(event.data["interaction_id"])
    assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 13, "result": {"action": "accept"}}


async def test_an_elicitation_mode_orbital_cannot_draw_is_declined_at_once():
    t, stdin = _wired()
    await t._route_server_message({"jsonrpc": "2.0", "id": 14,
        "method": "mcpServer/elicitation/request", "params": {
            "serverName": "s", "threadId": "T1", "mode": "openai/form",
            "message": "m", "requestedSchema": {}}})
    assert _drain(t) == []
    assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 14, "result": {"action": "decline"}}


async def test_stop_cancels_an_open_question():
    t, stdin = _wired()
    await t._route_server_message(dict(ELICIT))
    _drain(t)
    await t.stop()
    assert {"jsonrpc": "2.0", "id": 12, "result": {"action": "cancel"}} in stdin.frames
    assert t._pending_interactions == {}
