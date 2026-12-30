# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the typed official-SDK ACP transport."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from acp import RequestError
from acp.schema import (
    AgentCapabilities,
    ConfigOptionUpdate,
    InitializeResponse,
    NewSessionResponse,
    PermissionOption,
    SessionCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    ToolCallUpdate,
)
from unittest.mock import AsyncMock

from agent_os.agent.transports.acp_sdk_transport import (
    ACPSDKTransport,
    _interaction_response,
)
from agent_os.agents.permission_modes import parse_spec

# An agent whose own list has a never-ask mode, picked into its asking mode:
# its permission requests reach the card (2026-12-09; was permission_mode="ask").
ASKS = dict(permission_mode="ask",
            mode_spec=parse_spec({"option": "approvals", "unattended": "yolo",
                                  "factory": "ask"}))

FIXTURE = Path(__file__).parents[1] / "fixtures" / "dummy_acp_sdk_agent.py"


async def _start(tmp_path: Path, **kwargs) -> ACPSDKTransport:
    transport = ACPSDKTransport(**kwargs)
    await transport.start(sys.executable, [str(FIXTURE)], str(tmp_path))
    return transport


def _drain(transport: ACPSDKTransport):
    events = []
    while not transport._event_queue.empty():
        events.append(transport._event_queue.get_nowait())
    return events


async def _next_event(transport: ACPSDKTransport, event_type: str):
    while True:
        event = await asyncio.wait_for(transport._event_queue.get(), timeout=5)
        if event.event_type == event_type:
            return event


def test_internal_flags_are_stripped_and_cursor_model_is_global():
    args, model = ACPSDKTransport._extract_internal_args(
        ["acp", "--model", "grok-4.5", "--orbital-permission-mode", "ask"]
    )
    assert args == ["--model", "grok-4.5", "acp"]
    assert model == "grok-4.5"


@pytest.mark.asyncio
async def test_cursor_cli_alias_is_not_resent_over_config_after_canonicalization():
    transport = ACPSDKTransport(model="cursor-grok-4.5-low")
    transport._session_id = "session-1"
    transport._connection = AsyncMock()
    response = NewSessionResponse(
        session_id="session-1",
        config_options=[
            SessionConfigOptionSelect(
                type="select",
                id="model",
                name="Model",
                current_value="grok-4.5[effort=high,fast=true]",
                options=[
                    SessionConfigSelectOption(
                        value="grok-4.5[effort=high,fast=true]", name="Grok 4.5 Fast"
                    )
                ],
            )
        ],
    )
    transport._remember_session_configuration(response)
    await transport._apply_desired_configuration(response)
    transport._connection.set_config_option.assert_not_awaited()
    assert (
        transport._effective_config_value("model")
        == "grok-4.5[effort=high,fast=true]"
    )


@pytest.mark.asyncio
async def test_missing_resume_session_falls_back_fresh_but_reports_reason(tmp_path):
    transport = ACPSDKTransport(resume_record={"session_id": "missing"})
    transport._workspace = str(tmp_path)
    transport._connection = AsyncMock()
    transport._connection.initialize.return_value = InitializeResponse(
        protocol_version=1,
        agent_capabilities=AgentCapabilities(
            load_session=True, session_capabilities=SessionCapabilities()
        ),
    )
    transport._connection.load_session.side_effect = RequestError.resource_not_found(
        "missing"
    )
    transport._connection.new_session.return_value = NewSessionResponse(
        session_id="fresh", config_options=[]
    )
    await transport._initialize_and_open_session()
    assert transport.session_id == "fresh"
    assert transport.resume_outcome == ("fresh", "resume_failed")
    assert transport._resume_session_id is None


@pytest.mark.asyncio
async def test_resume_refused_as_invalid_params_falls_back_fresh(tmp_path):
    """Spec 138: a session imported into a group project ran in another
    folder; MiniMax Code refuses session/resume for a different cwd with
    Invalid params ("Requested cwd does not match the persisted session
    workspace"). That is a refusal of THIS session, so the dispatch starts
    fresh (the recap carries the conversation) instead of failing."""
    transport = ACPSDKTransport(resume_record={"session_id": "elsewhere"})
    transport._workspace = str(tmp_path)
    transport._connection = AsyncMock()
    transport._connection.initialize.return_value = InitializeResponse(
        protocol_version=1,
        agent_capabilities=AgentCapabilities(
            load_session=True, session_capabilities=SessionCapabilities()
        ),
    )
    transport._connection.load_session.side_effect = RequestError.invalid_params(
        {"message": "Requested cwd does not match the persisted session workspace"}
    )
    transport._connection.new_session.return_value = NewSessionResponse(
        session_id="fresh", config_options=[]
    )
    await transport._initialize_and_open_session()
    assert transport.session_id == "fresh"
    assert transport.resume_outcome == ("fresh", "resume_failed")
    assert transport._resume_session_id is None


@pytest.mark.asyncio
async def test_generic_resume_error_fails_start_instead_of_claiming_fresh(tmp_path):
    transport = ACPSDKTransport(resume_record={"session_id": "existing"})
    transport._workspace = str(tmp_path)
    transport._connection = AsyncMock()
    transport._connection.initialize.return_value = InitializeResponse(
        protocol_version=1,
        agent_capabilities=AgentCapabilities(
            load_session=True, session_capabilities=SessionCapabilities()
        ),
    )
    transport._connection.load_session.side_effect = RequestError.auth_required()
    with pytest.raises(RequestError, match="Authentication required"):
        await transport._initialize_and_open_session()
    transport._connection.new_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_session_updates_do_not_emit_phantom_turn_chunks():
    transport = ACPSDKTransport()
    transport._session_id = "session-1"
    update = ConfigOptionUpdate(
        session_update="config_option_update",
        config_options=[
            SessionConfigOptionSelect(
                type="select",
                id="model",
                name="Model",
                current_value="grok-4.5",
                options=[SessionConfigSelectOption(value="grok-4.5", name="Grok")],
            )
        ],
    )
    await transport.session_update("session-1", update)
    assert transport._event_queue.empty()
    assert transport.session_config_options["model"]["currentValue"] == "grok-4.5"


@pytest.mark.asyncio
async def test_official_sdk_initialize_config_and_prompt_boundary(tmp_path):
    transport = await _start(tmp_path, model="grok-4.5", mode="plan")
    try:
        startup = _drain(transport)
        assert [event.event_type for event in startup] == ["thread_started"]
        assert transport.session_id == "dummy-session"
        assert transport.resume_outcome == ("fresh", None)
        assert transport.session_config_options["model"]["currentValue"] == "grok-4.5"

        await transport.dispatch("hello")
        message = await _next_event(transport, "message")
        boundary = await _next_event(transport, "turn_complete")
        assert "Echo: hello" in message.raw_text
        assert "model=grok-4.5" in message.raw_text
        assert boundary.data == {
            "cause": "success",
            "stop_reason": "end_turn",
            "session_id": "dummy-session",
            "model": "grok-4.5",
        }
    finally:
        await transport.stop()
    assert not transport.is_alive()


@pytest.mark.asyncio
async def test_provider_confirmed_resume_uses_advertised_resume(tmp_path):
    transport = await _start(
        tmp_path, resume_record={"session_id": "existing-session"}
    )
    try:
        assert transport.session_id == "existing-session"
        assert transport.resume_outcome == ("resumed", None)
        assert transport._resume_session_id == "existing-session"
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_orbitals_answer_selects_allow_once_not_persistent_grant(tmp_path):
    # An agent with no never-ask mode on its list (rule 5): Orbital answers.
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        result = await transport.send("permission")
        outcome = json.loads(result)
        assert outcome == {"outcome": {"optionId": "allow-once", "outcome": "selected"}}
        assert not transport._pending_approvals
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_orbitals_answer_never_falls_back_to_allow_always():
    transport = ACPSDKTransport()
    transport._orbital_answers = True   # the pill's "Allow all" is on
    response = await transport.request_permission(
        "session",
        ToolCallUpdate(tool_call_id="tool", title="Tool"),
        [
            PermissionOption(
                option_id="allow-always", name="Always", kind="allow_always"
            )
        ],
    )
    assert response.outcome.outcome == "cancelled"


@pytest.mark.asyncio
async def test_boolean_deny_never_falls_back_to_reject_always():
    transport = ACPSDKTransport(**ASKS)
    request = asyncio.create_task(
        transport.request_permission(
            "session",
            ToolCallUpdate(tool_call_id="tool", title="Tool"),
            [
                PermissionOption(
                    option_id="reject-always", name="Always reject", kind="reject_always"
                )
            ],
        )
    )
    event = await _next_event(transport, "permission_request")
    await transport.respond_to_permission(event.data["request_id"], False)
    response = await request
    assert response.outcome.outcome == "cancelled"


@pytest.mark.asyncio
async def test_ask_permission_blocks_until_selected_option(tmp_path):
    transport = await _start(tmp_path, **ASKS)
    _drain(transport)
    try:
        await transport.dispatch("permission")
        event = await _next_event(transport, "permission_request")
        assert event.data["tool_name"] == "Run command"
        assert [item["optionId"] for item in event.data["options"]] == [
            "allow-once",
            "allow-always",
            "reject-once",
        ]
        await transport.respond_to_permission_response(
            event.data["request_id"],
            approved=True,
            reply_text=None,
            temporary_allow_s=600,
            decision="allow-once",
        )
        message = await _next_event(transport, "message")
        assert "allow-once" in message.raw_text
        assert (await _next_event(transport, "turn_complete")).data["cause"] == "success"
    finally:
        await transport.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["cancel", "cancelled", "deny-stop"])
async def test_rich_permission_cancel_vocabulary_cancels_request(tmp_path, decision):
    transport = await _start(tmp_path, **ASKS)
    _drain(transport)
    try:
        await transport.dispatch("permission")
        event = await _next_event(transport, "permission_request")
        await transport.respond_to_permission_response(
            event.data["request_id"],
            approved=False,
            reply_text=None,
            temporary_allow_s=None,
            decision=decision,
        )
        message = await _next_event(transport, "message")
        assert '"outcome": "cancelled"' in message.raw_text
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_cursor_question_extension_is_provider_neutral_interaction(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("question")
        event = await _next_event(transport, "interaction_required")
        assert event.data["kind"] == "cursor/ask_question"
        assert event.data["questions"][0]["options"][1]["label"] == "简体中文"
        await transport.resolve_interaction(
            event.data["interaction_id"], selection={"language": "zh"}
        )
        message = await _next_event(transport, "message")
        assert "selectedOptionIds" in message.raw_text
        assert "zh" in message.raw_text
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_cursor_option_question_does_not_encode_text_as_option_id(tmp_path):
    """Text that names no option is not an answer to an option question: the
    answerer is told what is missing and the question stays open."""
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("question")
        event = await _next_event(transport, "interaction_required")
        iid = event.data["interaction_id"]
        with pytest.raises(ValueError, match="Language"):
            await transport.respond_to_interaction(iid, text="please choose Chinese")
        assert iid in transport._pending_interactions
        await transport.respond_to_interaction(iid, text="简体中文")
        message = await _next_event(transport, "message")
        assert json.loads(message.raw_text) == {"outcome": {"outcome": "answered", "answers": [
            {"questionId": "language", "selectedOptionIds": ["zh"]}]}}
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


def test_explicit_free_text_question_uses_text_answer_shape():
    data = {
        "kind": "cursor/ask_question",
        "params": {
            "questions": [
                {"id": "details", "prompt": "Details?", "answerType": "text"}
            ]
        },
    }
    assert _interaction_response(
        data, text="some guidance", selection=None, accepted=None
    ) == {
        "outcome": {
            "outcome": "answered",
            "answers": [{"questionId": "details", "text": "some guidance"}],
        }
    }


@pytest.mark.asyncio
async def test_cursor_selection_list_answers_the_one_question(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("question")
        event = await _next_event(transport, "interaction_required")
        assert event.data["form"] == {"title": "Choose a language", "fields": [{
            "id": "language", "label": "Language?", "required": True, "type": "choice",
            "options": [{"id": "en", "label": "English"}, {"id": "zh", "label": "简体中文"}]}]}
        await transport.respond_to_interaction(
            event.data["interaction_id"], selection=["zh"]
        )
        message = await _next_event(transport, "message")
        decoded = json.loads(message.raw_text)
        assert decoded["outcome"]["answers"] == [
            {"questionId": "language", "selectedOptionIds": ["zh"]}
        ]
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_cursor_plan_extension_accepts_exact_response(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("plan")
        event = await _next_event(transport, "interaction_required")
        assert event.data["kind"] == "cursor/create_plan"
        await transport.respond_to_interaction(
            event.data["interaction_id"],
            response={"outcome": {"outcome": "accepted"}},
        )
        message = await _next_event(transport, "message")
        assert "accepted" in message.raw_text
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


def test_plan_text_is_not_encoded_as_plan_uri_and_rejection_uses_reason():
    data = {"kind": "cursor/create_plan", "params": {}}
    accepted = _interaction_response(
        data, text="revise phase two", selection=None, accepted=None
    )
    assert accepted == {"outcome": {"outcome": "accepted"}}
    assert "planUri" not in accepted["outcome"]
    rejected = _interaction_response(
        data, text="scope is too broad", selection="reject", accepted=None
    )
    assert rejected == {
        "outcome": {"outcome": "rejected", "reason": "scope is too broad"}
    }


@pytest.mark.asyncio
async def test_multiple_agent_message_deltas_emit_one_complete_turn_message(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("multi-delta")
        message = await _next_event(transport, "message")
        boundary = await _next_event(transport, "turn_complete")
        assert message.raw_text == "first second third"
        assert message.data == {"text": "first second third", "complete": True}
        assert boundary.data["stop_reason"] == "end_turn"
        assert not any(event.event_type == "message" for event in _drain(transport))
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_cancel_reaches_genuine_cancelled_prompt_response(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("wait")
        await transport.cancel()
        boundary = await _next_event(transport, "turn_complete")
        assert boundary.data["stop_reason"] == "cancelled"
        assert boundary.data["cause"] == "interrupted"
    finally:
        await transport.stop()


# ---------------------------------------------------------------------------
# One form shape (2026-12-09): elicitation/create carries its whole schema.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_elicitation_form_carries_every_field_and_returns_every_answer(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("form")
        event = await _next_event(transport, "interaction_required")
        form = event.data["form"]
        assert form["title"] == "The agent has 3 questions."
        assert [(f["id"], f["type"], f["label"], f["required"]) for f in form["fields"]] == [
            ("db", "choice", "Which database?", True),
            ("targets", "multi", "Which platforms?", True),
            ("notes", "text", "Anything else?", False),
        ]
        assert form["fields"][1]["options"][2] == {"id": "web", "label": "Web"}
        iid = event.data["interaction_id"]
        # A partial answer is refused and leaves the form open.
        with pytest.raises(ValueError, match="Which platforms"):
            await transport.respond_to_interaction(iid, answers={"db": "pg"})
        await transport.respond_to_interaction(iid, answers={
            "db": "sqlite", "targets": ["ios", "web"], "notes": "离线优先"})
        message = await _next_event(transport, "message")
        assert json.loads(message.raw_text) == {"action": "accept", "content": {
            "db": "sqlite", "targets": ["ios", "web"], "notes": "离线优先"}}
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_declining_an_elicitation_is_the_protocols_decline(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("form")
        event = await _next_event(transport, "interaction_required")
        await transport.respond_to_interaction(event.data["interaction_id"], accepted=False)
        message = await _next_event(transport, "message")
        assert json.loads(message.raw_text) == {"action": "decline"}
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_url_elicitation_is_declared_and_shows_its_link(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("url")
        event = await _next_event(transport, "interaction_required")
        assert event.data["form"] == {"title": "Sign in to continue.", "fields": [],
                                      "url": "https://example.com/login"}
        await transport.respond_to_interaction(event.data["interaction_id"])
        message = await _next_event(transport, "message")
        assert json.loads(message.raw_text) == {"action": "accept"}
        await _next_event(transport, "turn_complete")
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_an_unknown_extension_request_is_method_not_found_not_a_card(tmp_path):
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("unknown-ext")
        message = await _next_event(transport, "message")
        assert message.raw_text == "refused -32601"
        assert transport._pending_interactions == {}
        events = _drain(transport)
        assert not [e for e in events if e.event_type == "interaction_required"]
    finally:
        await transport.stop()


@pytest.mark.asyncio
async def test_cursor_todos_are_the_workers_plan(tmp_path):
    """Cursor's update_todos (a request it does not wait on) is the worker's
    plan: one Plan row in its activity, its result the checklist."""
    transport = await _start(tmp_path)
    _drain(transport)
    try:
        await transport.dispatch("todos")
        plan = await _next_event(transport, "tool_result")
        assert plan.data["tool_name"] == "Plan"
        assert plan.data["tool_input"] == {"description": "1/2 · Write fix"}
        assert plan.data["content"] == "✓ Read code\n▸ Write fix"
        message = await _next_event(transport, "message")
        assert message.raw_text == "todos {}"
    finally:
        await transport.stop()


def test_a_diff_tool_result_shows_the_change_not_just_its_path():
    """The row's result is the change itself, as Codex file changes already
    show (a unified diff in the row's result text)."""
    from acp.schema import FileEditToolCallContent, ToolCallProgress
    from agent_os.agent.transports.acp_sdk_transport import _tool_call_output
    update = ToolCallProgress(
        session_update="tool_call_update", tool_call_id="e1", status="completed",
        content=[FileEditToolCallContent(type="diff", path="/w/config.toml",
                                         old_text='name = "demo"\nport = 8000\n',
                                         new_text='name = "demo"\nport = 8451\ndebug = true\n')])
    out = _tool_call_output(update)
    assert out.splitlines() == [
        "--- /w/config.toml", "+++ /w/config.toml", "@@ -1,2 +1,3 @@",
        ' name = "demo"', "-port = 8000", "+port = 8451", "+debug = true"]
    new_file = ToolCallProgress(
        session_update="tool_call_update", tool_call_id="e2", status="completed",
        content=[FileEditToolCallContent(type="diff", path="/w/new.txt", old_text=None,
                                         new_text="hello\n")])
    assert _tool_call_output(new_file).splitlines()[-1] == "+hello"


@pytest.mark.asyncio
async def test_usage_update_is_the_threads_reported_context():
    """ACP usage_update (used / size) was dropped. It is what spec 181's
    hand-off budget reads from Codex and Claude Code: the agent's own word on
    its window. No event: nothing in the chat shows a worker's window."""
    from acp.schema import UsageUpdate
    transport = ACPSDKTransport()
    transport._session_id = "s"
    transport._turn_open = True
    await transport.session_update("s", UsageUpdate(session_update="usage_update", used=1200, size=200000))
    assert transport.reported_context == (200000, 1200)
    assert transport._event_queue.empty()
    transport._turn_open = False
    await transport.session_update("s", UsageUpdate(session_update="usage_update", used=5000, size=200000))
    assert transport.reported_context == (200000, 5000)


# ── One-off questions (spec 236) ────────────────────────────────────────

REFUSED = {"outcome": {"optionId": "reject-once", "outcome": "selected"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{}, ASKS])
async def test_a_question_gets_no_at_once_to_what_the_agent_asks(tmp_path, kwargs):
    """Nobody is there to click. ``{}``: the agent would run on "Allow all"."""
    transport = await _start(tmp_path, ephemeral=True, **kwargs)
    try:
        for prompt in ("permission", "orbital-tool"):
            assert json.loads(await asyncio.wait_for(transport.send(prompt), 5)) == REFUSED
        for prompt in ("question", "plan"):
            assert json.loads(await asyncio.wait_for(transport.send(prompt), 5)) == {
                "outcome": {"outcome": "cancelled"}}
        assert json.loads(await asyncio.wait_for(transport.send("form"), 5)) == {"action": "cancel"}
        kinds = {e.event_type for e in _drain(transport)}
        assert not kinds & {"permission_request", "interaction_required"}
        assert not transport._pending_approvals and not transport._pending_interactions
    finally:
        await transport.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_today", ["allow all", "orbital's tool", "attached file", "orbital/ edit"])
async def test_the_no_comes_before_each_automatic_yes(tmp_path, allowed_today):
    path = str(tmp_path / "orbital" / "a.md")
    call = {
        "allow all": dict(title="Run command", kind="execute"),
        "orbital's tool": dict(title="mcp__orbital__dispatch"),
        "attached file": dict(title="Read", kind="read", raw_input={"path": path}),
        "orbital/ edit": dict(title="Edit", kind="edit", raw_input={"path": path}),
    }[allowed_today]
    yes = PermissionOption(option_id="allow-once", name="Allow", kind="allow_once")
    no = PermissionOption(option_id="reject-once", name="Reject", kind="reject_once")

    async def ask(options, **kwargs):
        t = ACPSDKTransport(orbital_dir=str(tmp_path / "orbital"), **kwargs)
        t._orbital_answers = allowed_today == "allow all"
        if allowed_today == "attached file":
            t.set_read_grants(lambda: {str(Path(path).resolve())})
        answer = await asyncio.wait_for(t.request_permission(
            "s", ToolCallUpdate(tool_call_id="t", **call), options), 5)
        return answer.model_dump(by_alias=True, exclude_none=True)

    assert (await ask([yes, no]))["outcome"]["optionId"] == "allow-once"      # a chat
    assert await ask([yes, no], ephemeral=True) == REFUSED
    assert await ask([yes], ephemeral=True) == {"outcome": {"outcome": "cancelled"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt, why", [
    ("raise:no such model", "no such model"),
    ('say-then-raise:{"a": 1}', "out of credit"),
    ("say:not in your region", "not in your region"),        # the vendor's refusal
    ('stop:cancelled:{"a": 1}', "cancelled"),
    ('stop:max_tokens:{"a": 1}', "max_tokens"),
    ('stop:max_turn_requests:{"a": 1}', "max_turn_requests"),
    ('stop:refusal:{"a": 1}', "refusal"),
])
async def test_only_a_completed_turn_is_an_answer(tmp_path, prompt, why):
    transport = await _start(tmp_path, refusal_patterns=[
        {"regex": "not in your region", "reason": "region"}])
    try:
        reply = await transport.send(prompt)
        assert reply.startswith("Error: ") and why in reply
        # What a chat sees of the turn's end is as before.
        [end] = [e for e in _drain(transport) if e.event_type == "turn_complete"]
        assert "error" not in end.data
        assert await transport.send('stop:end_turn:{"a": 1}') == '{"a": 1}'
    finally:
        await transport.stop()
