#!/usr/bin/env python3
"""Official-SDK ACP agent fixture for ACPSDKTransport tests."""

from __future__ import annotations

import asyncio
import json
import os

from acp import PROTOCOL_VERSION, RequestError, run_agent, text_block
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AvailableCommand,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    ElicitationFormSessionMode,
    ElicitationUrlSessionMode,
    Implementation,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    RequestPermissionResponse,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionResumeCapabilities,
    SetSessionConfigOptionResponse,
    ToolCallStart,
    ToolCallUpdate,
)


def _config_options(
    model: str = "cursor-small", mode: str = "agent", approvals: str = "ask"
) -> list[SessionConfigOptionSelect]:
    # A permission option the way Kimi / Copilot / MiniMax advertise one
    # (2026-12-09 per-agent modes). Its starting value is the env's, so a
    # test can stand in for a user who set the agent's own default.
    return [
        SessionConfigOptionSelect(
            type="select",
            id="model",
            name="Model",
            current_value=model,
            options=[
                SessionConfigSelectOption(value="cursor-small", name="Cursor Small"),
                SessionConfigSelectOption(value="grok-4.5", name="Grok 4.5"),
            ],
        ),
        SessionConfigOptionSelect(
            type="select",
            id="mode",
            name="Mode",
            current_value=mode,
            options=[
                SessionConfigSelectOption(value="agent", name="Agent"),
                SessionConfigSelectOption(value="plan", name="Plan"),
                SessionConfigSelectOption(value="ask", name="Ask"),
            ],
        ),
        SessionConfigOptionSelect(
            type="select",
            id="approvals",
            name="Permissions",
            category="permissions",
            current_value=approvals,
            options=[
                SessionConfigSelectOption(value="ask", name="Ask", description="Asks first."),
                SessionConfigSelectOption(value="edits", name="Accept edits"),
                SessionConfigSelectOption(value="yolo", name="YOLO"),
            ],
        ),
    ]


class DummyAgent:
    def __init__(self) -> None:
        self.connection = None
        self.model = "cursor-small"
        self.mode = "agent"
        self.approvals = os.environ.get("DUMMY_APPROVALS", "ask")
        self.cancelled = asyncio.Event()

    def on_connect(self, connection) -> None:
        self.connection = connection

    async def initialize(self, protocol_version, **kwargs) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                session_capabilities=SessionCapabilities(
                    resume=SessionResumeCapabilities(),
                    close=SessionCloseCapabilities(),
                ),
            ),
            agent_info=Implementation(name="dummy-acp", version="1.0"),
        )

    async def _announce_commands(self, session_id, *names) -> None:
        # Spec 166: real agents (cursor, kimi) push their command list right
        # after session/new; this one sends it before the response, the
        # earliest a client can see it.
        await self.connection.session_update(
            session_id=session_id,
            update=AvailableCommandsUpdate(
                session_update="available_commands_update",
                available_commands=[
                    AvailableCommand.model_validate(
                        {"name": n, "description": f"{n} command",
                         **({"input": {"hint": "instructions"}} if n == "compact" else {})})
                    for n in names
                ],
            ),
        )

    async def new_session(self, cwd, **kwargs) -> NewSessionResponse:
        await self._announce_commands("dummy-session", "compact", "status")
        return NewSessionResponse(
            session_id="dummy-session",
            config_options=_config_options(self.model, self.mode, self.approvals),
        )

    async def load_session(self, cwd, session_id, **kwargs) -> LoadSessionResponse:
        return LoadSessionResponse(config_options=_config_options(self.model, self.mode, self.approvals))

    async def resume_session(self, session_id, cwd, **kwargs) -> ResumeSessionResponse:
        return ResumeSessionResponse(config_options=_config_options(self.model, self.mode, self.approvals))

    async def close_session(self, session_id, **kwargs):
        return {}

    async def set_config_option(self, config_id, session_id, value, **kwargs):
        if config_id == "model":
            self.model = str(value)
        elif config_id == "mode":
            self.mode = str(value)
        elif config_id == "approvals":
            self.approvals = str(value)
        return SetSessionConfigOptionResponse(
            config_options=_config_options(self.model, self.mode, self.approvals)
        )

    async def prompt(self, session_id, prompt, **kwargs) -> PromptResponse:
        text = "".join(getattr(block, "text", "") for block in prompt)
        if text == "permission":
            outcome: RequestPermissionResponse = await self.connection.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(
                    tool_call_id="tool-1",
                    title="Run command",
                    kind="execute",
                    status="pending",
                    raw_input={"command": "echo hello"},
                ),
                options=[
                    PermissionOption(
                        option_id="allow-once", name="Allow once", kind="allow_once"
                    ),
                    PermissionOption(
                        option_id="allow-always", name="Always allow", kind="allow_always"
                    ),
                    PermissionOption(
                        option_id="reject-once", name="Reject", kind="reject_once"
                    ),
                ],
            )
            text = json.dumps(outcome.model_dump(by_alias=True, exclude_none=True))
        elif text == "question":
            answer = await self.connection.ext_method(
                "cursor/ask_question",
                {
                    "sessionId": session_id,
                    "queryId": "query-1",
                    "title": "Choose a language",
                    "questions": [
                        {
                            "id": "language",
                            "prompt": "Language?",
                            "options": [
                                {"id": "en", "label": "English"},
                                {"id": "zh", "label": "简体中文"},
                            ],
                            "allowMultiple": False,
                        }
                    ],
                },
            )
            text = json.dumps(answer, ensure_ascii=False)
        elif text == "form":
            # Antigravity's ask_question shape: one property per question.
            answer = await self.connection.create_elicitation(
                message="The agent has 3 questions.",
                mode=ElicitationFormSessionMode(session_id=session_id, requested_schema={
                    "type": "object",
                    "properties": {
                        "db": {"type": "string", "title": "Which database?",
                               "oneOf": [{"const": "pg", "title": "Postgres"},
                                         {"const": "sqlite", "title": "SQLite"}]},
                        "targets": {"type": "array", "title": "Which platforms?",
                                    "items": {"anyOf": [{"const": "ios", "title": "iOS"},
                                                        {"const": "android", "title": "Android"},
                                                        {"const": "web", "title": "Web"}]}},
                        "notes": {"type": "string", "title": "Anything else?"},
                    },
                    "required": ["db", "targets"],
                }),
            )
            text = json.dumps(answer.model_dump(by_alias=True, exclude_none=True),
                              ensure_ascii=False)
        elif text == "url":
            answer = await self.connection.create_elicitation(
                message="Sign in to continue.",
                mode=ElicitationUrlSessionMode(session_id=session_id, elicitation_id="el-1",
                                               url="https://example.com/login"),
            )
            text = json.dumps(answer.model_dump(by_alias=True, exclude_none=True))
        elif text == "unknown-ext":
            try:
                answer = await self.connection.ext_method("cursor/task", {"toolCallId": "t1"})
                text = "answered " + json.dumps(answer)
            except RequestError as exc:
                text = f"refused {exc.code}"
        elif text == "todos":
            answer = await self.connection.ext_method("cursor/update_todos", {
                "toolCallId": "td", "merge": False,
                "todos": [{"id": "1", "content": "Read code", "status": "completed"},
                          {"id": "2", "content": "Write fix", "status": "in_progress"}]})
            text = "todos " + json.dumps(answer)
        elif text == "plan":
            answer = await self.connection.ext_method(
                "cursor/create_plan",
                {"toolCallId": "plan-1", "name": "Implementation", "plan": "Do it"},
            )
            text = json.dumps(answer)
        elif text == "commands":
            await self._announce_commands(session_id, "compact", "status", "review")
            text = "announced"
        elif text == "wait":
            await self.cancelled.wait()
            return PromptResponse(stop_reason="cancelled")
        elif text == "multi-delta":
            for delta in ("first ", "second", " third"):
                await self.connection.session_update(
                    session_id=session_id,
                    update=AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=text_block(delta),
                        message_id="message-multi",
                    ),
                )
            return PromptResponse(stop_reason="end_turn")
        elif text in ("orbital-tool", "orbital-tool-title"):
            # Orbital's own dispatch tool asked for, as an ACP agent names an
            # MCP tool (its raw name, or "<server>/<tool>" in the title).
            title = "mcp__orbital__dispatch" if text == "orbital-tool" else "orbital/dispatch"
            outcome = await self.connection.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(tool_call_id="tool-o", title=title, kind="other",
                                         status="pending", raw_input={"agent": "codex"}),
                options=[PermissionOption(option_id="allow-once", name="Allow once",
                                          kind="allow_once"),
                         PermissionOption(option_id="reject-once", name="Reject",
                                          kind="reject_once")],
            )
            text = json.dumps(outcome.model_dump(by_alias=True, exclude_none=True))
        elif text == "leave-yolo":
            # The agent changes its own mode (a plan approved, a policy).
            self.approvals = "ask"
            await self.connection.session_update(
                session_id=session_id,
                update=ConfigOptionUpdate(
                    session_update="config_option_update",
                    config_options=_config_options(self.model, self.mode, self.approvals)),
            )
        elif text.startswith("say:"):
            # Spec 193: reply with exactly this text (a vendor refusal).
            text = text[len("say:"):]
        elif text.startswith("tool-then-say:"):
            # A turn that ran a tool before its text: real work.
            await self.connection.session_update(
                session_id=session_id,
                update=ToolCallStart(
                    session_update="tool_call", tool_call_id="tool-9",
                    title="Read file", kind="read", status="completed",
                ),
            )
            text = text[len("tool-then-say:"):]
        elif text.startswith(("stop:", "say-then-raise:")):
            # A turn that said something and then did not complete: cut off
            # or refused ("stop:<stop reason>:<text>"), or an error.
            kind, _, said = text.partition(":")
            reason = None
            if kind == "stop":
                reason, _, said = said.partition(":")
            await self.connection.session_update(
                session_id=session_id,
                update=AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=text_block(said), message_id="message-1"),
            )
            if reason is None:
                raise RequestError(-32603, "the account is out of credit")
            return PromptResponse(stop_reason=reason)
        elif text.startswith("raise:"):
            raise RequestError(-32603, text[len("raise:"):])
        else:
            text = (f"Echo: {text}; model={self.model}; mode={self.mode}; "
                    f"approvals={self.approvals}")

        await self.connection.session_update(
            session_id=session_id,
            update=AgentMessageChunk(
                session_update="agent_message_chunk",
                content=text_block(text),
                message_id="message-1",
            ),
        )
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id, **kwargs) -> None:
        self.cancelled.set()


if __name__ == "__main__":
    asyncio.run(run_agent(DummyAgent(), use_unstable_protocol=True))
