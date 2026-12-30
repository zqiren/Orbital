# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Typed Agent Client Protocol transport built on the official Python SDK.

The transport owns protocol mechanics only.  Permission policy, blocked-agent
supervision, prompt queuing, and user-visible copy stay in the orchestration
layer.  Cursor-specific extension payloads are deliberately passed through as
data so the transport does not become the policy owner for questions or plans.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import uuid
from asyncio import subprocess as aio_subprocess
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import psutil
from acp import PROTOCOL_VERSION, RequestError, spawn_agent_process, text_block  # noqa: F401 — spawn_agent_process kept importable for callers/tests
from acp.stdio import ClientSideConnection
from acp.transports import default_environment

from agent_os.utils.subprocess_flags import win_no_window_flags
from acp.schema import (
    AcceptElicitationResponse,
    AgentMessageChunk,
    AgentPlanContentUpdate,
    AgentPlanRemovedUpdate,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AllowedOutcome,
    AuthCapabilities,
    CancelElicitationResponse,
    ClientCapabilities,
    DeclineElicitationResponse,
    ClientSessionCapabilities,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    DeniedOutcome,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
    ElicitationUrlCapabilities,
    FileSystemCapabilities,
    HttpHeader,
    HttpMcpServer,
    Implementation,
    PermissionOption,
    PlanCapabilities,
    RequestPermissionResponse,
    SessionConfigOptionsCapabilities,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
)

from agent_os.agent.transports.base import AgentTransport, TransportEvent
from agent_os.agents.permission_modes import (
    ALLOW_ALL,
    ASK,
    EMPTY as _NO_MODES,
    ORBITAL_TOOL_NAMES,
    ModeSpec,
    acp_mode_option,
    acp_modes,
    has_never_ask,
)
from agent_os.agent.transports.plan_row import plan_row_event, plan_status
from agent_os.agent.transports.user_form import (
    form_from_json_schema,
    missing_required,
    resolve_answers,
    schema_content,
    url_form,
)

logger = logging.getLogger(__name__)

SUPPORTED_ACP_SDK_VERSION = "0.11.0"

# A tool of Orbital's own MCP server as an ACP agent names it in a permission
# request: the raw name (``mcp__orbital__<tool>``), or "<server>/<tool>" /
# "<server>: <tool>" in the title. The server's tools are dispatch, the two
# session reads, trigger and the connectors Orbital serves (``<connector>__<tool>``,
# connector_sharing): the whole server is pre-allowed, as Claude Code's
# ``mcp__orbital`` rule and Codex's ``default_tools_approval_mode`` do, so a
# connector write gets only Orbital's own connector card. A name must end the
# title or be followed by a space or "(": "orbital/notes__x.md" is a file.
# GitHub Copilot CLI opens the call as "orbital-list_sessions" and titles its
# permission request bare "list_sessions" (live 2026-12-09), so the request is
# also judged by the title its tool call opened with.
_ORBITAL_TOOL_TITLE = re.compile(
    r"^\s*(?:mcp__orbital__[A-Za-z0-9_-]+"
    r"|(?:orbital\s*[-/:.]\s*|orbital__)"
    r"(?:dispatch|list_sessions|read_session|trigger|[A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*__[A-Za-z0-9_-]+))"
    r"(?=\s|\(|$)", re.IGNORECASE)


@asynccontextmanager
async def _spawn_agent_process_no_window(
    to_client: Any,
    command: str,
    *args: str,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    transport_kwargs: Mapping[str, Any] | None = None,
    **connection_kwargs: Any,
) -> AsyncIterator[tuple[ClientSideConnection, aio_subprocess.Process]]:
    """``acp.spawn_agent_process`` with Windows no-window creation flags.

    The SDK's spawn (``acp.transports.spawn_stdio_transport``) has no
    ``creationflags`` hook. An npm ``.cmd`` launcher — dsh's only spawn
    target on Windows — runs through ``cmd.exe``, and without
    ``CREATE_NO_WINDOW`` that cmd.exe owns a visible console for the whole
    life of the agent process (spec 055; seen on the spec 127 V2 run,
    2026-10-22). This mirrors the SDK helper, including its shutdown
    sequence, and adds the flag.
    """
    merged_env = dict(default_environment())
    if env:
        merged_env.update(env)
    kwargs = dict(transport_kwargs or {})
    shutdown_timeout = float(kwargs.pop("shutdown_timeout", 2.0))
    process = await asyncio.create_subprocess_exec(
        command,
        *args,
        stdin=aio_subprocess.PIPE,
        stdout=aio_subprocess.PIPE,
        stderr=aio_subprocess.PIPE,
        env=merged_env,
        cwd=str(cwd) if cwd is not None else None,
        creationflags=win_no_window_flags(),
    )
    if process.stdout is None or process.stdin is None:
        process.kill()
        await process.wait()
        raise RuntimeError("ACP agent spawn requires stdin/stdout pipes")
    conn = ClientSideConnection(to_client, process.stdin, process.stdout,
                                **connection_kwargs)
    try:
        yield conn, process
    finally:
        with contextlib.suppress(Exception):
            await conn.close()
        if process.stdin is not None:
            try:
                process.stdin.write_eof()
            except (AttributeError, OSError, RuntimeError):
                process.stdin.close()
            with contextlib.suppress(Exception):
                await process.stdin.drain()
            with contextlib.suppress(Exception):
                process.stdin.close()
            with contextlib.suppress(Exception):
                await process.stdin.wait_closed()
        try:
            await asyncio.wait_for(process.wait(), timeout=shutdown_timeout)
        except asyncio.TimeoutError:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=shutdown_timeout)
            except asyncio.TimeoutError:
                process.kill()
                with contextlib.suppress(Exception):
                    await process.wait()


class ACPSDKTransport(AgentTransport):
    """Persistent ACP stdio client using ``agent-client-protocol`` 0.11.0.

    ``resume_record`` has the same shape used by the other persistent
    transports: only ``session_id`` is identity.  Model and mode are live
    configuration and are never restored from that record.
    """

    supports_background_status = False

    def __init__(
        self,
        *,
        resume_record: dict[str, Any] | None = None,
        permission_mode: str | None = None,
        mode_spec: ModeSpec | None = None,
        orbital_dir: str | None = None,
        model: str | None = None,
        mode: str | None = None,
        config_options: Mapping[str, str | bool] | None = None,
        auth_method_id: str | None = None,
        dispatch_mcp: dict | None = None,
        refusal_patterns: list[dict] | None = None,
        agent_name: str | None = None,
        ephemeral: bool = False,
    ) -> None:
        record = resume_record or {}
        # A one-off question (``SubAgentManager.ask_once``): nobody is there
        # to click, so whatever the agent asks gets a no at once. Workers
        # never set it.
        self._ephemeral = ephemeral
        self._resume_session_id: str | None = record.get("session_id")
        # The agent's own permission mode (2026-12-09): the user's pick, else
        # what the agent reports when it is not its factory mode (the user
        # set it so), else its never-ask mode. An agent whose own list has
        # no never-ask mode, or no list at all, also has Orbital's "Allow
        # all" (its never-ask mode then) and, without a list, "Ask": Orbital
        # answers a permission request itself ("allow once") only while
        # "Allow all" is on, and the agent stays in its own default.
        self._mode_pick: str | None = permission_mode
        self._mode_spec: ModeSpec = mode_spec or _NO_MODES
        # The project's orbital/ folder: Orbital's own memory, which the
        # end-of-turn record edits; allowed once in every mode.
        self._orbital_dir: str | None = orbital_dir
        self._mode_source: str | None = None
        # True while "Allow all" is on: the only state Orbital answers in.
        self._orbital_answers: bool = False
        # Whether the agent offers Orbital's entries (no never-ask mode of
        # its own, decided from the list it advertises) and the mode a fresh
        # session opened in (its own default, where "Allow all" keeps it).
        self._allow_all_offered: bool = False
        self._home_mode: str | None = None
        # The value Orbital last set, so its echo is not the agent's change.
        self._mode_requested: str | None = None
        # False until rule 4 has run on the opened session: what the agent
        # announces while it starts is never "the agent changed its mode".
        self._mode_settled: bool = False
        self._model = model
        self._mode = mode
        self._desired_config: dict[str, str | bool] = dict(config_options or {})
        if model is not None:
            self._desired_config.setdefault("model", model)
        if mode is not None:
            self._desired_config.setdefault("mode", mode)
        self._auth_method_id = auth_method_id
        # Spec 161: ``{"url", "token"}`` of the daemon's dispatch MCP endpoint
        # when this worker sits at the top of its session, else None. Handed
        # to the agent on every session open; ``dispatch_mounted`` says
        # whether the agent took it (it must advertise HTTP MCP).
        self.dispatch_mcp: dict | None = dispatch_mcp
        self.dispatch_mounted = False
        # The manifest's ``runtime.refusal_patterns``: a vendor's soft refusal
        # that arrives as an ordinary end_turn reply (Antigravity outside its
        # regions). Compiled once; a broken regex is dropped with a warning
        # rather than failing the spawn.
        self._refusal_patterns = _compile_refusal_patterns(refusal_patterns)
        self._agent_name = agent_name

        self._workspace = ""
        # The binary started, for the model-list memory (acp_model_lists).
        self._command: str | None = None
        self._session_id: str | None = None
        self._resume_outcome: tuple[str, str | None] = ("fresh", None)
        self._agent_capabilities: Any = None
        self._available_auth_methods: list[dict[str, Any]] = []
        self._session_config_options: dict[str, dict[str, Any]] = {}
        # Desired options the agent did not offer when the session opened.
        # dsh registers user-configured provider routes asynchronously after
        # boot, so a resumed session can briefly list only its recorded
        # model; these are retried before each prompt, a few times at most.
        self._pending_config: dict[str, int] = {}

        self._connection: Any = None
        self._stdio_context: Any = None
        self._popen: asyncio.subprocess.Process | None = None
        self._proc: psutil.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._prompt_task: asyncio.Task[dict[str, Any]] | None = None
        self._alive = False
        self._stopping = False
        self._turn_open = False
        self._event_queue: asyncio.Queue[TransportEvent] = asyncio.Queue()
        self._turn_text_parts: list[str] = []
        self._turn_message_emitted = False
        # Tool calls opened this turn: a turn that ran a tool is real work,
        # never a refusal, whatever its text says.
        self._turn_tool_calls = 0
        # Counts prompts: the worker's plan row is one per turn.
        self._turn_seq = 0
        # The SDK dispatcher runs notifications concurrently with response
        # handling. Raw-wire observation lets us wait until every preceding
        # session/update handler has finished before treating prompt response
        # as the transcript-facing boundary.
        self._pending_session_updates = 0
        self._session_updates_idle = asyncio.Event()
        self._session_updates_idle.set()

        # Names retained for compatibility with SubAgentManager's approval
        # recovery scan.  Values are typed response futures owned by the SDK
        # callback that is currently blocking the provider.
        self._pending_approvals: dict[str, asyncio.Future[RequestPermissionResponse]] = {}
        self._pending_approval_data: dict[str, dict[str, Any]] = {}
        self._pending_interactions: dict[str, dict[str, Any]] = {}
        # The title each tool call opened with, by id: a permission request
        # may name the tool bare (Copilot) while its call named the server.
        self._tool_call_titles: dict[str, str] = {}

    # ------------------------------------------------------------------
    # process/session startup
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_internal_args(
        args: list[str],
    ) -> tuple[list[str], str | None]:
        """Strip Orbital-only flags and normalize Cursor's global model flag.

        ``--orbital-permission-mode`` (Orbital's retired auto/ask switch) is
        dropped wherever it still appears.

        Cursor requires ``agent --model X acp`` rather than
        ``agent acp --model X``.  We also apply the model through advertised
        session configuration after ``session/new``/``session/load``; keeping
        the reordered flag is the compatibility fallback for ACP agents that
        do not advertise a model option.
        """
        cleaned: list[str] = []
        model: str | None = None
        index = 0
        while index < len(args):
            arg = args[index]
            if arg == "--orbital-permission-mode":
                index += 2
                continue
            if arg == "--model":
                if index + 1 >= len(args):
                    raise ValueError("--model requires a value")
                model = args[index + 1]
                index += 2
                continue
            cleaned.append(arg)
            index += 1
        if model is not None:
            try:
                acp_index = cleaned.index("acp")
            except ValueError:
                cleaned.extend(["--model", model])
            else:
                cleaned[acp_index:acp_index] = ["--model", model]
        return cleaned, model

    async def start(
        self,
        command: str,
        args: list[str],
        workspace: str,
        env: dict | None = None,
    ) -> None:
        if self._alive:
            raise RuntimeError("ACP transport is already started")
        cleaned_args, argv_model = self._extract_internal_args(list(args))
        if argv_model is not None:
            self._model = argv_model
            self._desired_config["model"] = argv_model

        self._workspace = os.path.abspath(workspace)
        self._command = command
        merged_env = dict(os.environ)
        merged_env.pop("CLAUDECODE", None)
        if env:
            merged_env.update(env)

        self._stdio_context = _spawn_agent_process_no_window(
            self,
            command,
            *cleaned_args,
            cwd=self._workspace,
            env=merged_env,
            transport_kwargs={"shutdown_timeout": 2.0},
            # session/resume and session/close are advertised typed methods in
            # SDK 0.11 but remain protocol-marked unstable.  We only call them
            # after capability negotiation.
            use_unstable_protocol=True,
            observers=[self._observe_stream],
        )
        try:
            self._connection, self._popen = await self._stdio_context.__aenter__()
            self._alive = True
            try:
                self._proc = psutil.Process(self._popen.pid)
            except Exception:
                logger.warning("ACPSDKTransport: could not capture process pid=%s", self._popen.pid)
            from agent_os.utils.windows_job import assign_worker
            assign_worker(self._popen.pid)
            if self._popen.stderr is not None:
                self._stderr_task = asyncio.create_task(
                    self._drain_stderr(), name=f"acp-stderr-{self._popen.pid}"
                )
            await self._initialize_and_open_session()
        except BaseException:
            await self.stop()
            raise

    async def _initialize_and_open_session(self) -> None:
        response = await self._connection.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(
                fs=FileSystemCapabilities(read_text_file=False, write_text_file=False),
                terminal=False,
                session=ClientSessionCapabilities(
                    config_options=SessionConfigOptionsCapabilities(boolean={})
                ),
                plan=PlanCapabilities(),
                auth=AuthCapabilities(terminal=False),
                elicitation=ElicitationCapabilities(
                    form=ElicitationFormCapabilities(),
                    url=ElicitationUrlCapabilities(),
                ),
            ),
            client_info=Implementation(
                name="orbital", title="Orbital", version="0.7.5"
            ),
        )
        if response.protocol_version != PROTOCOL_VERSION:
            raise RuntimeError(
                "ACP protocol negotiation failed: "
                f"agent selected {response.protocol_version}, client supports {PROTOCOL_VERSION}"
            )
        self._agent_capabilities = response.agent_capabilities
        self._available_auth_methods = [
            method.model_dump(by_alias=True, exclude_none=True)
            for method in (response.auth_methods or [])
        ]
        if self._auth_method_id is not None:
            await self.authenticate(self._auth_method_id)

        mcp = self._mcp_servers() or None  # None: the call is byte-identical to before
        session_response: Any
        requested_resume = self._resume_session_id
        if requested_resume is not None:
            try:
                session_caps = getattr(self._agent_capabilities, "session_capabilities", None)
                if session_caps is not None and session_caps.resume is not None:
                    session_response = await self._connection.resume_session(
                        session_id=requested_resume, cwd=self._workspace,
                        mcp_servers=mcp,
                    )
                elif bool(getattr(self._agent_capabilities, "load_session", False)):
                    session_response = await self._connection.load_session(
                        session_id=requested_resume, cwd=self._workspace,
                        mcp_servers=mcp,
                    )
                else:
                    raise _ResumeUnsupported
            except _ResumeUnsupported:
                self._resume_session_id = None
                self._resume_outcome = ("fresh", "resume_unsupported")
                session_response = await self._connection.new_session(cwd=self._workspace, mcp_servers=mcp)
                self._session_id = session_response.session_id
            except RequestError as exc:
                # ACP resource-not-found, or invalid-params: the agent refused
                # this session for this request — MiniMax Code does so when
                # the cwd differs from the session's own folder (spec 138: a
                # group project's imported session). Fresh + recap instead.
                if exc.code not in (-32002, -32602):
                    raise
                logger.warning(
                    "ACPSDKTransport: session %s could not be resumed; starting fresh: %s",
                    requested_resume,
                    exc,
                )
                self._resume_session_id = None
                self._resume_outcome = ("fresh", "resume_failed")
                session_response = await self._connection.new_session(cwd=self._workspace, mcp_servers=mcp)
                self._session_id = session_response.session_id
            else:
                self._session_id = requested_resume
                self._resume_outcome = ("resumed", None)
        else:
            session_response = await self._connection.new_session(cwd=self._workspace, mcp_servers=mcp)
            self._session_id = session_response.session_id
            self._resume_outcome = ("fresh", None)

        self._remember_session_configuration(session_response)
        await self._apply_desired_configuration(session_response)
        await self._apply_permission_mode()
        await self._wait_for_session_updates()
        self._publish_model_options()
        event_data = {
            "session_id": self._session_id,
            "resume_status": self._resume_outcome[0],
            "resume_reason": self._resume_outcome[1],
            "model": self._effective_config_value("model") or self._model,
        }
        await self._event_queue.put(TransportEvent("thread_started", event_data))

    def _mcp_servers(self) -> list:
        """Orbital's dispatch server for this session open, when this worker
        holds the seat and the agent speaks HTTP MCP; else none."""
        self.dispatch_mounted = False
        if not self.dispatch_mcp:
            return []
        caps = getattr(self._agent_capabilities, "mcp_capabilities", None)
        if not getattr(caps, "http", False):
            logger.warning(
                "ACPSDKTransport: the agent does not advertise HTTP MCP; "
                "the dispatch tool is not mounted")
            return []
        self.dispatch_mounted = True
        return [HttpMcpServer(
            type="http", name="orbital", url=self.dispatch_mcp["url"],
            headers=[HttpHeader(name="Authorization",
                                value=f"Bearer {self.dispatch_mcp['token']}")],
        )]

    async def authenticate(self, method_id: str) -> None:
        if self._connection is None:
            raise RuntimeError("ACP transport is not started")
        advertised = {
            item.get("id") or item.get("methodId") for item in self._available_auth_methods
        }
        if advertised and method_id not in advertised:
            raise ValueError(f"ACP authentication method is not advertised: {method_id}")
        await self._connection.authenticate(method_id=method_id)

    def _remember_session_configuration(self, response: Any) -> None:
        self._session_config_options = {}
        for option in getattr(response, "config_options", None) or []:
            dumped = option.model_dump(by_alias=True, exclude_none=True)
            self._session_config_options[option.id] = dumped

    async def _apply_desired_configuration(self, response: Any) -> None:
        if self._session_id is None:
            return
        options = {
            option.id: option for option in (getattr(response, "config_options", None) or [])
        }
        for config_id, value in self._desired_config.items():
            option = options.get(config_id)
            if option is None or option.current_value == value:
                continue
            if not _config_value_is_advertised(option, value):
                self._pending_config.setdefault(config_id, 0)
                # Cursor accepts friendly CLI aliases (for example
                # ``cursor-grok-4.5-low``) then reports a canonical session
                # value (for example ``grok-4.5[effort=high,fast=true]``).
                # Re-sending the alias through session/set_config_option is
                # invalid.  Trust the provider's canonicalized current value.
                logger.debug(
                    "ACPSDKTransport: desired %s=%r is not an advertised session value; "
                    "keeping provider-selected %r",
                    config_id,
                    value,
                    option.current_value,
                )
                continue
            result = await self._connection.set_config_option(
                config_id=config_id, session_id=self._session_id, value=value
            )
            self._remember_session_configuration(result)

    # ------------------------------------------------------------------
    # the agent's own permission mode (2026-12-09)
    # ------------------------------------------------------------------

    def _mode_option(self) -> dict[str, Any] | None:
        return acp_mode_option(self._session_config_options.values(), self._mode_spec)

    def _refresh_modes(self) -> str | None:
        """Re-read the advertised list; the current value, or None."""
        option = self._mode_option()
        if option is None:
            self.advertised_modes = None
            self._allow_all_offered = True
            return None
        modes = acp_modes(self._session_config_options.values(), self._mode_spec)
        self.advertised_modes = [m.to_dict(self._mode_spec.risky) for m in modes]
        self._allow_all_offered = not has_never_ask(self._mode_spec, modes)
        current = option.get("currentValue")
        return str(current) if current is not None else None

    def _orbital_entries(self) -> set[str]:
        """Orbital's own pill entries this agent has: "Allow all" without a
        never-ask mode of its own; "Ask" too without a list."""
        if not self._allow_all_offered:
            return set()
        return {ALLOW_ALL} if self.advertised_modes else {ALLOW_ALL, ASK}

    def _shown_mode(self, native: str | None) -> str | None:
        """What the pill names: "Allow all" while it is on, "Ask" for an
        agent with no list of its own, else the agent's own mode."""
        if self._orbital_answers:
            return ALLOW_ALL
        if self._allow_all_offered and not self.advertised_modes:
            return ASK
        return native

    async def _apply_permission_mode(self) -> None:
        """Rule 4 on the opened session; never fails the start."""
        if self._session_id is None:
            return
        current = self._refresh_modes()
        if current is not None:
            self._publish_modes(
                fresh_mode=current if self._resume_outcome[0] == "fresh" else None)
            self._home_mode = (current if self._resume_outcome[0] == "fresh"
                               else self._mode_spec.factory or current)
        advertised = {m["id"] for m in self.advertised_modes or []}
        target: str | None = None
        self._orbital_answers = False
        if self._mode_pick and self._mode_pick in advertised:
            self._mode_source, target = "user", self._mode_pick
        elif self._mode_pick and self._mode_pick in self._orbital_entries():
            self._mode_source = "user"
            self._orbital_answers = self._mode_pick == ALLOW_ALL
            if self._orbital_answers:
                target = self._home_mode
        elif current is not None and self._mode_spec.factory and current != self._mode_spec.factory:
            self._mode_source = "agent"
        elif self._mode_spec.unattended and self._mode_spec.unattended in advertised:
            self._mode_source, target = "orbital", self._mode_spec.unattended
        elif self._allow_all_offered:
            # No never-ask mode of its own: Orbital's "Allow all", in the
            # agent's own default (what ran before this change).
            self._mode_source, self._orbital_answers = "orbital", True
        else:
            self._mode_source = "agent"
        if current is not None and target is not None and target != current:
            if not await self._set_mode_option(target):
                logger.warning("ACPSDKTransport: the agent refused mode %s; it stays in %s",
                               target, current)
            current = self._refresh_modes() or current
        logger.info("ACPSDKTransport: permission mode %s (%s)%s", current,
                    self._mode_source,
                    "; Allow all: Orbital answers its requests" if self._orbital_answers else "")
        self._mode_requested = None
        self._mode_settled = True
        self._report_mode(self._shown_mode(current))

    async def _set_mode_option(self, value: str) -> bool:
        option = self._mode_option()
        if option is None or self._connection is None or self._session_id is None:
            return False
        self._mode_requested = value
        try:
            result = await self._connection.set_config_option(
                config_id=option["id"], session_id=self._session_id, value=value)
        except Exception as exc:  # noqa: BLE001 — the agent keeps its mode
            self._mode_requested = None
            logger.warning("ACPSDKTransport: set %s=%s failed: %s", option["id"], value, exc)
            return False
        self._remember_session_configuration(result)
        return True

    async def set_permission_mode(self, mode: str) -> bool:
        """The pill's pick on a live worker: the agent's own option, now;
        Orbital's "Allow all" / "Ask" switch whether Orbital answers ("Allow
        all" also puts the agent back in its own default)."""
        if mode in self._orbital_entries():
            if mode == ALLOW_ALL and self.advertised_modes and self._home_mode:
                current = self._refresh_modes()
                if current != self._home_mode and not await self._set_mode_option(
                        self._home_mode):
                    return False
                if self._refresh_modes() == self._home_mode:
                    self._mode_requested = None
            self._mode_pick, self._mode_source = mode, "user"
            self._orbital_answers = mode == ALLOW_ALL
            self._report_mode(mode)
            return True
        if mode not in {m["id"] for m in self.advertised_modes or []}:
            return False
        if not await self._set_mode_option(mode):
            return False
        self._mode_pick, self._mode_source = mode, "user"
        self._orbital_answers = False
        current = self._refresh_modes()
        if current == mode:
            self._mode_requested = None
        self._report_mode(current)
        return current == mode

    def _publish_modes(self, *, fresh_mode: str | None = None) -> None:
        """The pill's list before this agent's next session (the model-list
        memory, ``acp_model_lists``). Never raises."""
        if not self.advertised_modes:
            return
        try:
            from agent_os.agents import acp_model_lists
            acp_model_lists.publish(self._command, list(self._session_config_options.values()),
                                    modes=self.advertised_modes, fresh_mode=fresh_mode)
        except Exception:  # noqa: BLE001 — display data
            logger.debug("ACPSDKTransport: mode list publish failed", exc_info=True)

    def _on_config_update(self) -> None:
        """A config_option_update: the agent may have moved its own mode."""
        current = self._refresh_modes()
        if current is None or not self._mode_settled:
            return
        if self._mode_requested is not None:
            # Orbital's own switch: its echo (or an older announcement
            # crossing it) is not the agent changing on its own.
            if current == self._mode_requested:
                self._mode_requested = None
                self._report_mode(self._shown_mode(current))
            return
        if self._orbital_answers:
            return  # "Allow all" stays what the user picked
        self._report_mode(current, by_agent=True)

    def _is_orbital_tool(self, tool_call: Any) -> bool:
        """Orbital's own MCP tools (dispatch, the two session reads, trigger):
        the user put this worker in the seat, so they need no prompt in any
        mode. ACP has no allow-list to hand the agent, hence this rule."""
        names = [getattr(tool_call, "title", None),
                 self._tool_call_titles.get(getattr(tool_call, "tool_call_id", None) or "")]
        raw = getattr(tool_call, "raw_input", None)
        if isinstance(raw, dict):
            names += [raw.get("tool"), raw.get("toolName"), raw.get("name")]
        for name in names:
            if not isinstance(name, str):
                continue
            if name in ORBITAL_TOOL_NAMES or _ORBITAL_TOOL_TITLE.match(name):
                return True
        return False

    def _publish_model_options(self) -> None:
        """Hand the models this real session advertises to the model-list
        memory, which serves the picker (batch 1122). Never raises."""
        if "model" not in self._session_config_options:
            return
        try:
            from agent_os.agents import acp_model_lists
            acp_model_lists.publish(self._command,
                                    list(self._session_config_options.values()))
        except Exception:  # noqa: BLE001 — display data
            logger.debug("ACPSDKTransport: model list publish failed", exc_info=True)

    def _effective_config_value(self, config_id: str) -> str | bool | None:
        option = self._session_config_options.get(config_id) or {}
        return option.get("currentValue")

    # ------------------------------------------------------------------
    # prompt lifecycle and event streaming
    # ------------------------------------------------------------------

    async def dispatch(self, message: str) -> None:
        if not self.is_alive() or self._connection is None or self._session_id is None:
            raise RuntimeError("ACP transport is not initialized")
        if self._prompt_task is not None and not self._prompt_task.done():
            raise RuntimeError("ACP prompt already in progress; queue the follow-up")
        self._turn_text_parts = []
        self._turn_message_emitted = False
        self._turn_tool_calls = 0
        self._turn_seq += 1
        self._turn_open = True
        self._prompt_task = asyncio.create_task(
            self._run_prompt(message), name=f"acp-prompt-{self._session_id}"
        )

    async def send(self, message: str) -> str | None:
        """Dispatch and wait. The text only of a turn the agent completed;
        a turn that failed, was cancelled or was cut off is ``"Error: …"``,
        whatever text it had by then."""
        await self.dispatch(message)
        assert self._prompt_task is not None
        end = await self._prompt_task
        if end["cause"] == "success" and end.get("stop_reason") == "end_turn":
            return "".join(self._turn_text_parts) or "(no response)"
        why = end.get("error") or end.get("stop_reason") or end["cause"]
        return f"Error: the turn did not complete: {why}"

    _PENDING_CONFIG_ATTEMPTS = 3

    async def _retry_pending_configuration(self) -> None:
        """Apply desired options the agent did not offer at session start.

        Bounded: an agent that never offers the value (Cursor's model
        aliases, which it canonicalises) costs at most a few rejected
        requests, never one per prompt forever.
        """
        for config_id in list(self._pending_config):
            value = self._desired_config.get(config_id)
            current = (self._session_config_options.get(config_id) or {}).get("currentValue")
            attempts = self._pending_config[config_id]
            if value is None or current == value or attempts >= self._PENDING_CONFIG_ATTEMPTS:
                self._pending_config.pop(config_id, None)
                continue
            self._pending_config[config_id] = attempts + 1
            try:
                result = await self._connection.set_config_option(
                    config_id=config_id, session_id=self._session_id, value=value
                )
            except Exception as exc:  # noqa: BLE001 — the prompt goes ahead either way
                logger.debug("ACPSDKTransport: pending %s=%r still not accepted: %s",
                             config_id, value, exc)
                continue
            self._remember_session_configuration(result)
            self._pending_config.pop(config_id, None)

    async def _run_prompt(self, message: str) -> dict[str, Any]:
        """One turn. Returns how it ended: the ``turn_complete`` data, plus
        ``error`` (the agent's words) when it failed."""
        try:
            if self._pending_config:
                await self._retry_pending_configuration()
            response = await self._connection.prompt(
                session_id=self._session_id, prompt=[text_block(message)]
            )
            await self._wait_for_session_updates()
            stop_reason = response.stop_reason
            refusal = self._turn_refusal()
            if refusal is not None:
                # The whole turn was the vendor's refusal: an error, not a
                # reply. The session is untouched, so the next message (after
                # a network change, say) runs normally.
                text = "".join(self._turn_text_parts).strip()
                self._turn_message_emitted = True
                await self._event_queue.put(self._refusal_event(refusal, text))
                boundary = {
                    "cause": "error",
                    "stop_reason": stop_reason,
                    "reason": refusal,
                    "session_id": self._session_id,
                    "model": self._effective_config_value("model") or self._model,
                }
                usage = _turn_usage(getattr(response, "usage", None))
                if usage is not None:
                    boundary["usage"] = usage
                await self._event_queue.put(TransportEvent("turn_complete", boundary))
                return {**boundary, "error": text}
            await self._emit_accumulated_message()
            if stop_reason == "cancelled":
                cause = "stopped" if self._stopping else "interrupted"
            elif stop_reason == "refusal":
                cause = "error"
            else:
                cause = "success"
            boundary = {
                "cause": cause,
                "stop_reason": stop_reason,
                "session_id": self._session_id,
                "model": self._effective_config_value("model") or self._model,
            }
            usage = _turn_usage(getattr(response, "usage", None))
            if usage is not None:
                boundary["usage"] = usage
            await self._event_queue.put(TransportEvent("turn_complete", boundary))
            return boundary
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            boundary = {
                "cause": "error",
                "session_id": self._session_id,
                "model": self._effective_config_value("model") or self._model,
            }
            if not self._stopping:
                await self._emit_accumulated_message()
                refusal = self._match_refusal(str(exc), whole=False)
                if refusal is not None:
                    error_event = self._refusal_event(refusal, str(exc))
                else:
                    error_event = TransportEvent(
                        "error", {"error": str(exc)}, f"Error: {exc}")
                await self._event_queue.put(error_event)
                await self._event_queue.put(TransportEvent("turn_complete", boundary))
            return {**boundary, "error": str(exc)}
        finally:
            self._turn_open = False

    def _match_refusal(self, text: str, *, whole: bool) -> str | None:
        """The ``reason`` of the first refusal pattern ``text`` matches.

        ``whole``: the pattern must match the entire (stripped) text — a
        reply that merely quotes the refusal is a reply. An error raised by
        the agent is already an error, so there a search is enough.
        """
        text = (text or "").strip()
        if not text:
            return None
        for pattern, reason in self._refusal_patterns:
            hit = pattern.fullmatch(text) if whole else pattern.search(text)
            if hit:
                return reason
        return None

    def _turn_refusal(self) -> str | None:
        """A refusal reason when this turn's entire output is one refusal
        message and it made no tool call; else None."""
        if not self._refusal_patterns or self._turn_tool_calls:
            return None
        return self._match_refusal("".join(self._turn_text_parts), whole=True)

    def _refusal_event(self, reason: str, text: str) -> TransportEvent:
        """The error a refusal becomes. ``error`` keeps the vendor's own words
        (the log and the manager read them); the UI shows its own sentence
        for ``reason``, naming the agent by ``name``."""
        logger.info("ACPSDKTransport: turn refused by %s (%s): %r",
                    self._agent_name or "agent", reason, text[:300])
        data = {"error": text, "reason": reason}
        if self._agent_name:
            data["name"] = self._agent_name
        return TransportEvent("error", data, text)

    async def read_stream(self) -> AsyncIterator[TransportEvent]:
        while self.is_alive() or not self._event_queue.empty():
            try:
                yield await asyncio.wait_for(self._event_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                if not self.is_alive():
                    break

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        try:
            if isinstance(update, AvailableCommandsUpdate):
                # Spec 166: the agent's command list for the `/` picker. Kept
                # whenever it arrives — before session/new has returned, idle,
                # or re-announced mid-turn — and never an event. The process
                # serves one workspace, so the session it names doesn't matter.
                from agent_os.daemon_v2.worker_commands import acp_commands
                self._publish_commands(acp_commands(update.available_commands))
                return
            if session_id != self._session_id:
                logger.debug("ACPSDKTransport: update for inactive session %s", session_id)
                return
            if isinstance(update, UsageUpdate):
                # The agent's own word on this thread's window (spec 181's
                # hand-off budget reads it); never an event.
                if update.size > 0:
                    self.reported_context = (update.size, max(0, update.used))
                return
            if not self._turn_open:
                # A load/resume may replay history and agents may announce config
                # during startup.  Neither is a user turn; emitting an ordinary
                # chunk here would make ProcessManager open a phantom dispatch.
                if isinstance(update, ConfigOptionUpdate):
                    for option in update.config_options:
                        self._session_config_options[option.id] = option.model_dump(
                            by_alias=True, exclude_none=True
                        )
                    if self._session_id is not None:
                        self._publish_model_options()
                        self._on_config_update()
                return
            if isinstance(update, AgentMessageChunk):
                # ACP agent-message chunks are deltas. ProcessManager's `message`
                # event is a complete transcript/UI message, so retain deltas
                # through the turn and emit exactly once immediately before the
                # genuine session/prompt response boundary.
                self._turn_text_parts.append(_content_text(update.content))
                return
            event = self._session_update_to_event(update)
            if event is not None:
                await self._event_queue.put(event)
        finally:
            if self._pending_session_updates > 0:
                self._pending_session_updates -= 1
                if self._pending_session_updates == 0:
                    self._session_updates_idle.set()

    def _observe_stream(self, event: Any) -> None:
        """Synchronously count incoming session updates before dispatch."""
        message = getattr(event, "message", {})
        direction = getattr(getattr(event, "direction", None), "value", None)
        if direction == "incoming" and message.get("method") == "session/update":
            self._pending_session_updates += 1
            self._session_updates_idle.clear()

    async def _wait_for_session_updates(self) -> None:
        if self._pending_session_updates == 0:
            return
        try:
            await asyncio.wait_for(self._session_updates_idle.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            logger.warning(
                "ACPSDKTransport: timed out draining %s session updates",
                self._pending_session_updates,
            )

    async def _emit_accumulated_message(self) -> None:
        if self._turn_message_emitted or not self._turn_text_parts:
            return
        text = "".join(self._turn_text_parts)
        self._turn_message_emitted = True
        await self._event_queue.put(
            TransportEvent("message", {"text": text, "complete": True}, text)
        )

    def _session_update_to_event(self, update: Any) -> TransportEvent | None:
        dumped = update.model_dump(by_alias=True, exclude_none=True)
        if isinstance(update, AgentMessageChunk):
            text = _content_text(update.content)
            return TransportEvent(
                "message",
                {"text": text, "delta": True, "message_id": update.message_id},
                text,
            )
        if isinstance(update, AgentThoughtChunk):
            # Spec 100: a streamed thought is display-only thinking. An empty
            # chunk renders nothing, so it emits nothing.
            text = _content_text(update.content)
            if not text:
                return None
            return TransportEvent("thinking", {"text": text, "delta": True}, text)
        if isinstance(update, ToolCallStart):
            self._turn_tool_calls += 1
            if update.title and update.tool_call_id:
                if len(self._tool_call_titles) > 500:
                    self._tool_call_titles.clear()   # bounded; requests follow their call
                self._tool_call_titles[update.tool_call_id] = update.title
            return TransportEvent(
                "tool_use",
                {
                    "tool_name": update.title or update.kind or "tool",
                    "tool_call_id": update.tool_call_id,
                    "tool_input": update.raw_input,
                    "status": update.status,
                    "update": dumped,
                },
                # The post-hoc capsule parser recovers tool names from this text
                # when a row has no metadata (transcripts written before spec
                # 100), so the format IS the contract
                # (sub_agent_transcript.py:17-19). Plain titles produced zero
                # capsule rows for every ACP agent, cursor included.
                f"[Using tool: {update.title or update.kind or 'tool'}]",
            )
        if isinstance(update, ToolCallProgress):
            # Spec 100: a progress update belongs to the row its ToolCallStart
            # opened (paired by tool_call_id), never a row of its own. So no
            # ``[Using tool: X]`` text here: the legacy regex would count it
            # as another call. Output or a terminal status is the row's result;
            # anything else updates the row in place.
            output = _tool_call_output(update)
            data = {
                "tool_call_id": update.tool_call_id,
                "status": update.status,
            }
            if update.title or update.kind:
                data["tool_name"] = update.title or update.kind
            if update.raw_input is not None:
                data["tool_input"] = update.raw_input
            if output is not None or update.status in ("completed", "failed"):
                data["content"] = output or ""
                data["is_error"] = update.status == "failed"
                return TransportEvent("tool_result", data, "")
            data["update"] = dumped
            return TransportEvent("tool_use", data, "")
        if isinstance(update, AgentPlanUpdate):
            return plan_row_event(
                [{"content": e.content, "status": e.status} for e in update.entries],
                self._plan_row_id())
        if isinstance(update, AgentPlanContentUpdate):
            plan = update.plan
            entries = getattr(plan, "entries", None)
            if entries is not None:
                return plan_row_event(
                    [{"content": e.content, "status": e.status} for e in entries],
                    self._plan_row_id())
            text = getattr(plan, "content", None) or getattr(plan, "uri", None) or ""
            return TransportEvent("tool_result", {
                "tool_call_id": self._plan_row_id(), "tool_name": "Plan",
                "status": "completed", "tool_input": {"description": text.split("\n")[0][:120]},
                "content": text, "is_error": False}, "")
        if isinstance(update, AgentPlanRemovedUpdate):
            return None
        if isinstance(update, ConfigOptionUpdate):
            for option in update.config_options:
                self._session_config_options[option.id] = option.model_dump(
                    by_alias=True, exclude_none=True
                )
            self._publish_model_options()
            self._on_config_update()
            return TransportEvent(
                "status", {"kind": "config_options", "options": dumped}, ""
            )
        return TransportEvent("status", {"kind": "session_update", "update": dumped}, "")

    # ------------------------------------------------------------------
    # permission requests
    # ------------------------------------------------------------------

    async def request_permission(
        self,
        session_id: str,
        tool_call: Any,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        if self._ephemeral:
            # Before every automatic yes below: a question needs no tool.
            logger.info("ACPSDKTransport: one-off question, refused: %s",
                        getattr(tool_call, "title", None) or "a tool")
            option = _choose_permission_option(options, approved=False)
            if option is None:
                return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=option.option_id))
        if getattr(tool_call, "tool_call_id", None) not in self._tool_call_titles:
            # The call's own update may still be in a handler (the SDK runs
            # notifications concurrently): its title names the server.
            await self._wait_for_session_updates()
        if (self._orbital_answers or self._is_orbital_tool(tool_call)
                or self._is_attached_file_read(tool_call)
                or self._is_orbital_folder_edit(tool_call)):
            # Allowed once, never a persistent grant: everything while the
            # user's pill says "Allow all" (Orbital's entry for an agent with
            # no never-ask mode of its own); in every mode, the tools of
            # Orbital's own server (dispatch, session reads, connectors,
            # whose writes Orbital approves itself), an attached file read
            # (desktop app, by local path) and Orbital's own memory edits.
            option = _choose_permission_option(options, approved=True)
            if option is None:
                return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=option.option_id)
            )

        request_id = str(uuid.uuid4())
        future: asyncio.Future[RequestPermissionResponse] = (
            asyncio.get_running_loop().create_future()
        )
        data = {
            "request_id": request_id,
            "permission_id": request_id,
            "session_id": session_id,
            "tool_name": tool_call.title or tool_call.kind or "tool",
            "tool_input": tool_call.raw_input,
            "tool_call": tool_call.model_dump(by_alias=True, exclude_none=True),
            "options": [
                option.model_dump(by_alias=True, exclude_none=True) for option in options
            ],
        }
        self._pending_approvals[request_id] = future
        self._pending_approval_data[request_id] = data
        self._status_changed()
        await self._event_queue.put(
            TransportEvent(
                "permission_request",
                data,
                f"Permission requested: {data['tool_name']}",
            )
        )
        try:
            return await future
        finally:
            self._pending_approvals.pop(request_id, None)
            self._pending_approval_data.pop(request_id, None)
            self._status_changed()

    def _is_orbital_folder_edit(self, tool_call: Any) -> bool:
        """An ``edit`` whose every location is inside the project's
        ``orbital/`` folder (realpath on both sides, trailing separator)."""
        if not self._orbital_dir or getattr(tool_call, "kind", None) != "edit":
            return False
        root = os.path.join(os.path.realpath(self._orbital_dir), "")
        paths = [getattr(loc, "path", None) for loc in (getattr(tool_call, "locations", None) or [])]
        raw = getattr(tool_call, "raw_input", None)
        if not paths and isinstance(raw, dict):
            paths = [raw.get(k) for k in ("path", "file_path", "filePath") if raw.get(k)]
        return bool(paths) and all(
            isinstance(p, str) and os.path.realpath(p).startswith(root) for p in paths)

    def _is_attached_file_read(self, tool_call: Any) -> bool:
        """A ``read`` tool call whose every location is an attached file."""
        if getattr(tool_call, "kind", None) != "read":
            return False
        paths = [getattr(loc, "path", None) for loc in (getattr(tool_call, "locations", None) or [])]
        raw = getattr(tool_call, "raw_input", None)
        if not paths and isinstance(raw, dict):
            paths = [raw.get(k) for k in ("path", "file_path", "filePath") if raw.get(k)]
        return bool(paths) and all(self.read_is_granted(p) for p in paths)

    async def respond_to_permission(self, permission_id: str, approved: bool) -> None:
        data = self._pending_approval_data.get(permission_id)
        if data is None:
            return
        options = [PermissionOption.model_validate(item) for item in data.get("options", [])]
        selected = _choose_permission_option(options, approved=approved)
        await self.respond_to_permission_option(
            permission_id, selected.option_id if selected is not None else None
        )

    async def respond_to_permission_option(
        self,
        permission_id: str,
        option_id: str | None,
        *,
        outcome: str = "selected",
    ) -> None:
        future = self._pending_approvals.get(permission_id)
        if future is None or future.done():
            return
        valid_ids = {
            option.get("optionId")
            for option in self._pending_approval_data[permission_id].get("options", [])
        }
        if outcome == "cancelled" or option_id is None:
            response = RequestPermissionResponse(
                outcome=DeniedOutcome(outcome="cancelled")
            )
        else:
            if option_id not in valid_ids:
                raise ValueError(f"unknown ACP permission option: {option_id}")
            response = RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=option_id)
            )
        future.set_result(response)
        # Answered: the worker is back to the model (the entry is popped
        # when the waiter wakes; a done future already reads as answered).
        self._status_changed()

    async def respond_to_permission_response(
        self,
        permission_id: str,
        *,
        approved: bool,
        reply_text: str | None = None,
        temporary_allow_s: int | None = None,
        decision: str | None = None,
    ) -> None:
        """Rich orchestration seam; text/temporary bypass remain Orbital state."""
        del reply_text, temporary_allow_s
        if decision is not None:
            normalized = decision.lower().replace("_", "-")
            if normalized in {"cancel", "cancelled", "deny-stop", "deny-and-stop"}:
                await self.respond_to_permission_option(
                    permission_id, None, outcome="cancelled"
                )
            elif normalized in {"decline", "deny", "reject"}:
                await self.respond_to_permission(permission_id, False)
            elif normalized in {"accept", "approve", "allow"}:
                await self.respond_to_permission(permission_id, True)
            else:
                # Provider-native option ids remain available to richer cards.
                await self.respond_to_permission_option(permission_id, decision)
        else:
            await self.respond_to_permission(permission_id, approved)

    # ------------------------------------------------------------------
    # provider-neutral blocking interactions and ACP extensions
    # ------------------------------------------------------------------

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """An agent's extension request. Only the kinds Orbital can show are
        answered; anything else is method-not-found, so the agent falls back
        on its own (Cursor asks its questions as permission prompts and
        writes its plan to a file) instead of waiting on a blank card."""
        kind = method.removeprefix("_")
        if kind.endswith("ask_question") or kind.endswith("create_plan"):
            return await self._request_interaction(method, params)
        if kind.endswith("update_todos"):
            # Cursor's running checklist, sent as a request it does not wait
            # on: the worker's plan, like an ACP plan update.
            entries = _todo_entries(params.get("todos"))
            if entries is not None and self._turn_open:
                await self._event_queue.put(plan_row_event(entries, self._plan_row_id()))
            return {}
        raise RequestError.method_not_found(method)

    def _plan_row_id(self) -> str:
        return f"plan-{self._turn_seq}"

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        await self._event_queue.put(
            TransportEvent(
                "status",
                {"kind": "extension_notification", "method": method, "params": params},
                "",
            )
        )

    async def create_elicitation(
        self, message: str, mode: Any, **kwargs: Any
    ) -> AcceptElicitationResponse | DeclineElicitationResponse | CancelElicitationResponse:
        payload = {
            "message": message,
            "mode": mode.model_dump(by_alias=True, exclude_none=True, mode="json"),
            **kwargs,
        }
        response = await self._request_interaction("elicitation/create", payload)
        action = response.get("action")
        if action == "accept":
            return AcceptElicitationResponse(
                action="accept", content=response.get("content")
            )
        if action == "decline":
            return DeclineElicitationResponse(action="decline")
        return CancelElicitationResponse(action="cancel")

    async def complete_elicitation(self, elicitation_id: str, **kwargs: Any) -> None:
        del elicitation_id, kwargs

    async def _request_interaction(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        kind = method.removeprefix("_")
        if self._ephemeral:
            return _cancelled_interaction_response({"kind": kind})
        interaction_id = str(uuid.uuid4())
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        form = _interaction_form(kind, params)
        data = {
            "interaction_id": interaction_id,
            "kind": kind,
            "method": kind,
            "params": params,
            "prompt": params.get("title") or params.get("message") or kind,
            "form": form,
        }
        if "questions" in params:
            data["questions"] = params["questions"]
        if kind.endswith("create_plan"):
            data["plan"] = _plan_of(params)
        self._pending_interactions[interaction_id] = {
            "future": future,
            "data": data,
        }
        self._status_changed()
        await self._event_queue.put(
            TransportEvent("interaction_required", data, str(data["prompt"]))
        )
        try:
            return await future
        finally:
            self._pending_interactions.pop(interaction_id, None)
            self._status_changed()

    async def resolve_interaction(
        self,
        interaction_id: str,
        response: dict[str, Any] | None = None,
        *,
        text: str | None = None,
        selection: Any = None,
        accepted: bool | None = None,
        answers: dict[str, Any] | None = None,
    ) -> None:
        """Answer an open interaction. Raises ``ValueError`` (and leaves the
        question open) when the answer leaves a required field empty."""
        pending = self._pending_interactions.get(interaction_id)
        if pending is None:
            raise KeyError(f"unknown ACP interaction: {interaction_id}")
        future: asyncio.Future[dict[str, Any]] = pending["future"]
        if future.done():
            return
        if response is None:
            response = _interaction_response(
                pending["data"], text=text, selection=selection,
                accepted=accepted, answers=answers,
            )
        future.set_result(response)

    async def respond_to_interaction(self, interaction_id: str, **kwargs: Any) -> None:
        """Alias used by orchestration code that names the action ``respond``."""
        await self.resolve_interaction(interaction_id, **kwargs)

    # ------------------------------------------------------------------
    # teardown/introspection
    # ------------------------------------------------------------------

    async def cancel(self) -> None:
        if self._connection is not None and self._session_id is not None and self._turn_open:
            await self._connection.cancel(session_id=self._session_id)

    async def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        try:
            with contextlib.suppress(Exception):
                await self.cancel()

            for future in list(self._pending_approvals.values()):
                if not future.done():
                    future.set_result(
                        RequestPermissionResponse(
                            outcome=DeniedOutcome(outcome="cancelled")
                        )
                    )
            for pending in list(self._pending_interactions.values()):
                future = pending["future"]
                if not future.done():
                    future.set_result(_cancelled_interaction_response(pending["data"]))

            if self._prompt_task is not None and not self._prompt_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(self._prompt_task), timeout=2.0)
                except Exception:
                    self._prompt_task.cancel()
                    await asyncio.gather(self._prompt_task, return_exceptions=True)
            self._prompt_task = None

            session_caps = getattr(self._agent_capabilities, "session_capabilities", None)
            if (
                self._connection is not None
                and self._session_id is not None
                and session_caps is not None
                and session_caps.close is not None
            ):
                with contextlib.suppress(Exception):
                    await self._connection.close_session(session_id=self._session_id)

            if self._stderr_task is not None and not self._stderr_task.done():
                self._stderr_task.cancel()
                await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None

            if self._proc is not None:
                try:
                    from agent_os.agent.transports.process_kill import kill_process_tree

                    outcome = await kill_process_tree(self._proc, label="acp-sdk")
                    if not outcome.parent_dead:
                        logger.error("ACPSDKTransport: agent process survived teardown")
                except Exception:
                    logger.exception("ACPSDKTransport: process-tree teardown failed")
                    if self._popen is not None and self._popen.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            self._popen.kill()
            elif self._popen is not None and self._popen.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    self._popen.kill()

            if self._stdio_context is not None:
                with contextlib.suppress(Exception):
                    await self._stdio_context.__aexit__(None, None, None)
        finally:
            self._alive = False
            self._turn_open = False
            self._connection = None
            self._stdio_context = None
            self._popen = None
            self._proc = None
            self._session_id = None

    async def _drain_stderr(self) -> None:
        assert self._popen is not None and self._popen.stderr is not None
        while True:
            line = await self._popen.stderr.readline()
            if not line:
                return
            logger.debug("ACP agent stderr: %s", line.decode(errors="replace").rstrip())

    def is_alive(self) -> bool:
        return bool(
            self._alive and self._popen is not None and self._popen.returncode is None
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def resume_outcome(self) -> tuple[str, str | None]:
        return self._resume_outcome

    @property
    def available_auth_methods(self) -> list[dict[str, Any]]:
        return list(self._available_auth_methods)

    @property
    def session_config_options(self) -> dict[str, dict[str, Any]]:
        return dict(self._session_config_options)


class _ResumeUnsupported(Exception):
    pass


def _compile_refusal_patterns(
    patterns: list[dict] | None,
) -> list[tuple[re.Pattern[str], str]]:
    """``[(compiled regex, reason)]`` from manifest ``refusal_patterns``."""
    compiled: list[tuple[re.Pattern[str], str]] = []
    for entry in patterns or []:
        regex = (entry or {}).get("regex")
        reason = (entry or {}).get("reason")
        if not regex or not reason:
            continue
        try:
            compiled.append((re.compile(regex), str(reason)))
        except re.error as exc:
            logger.warning("ACPSDKTransport: ignoring refusal pattern %r: %s",
                           regex, exc)
    return compiled


def _content_text(content: Any) -> str:
    return content.text if isinstance(content, TextContentBlock) else ""


def _turn_usage(usage: Any) -> dict[str, int] | None:
    """Spec 207: the turn's tokens as ``{"in", "out"}`` when the agent
    reported them on ``PromptResponse.usage`` (UNSTABLE in ACP, optional), or
    None. Never an estimate, never raises.

    Everything that entered the context counts as "in", like the ledger. ACP
    does not say whether ``input_tokens`` already includes the cached part
    (Anthropic-shaped agents report it apart, OpenAI/Gemini-shaped ones
    inside), so the cache fields are added only when the agent's own
    ``total_tokens`` shows the fields are disjoint; otherwise ``input_tokens``
    alone is "in" and nothing is counted twice. "out" is ``output_tokens``.
    """
    try:
        if usage is None:
            return None

        def field(name: str) -> int:
            value = getattr(usage, name, None)
            if isinstance(value, bool) or not isinstance(value, int):
                return 0
            return max(0, value)

        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if not any(isinstance(v, int) and not isinstance(v, bool)
                   for v in (input_tokens, output_tokens)):
            return None
        tokens_in, tokens_out = field("input_tokens"), field("output_tokens")
        cached = field("cached_read_tokens") + field("cached_write_tokens")
        total = getattr(usage, "total_tokens", None)
        # Thought tokens join the check (not the count): when in doubt the
        # cache is left out, so a report can only undercount, never double.
        disjoint = (not isinstance(total, int) or isinstance(total, bool)
                    or tokens_in + cached + tokens_out
                    + field("thought_tokens") <= total)
        if disjoint:
            tokens_in += cached
        return {"in": tokens_in, "out": tokens_out}
    except Exception:  # noqa: BLE001 — a usage report must never fail a turn
        return None


def _tool_call_output(update: Any) -> str | None:
    """A tool call update's output as text, or None when it carries none.

    Text content blocks first, then a diff as a unified diff (the change
    itself, as a Codex file change's row shows it), then ``raw_output`` (a
    string as-is; a structured value as compact JSON).
    """
    parts: list[str] = []
    for item in getattr(update, "content", None) or []:
        inner = getattr(item, "content", None)
        if isinstance(inner, TextContentBlock):
            parts.append(inner.text)
        elif getattr(item, "type", None) == "diff":
            parts.append(_unified_diff(
                str(getattr(item, "path", "") or ""),
                getattr(item, "old_text", None), getattr(item, "new_text", None)))
    if parts:
        return "\n".join(parts)
    raw = getattr(update, "raw_output", None)
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    try:
        return json.dumps(raw, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(raw)


def _unified_diff(path: str, old: str | None, new: str | None) -> str:
    """A unified diff of one file edit; ``old`` None is a new file."""
    import difflib
    lines = difflib.unified_diff(
        (old or "").splitlines(), (new or "").splitlines(),
        fromfile=path if old is not None else "/dev/null", tofile=path, lineterm="")
    return "\n".join(lines) or path


def _choose_permission_option(
    options: list[PermissionOption], *, approved: bool
) -> PermissionOption | None:
    # Orbital's automatic/boolean policy is deliberately session-local. Never
    # translate it into a provider-persistent grant or rejection. A richer
    # permission card may still select a provider option id explicitly via
    # respond_to_permission_option().
    kind = "allow_once" if approved else "reject_once"
    for option in options:
        if option.kind == kind:
            return option
    return None


def _config_value_is_advertised(option: Any, value: str | bool) -> bool:
    """Whether ``value`` can safely be sent for an advertised config option."""
    if isinstance(value, bool):
        return getattr(option, "type", None) == "boolean"
    advertised: set[str] = set()
    for item in getattr(option, "options", None) or []:
        direct = getattr(item, "value", None)
        if direct is not None:
            advertised.add(direct)
        for nested in getattr(item, "options", None) or []:
            nested_value = getattr(nested, "value", None)
            if nested_value is not None:
                advertised.add(nested_value)
    return value in advertised


def _question_form(params: dict[str, Any]) -> dict[str, Any]:
    """Cursor's ``ask_question``: each question a choice (or a multi choice
    when ``allowMultiple``); free text only where the agent marks it."""
    fields = []
    for index, question in enumerate(params.get("questions") or []):
        if not isinstance(question, dict):
            continue
        options = [
            {"id": str(o.get("id")),
             "label": str(o.get("label") or o.get("name") or o.get("title") or o.get("id"))}
            for o in question.get("options") or []
            if isinstance(o, dict) and o.get("id") is not None
        ]
        free_text = bool(
            question.get("allowFreeText") or question.get("freeText")
            or question.get("answerType") == "text" or question.get("type") == "text")
        field: dict[str, Any] = {
            "id": str(question.get("id") or f"question-{index}"),
            "label": str(question.get("prompt") or question.get("question")
                         or question.get("title") or ""),
            "required": True,
        }
        if options:
            field["type"] = "multi" if question.get("allowMultiple") else "choice"
            field["options"] = options
            if free_text:
                field["other"] = True
        else:
            field["type"] = "text"
        fields.append(field)
    return {"title": str(params.get("title") or ""), "fields": fields}


def _interaction_form(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """The one form shape (``user_form``) for an interaction."""
    if kind == "elicitation/create":
        mode = params.get("mode") or {}
        message = str(params.get("message") or "")
        if isinstance(mode, dict) and mode.get("url"):
            return url_form(str(mode["url"]), title=message)
        schema = mode.get("requestedSchema") if isinstance(mode, dict) else None
        return form_from_json_schema(schema, title=message)
    if kind.endswith("ask_question"):
        return _question_form(params)
    if kind.endswith("create_plan"):
        return {"title": str(params.get("name") or params.get("title") or ""), "fields": []}
    return {"title": str(params.get("title") or params.get("message") or ""), "fields": []}


def _todo_entries(todos: Any) -> list[dict[str, str]] | None:
    """Cursor todos ``[{id, content, status}]`` as plan entries."""
    if not isinstance(todos, list):
        return None
    out = []
    for todo in todos:
        if isinstance(todo, dict) and isinstance(todo.get("content"), str):
            out.append({"content": todo["content"],
                        "status": plan_status(todo.get("status"))})
    return out


def _plan_of(params: dict[str, Any]) -> dict[str, Any]:
    """Cursor's ``create_plan`` as what the confirm card draws: its name,
    overview, the markdown plan and the todos (phases flattened)."""
    entries = _todo_entries(params.get("todos")) or []
    for phase in params.get("phases") or []:
        if isinstance(phase, dict):
            entries.extend(_todo_entries(phase.get("todos")) or [])
    plan: dict[str, Any] = {"entries": entries}
    for key in ("name", "overview"):
        if isinstance(params.get(key), str) and params[key]:
            plan[key] = params[key]
    if isinstance(params.get("plan"), str) and params["plan"]:
        plan["markdown"] = params["plan"]
    return plan


def _require(form: dict[str, Any], answers: dict[str, Any]) -> None:
    missing = missing_required(form, answers)
    if missing:
        raise ValueError(
            "not answered: " + "; ".join(missing)
            + ". Answer every required field (selection={\"<field id>\": value}).")


def _interaction_response(
    data: dict[str, Any],
    *,
    text: str | None,
    selection: Any,
    accepted: bool | None,
    answers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kind = data["kind"]
    form = data.get("form") or _interaction_form(kind, data.get("params") or {})
    if kind.endswith("ask_question"):
        if accepted is False or (isinstance(selection, str)
                                 and selection.lower() in ("cancel", "cancelled", "decline")):
            return {"outcome": {"outcome": "cancelled"}}
        if isinstance(selection, list) and selection and all(
            isinstance(item, dict) for item in selection
        ):
            # The provider's own answer list, passed through verbatim.
            return {"outcome": {"outcome": "answered", "answers": selection}}
        if selection is None and text is None and not answers:
            return {"outcome": {"outcome": "cancelled"}}
        resolved = resolve_answers(form, answers=answers, text=text, selection=selection)
        _require(form, resolved)
        out = []
        for field in form["fields"]:
            value = resolved.get(field["id"])
            if value is None:
                continue
            values = value if isinstance(value, list) else [value]
            ids = {o["id"] for o in field.get("options") or []}
            chosen = [v for v in values if v in ids]
            typed = [v for v in values if v not in ids]
            answer: dict[str, Any] = {"questionId": field["id"]}
            if chosen:
                answer["selectedOptionIds"] = chosen
            if typed:
                answer["text"] = ", ".join(typed)
            out.append(answer)
        return {"outcome": {"outcome": "answered", "answers": out}}
    if kind.endswith("create_plan"):
        normalized = selection.lower() if isinstance(selection, str) else None
        if normalized in {"cancel", "cancelled"}:
            return {"outcome": {"outcome": "cancelled"}}
        if accepted is False or normalized in {"reject", "rejected", "deny"}:
            return {"outcome": {"outcome": "rejected", "reason": text or "Rejected"}}
        # `text` is management guidance/reason, never a filesystem URI. An
        # exact provider response (including an actual planUri) can still be
        # supplied through resolve_interaction(response=...).
        return {"outcome": {"outcome": "accepted"}}
    if kind == "elicitation/create":
        normalized = selection.lower() if isinstance(selection, str) else None
        if normalized == "cancel":
            return {"action": "cancel"}
        if accepted is False or normalized == "decline":
            return {"action": "decline"}
        if form.get("url"):
            return {"action": "accept"}
        resolved = resolve_answers(form, answers=answers, text=text, selection=selection)
        _require(form, resolved)
        return {"action": "accept", "content": schema_content(form, resolved)}
    return {"text": text, "selection": selection, "accepted": accepted}


def _cancelled_interaction_response(data: dict[str, Any]) -> dict[str, Any]:
    kind = data["kind"]
    if kind.endswith("ask_question"):
        return {"outcome": {"outcome": "cancelled"}}
    if kind.endswith("create_plan"):
        return {"outcome": {"outcome": "cancelled"}}
    if kind == "elicitation/create":
        return {"action": "cancel"}
    return {"cancelled": True}
