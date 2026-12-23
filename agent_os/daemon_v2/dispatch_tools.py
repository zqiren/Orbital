# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 161: the worker at the top of a session can dispatch other workers.

The manager seat is a position. Whoever holds it — the Orbital loop, a CLI
worker the user pinned the chat to, or a worker an automation is assigned
to — can hand work to any other installed worker, and the result comes back
to whoever asked as its next turn. The Orbital loop does it with
``agent_message``; a CLI worker does it with the one tool here, served over
one streamable-HTTP MCP endpoint on the daemon (``/mcp``, loopback).

Only the top of a session gets the tool (``TOP_INITIATORS``): workers below
the seat pay no context for it, so nothing deeper than one level can exist.
Each such spawn mints a bearer token that resolves to its
``DispatchContext``; the token lives in memory on the sub-agent manager and
dies with the adapter. The tool is a thin wrapper over
``SubAgentManager.send`` — the only dispatch verb — with
``initiator="worker:<handle>"``, which is what routes the child's dispatch
marker and terminal back to this worker (``LifecycleObserver``).

The same endpoint also serves a worker its shared connectors
(``connector_sharing``): the token's context lists them, and a worker below
the seat holds a connectors-only token (``can_dispatch=False``) that never
lists or runs ``dispatch``.

The seat-holder also gets the manager's two read-only session tools,
``list_sessions`` and ``read_session`` (``SESSION_TOOL_NAMES``), built by the
same factory the manager's registry uses (``sessions_tool.session_tools``):
same parameters, same output, scoped to the token's project with the
caller's own session excluded by default. Same gate as ``dispatch``: listed
only to a seat token, run only while the caller's turn is the top of its
session.

And the manager's ``trigger`` tool (``TRIGGER_TOOL_NAME``: the project's
automations, create / list / update / delete), the same ``TriggerTool`` over
the agent manager's project store and trigger manager, so a record made here
is the record Orbital's own agent makes. Always on the token's project, under
the session tools' gate.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Annotated

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from mcp.types import Tool as MCPTool
from pydantic import Field
from mcp.server.fastmcp.server import StreamableHTTPASGIApp
from starlette.routing import Route

from agent_os import people
from agent_os.people import tool as person_tool

logger = logging.getLogger(__name__)

#: The MCP server name both CLIs see; claude-code prefixes tools with it.
SERVER_NAME = "orbital"
TOOL_NAME = "dispatch"
#: The env var codex reads the bearer token from (``bearer_token_env_var``).
TOKEN_ENV = "ORBITAL_DISPATCH_TOKEN"
#: Initiators that put a worker at the top of its session (spec 161 §5.2).
TOP_INITIATORS = ("user_pinned", "queue_item")
#: ``initiator`` prefix for a dispatch a worker made (the parent's handle follows).
WORKER_INITIATOR_PREFIX = "worker:"
#: Orbital's own agent as the seat-holder's list names it. A call naming it
#: starts one one-shot native worker (``SubAgentManager.dispatch_orbital_worker``),
#: never a send. The product name, because the model repeats it to the user.
ORBITAL_AGENT = "orbital"
#: Also accepted, case-insensitively: ``built-in``, the built-in manifest's slug
#: (``agents/manifests/built_in.yaml``) and the id round 1 of batch 1214 showed.
#: Both are reserved names (``agents_v2`` refuses them for a user agent), so
#: neither can be a CLI peer.
_ORBITAL_ALIASES = frozenset({ORBITAL_AGENT, "built-in"})

_DESCRIPTION = (
    "Hand a task to another agent in this project. Use it whenever the user "
    "asks for another agent, by name or by role. Never run another agent's "
    "CLI from your shell instead: its reply would never reach the user. The "
    "agent works in the background and its result arrives as your next "
    "message: after calling this, end your turn and wait."
)
# Live 2026-11-09 (v0.21.0): with only "what it does" in the description,
# pinned Codex listed the tool and then ran ``claude -p`` in its shell. Codex
# gets no Orbital system prompt, so the trigger has to live here.

_AGENT_PARAM = "The agent's id, exactly as listed in this tool's description."
# Live 2026-11-10 (Windows smoke, 168-2): Claude Code first passed the text as
# `message`, got a validation error, and then recorded the schema detail in the
# project's LESSONS.md. The argument's own words now say where the text goes.
_TASK_PARAM = ("The task text itself goes in this `task` argument (there is no "
               "`message` argument). Write the whole task so the agent can act "
               "on it without seeing this conversation.")
_FRESH_PARAM = ("true starts the agent over without its earlier conversation. "
                "Leave false to continue it.")
_MODEL_PARAM = (f"Only for {ORBITAL_AGENT}: one of its model names, exactly as listed. "
                "Leave it out for the project's model.")


@dataclass(frozen=True)
class DispatchContext:
    project_id: str
    session_id: str
    handle: str          # the seat-holder's handle (slug)
    # The project's enabled slugs at spawn time, named in the tool
    # description so the model needs no lookup.
    agents: tuple[str, ...] = ()
    # Connectors shared with workers: a worker below the seat (dispatched by
    # the manager or by a worker) holds a token only for its connectors, and
    # must not gain ``dispatch`` through it.
    can_dispatch: bool = True
    # The connectors this worker got at spawn (connected, enabled for the
    # project, allowed for this agent); re-checked on every list and call.
    connectors: tuple[str, ...] = ()
    # Batch 1214: the names of the saved models (credential cards) an Orbital
    # worker can run on, when the project resolves one; None (a keyless
    # project) leaves ``ORBITAL_AGENT`` off the list. Fixed at spawn, like
    # ``agents``; a call re-checks it live.
    orbital_models: tuple[str, ...] | None = None
    # Spec 224: the token of a record fork. It lists the same tools as its
    # parent's (the fork's first call reads the parent's cache) and refuses
    # every call: a memory record turn reads files and writes memory only.
    record_fork: bool = False


RECORD_FORK_TEXT = ("Error: this turn only records project memory; Orbital's "
                    "tools are not available in it.")


def is_orbital_agent(agent: str) -> bool:
    return (agent or "").strip().lower() in _ORBITAL_ALIASES


def dispatch_url() -> str | None:
    """``http://127.0.0.1:{AGENT_OS_PORT}/mcp``, or None when the port is
    unknown (the packaged app and the dev scripts export it)."""
    port = (os.environ.get("AGENT_OS_PORT") or "").strip()
    if not port.isdigit():
        return None
    return f"http://127.0.0.1:{port}/mcp"


def _orbital_text(models: tuple[str, ...]) -> str:
    """The built-in agent's entry: what a call to it is, and its models."""
    names = ", ".join(f'"{m}"' for m in models)
    return (f"{ORBITAL_AGENT} (each call starts a new one-shot worker; calls run in "
            "parallel; a follow-up is a new call with the full brief"
            + (f"; `model`: {names}" if names else "") + ")")


def _agents_text(others: list[str],
                 orbital_models: tuple[str, ...] | None = None) -> tuple[str, bool]:
    """``"claude-code (its own connectors: Figma, Gmail), codex"`` and
    whether any agent named connectors: the connectors each other agent
    holds itself (``agent_connectors``), so a task needing one is handed to
    it. An agent with nothing known is its bare id, as before. Orbital's own
    agent comes last when a model resolves for it (batch 1214)."""
    from agent_os.daemon_v2.agent_connectors import roster_names
    parts, any_own = [], False
    for a in others:
        own = roster_names(a)
        any_own = any_own or bool(own)
        parts.append(f"{a} (its own connectors: {own})" if own else a)
    if orbital_models is not None:
        parts.append(_orbital_text(orbital_models))
    return ", ".join(parts), any_own


def _others(ctx: DispatchContext) -> list[str]:
    return [a for a in ctx.agents if a != ctx.handle and not is_orbital_agent(a)]


def tool_description(ctx: DispatchContext | None) -> str:
    if ctx is None:
        return _DESCRIPTION
    others = _others(ctx)
    if not others and ctx.orbital_models is None:
        return _DESCRIPTION
    return f"{_DESCRIPTION} Agents: {_agents_text(others, ctx.orbital_models)[0]}."


def seat_note(ctx: DispatchContext) -> str | None:
    """The first-turn line for every seat-holder with dispatch available,
    whatever its transport. Codex's code mode lists MCP tools only inside
    ``ALL_TOOLS`` and Claude Code may defer them behind ToolSearch, so a
    tool's own description is not enough for the model to reach for it.
    None when there is no one to hand work to."""
    others = _others(ctx)
    if not others and ctx.orbital_models is None:
        return None
    agents, any_own = _agents_text(others, ctx.orbital_models)
    when = ("asks for one of them, or for a task that needs one of their own "
            "connectors," if any_own else "asks for one of them,")
    return (f"Other agents in this project: {agents}. When the user "
            f"{when} hand it the task with the `{TOOL_NAME}` tool "
            f"of the `{SERVER_NAME}` MCP server. Never run that agent's CLI from "
            f"your shell: its reply would never reach the user.")


def no_dispatch_note() -> str:
    """The first-turn line for a seat-holder that ended up without the tool
    (spec 184 §5.3): a failed Codex mount, an ACP agent without HTTP MCP, Pi
    below 0.99, pipe/PTY, no endpoint. Without it the worker improvises when
    the user asks for another agent (that agent's CLI from its shell, or
    computer use on the Orbital window)."""
    return ("You cannot hand tasks to other agents from this chat. If the user "
            "asks for another agent, do not try to reach it through your shell, "
            "a browser or computer use. Tell the user to switch this chat to "
            "that agent, or to Orbital, in the agent picker.")


#: What a worker reads when it may not hand work on (below the seat).
NO_DISPATCH_TEXT = ("Error: this agent cannot hand tasks to other agents. Do the "
                    "task yourself or tell the user.")

#: The manager's session tools, served to the seat-holder under the same names.
SESSION_TOOL_NAMES = ("list_sessions", "read_session")
NO_SESSIONS_TEXT = ("Error: this agent cannot read the project's other sessions "
                    "from here. Ask the user instead.")
STALE_LINK_TEXT = ("Error: this link to Orbital is no longer valid (the agent was "
                   "restarted). Tell the user.")
#: The manager's trigger tool, served to the seat-holder under the same name.
TRIGGER_TOOL_NAME = "trigger"
NO_TRIGGER_TEXT = ("Error: this agent cannot change the project's automations from "
                   "here. Tell the user.")


def session_search_note() -> str:
    """The line that tells a seat-holder to search the project's other
    sessions. It rides the "Previous session logs" block of every dispatch
    whose worker can call the session tools on that turn
    (``SubAgentManager._offers_session_search``), as the block's last bullet:
    the logs above it are this chat's, this one is for every other session.
    Static text, so it never varies between turns."""
    return ("- Other sessions in this project: when you need something from an "
            "earlier conversation that the project notes do not answer (a past "
            "decision, something the user said before, earlier work on the same "
            f"topic), search them with the `{SESSION_TOOL_NAMES[0]}` tool of the "
            f"`{SERVER_NAME}` MCP server and a `grep` term, not by reading their log "
            f"files, then open the match with `{SESSION_TOOL_NAMES[1]}`.")


def _holds_seat_now(sub_agent_manager, ctx: DispatchContext) -> bool:
    """Spec 195: the tool is fixed when the worker spawns and lives as long
    as the adapter, so a worker pinned earlier keeps it after Orbital takes
    it back. Whether it may dispatch is decided by the turn it is running
    NOW: only a top-of-session turn (the user's pin, a queue item) may. A
    worker Orbital or another worker dispatched is below the seat, so cards
    never nest. No observer wired (a standalone manager) reads as allowed."""
    observer = getattr(sub_agent_manager, "_lifecycle_observer", None)
    initiator_of = getattr(observer, "initiator_of", None)
    if not callable(initiator_of):
        return True
    return initiator_of(ctx.project_id, ctx.handle, ctx.session_id) in TOP_INITIATORS


async def dispatch(sub_agent_manager, ctx: DispatchContext, agent: str, task: str,
                   fresh: bool = False, model: str | None = None) -> str:
    """Send ``task`` to ``agent`` on behalf of the seat-holder ``ctx``.

    ``agent`` naming Orbital's own agent starts one one-shot worker on
    ``model`` (a saved card's name; None = the project's worker model);
    ``fresh`` means nothing there. ``model`` means nothing for a CLI agent."""
    agent = (agent or "").strip()
    if agent == ctx.handle:
        return f"You are {agent}; do this task yourself."
    if not _holds_seat_now(sub_agent_manager, ctx):
        logger.info("dispatch from %s/%s refused: its current turn is not the "
                    "top of the session", ctx.project_id, ctx.handle)
        return NO_DISPATCH_TEXT
    if is_orbital_agent(agent):
        ack = await sub_agent_manager.dispatch_orbital_worker(
            ctx.project_id, task, session_id=ctx.session_id, parent=ctx.handle,
            model=(model or "").strip() or None)
        if isinstance(ack, str) and ack.startswith("Error"):
            return ack
        return (f"{ack} Its result will arrive as its own message. End your turn "
                f"now and wait for it.")
    ack = await sub_agent_manager.send(
        ctx.project_id, agent, task, session_id=ctx.session_id, depth=1,
        fresh=fresh, initiator=f"{WORKER_INITIATOR_PREFIX}{ctx.handle}")
    if isinstance(ack, str) and ack.startswith("Error"):
        return ack
    return (f"Dispatched to {agent}. {ack} The result will arrive as your next "
            f"message. End your turn now and wait for it.")


def _request_of(ctx):
    try:
        return ctx.request_context.request
    except Exception:  # noqa: BLE001 — no request in scope
        return None


def _bearer(request) -> str | None:
    if request is None:
        return None
    header = request.headers.get("authorization") or ""
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


class DispatchServer:
    """The one MCP endpoint: a FastMCP app whose single tool resolves the
    caller's context from its bearer token. Mounted as a plain route on the
    daemon's FastAPI app; its session manager runs for the daemon's life."""

    def __init__(self, sub_agent_manager, agent_manager=None):
        self._sam = sub_agent_manager
        # The session list behind list_sessions / read_session; None (a
        # standalone server) serves dispatch and connectors only.
        self._am = agent_manager
        from agent_os.daemon_v2.connector_sharing import WorkerConnectorTools
        self._connectors = WorkerConnectorTools(sub_agent_manager)
        server_self = self

        class _Server(FastMCP):
            async def list_tools(self):
                tools = await super().list_tools()
                ctx = server_self._context_of(self.get_context())
                for tool in tools:
                    if tool.name == TOOL_NAME:
                        tool.description = tool_description(ctx)
                        if ctx is None or ctx.orbital_models is None:
                            # No Orbital worker here: the argument that picks
                            # its model is not offered either.
                            schema = dict(tool.inputSchema or {})
                            props = dict(schema.get("properties") or {})
                            props.pop("model", None)
                            schema["properties"] = props
                            tool.inputSchema = schema
                if ctx is not None and not ctx.can_dispatch:
                    tools = [t for t in tools if t.name != TOOL_NAME]
                tools = (tools + server_self._session_tool_list(ctx)
                         + server_self._trigger_tool_list(ctx))
                if ctx is not None and ctx.can_dispatch and people.connected():
                    tools.append(MCPTool(name=person_tool.NAME, description=person_tool.DESCRIPTION,
                                         inputSchema=person_tool.PARAMETERS))
                if ctx is not None and ctx.connectors:
                    shared = await server_self._connectors.list(ctx)
                    logger.info("orbital MCP tools/list for %s/%s: dispatch=%s, "
                                "%d connector tools", ctx.project_id, ctx.handle,
                                ctx.can_dispatch, len(shared))
                    tools = tools + shared
                return tools

            async def call_tool(self, name, arguments):
                ctx = server_self._context_of(self.get_context())
                if ctx is not None and ctx.record_fork:
                    return CallToolResult(isError=True, content=[TextContent(
                        type="text", text=RECORD_FORK_TEXT)])
                if (ctx is not None and name not in person_tool.MCP_READING
                        and people.is_read_only(ctx.session_id)):
                    # Another agent, an automation or a connector would get
                    # around the read-only worker (spec 226).
                    return CallToolResult(isError=True, content=[TextContent(
                        type="text", text=person_tool.READ_ONLY_TEXT)])
                if name == person_tool.NAME:
                    return await server_self._call_person_tool(
                        ctx, arguments, _request_of(self.get_context()))
                if name == TOOL_NAME and ctx is not None and not ctx.can_dispatch:
                    return CallToolResult(isError=True, content=[TextContent(
                        type="text", text=NO_DISPATCH_TEXT)])
                if name in SESSION_TOOL_NAMES and server_self._am is not None:
                    return await server_self._call_session_tool(ctx, name, arguments)
                if name == TRIGGER_TOOL_NAME and server_self._am is not None:
                    return await server_self._call_seat_tool(
                        ctx, name, arguments, server_self._trigger_tool, NO_TRIGGER_TEXT)
                if name != TOOL_NAME and ctx is not None and ctx.connectors:
                    result = await server_self._connectors.call(
                        ctx, name, arguments, request=_request_of(self.get_context()))
                    if result is not None:
                        return result
                return await super().call_tool(name, arguments)

        mcp = _Server(SERVER_NAME, stateless_http=True, json_response=True,
                      streamable_http_path="/mcp")

        @mcp.tool(name=TOOL_NAME, description=_DESCRIPTION, structured_output=False)
        async def _dispatch(
            agent: Annotated[str, Field(description=_AGENT_PARAM)],
            task: Annotated[str, Field(description=_TASK_PARAM)],
            ctx: Context,
            fresh: Annotated[bool, Field(description=_FRESH_PARAM)] = False,
            model: Annotated[str | None, Field(description=_MODEL_PARAM)] = None,
        ) -> str:
            dctx = server_self._context_of(ctx)
            if dctx is None:
                return ("Error: this dispatch link is no longer valid (the agent "
                        "was restarted). Tell the user the task was not handed on.")
            try:
                return await dispatch(server_self._sam, dctx, agent, task, fresh=fresh,
                                      model=model)
            except Exception as exc:  # noqa: BLE001 — the model gets text, never a trace
                logger.warning("dispatch from %s to %s failed", dctx.handle, agent,
                               exc_info=True)
                return f"Error: the dispatch failed ({type(exc).__name__})."

        mcp.streamable_http_app()  # builds the session manager
        self._mcp = mcp
        self.route = Route("/mcp", endpoint=StreamableHTTPASGIApp(mcp.session_manager))
        self._task: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None

    def _serves_sessions(self, ctx: DispatchContext | None) -> bool:
        """Dispatch's own listing rule: a seat token (not a connectors-only
        one below the seat), and a session list to read from."""
        return self._am is not None and ctx is not None and ctx.can_dispatch

    def _session_tools(self, ctx: DispatchContext) -> dict:
        from agent_os.agent.tools.sessions_tool import session_tools
        project = self._sam._project_store.get_project(ctx.project_id) or {}
        workspace = project.get("workspace")
        if not isinstance(workspace, str) or not workspace:
            raise LookupError(f"project {ctx.project_id} has no workspace")
        tools = session_tools(
            list_sessions=lambda: self._am.list_sessions(ctx.project_id),
            workspace=workspace, current_session_id=ctx.session_id)
        return {tool.name: tool for tool in tools}

    def _session_tool_list(self, ctx: DispatchContext | None) -> list[MCPTool]:
        if not self._serves_sessions(ctx):
            return []
        # Descriptions and schemas only: no project lookup, no disk.
        from agent_os.agent.tools.sessions_tool import session_tools
        return [MCPTool(name=tool.name, description=tool.description,
                        inputSchema=tool.parameters,
                        annotations=ToolAnnotations(readOnlyHint=True))
                for tool in session_tools(list_sessions=lambda: [], workspace=os.sep,
                                          current_session_id=None)]

    def _trigger_tool(self, ctx: DispatchContext):
        """The manager's ``TriggerTool`` for the token's project, over the
        agent manager's store and trigger manager (read live: the trigger
        manager is set on the agent manager after both are built).

        An automation the seat-holder sets up is run by the seat-holder
        (``default_agent``: its handle) unless the call names an agent. The
        manager's own copy leaves it to Orbital's agent, and so does a token
        whose handle is Orbital's own."""
        from agent_os.agent.tools.triggers import TriggerTool
        return TriggerTool(project_id=ctx.project_id,
                           project_store=self._am._project_store,
                           trigger_manager=getattr(self._am, "_trigger_manager", None),
                           default_agent=None if is_orbital_agent(ctx.handle) else ctx.handle)

    def _trigger_tool_list(self, ctx: DispatchContext | None) -> list[MCPTool]:
        if not self._serves_sessions(ctx):
            return []
        from agent_os.agent.tools.triggers import TriggerTool
        tool = TriggerTool(project_id="", project_store=None)
        return [MCPTool(name=tool.name, description=tool.description,
                        inputSchema=tool.parameters)]

    async def _call_session_tool(self, ctx: DispatchContext | None, name: str,
                                 arguments: dict | None) -> CallToolResult:
        return await self._call_seat_tool(
            ctx, name, arguments, lambda c: self._session_tools(c)[name], NO_SESSIONS_TEXT)

    async def _call_seat_tool(self, ctx: DispatchContext | None, name: str,
                              arguments: dict | None, build, refused: str) -> CallToolResult:
        """Run one of the manager's own tools (``build(ctx)``) for the
        seat-holder: a seat token, and a turn at the top of its session."""
        def _error(text: str) -> CallToolResult:
            return CallToolResult(isError=True, content=[TextContent(type="text", text=text)])
        if ctx is None:
            return _error(STALE_LINK_TEXT)
        if not ctx.can_dispatch or not _holds_seat_now(self._sam, ctx):
            logger.info("%s from %s/%s refused: not the top of the session",
                        name, ctx.project_id, ctx.handle)
            return _error(refused)

        def _run() -> str:
            # Off the event loop, as the manager's loop runs sync tools: they
            # read and write disk (session logs, the project store).
            return build(ctx).execute(**dict(arguments or {})).content
        try:
            text = await asyncio.to_thread(_run)
        except Exception as exc:  # noqa: BLE001 — the model gets text, never a trace
            logger.warning("%s from %s/%s failed", name, ctx.project_id, ctx.handle,
                           exc_info=True)
            return _error(f"Error: {name} failed ({type(exc).__name__}).")
        return CallToolResult(content=[TextContent(type="text", text=text)],
                              isError=text.startswith("Error"))

    async def _call_person_tool(self, ctx: DispatchContext | None, arguments: dict | None,
                                request) -> CallToolResult:
        """``send_to_person`` for the seat-holder. A new request waits here on
        the worker's approval card, which no "approve all" answers."""
        if ctx is None:
            text = STALE_LINK_TEXT
        elif not ctx.can_dispatch or not _holds_seat_now(self._sam, ctx):
            text = "Error: only the agent the user talks to can write to a person."
        else:
            async def approve(card: dict) -> bool | None:
                return await self._connectors._approved(
                    ctx, person_tool.NAME, card, request, always_ask=True)
            try:
                text = await person_tool.run(ctx.project_id, ctx.session_id, dict(arguments or {}),
                                             agent=ctx.handle, approve=approve)
            except Exception as exc:  # noqa: BLE001 — the model gets text, never a trace
                logger.warning("send_to_person from %s/%s failed", ctx.project_id, ctx.handle,
                               exc_info=True)
                text = f"Error: not sent ({type(exc).__name__})."
        return CallToolResult(content=[TextContent(type="text", text=text)],
                              isError=text.startswith("Error"))

    def _context_of(self, ctx) -> DispatchContext | None:
        try:
            request = ctx.request_context.request
        except Exception:  # noqa: BLE001 — no request in scope
            return None
        token = _bearer(request)
        if token is None:
            return None
        return self._sam.dispatch_context(token)

    async def start(self) -> None:
        if self._task is not None:
            return
        ready = asyncio.Event()
        self._stop = asyncio.Event()

        async def _run():
            async with self._mcp.session_manager.run():
                ready.set()
                await self._stop.wait()

        self._task = asyncio.create_task(_run(), name="orbital-dispatch-mcp")
        await ready.wait()

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stop.set()
        try:
            await self._task
        except Exception:  # noqa: BLE001 — shutdown must not raise
            logger.warning("dispatch MCP server stopped with an error", exc_info=True)
        self._task = None


class BoundPortProbe:
    """ASGI middleware: the first request tells the daemon which port it is
    bound to, so the dispatch URL never has to be guessed.

    ``AGENT_OS_PORT`` is what the packaged app and the scripts export; a
    daemon started any other way (``python -m uvicorn … --port N``) used to
    attach no dispatch endpoint at all, and a pinned worker then quietly ran
    the other agent's CLI from its shell (batch 1110, item 7). uvicorn puts
    the bound ``(host, port)`` in every request scope, and no worker is ever
    spawned before an HTTP request has arrived, so the first request pins
    the URL exactly. A wrong default (another daemon on 8000) would be worse
    than none, so there is no default."""

    def __init__(self, app, sub_agent_manager) -> None:
        self._app = app
        self._sam = sub_agent_manager

    async def __call__(self, scope, receive, send):
        if (self._sam._dispatch_url is None
                and scope.get("type") in ("http", "websocket")):
            server = scope.get("server")
            port = server[1] if isinstance(server, (tuple, list)) and len(server) > 1 else None
            if isinstance(port, int) and port > 0:
                self._sam._dispatch_url = f"http://127.0.0.1:{port}/mcp"
                logger.info("dispatch MCP endpoint resolved from the bound port: %s",
                            self._sam._dispatch_url)
        await self._app(scope, receive, send)


def attach_dispatch_server(app, sub_agent_manager, connector_manager=None,
                           agent_manager=None) -> DispatchServer:
    """Mount ``/mcp`` on ``app`` and tell the sub-agent manager its URL.

    The URL comes from ``AGENT_OS_PORT`` when set; otherwise from the port
    the first request shows the daemon is bound to (``BoundPortProbe``).
    ``connector_manager`` (connectors shared with workers) is what the same
    endpoint serves a worker's connector tools from; ``agent_manager`` is the
    session list the seat-holder's ``list_sessions`` / ``read_session`` read."""
    if connector_manager is not None:
        sub_agent_manager._connector_manager = connector_manager
    server = DispatchServer(sub_agent_manager, agent_manager=agent_manager)
    # Whether the seat-holder's list_sessions / read_session exist at all
    # (``DispatchServer._serves_sessions``); a dispatch mentions them only
    # when they do.
    sub_agent_manager._serves_session_tools = agent_manager is not None
    app.router.routes.append(server.route)
    app.on_event("startup")(server.start)
    app.on_event("shutdown")(server.stop)
    url = dispatch_url()
    if url is not None:
        sub_agent_manager._dispatch_url = url
    else:
        sub_agent_manager._dispatch_url = None
        app.add_middleware(BoundPortProbe, sub_agent_manager=sub_agent_manager)
        logger.info("AGENT_OS_PORT is not set: the dispatch MCP URL is taken from "
                    "the bound port on the first request")
    return server
