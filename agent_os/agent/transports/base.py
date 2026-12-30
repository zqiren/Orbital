# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Abstract transport interface and shared event type."""
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncIterator


@dataclass
class TransportEvent:
    """Structured event from a transport."""
    event_type: str  # "message" | "tool_use" | "tool_result" | "thinking" | "permission_request" | "status" | "error" | "session_created" | "turn_complete"
    data: dict = field(default_factory=dict)
    raw_text: str = ""


class AgentTransport(ABC):
    """How to talk to an agent process. Separate from what the agent is."""

    # Session worktree (2026-12-03): the project folder when the worker runs
    # in a session's worktree (``start``'s ``workspace`` is then the
    # worktree). Orbital's own records (the usage ledger) stay there. None:
    # the two are one folder.
    ledger_workspace: str | None = None

    # Spec 224: the agent's end-of-turn record can run on a throwaway fork of
    # its session, which Orbital deletes afterwards. A transport that says
    # True also provides ``record_cut``, ``start_spec``, ``record_fork()``,
    # ``record_fork_entry()`` and ``run_record_turn()`` (see SDKTransport,
    # CodexTransport). Everyone else keeps the in-session record.
    can_fork_record: bool = False

    @abstractmethod
    async def start(self, command: str, args: list[str], workspace: str, env: dict | None = None) -> None:
        """Spawn or prepare the agent process."""

    @abstractmethod
    async def send(self, message: str) -> str | None:
        """Send a message. Returns response text for request-response transports (pipe), None for streaming."""

    @abstractmethod
    async def read_stream(self) -> AsyncIterator[TransportEvent]:
        """Yield structured events."""

    @abstractmethod
    async def stop(self) -> None:
        """Terminate the agent process."""

    @abstractmethod
    def is_alive(self) -> bool:
        """Check if agent process is running."""

    @property
    def session_id(self) -> str | None:
        """Current session ID, if transport tracks sessions."""
        return None

    async def respond_to_permission(self, permission_id: str, approved: bool) -> None:
        """Respond to a permission request. No-op for transports that don't support it."""
        pass

    # Per-agent permission modes (2026-12-09, agents/permission_modes.py).
    # ``permission_mode`` is the worker's own mode as the agent last reported
    # it (Claude Code's init/status ``permissionMode``, the Codex preset of
    # the open thread, an ACP agent's mode option), else None. The composer
    # pill follows it. ``advertised_modes`` is the list an ACP agent offered
    # (``[{id, name, hint?}]``); the others' lists are in their manifest.
    permission_mode: str | None = None
    advertised_modes: list[dict] | None = None
    _mode_sink = None

    def set_mode_sink(self, sink) -> None:
        """``sink(mode_id)`` receives a mode the agent changed to itself
        (leaving plan mode, say), so the conversation keeps it."""
        self._mode_sink = sink

    def _report_mode(self, mode: str | None, *, by_agent: bool = False) -> None:
        """Record the agent's reported mode; push the status when it moved.
        ``by_agent``: the agent changed it on its own (not a start, not
        Orbital's own request). Never raises."""
        if not mode or mode == self.permission_mode:
            return
        self.permission_mode = mode
        self._status_changed()
        sink = self._mode_sink
        if by_agent and sink is not None:
            try:
                sink(mode)
            except Exception:
                logging.getLogger(__name__).warning("mode sink failed", exc_info=True)

    async def set_permission_mode(self, mode: str) -> bool:
        """Switch a live worker to ``mode`` in the agent's own terms. False
        when this transport cannot switch live (the worker is rebuilt with
        resume on its next message instead)."""
        return False

    # Files the user attached by local path (desktop app) are a read grant
    # for every agent. SubAgentManager hands each transport a callable that
    # returns the project's granted realpaths; a transport whose CLI asks
    # before reading outside its folder answers "allow" for exactly those
    # files, through the CLI's own permission mechanism.
    _read_grants = None

    # Spec 181: ``(context_window, tokens_in_use)`` for this thread, exactly as
    # the agent itself last reported them (Codex's ``thread/tokenUsage``,
    # Claude Code's result ``modelUsage``), else None. Read only to shrink
    # the hand-off budget; never a table of model ids.
    reported_context: tuple[int, int] | None = None

    def set_read_grants(self, grants) -> None:
        """``grants()`` → the realpaths this worker may read (attached files)."""
        self._read_grants = grants

    # The worker's status is pushed, not polled: SubAgentManager hands each
    # transport a zero-arg callable that recomputes the worker's status and
    # broadcasts it if it changed. A transport calls ``_status_changed()``
    # where only it can see a transition — a permission request opening or
    # closing (``_pending_approvals``), its reader dying.
    _on_status_change = None

    def set_status_listener(self, listener) -> None:
        self._on_status_change = listener

    def _status_changed(self) -> None:
        listener = self._on_status_change
        if listener is None:
            return
        try:
            listener()
        except Exception:
            logging.getLogger(__name__).exception(
                "transport status listener raised")

    def granted_read_paths(self) -> frozenset:
        fn = self._read_grants
        if fn is None:
            return frozenset()
        try:
            return frozenset(fn() or ())
        except Exception:
            return frozenset()

    # Spec 166: the worker's own command list (Claude's initialize commands,
    # Codex's skills/list, an ACP available_commands_update), handed to the
    # daemon's worker-commands store whenever the worker reports it.
    # SubAgentManager sets the sink right after constructing the transport.
    _commands_sink = None

    def set_commands_sink(self, sink) -> None:
        """``sink(commands)`` receives each report in the normal form."""
        self._commands_sink = sink

    def _publish_commands(self, commands) -> None:
        """Hand a parsed report on; None (malformed) is dropped. Never raises."""
        sink = self._commands_sink
        if sink is None or commands is None:
            return
        try:
            sink(commands)
        except Exception:
            import logging
            logging.getLogger(__name__).warning(
                "worker commands sink failed", exc_info=True)

    # Agent-held connectors: the MCP servers the worker reports as its own
    # (Claude's init / get_mcp_status, Codex's mcpServerStatus/list), as
    # ``[{name, status}]``, handed to the daemon's registry. Never raises.
    _mcp_servers_sink = None

    def set_mcp_servers_sink(self, sink) -> None:
        """``sink(servers)`` receives each report."""
        self._mcp_servers_sink = sink

    def _publish_mcp_servers(self, servers) -> None:
        sink = self._mcp_servers_sink
        if sink is None or servers is None:
            return
        try:
            sink(servers)
        except Exception:
            import logging
            logging.getLogger(__name__).debug(
                "mcp servers sink failed", exc_info=True)

    # Batch 1110 item 13: the native thread id as soon as the worker has one
    # (Claude's init frame, Codex's thread/start), so a daemon restart during
    # the FIRST turn can still resume it. The completion-time record keeps
    # adding model and process identity on top.
    _thread_sink = None

    def set_thread_sink(self, sink) -> None:
        """``sink(native_id, rollout_path=None)`` receives each new id."""
        self._thread_sink = sink

    def _publish_thread(self, native_id, rollout_path=None) -> None:
        """Hand a new native thread id on. Never raises."""
        sink = self._thread_sink
        if sink is None or not native_id:
            return
        try:
            sink(native_id, rollout_path=rollout_path)
        except Exception:
            import logging
            logging.getLogger(__name__).warning(
                "thread sink failed", exc_info=True)

    def read_is_granted(self, path) -> bool:
        """True when ``path`` (absolute) resolves to a granted attached file."""
        import os
        if not isinstance(path, str) or not path or not os.path.isabs(path):
            return False
        grants = self.granted_read_paths()
        return bool(grants) and os.path.realpath(path) in grants


def transport_event_to_chunk(event: TransportEvent) -> "OutputChunk":
    """Convert a TransportEvent to an OutputChunk for backward compatibility."""
    from agent_os.agent.adapters.base import OutputChunk
    type_map = {
        "message": "response",
        "tool_use": "tool_activity",
        # Spec 100: a worker's tool results and non-empty thinking keep their
        # own chunk types. Falling through to the "response" default would make
        # them the turn's summary text and a chat.sub_agent_message bubble.
        "tool_result": "tool_result",
        "thinking": "thinking",
        "permission_request": "approval_request",
        # Provider reverse requests (questions/plans) block the current turn
        # and must reach ProcessManager as control-plane state, not fall
        # through to an ordinary response bubble.
        "interaction_required": "interaction_required",
        "status": "status",
        "turn_complete": "status",
        # Errors must keep their identity: without this mapping they fell
        # through the "response" default, so the error text became the
        # last-response "summary" and a failed turn was reported as
        # completed (TASK-honest-subagent-completion-reporting, fix 1).
        "error": "error",
        # BACKLOG 005 §4a: an eager resume-identity control event. Must keep
        # its own chunk_type so ProcessManager records the resume id and does
        # NOT treat it as response content (the "response" default would write
        # it to the transcript and broadcast it as a sub-agent message).
        "thread_started": "thread_started",
        # ACP SDK exposes the freshly-created session before the provider's
        # first prompt. Treat it as the same identity control-plane event,
        # never as an empty response that opens a phantom turn.
        "session_created": "thread_started",
        # Spec 241: an agent the worker started itself. Its own type, so it
        # can never become the worker's reply (the "response" default).
        "own_agent": "own_agent",
    }
    return OutputChunk(
        text=event.raw_text or event.data.get("text", ""),
        chunk_type=type_map.get(event.event_type, "response"),
        timestamp=event.data.get("timestamp", ""),
        metadata=dict(event.data),
    )
