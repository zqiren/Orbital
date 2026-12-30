# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""SDK transport: uses claude-agent-sdk to communicate with Claude Code."""
import asyncio
import json
import logging
import os
import re
import shutil
import sys
import uuid
from typing import AsyncIterator, Callable

from agent_os.agent.transports.base import AgentTransport, TransportEvent
from agent_os.agents import permission_modes
from agent_os.agents.permission_modes import EMPTY as _NO_MODES, ORBITAL_SERVER_RULE, ModeSpec
from agent_os.utils.subprocess_flags import CREATE_NO_WINDOW

def orbital_folder_rule(orbital_dir: str) -> str:
    """Claude Code's allow rule for edits in the project's ``orbital/``
    folder: ``//`` marks an absolute path in its permission rules."""
    path = orbital_dir.replace("\\", "/").rstrip("/")
    return f"Edit(//{path.lstrip('/')}/**)"


# Claude Code's read tools: the ones an attached file's read grant covers.
_READ_TOOLS = frozenset({"Read", "Glob", "Grep", "LS", "NotebookRead"})

try:
    from claude_agent_sdk import (
        ClaudeSDKClient,
        ClaudeAgentOptions,
        PermissionResultAllow,
        PermissionResultDeny,
    )
    from claude_agent_sdk.types import (
        AssistantMessage,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )
    HAS_SDK = True
except ImportError:
    HAS_SDK = False

try:
    from claude_agent_sdk import HookMatcher as _HookMatcher
except ImportError:  # an SDK without hooks cannot confine a record fork
    _HookMatcher = None

try:
    # Spec 099: the CLI's per-turn subscription quota (claude-agent-sdk >=
    # 0.1.58 parses ``rate_limit_event``). Same ``()`` sentinel as below so an
    # older SDK degrades to "no quota" instead of failing the import.
    from claude_agent_sdk.types import RateLimitEvent as _RateLimitEvent
except ImportError:
    _RateLimitEvent = ()

try:
    # Background-task lifecycle messages (claude-agent-sdk >= ~0.1.5x). Used to
    # tell when an AWAITED background task is still running so the dispatch
    # consumer keeps reading until its continuation turn arrives. Imported
    # separately so an older SDK lacking them degrades gracefully (the ``()``
    # sentinel makes ``isinstance(msg, _TaskStarted)`` always False).
    from claude_agent_sdk.types import (
        TaskStartedMessage as _TaskStarted,
        TaskNotificationMessage as _TaskNotification,
    )
except ImportError:
    _TaskStarted = _TaskNotification = ()

try:
    # A task's terminal state can come only as ``task_updated`` (TaskStop's
    # ``killed``: the SDK documents the notification as sometimes
    # suppressed). Same sentinel for an older SDK.
    from claude_agent_sdk.types import TaskUpdatedMessage as _TaskUpdated
except ImportError:
    _TaskUpdated = ()

#: Terminal task statuses on ``task_updated`` / ``task_notification``.
_TERMINAL_TASK_STATUSES = frozenset({"completed", "failed", "killed", "stopped"})

#: How an own agent's card ends, by its terminal task status (spec 241).
_OWN_AGENT_END = {"completed": "completed", "failed": "error",
                  "killed": "stopped", "stopped": "stopped"}

try:
    # Not re-exported by the package; same ``()`` sentinel so a move degrades
    # to "every consumer error is checked against the reader".
    from claude_agent_sdk._errors import MessageParseError as _MessageParseError
except ImportError:
    _MessageParseError = ()

logger = logging.getLogger(__name__)

#: Connectors shared with workers: how long Claude Code waits on one call to
#: Orbital's MCP server when that server carries connector tools (a write
#: waits there for the user's approval).
CONNECTOR_TOOL_TIMEOUT_MS = 3_600_000
#: What a worker held to reading may use (``set_read_only``). ToolSearch only
#: loads the deferred tools of Orbital's own MCP server.
READ_ONLY_TOOLS = ("Read", "Glob", "Grep", "TodoWrite", "ToolSearch")

#: Spec 222: Claude Code (2.1.345, live 2026-12-15) gives a headless SDK
#: session no to-do tool unless this is set; with it the session gets
#: TaskCreate / TaskUpdate / TaskList / TaskGet. A CLI that does not know the
#: variable ignores it (and keeps TodoWrite, handled as before).
TODO_TOOLS_ENV = "CLAUDE_CODE_ENABLE_TODO_TOOLS"
_TASK_TOOLS = frozenset({"TaskCreate", "TaskUpdate", "TaskList", "TaskGet"})
# Claude Code's own result texts (the CLI matches the same ones).
_TASK_CREATED_RE = re.compile(r"^Task #(\S+) created successfully")
_TASK_LIST_LINE_RE = re.compile(r"^#(\S+) \[([a-z_]+)\] (.*)$")


class _NoWindowAnyio:
    """``anyio`` as the SDK's subprocess transport sees it, except that
    ``open_process`` always adds ``CREATE_NO_WINDOW``."""

    _orbital_no_window = True

    def __init__(self, real) -> None:
        self._real = real

    def __getattr__(self, name: str):
        return getattr(self._real, name)

    async def open_process(self, command, **kwargs):
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | CREATE_NO_WINDOW
        return await self._real.open_process(command, **kwargs)


def install_sdk_no_window_spawn(*, windows: bool | None = None) -> None:
    """Make the SDK start ``claude.exe`` without a console window (Windows).

    The packaged Orbital.exe is a windowed app with no console, so Windows
    gives every console child started without ``CREATE_NO_WINDOW`` a new,
    visible console: an empty "claude" window on every Claude Code dispatch
    (and a flash for the SDK's ``claude -v`` version check). Orbital's own
    spawns pass the flag (``agent_os/utils/subprocess_flags.py``), but the
    SDK starts the CLI itself through ``anyio.open_process`` and offers no
    option for it. Its module-level ``anyio`` reference is swapped for a
    proxy that adds the flag; nothing else in anyio changes, and no other
    module sees the proxy. ``test_sdk_still_spawns_through_anyio_open_process``
    fails if an SDK release stops spawning that way. Idempotent.
    """
    if windows is None:
        windows = sys.platform == "win32"
    if not windows:
        return
    try:
        from claude_agent_sdk._internal.transport import subprocess_cli
    except ImportError:
        return
    current = getattr(subprocess_cli, "anyio", None)
    if current is None or getattr(current, "_orbital_no_window", False):
        return
    subprocess_cli.anyio = _NoWindowAnyio(current)


async def _one_prompt(message: str, prompt_uuid: str):
    """One streamed user prompt with a caller-chosen native uuid: the wire
    shape the SDK writes for a string prompt, plus ``uuid`` (spec 156)."""
    yield {
        "type": "user",
        "message": {"role": "user", "content": message},
        "parent_tool_use_id": None,
        "uuid": prompt_uuid,
    }


#: A built-in command's own output frame (``/compact`` → "Compacted").
_LOCAL_COMMAND_OUTPUT_RE = re.compile(
    r"<local-command-(stdout|stderr)>([\s\S]*)</local-command-\1>")


def _is_batch_file(path: str) -> bool:
    return path.lower().endswith((".cmd", ".bat"))


# Spec 156 §5.4: every prompt Orbital dispatches to Claude Code carries a
# caller-chosen native uuid, ``uuid5(ORBITAL_PROMPT_NS, dispatch_id)``. The
# dispatch marker already records ``dispatch_id``, so an Orbital dispatch
# maps to its native prompt entry by construction (no content matching), and
# a fork can name the native cut point: the ``parentUuid`` of the first
# discarded prompt. Fixed forever: changing it orphans every stamped prompt.
ORBITAL_PROMPT_NS = uuid.UUID("5b1e6f0c-9a3d-4c2e-8f71-0b17a1f00156")


def prompt_uuid_for(dispatch_id: str) -> str:
    """The native prompt uuid Orbital stamps on ``dispatch_id``'s prompt."""
    return str(uuid.uuid5(ORBITAL_PROMPT_NS, dispatch_id))


# claude-agent-sdk's own message when handed a .cmd/.bat as cli_path
# (``_reject_windows_batch_cli``). Spec 116 D9 maps it to an update hint.
BATCH_REFUSAL_PREFIX = "Refusing to execute batch script"


def native_claude_cli(
    command: str | None,
    *,
    windows: bool | None = None,
    home: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> str | None:
    """Swap npm's ``claude.cmd`` shim for a native ``claude.exe`` on Windows.

    claude-agent-sdk 0.2.x refuses to spawn a ``.bat``/``.cmd`` file as the
    CLI (cmd.exe re-parses the argv; no escaping is reliable), and PATH
    resolution of ``claude`` lands on ``%APPDATA%\\npm\\claude.CMD`` for an
    npm install — so every Claude Code dispatch failed at adapter start. The
    shim only runs ``node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe``
    beside it. Order: that exe, then ``claude.exe`` on PATH, then the native
    installer's ``~\\.local\\bin\\claude.exe``. With none of them the shim is
    returned unchanged, so the SDK's own refusal explains what to install.
    """
    if windows is None:
        windows = sys.platform == "win32"
    if not windows or not command or not _is_batch_file(command):
        return command
    candidates = [os.path.join(os.path.dirname(command), "node_modules",
                               "@anthropic-ai", "claude-code", "bin", "claude.exe")]
    on_path = which("claude.exe")
    if on_path and not _is_batch_file(on_path):
        candidates.append(on_path)
    candidates.append(os.path.join(home or os.path.expanduser("~"),
                                   ".local", "bin", "claude.exe"))
    for candidate in candidates:
        if candidate.lower().endswith(".exe") and os.path.isfile(candidate):
            logger.info("Claude Code CLI: using native %s instead of shim %s",
                        candidate, command)
            return candidate
    return command


if HAS_SDK:
    install_sdk_no_window_spawn()


class SDKTransport(AgentTransport):
    """Transport using the Claude Agent SDK (claude-agent-sdk).

    The SDK spawns claude.exe as a subprocess internally. We configure it
    with a can_use_tool callback that routes permission requests through
    AgentOS's approval system.
    """

    # Piece 3 Part A: this transport's event stream carries tool_input
    # (incl. run_in_background) and exposes the subprocess handle, so the
    # provenance-based three-state status applies. Pipe/ACP/PTY discard
    # tool_input (pipe_transport.py / acp_sdk_transport.py) and stay two-state.
    supports_background_status = True

    def __init__(self, resume_session_id: str | None = None, model: str | None = None,
                 effort: str | None = None, dispatch_mcp: dict | None = None,
                 fork_session: bool = False, resume_session_at: str | None = None,
                 ephemeral: bool = False, permission_mode: str | None = None,
                 mode_spec: ModeSpec | None = None, orbital_dir: str | None = None,
                 record_fork: dict | None = None):
        if not HAS_SDK:
            raise ImportError("claude-agent-sdk is not installed")
        # Spec 224: this transport IS a record fork (``record_fork()`` builds
        # it): ``{"session_id": the fork's id, chosen before use,
        # "allow_write": path predicate, "ledger_session_id": the parent's
        # id}``. A PreToolUse hook lets it read and write only the memory
        # files; its usage is the parent session's.
        self._record_fork: dict | None = record_fork
        # The last main-thread transcript entry seen, and (at each turn end)
        # the one that closed the turn: a record fork is cut there.
        self._last_entry_uuid: str | None = None
        self.record_cut: str | None = None
        # (command, args, workspace, env) as start() got them: a record fork
        # starts the same way.
        self.start_spec: tuple | None = None
        # One-off question mode (keyless Workbench routing, 2026-11-23): the
        # CLI writes no session file (``--no-session-persistence``), offers
        # no tools and no MCP servers, and answers in one turn. Workers never
        # set it.
        self._ephemeral: bool = bool(ephemeral)
        self._client: "ClaudeSDKClient | None" = None
        self._session_id: str | None = None
        # Resume identity (TASK-resume-persistence): when set, start() passes
        # ClaudeAgentOptions(resume=..., model=...) so the spawned claude
        # session continues the persisted thread instead of starting fresh.
        # Model is config — the caller passes the current override or None
        # (CLI serves the session's last-used model when omitted;
        # mid-thread switch wire-verified coherent; AMENDS piece 2).
        self._resume_session_id: str | None = resume_session_id
        # Spec 156 §5.4: an edited message's fork resumes the PARENT's native
        # session with ``--fork-session`` (the CLI mints a new id and leaves
        # the parent's file untouched) cut at ``resume_session_at`` (None =
        # keep the whole thread). Only meaningful with a resume id.
        self._fork_session: bool = bool(fork_session and resume_session_id)
        self._resume_session_at: str | None = (
            resume_session_at if self._fork_session else None)
        self._model: str | None = model
        # Thinking level (spec 149): Settings' claude-code effort, or this
        # conversation's override. Config like the model; None = CLI default.
        self._effort: str | None = effort
        # Last model observed on an AssistantMessage this turn — captured so
        # the thread record can persist it (turn_complete carries it).
        self._last_model: str | None = model
        # The CLI process's running ``total_cost_usd`` as of the last result
        # message; each turn records only the increase. Zeroed per client.
        self._session_cost_seen: float = 0.0
        self._alive: bool = False
        self._workspace: str = ""
        # Pending permission requests: request_id -> asyncio.Future
        self._pending_approvals: dict[str, asyncio.Future] = {}
        # Metadata for pending approvals (for REST recovery):
        # request_id -> {"request_id", "tool_name", "tool_input"}
        self._pending_approval_data: dict[str, dict] = {}
        # Open AskUserQuestion calls (a question, never a permission):
        # interaction_id -> {"future", "data"}, the shape SubAgentManager's
        # question routing reads on every transport.
        self._pending_interactions: dict[str, dict] = {}
        # TodoWrite calls awaiting their result: tool id -> the todos.
        self._todo_inputs: dict[str, list] = {}
        # Spec 222: Claude Code's task list (TaskCreate / TaskUpdate /
        # TaskList), which it keeps for the life of the session (across turns
        # and a --resume). Each call names one task, so the list is kept
        # here: task id -> {"content", "status"}. Calls wait for their result
        # (the id of a new task is in it): tool id -> (name, input).
        self._tasks: dict[str, dict] = {}
        self._task_calls: dict[str, tuple[str, dict]] = {}
        self._tasks_seeded: bool = False
        # The Plan row this turn's task changes rewrite (one per turn).
        self._task_plan_row_id: str | None = None
        # The worker's CLAUDE_CONFIG_DIR (an added account's folder), where
        # Claude Code stores a session's tasks; None = the default.
        self._claude_config_dir: str | None = None
        # Event queue for streaming events (tool use, permission requests)
        self._event_queue: asyncio.Queue[TransportEvent] = asyncio.Queue()
        # Claude Code's own permission mode (2026-12-09): the user's pick for
        # this conversation or agent, else None (start() resolves the user's
        # own defaultMode, then the manifest's unattended mode). Orbital
        # never answers a permission request for the user: what the mode
        # asks reaches the card.
        self._mode_pick: str | None = permission_mode
        self._mode_spec: ModeSpec = mode_spec or _NO_MODES
        # The project's orbital/ folder: the end-of-turn record writes
        # Orbital's own memory there, allowed in every mode (start()).
        self._orbital_dir: str | None = orbital_dir
        # Where the starting mode came from: "user" | "agent" | "orbital".
        self._mode_source: str | None = None
        # The mode Orbital asked for and the CLI has not confirmed yet (its
        # status echo is not the agent changing on its own).
        self._mode_requested: str | None = None
        # Orbital's unattended default refused by the CLI: the switch to the
        # manifest's fallback, awaited by a permission request meanwhile.
        self._mode_fallback: "asyncio.Task | None" = None
        # Spec 129: ONE reader for the life of the process (strongly
        # referenced so the loop cannot GC it; cancelled by stop()). It
        # feeds _event_queue from the SDK's unbounded iterator whether or
        # not a dispatch is pending — the CLI runs turns of its own when a
        # run_in_background shell exits, and the SDK's 100-slot channel
        # must never fill (its reader answers tool permissions inline).
        self._reader_task: asyncio.Task | None = None
        # Dispatch bookkeeping. A ResultMessage closes the pending dispatch
        # when one is pending; otherwise it ends a self-initiated turn.
        self._pending_dispatch: bool = False
        # Claude Code's own background jobs as the CLI reports them (the
        # Agent tool's local_agent / local_workflow tasks, shells those
        # agents start, and the main agent's run_in_background shells):
        # task id → description, from task_started until its terminal
        # task_notification / task_updated. They never hold a dispatch
        # open, and the worker's status reads them (``background_agents``).
        self._background_agents: dict[str, str] = {}
        # task id → the tool call that started it (dedupes the chip against
        # the BackgroundWorkRegistry's record of the same shell).
        self._background_tool_ids: dict[str, str] = {}
        # Spec 241: the agents Claude Code started itself (its Agent tool):
        # the Agent call's id, which labels each of the agent's messages
        # (also when it is continued later), → its task id; and the task ids
        # of those running now.
        self._own_agents: dict[str, str] = {}
        self._own_agents_running: set[str] = set()
        # Agent call id → the model asked for, until its task_started (which
        # does not name one).
        self._agent_call_models: dict[str, str] = {}
        # The blocking send() variant rides the same reader: it awaits this
        # future (resolved by the dispatch-origin boundary) and returns the
        # message text collected while the dispatch was pending.
        self._dispatch_done: "asyncio.Future | None" = None
        self._dispatch_text: list[str] = []
        # Steering (2026-11-26): uuids of user messages written into the
        # running dispatch that the CLI has not echoed yet
        # (``--replay-user-messages``). The echo is the moment the model
        # takes one in. A result that arrives while one is still waiting does
        # not end the dispatch: the CLI runs that message as its next turn,
        # and that turn's result ends it (``_held_result``: the result seen).
        self._steers_waiting: set[str] = set()
        self._held_result: bool = False
        self._held_cause: str = "success"
        self._last_prompt_uuid: str | None = None
        # The hold is bounded (2026-12-02): ``_held_echo_seen`` says a steer's
        # echo arrived since the result was held (its turn is running, so the
        # next result is that turn's); with none, ``_steer_echo_timer`` ends
        # the dispatch after ``STEER_ECHO_TIMEOUT_S`` of silence.
        self._held_echo_seen: bool = False
        self._steer_echo_timer: "asyncio.TimerHandle | None" = None
        # 2026-12-21: the CLI has echoed the pending dispatch's own prompt
        # (its turn has begun). Until then a result of a turn that is not
        # the prompt's (a leftover task notification on resume) does not
        # close the dispatch; ``_prompt_start_timer`` bounds that wait.
        self._prompt_echo_seen: bool = True
        self._prompt_start_timer: "asyncio.TimerHandle | None" = None
        # Spec 197: this turn hit the subscription limit (the CLI's
        # ``rate_limit`` error on its synthetic message, or a rejected
        # rate_limit_event with no paid overage). Read and reset at the
        # turn's ResultMessage.
        self._turn_limited = False
        # The CLI's synthetic error message (``AssistantMessage.error`` set):
        # its text is the result's error text, so it is not a reply bubble.
        # Held until the result says whether that error really came.
        self._held_error_text: list[str] = []
        self._turn_limit_signals: list[str] = []
        # Direction B (own the kill): captured at connect() so stop() can
        # terminate the claude subprocess tree directly, independent of the
        # SDK's cross-task-failing graceful disconnect(). ``_proc`` is a
        # ``psutil.Process`` (PID-reuse-safe kill anchor); ``_raw_proc`` is the
        # SDK's anyio process handle, kept only for best-effort FD close.
        self._proc = None
        self._raw_proc = None
        # Spec 161: ``{"url", "token"}`` of the daemon's dispatch MCP endpoint
        # when this worker sits at the top of its session, else None. The
        # token travels only as the server's Authorization header.
        self.dispatch_mcp: dict | None = dispatch_mcp
        # Spec 212: the quota key of the account this worker runs on
        # (``claude-code`` for the normal login, ``claude-code@<id>``),
        # set by the spawn. Its rate-limit events are that account's.
        self.quota_key: str = "claude-code"

    @staticmethod
    def claude_project_slug(workspace: str) -> str:
        """Derive claude-code's per-cwd session-store directory name.

        Observed layout (confirmed against ~/.claude/projects):
        ``/Users/x/Desktop/orbital-test`` -> ``-Users-x-Desktop-orbital-test``;
        symlinked paths are stored by realpath (``/tmp`` -> ``/private/tmp``
        on macOS). Non ``[A-Za-z0-9-]`` characters become ``-``.
        """
        import re as _re
        real = os.path.realpath(workspace)
        return _re.sub(r"[^A-Za-z0-9-]", "-", real)

    @staticmethod
    def resume_source_path(workspace: str, session_id: str,
                           *, projects_root: str | None = None) -> str | None:
        """The native session JSONL a claude-code session id resolves to,
        or None. Same lookup as ``resume_source_exists`` (cwd slug first,
        then the glob fallback); metadata only, the file is never opened.
        Shared with the spec 128 dispatch path block."""
        import glob as _glob
        root = projects_root or os.path.join(
            os.environ.get("CLAUDE_CONFIG_DIR")
            or os.path.join(os.path.expanduser("~"), ".claude"),
            "projects")
        slug = SDKTransport.claude_project_slug(workspace)
        primary = os.path.join(root, slug, f"{session_id}.jsonl")
        if os.path.isfile(primary):
            return primary
        matches = sorted(_glob.glob(os.path.join(root, "*", f"{session_id}.jsonl")))
        return matches[0] if matches else None

    @staticmethod
    def resume_source_exists(workspace: str, session_id: str,
                             *, projects_root: str | None = None) -> bool:
        """Pre-check that the resumable session state still exists on disk.

        TASK-resume-persistence: do NOT trust the resume call to error on a
        dead id — claude-code prunes its store (~30 days, machine-local).
        Primary check is the derived cwd-slug path; a glob fallback covers
        any slug-derivation drift (session ids are UUIDs, so a cross-project
        match is unambiguous).

        The store is ``$CLAUDE_CONFIG_DIR/projects`` when that is set (Claude
        Code's own override, honoured by the session importer too), else
        ``~/.claude/projects``.
        """
        return SDKTransport.resume_source_path(
            workspace, session_id, projects_root=projects_root) is not None

    @staticmethod
    def fork_point(native_path: str, prompt_uuid: str) -> tuple[bool, str | None]:
        """Spec 156 §5.4: where a native session must be cut so that the
        prompt stamped ``prompt_uuid`` and everything after it are dropped.

        Returns ``(found, parent_uuid)``: the prompt entry's ``parentUuid``
        (the last entry of the turn being kept; None when the prompt opened
        the session). ``found`` is False when no entry carries that uuid (a
        prompt sent before stamping, or a pruned log). Read-only, line by
        line; never raises.
        """
        needle = f'"{prompt_uuid}"'
        try:
            with open(native_path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if needle not in line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(entry, dict) and entry.get("uuid") == prompt_uuid:
                        parent = entry.get("parentUuid")
                        return True, parent if isinstance(parent, str) and parent else None
        except OSError:
            pass
        return False, None

    @staticmethod
    def prompts_around(native_path: str, at_uuid: str | None) -> tuple[list[str], list[str]]:
        """The texts of the native log's user entries ``(up to and including
        the entry at_uuid, after it)``: what a fork cut there keeps and what
        it drops. Everything is kept when ``at_uuid`` is None. Read-only;
        raises ``OSError`` when the log cannot be read."""
        kept: list[str] = []
        dropped: list[str] = []
        into = kept
        with open(native_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") == "user":
                    content = (entry.get("message") or {}).get("content")
                    if isinstance(content, list):
                        content = "\n".join(
                            b["text"] for b in content
                            if isinstance(b, dict) and isinstance(b.get("text"), str))
                    if isinstance(content, str):
                        into.append(content)
                if at_uuid and entry.get("uuid") == at_uuid:
                    into = dropped
        return kept, dropped

    # ── Spec 224: the end-of-turn record runs on a throwaway fork ─────────

    #: Claude Code's tools a record fork may run without restriction: they
    #: only read. Its writes are the edit tools below, on memory files only.
    _RECORD_READ_TOOLS = _READ_TOOLS
    _RECORD_WRITE_TOOLS = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})

    @property
    def can_fork_record(self) -> bool:
        """This worker's record can run on a fork of its session: an SDK
        that can pin the fork's id, cut it and hook its tools, and a worker
        that is a real session (not a one-off question, not a fork)."""
        if self._ephemeral or self._record_fork is not None or _HookMatcher is None:
            return False
        fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", {})
        return all(f in fields for f in ("session_id", "fork_session",
                                          "resume_session_at", "hooks"))

    def _claude_home(self, env: dict | None = None) -> str:
        return ((env or {}).get("CLAUDE_CONFIG_DIR") or self._claude_config_dir
                or os.environ.get("CLAUDE_CONFIG_DIR")
                or os.path.join(os.path.expanduser("~"), ".claude"))

    def record_fork(self, *, fork_id: str, allow_write: Callable[[str], bool],
                    dispatch_mcp: dict | None = None,
                    cut: str | None = None, refuse_tools: bool = False) -> "SDKTransport":
        """A transport that forks this worker's session at ``record_cut``
        (the end of its last finished turn) under the id ``fork_id``. Same
        system prompt, model, effort, mode and MCP servers as this one (the
        fork's first call reads this session's cache); ``dispatch_mcp``
        replaces Orbital's own server entry (a token that refuses calls).
        ``cut`` (default ``record_cut``) is the turn end taken when the
        record was scheduled, so a turn finished since then stays out.
        ``refuse_tools``: the record is written in the reply, so every tool
        call is refused (the tools stay listed: the cache depends on it)."""
        cut = cut or self.record_cut
        if not self._session_id or not cut:
            raise RuntimeError("no finished turn to fork from")
        fork = SDKTransport(
            resume_session_id=self._session_id, fork_session=True,
            resume_session_at=cut,
            model=self._model, effort=self._effort,
            dispatch_mcp=dispatch_mcp if dispatch_mcp is not None else self.dispatch_mcp,
            permission_mode=self.permission_mode or self._mode_pick,
            mode_spec=self._mode_spec, orbital_dir=self._orbital_dir,
            record_fork={"session_id": fork_id, "allow_write": allow_write,
                         "ledger_session_id": self._session_id,
                         "refuse_tools": refuse_tools},
        )
        fork.quota_key = self.quota_key
        fork.ledger_workspace = self.ledger_workspace
        env = (self.start_spec or (None, None, None, None))[3]
        fork._claude_config_dir = self._claude_home(env)
        fork._workspace = self._workspace
        return fork

    def record_fork_entry(self) -> dict:
        """What deleting this fork removes: its session file, which the CLI
        writes under the id Orbital chose (``--session-id``)."""
        fork_id = (self._record_fork or {}).get("session_id")
        if not fork_id or not self._workspace:
            return {"agent": "claude-code", "native_id": fork_id}
        root = os.path.join(self._claude_home(), "projects",
                            self.claude_project_slug(self._workspace))
        return {"agent": "claude-code", "native_id": fork_id,
                "path": os.path.join(root, f"{fork_id}.jsonl")}

    async def run_record_turn(self, message: str) -> str:
        """One turn on the fork; the cause its result closed with."""
        await self.dispatch(message)
        done = self._dispatch_done
        if done is None:
            return "error"
        cause = await done
        self.record_reply = "\n".join(self._dispatch_text)
        return cause

    #: ``run_fork``'s ``on_write``: hears each allowed write's arguments.
    on_record_write = None
    #: The fork's reply text (for the log line), set by ``run_record_turn``.
    record_reply: str = ""

    @property
    def record_usage(self) -> dict:
        """The fork's model calls and tokens so far (``record_fork.USAGE_KEYS``)."""
        fork = self._record_fork or {}
        return {**(fork.get("usage") or {}), "calls": len(fork.get("requests") or ())}

    def _count_record_usage(self, usage: dict) -> None:
        """One turn's totals, from its result (a message's own output count
        is partial)."""
        total = self._record_fork.setdefault("usage", {})
        for key, name in (("cache_read", "cache_read_input_tokens"),
                          ("cache_write", "cache_creation_input_tokens"),
                          ("input", "input_tokens"), ("output", "output_tokens")):
            total[key] = total.get(key, 0) + int(usage.get(name, 0) or 0)

    async def _record_fork_hook(self, input_data, tool_use_id, context):
        """PreToolUse on a record fork: reads run, the edit tools run on a
        memory file, everything else is refused without asking (a hidden
        turn has nowhere to show an approval)."""
        name = (input_data or {}).get("tool_name") or ""
        tool_input = (input_data or {}).get("tool_input") or {}
        allow_write = (self._record_fork or {}).get("allow_write")
        if (self._record_fork or {}).get("refuse_tools"):
            from agent_os.agent.record_reply import TOOLS_CLOSED
            decision, why = "deny", TOOLS_CLOSED
        elif name in self._RECORD_READ_TOOLS:
            decision, why = "allow", "reading is allowed"
        elif name in self._RECORD_WRITE_TOOLS:
            path = tool_input.get("file_path") or tool_input.get("notebook_path")
            if callable(allow_write) and allow_write(path):
                decision, why = "allow", "a project memory file"
                if callable(self.on_record_write):
                    self.on_record_write(tool_input)
            else:
                decision, why = "deny", ("This turn records project memory: it may "
                                         "write only the orbital/ memory files.")
        else:
            decision, why = "deny", ("This turn records project memory: it may only "
                                     "read files and edit the orbital/ memory files.")
        if decision == "deny":
            logger.info("record fork refused %s (%s)", name,
                        tool_input.get("file_path") or tool_input.get("command") or "")
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                       "permissionDecision": decision,
                                       "permissionDecisionReason": why}}

    async def start(self, command: str, args: list[str], workspace: str, env: dict | None = None) -> None:
        self._workspace = workspace
        self.start_spec = (command, list(args or []), workspace, dict(env) if env else None)
        # Build env for SDK subprocess: override CLAUDECODE to prevent nested session detection
        # The SDK merges options.env on top of os.environ, so we must explicitly blank it
        sdk_env = dict(env) if env else {}
        sdk_env.pop("CLAUDECODE", None)
        sdk_env["CLAUDECODE"] = ""  # Override os.environ value in subprocess
        self._claude_config_dir = sdk_env.get("CLAUDE_CONFIG_DIR") or None
        if (not self._ephemeral and TODO_TOOLS_ENV not in sdk_env
                and TODO_TOOLS_ENV not in os.environ):
            # The worker's to-do list is its plan on the session row (spec
            # 222). A value the user set themselves is left alone.
            sdk_env[TODO_TOOLS_ENV] = "1"
        options_kwargs: dict = dict(
            cwd=workspace,
            can_use_tool=self._handle_permission,
            cli_path=native_claude_cli(command) or None,
            env=sdk_env,
            # The SDK's 1 MiB default refuses a single stdout line above it
            # and kills its reader (spec 098): a Read of a ~660 KB PNG comes
            # back as a 1.2 MB base64 tool-result line. The CLI already
            # downscales images, so 16 MiB is headroom, not a licence.
            max_buffer_size=16 * 1024 * 1024,
        )
        if not self._ephemeral and self._record_fork is None:
            # Spec 241: an own agent's text (its report) for its card. The
            # CLI sends only its tool calls without this.
            options_kwargs["forward_subagent_text"] = True
        if not self._ephemeral:
            # Claude Code's own system prompt, nothing added (spec 229). It
            # must be asked for: with no value the SDK passes
            # ``--system-prompt ""`` and the worker would have none.
            options_kwargs["system_prompt"] = {
                "type": "preset", "preset": "claude_code"}
        if self._resume_session_id is not None:
            options_kwargs["resume"] = self._resume_session_id
        if self._fork_session:
            # An SDK without the fork options would silently RESUME the
            # parent's own id: two Orbital sessions on one native session
            # (spec 156 invariant). Refuse instead; the spawn path's one
            # fresh retry carries the conversation over with the recap.
            fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", {})
            if "fork_session" not in fields or (
                    self._resume_session_at and "resume_session_at" not in fields):
                raise RuntimeError(
                    "claude-agent-sdk has no fork_session/resume_session_at "
                    "option; cannot fork the native session")
            options_kwargs["fork_session"] = True
            if self._resume_session_at:
                options_kwargs["resume_session_at"] = self._resume_session_at
            logger.info("SDKTransport.start: resume=%s fork_session "
                        "resume_session_at=%s", self._resume_session_id,
                        self._resume_session_at)
        if self.dispatch_mcp:
            # Added beside the user's own MCP servers (no strict mode); the
            # CLI names the tool mcp__orbital__dispatch.
            options_kwargs["mcp_servers"] = {"orbital": {
                "type": "http",
                "url": self.dispatch_mcp["url"],
                "headers": {"Authorization": f"Bearer {self.dispatch_mcp['token']}"},
            }}
            if self.dispatch_mcp.get("connectors"):
                # Connectors shared with workers: a write waits on the user's
                # approval inside the call; Claude Code's per-server tool
                # timeout (ms) otherwise gives up after 60 s (live 2026-11-17).
                options_kwargs["mcp_servers"]["orbital"]["timeout"] = \
                    CONNECTOR_TOOL_TIMEOUT_MS
        allowed: list[str] = []
        if self.dispatch_mcp:
            # Every tool of Orbital's own server runs without Claude Code's
            # prompt in every mode: dispatch and the session reads (the user
            # put this worker in the seat, spec 161) and the connectors
            # Orbital serves, whose writes Orbital approves itself inside the
            # call (its connector card), so Claude asking first would ask
            # twice. Claude Code's own server-wide allow rule.
            allowed.append(ORBITAL_SERVER_RULE)
        if self._orbital_dir and not self._ephemeral:
            # Orbital's own memory files (the end-of-turn record): an asking
            # mode would otherwise put a card up after every turn.
            allowed.append(orbital_folder_rule(self._orbital_dir))
        if allowed:
            options_kwargs["allowed_tools"] = allowed
        if not self._ephemeral:
            mode = self._starting_mode(workspace)
            if mode is not None:
                options_kwargs["permission_mode"] = mode
        if self._record_fork is not None:
            # Spec 224: the fork's id is ours (the ledger names it before the
            # CLI writes anything), and every tool call passes the hook. The
            # tools, system prompt and MCP servers stay the parent's, so the
            # fork's first call reads the parent's cache.
            fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", {})
            if "session_id" not in fields or "hooks" not in fields or _HookMatcher is None:
                raise RuntimeError("claude-agent-sdk cannot pin a fork's id or hook its tools")
            options_kwargs["session_id"] = self._record_fork["session_id"]
            options_kwargs["hooks"] = {"PreToolUse": [
                _HookMatcher(matcher=None, hooks=[self._record_fork_hook])]}
        if self._ephemeral:
            options_kwargs.update(
                extra_args={"no-session-persistence": None},
                tools=[], strict_mcp_config=True, max_turns=1)
        else:
            # Steering: the CLI echoes each user message we write at the
            # moment it takes it in, so a message steered into a running
            # turn is known to be absorbed or still waiting (``steer``).
            options_kwargs["extra_args"] = {
                "replay-user-messages": None,
                # Bypass Permissions as an option, not on (CLI flag): without
                # it the CLI refuses a live switch to bypassPermissions
                # ("the session was not launched with
                # --dangerously-skip-permissions", live 2026-12-09), both the
                # pill's pick and the fallback for a refused Auto.
                "allow-dangerously-skip-permissions": None,
            }
        if self._read_only:
            # An allowlist of Claude Code's own tools (``--tools``) and only
            # Orbital's MCP server: no shell, no edits, no other agents, and
            # nothing that reaches the network with what it read.
            options_kwargs.update(tools=list(READ_ONLY_TOOLS), strict_mcp_config=True,
                                  permission_mode="default",
                                  allowed_tools=[ORBITAL_SERVER_RULE] if self.dispatch_mcp else [])
        if self._model is not None:
            options_kwargs["model"] = self._model
        if self._effort is not None and "effort" in getattr(
                ClaudeAgentOptions, "__dataclass_fields__", {}):
            # The SDK renders this as ``--effort <value>``; an SDK too old to
            # know the field keeps the CLI default rather than failing.
            options_kwargs["effort"] = self._effort
        logger.info("SDKTransport.start: model=%s effort=%s resume=%s mode=%s (%s)",
                    self._model, self._effort, bool(self._resume_session_id),
                    options_kwargs.get("permission_mode"), self._mode_source)
        options = ClaudeAgentOptions(**options_kwargs)
        self._client = ClaudeSDKClient(options=options)
        self._session_cost_seen = 0.0
        try:
            await self._client.connect()
        except Exception as exc:
            # Spec 116 D9: the SDK's refusal to spawn npm's claude.cmd shim
            # means no native claude.exe exists beside it — an npm layout
            # older than 2.1.114, or a 2.1.114+ install whose postinstall
            # left the stub. Say that, and what to do, instead of the SDK's
            # batch-script paragraph. Everything else re-raises untouched.
            if BATCH_REFUSAL_PREFIX in str(exc):
                raise RuntimeError(
                    f"Claude Code at {options_kwargs['cli_path']} has no native "
                    f"claude.exe (npm layout older than 2.1.114 or an incomplete "
                    f"install); open Settings → Sub-agents and click Update"
                ) from exc
            raise
        self._alive = True
        self._capture_process_handle()
        self._ensure_reader()
        if not self._ephemeral and self._record_fork is None:
            await self._publish_server_commands()

    _read_only = False

    def set_read_only(self) -> None:
        """Start this process unable to change anything (spec 226), whatever
        the user's mode says. Before ``start`` only."""
        self._read_only = True

    def _starting_mode(self, workspace: str) -> str | None:
        """The mode this worker starts in (rule 4): the user's pick, else
        the user's own ``permissions.defaultMode`` (None: the CLI applies it
        itself), else the manifest's unattended mode (Auto)."""
        if self._mode_pick:
            self._mode_source = "user"
            self._mode_requested = self._mode_pick
            return self._mode_pick
        if permission_modes.claude_saved_default(workspace) is not None:
            self._mode_source = "agent"
            return None
        self._mode_source = "orbital"
        self._mode_requested = self._mode_spec.unattended
        return self._mode_spec.unattended

    def _on_reported_mode(self, subtype: str, mode) -> None:
        """``init`` (every turn) and ``status`` (a change) carry the CLI's
        own ``permissionMode``. A change Orbital did not ask for is the
        agent's own (leaving plan mode), except Orbital's unattended default
        reported away right after start: the CLI refused it."""
        if not isinstance(mode, str) or not mode:
            return
        requested = self._mode_requested
        if requested is not None and mode == requested:
            if subtype == "status":
                self._mode_requested = None
            self._report_mode(mode)
            return
        if (subtype == "status" and requested is not None
                and self._mode_source == "orbital"
                and requested == self._mode_spec.unattended
                and self._mode_spec.fallback and self._mode_fallback is None):
            logger.warning(
                "SDKTransport: Claude Code refused permission mode %s (reported %s); "
                "running %s instead", requested, mode, self._mode_spec.fallback)
            self._report_mode(mode)
            self._mode_fallback = asyncio.ensure_future(
                self._switch_mode(self._mode_spec.fallback))
            return
        if subtype == "status":
            self._mode_requested = None
        self._report_mode(mode, by_agent=subtype == "status")

    async def _switch_mode(self, mode: str) -> bool:
        client = self._client
        if client is None or not self._alive:
            return False
        self._mode_requested = mode
        try:
            await client.set_permission_mode(mode)
        except Exception as exc:  # noqa: BLE001 — the old mode stays
            self._mode_requested = None
            logger.warning("SDKTransport: set_permission_mode(%s) failed: %s", mode, exc)
            return False
        self._report_mode(mode)
        return True

    async def set_permission_mode(self, mode: str) -> bool:
        """The pill's pick on a live worker, applied now (Claude Code's own
        control request; streaming mode only, which Orbital uses)."""
        self._mode_source = "user"
        self._mode_pick = mode
        return await self._switch_mode(mode)

    async def _publish_server_commands(self) -> None:
        """Spec 166: the CLI's ``initialize`` response (stored by the SDK at
        connect, no round trip) lists its slash commands."""
        from agent_os.daemon_v2.worker_commands import claude_commands
        try:
            info = await self._client.get_server_info()
        except Exception as exc:  # noqa: BLE001 — an older SDK; display data only
            logger.info("SDKTransport: no server info (%s)", exc)
            return
        self._publish_commands(claude_commands(info))

    def _capture_process_handle(self) -> None:
        """Capture the claude subprocess handle for own-the-kill teardown.

        Reaches into the SDK's subprocess transport (read-only) for the spawned
        process. Stores a ``psutil.Process`` (identity-checked by pid+create_time,
        so a recycled PID raises ``NoSuchProcess`` rather than signalling an
        innocent process) plus the raw anyio handle for best-effort FD close.
        """
        try:
            raw = self._client._transport._process  # anyio Process
        except Exception:
            logger.warning("SDKTransport: could not reach subprocess handle; "
                           "teardown will rely on disconnect() only")
            return
        self._raw_proc = raw
        pid = getattr(raw, "pid", None)
        if pid is None:
            return
        try:
            import psutil
            self._proc = psutil.Process(pid)
        except Exception:
            logger.warning("SDKTransport: could not wrap subprocess pid=%s in "
                           "psutil.Process", pid, exc_info=True)
        # Windows: the worker (and its shells) die with the daemon.
        from agent_os.utils.windows_job import assign_worker
        assign_worker(pid)

    @property
    def dispatch_pending(self) -> bool:
        """True between ``dispatch()`` and the result that closes it."""
        return self._pending_dispatch

    async def send(self, message: str) -> str | None:
        """Blocking variant: dispatch, then wait for the dispatch-origin
        boundary on the same reader (no second consumer of the SDK stream).
        Events still flow to ``read_stream()``; the collected message text
        is returned."""
        if self._client is None:
            return "Error: SDK client not initialized"
        try:
            await self.dispatch(message)
        except Exception as e:
            return f"Error: SDK query failed: {e}"
        done = self._dispatch_done
        if done is None:
            return "(no response)"
        cause = await done
        parts, self._dispatch_text = self._dispatch_text, []
        if self._ephemeral and cause != "success":
            # Half an answer of a failed turn is not an answer.
            return f"Error: the turn did not complete ({cause})"
        if not parts:
            return "(no response)"
        return "\n".join(parts)

    async def dispatch(self, message: str, *, prompt_uuid: str | None = None) -> None:
        """Send query without waiting for response. Events flow via read_stream().

        ``prompt_uuid`` (spec 156 §5.4) is the native uuid the CLI stores on
        this prompt's transcript entry: the prompt goes out as one streamed
        user message carrying it instead of a bare string. Every daemon
        dispatch passes ``prompt_uuid_for(dispatch_id)``.

        Marks a dispatch pending; the reader's next ``ResultMessage`` closes
        it (``turn_complete`` with ``origin="dispatch"``). A dispatch issued
        while one is still pending closes the prior boundary as ``stopped``
        first, as the per-dispatch consumer's cancel used to, so the
        daemon's dispatch-id FIFO stays paired one boundary per dispatch.
        """
        if self._client is None:
            raise RuntimeError("SDK client not initialized — call start() first")

        if self._pending_dispatch:
            logger.warning("dispatch while a dispatch is pending; closing the "
                           "prior boundary as stopped")
            self._close_dispatch("stopped")

        # Spec 197: a turn that ended without a result leaves nothing behind.
        self._turn_limited = False
        self._held_error_text = []
        self._turn_limit_signals = []
        self._steers_waiting = set()
        self._held_result = False
        self._held_echo_seen = False
        self._cancel_steer_echo_timer()
        self._cancel_prompt_start_timer()
        self._last_prompt_uuid = prompt_uuid
        # Only a stamped prompt can be recognised in the echo (and only a
        # non-ephemeral client asks for echoes, start()).
        self._prompt_echo_seen = not (prompt_uuid and not self._ephemeral)
        if prompt_uuid:
            await self._client.query(_one_prompt(message, prompt_uuid))
        else:
            await self._client.query(message)

        self._pending_dispatch = True
        self._dispatch_text = []
        self._dispatch_done = asyncio.get_running_loop().create_future()
        self._ensure_reader()

    #: Steering capability (SubAgentManager reads it before ``steer``).
    supports_steer = True
    #: How long a result held for a steered message waits, with nothing
    #: arriving from the CLI, for a sign that the message's turn started: its
    #: ``init`` (within milliseconds of the result, live 2026-12-02) or the
    #: message's echo (with the turn's first output). Silence this long after
    #: a result means no such turn is coming: the dispatch ends with the held
    #: result instead of staying open until the user presses Stop.
    STEER_ECHO_TIMEOUT_S = 60.0

    async def steer(self, message: str) -> bool:
        """Write ``message`` into the dispatch that is running now.

        True: the CLI has it, and it belongs to this dispatch (taken in
        alongside the next tool result, or run as the CLI's next turn; either
        way the dispatch ends once, after it). False: no dispatch is running
        (or the write failed), so the caller sends it as a new dispatch.

        The uuid is registered before the write, with no await between the
        check and the registration, so a result that lands during the write
        cannot end the dispatch under it."""
        if (self._client is None or self._ephemeral or not self._alive
                or not self._pending_dispatch):
            return False
        steer_uuid = str(uuid.uuid4())
        self._steers_waiting.add(steer_uuid)
        try:
            await self._client.query(_one_prompt(message, steer_uuid))
        except Exception as exc:  # noqa: BLE001 — the caller falls back
            logger.warning("SDKTransport: steer write failed (%s)", exc)
            self._steers_waiting.discard(steer_uuid)
            self._release_held_result()
            return False
        return True

    def _release_held_result(self) -> None:
        """A result was held for a steer that is no longer waiting: end the
        dispatch with it now."""
        if self._held_result and not self._steers_waiting and self._pending_dispatch:
            cause = self._held_cause
            self._held_result = False
            self._close_dispatch(cause)

    def _note_user_echo(self, msg) -> bool:
        """``--replay-user-messages``: the CLI's echo of a user message we
        wrote. True when it is one (no transcript value: the chat row is the
        daemon's). A steer's echo means the model has it.

        Matched by the uuid we chose, whatever shape the content has (a
        string, or a list of content blocks): a tool result or a command's
        output frame carries a uuid of the CLI's own."""
        if not isinstance(msg, UserMessage):
            return False
        echo = getattr(msg, "uuid", None)
        if not echo:
            return False
        if echo in self._steers_waiting:
            self._steers_waiting.discard(echo)
            # Its turn is running (or it was taken into the running one):
            # the next result is that turn's, however long it takes.
            self._held_echo_seen = True
            self._cancel_steer_echo_timer()
            return True
        if echo == self._last_prompt_uuid:
            self._prompt_echo_seen = True
            self._cancel_prompt_start_timer()
            return True
        return False

    def _cancel_steer_echo_timer(self) -> None:
        timer = self._steer_echo_timer
        self._steer_echo_timer = None
        if timer is not None:
            timer.cancel()

    def _arm_steer_echo_timer(self) -> None:
        """(Re)start the wait for a steer's echo after a held result."""
        self._cancel_steer_echo_timer()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._steer_echo_timer = loop.call_later(
            self.STEER_ECHO_TIMEOUT_S, self._steer_echo_timed_out)

    def _steer_echo_timed_out(self) -> None:
        self._steer_echo_timer = None
        if not (self._held_result and self._steers_waiting and self._pending_dispatch):
            return
        self._end_hold_without_echo(
            self._held_cause,
            f"nothing arrived for {self.STEER_ECHO_TIMEOUT_S:g}s after the held result")

    def _end_hold_without_echo(self, cause: str, why: str) -> None:
        """End the dispatch although a steered message was never echoed. We
        cannot tell whether the model saw it, so it is not sent again (that
        could deliver it twice); the warning is the record."""
        logger.warning(
            "SDKTransport: %d steered message(s) were never echoed by the CLI "
            "(%s); ending the dispatch (%s) instead of holding it open. The "
            "model may not have seen them.",
            len(self._steers_waiting), why, cause)
        self._steers_waiting = set()
        self._close_dispatch(cause)

    #: How long a dispatch whose prompt the CLI has not taken in yet waits,
    #: after a result of some other turn (a leftover task notification), with
    #: nothing arriving from the CLI, for a sign that the prompt's turn began:
    #: its ``init`` or the prompt's echo. Then the dispatch ends anyway.
    PROMPT_START_TIMEOUT_S = 60.0

    def _cancel_prompt_start_timer(self) -> None:
        timer = self._prompt_start_timer
        self._prompt_start_timer = None
        if timer is not None:
            timer.cancel()

    def _arm_prompt_start_timer(self) -> None:
        self._cancel_prompt_start_timer()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._prompt_start_timer = loop.call_later(
            self.PROMPT_START_TIMEOUT_S, self._prompt_start_timed_out)

    def _prompt_start_timed_out(self) -> None:
        self._prompt_start_timer = None
        if not self._pending_dispatch or self._prompt_echo_seen:
            return
        logger.warning(
            "SDKTransport: the dispatch's prompt was never taken in (no echo, "
            "nothing from the CLI for %gs after another turn's result); "
            "ending the dispatch instead of holding it open",
            self.PROMPT_START_TIMEOUT_S)
        self._close_dispatch("success")

    def _ensure_reader(self) -> None:
        """Start the persistent reader if it is not running."""
        task = self._reader_task
        if task is not None and not task.done():
            return
        self._reader_task = asyncio.create_task(
            self._reader_loop(), name=f"sdk-reader-{id(self)}")
        self._reader_task.add_done_callback(self._on_reader_done)

    def _on_reader_done(self, task: "asyncio.Task") -> None:
        """Log a reader that died by exception (never silently)."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is None or isinstance(exc, asyncio.CancelledError):
            return
        logger.error("SDKTransport: persistent reader raised", exc_info=exc)

    @property
    def background_agents(self) -> list[str]:
        """Descriptions of Claude Code's own background jobs still running
        (the Agent tool's async agents, the shells they started, and the main
        agent's run_in_background shells). The worker's status reports them
        while its turn is closed."""
        return list(self._background_agents.values())

    @property
    def background_jobs(self) -> list[tuple[str | None, str]]:
        """``(tool_use_id, description)`` of each job in
        ``background_agents``: the tool call that started it, so a reader
        can tell it apart from the registry's record of the same shell."""
        return [(self._background_tool_ids.get(tid), desc)
                for tid, desc in self._background_agents.items()]

    def _track_background_task(self, msg) -> None:
        """Keep ``_background_agents`` from the CLI's task frames.

        ``TaskStartedMessage`` adds an agent task (``local_agent`` /
        ``local_workflow``, anything but ``local_bash``), a shell a
        background agent started (``local_bash`` with
        ``data.owned_by_subagent``, live-captured 2026-11-22: the agent's own
        notification can come while its shell still runs, and it resumes
        when the shell ends), and the main agent's own ``run_in_background``
        shell (``local_bash`` with ``data.is_backgrounded``, live-captured
        2026-12-21: started when the shell process really starts, however
        long after the Bash call that is; a foreground Bash call is a
        ``local_bash`` task too, with ``is_backgrounded`` False, and is not
        tracked). A terminal ``TaskNotificationMessage`` or
        ``TaskUpdatedMessage`` removes it.

        The main agent's shells were left to the BackgroundWorkRegistry's
        process anchor alone until 2026-12-21; a shell that started after
        its 6 s capture window then read as finished, and the idle sweep
        stopped the worker under it. The registry still anchors them (the
        user's Stop kills and reports that subtree).

        None of this holds the dispatch: the main agent's result closes it,
        and its follow-up turn after a job ends arrives as a self turn.
        """
        before = len(self._background_agents)
        if _TaskStarted and isinstance(msg, _TaskStarted):
            tid = getattr(msg, "task_id", None)
            data = getattr(msg, "data", None) or {}
            if tid and (getattr(msg, "task_type", None) != "local_bash"
                        or data.get("owned_by_subagent") is True
                        or data.get("is_backgrounded") is True):
                self._background_agents[tid] = (
                    getattr(msg, "description", None) or tid)
                tool_id = getattr(msg, "tool_use_id", None)
                if tool_id:
                    self._background_tool_ids[tid] = tool_id
        elif ((_TaskNotification and isinstance(msg, _TaskNotification))
              or (_TaskUpdated and isinstance(msg, _TaskUpdated)
                  and getattr(msg, "status", None) in _TERMINAL_TASK_STATUSES)):
            tid = getattr(msg, "task_id", None)
            if tid:
                self._background_agents.pop(tid, None)
                self._background_tool_ids.pop(tid, None)
        if len(self._background_agents) != before:
            self._status_changed()

    def _forget_background_agents(self) -> None:
        """The CLI process is gone, and its background agents with it."""
        self._background_tool_ids = {}
        for task_id in self._own_agents_running:
            self._event_queue.put_nowait(self._own_agent_ended(task_id, "stopped"))
        self._own_agents_running = set()
        if self._background_agents:
            self._background_agents = {}
            self._status_changed()

    # ── Spec 241: the agents Claude Code starts itself ────────────────────

    def _own_agent_task_events(self, msg) -> list[TransportEvent]:
        """An own agent's start or end, from the CLI's task frames. An agent
        started by another own agent (``spawn_depth`` above 1) has no card."""
        if _TaskStarted and isinstance(msg, _TaskStarted):
            model = self._agent_call_models.pop(msg.tool_use_id, None)
            data = msg.data
            if (msg.task_type != "local_agent" or not msg.tool_use_id
                    or (data.get("spawn_depth") or 1) != 1):
                return []
            self._own_agents[msg.tool_use_id] = msg.task_id
            self._own_agents_running.add(msg.task_id)
            return [TransportEvent(event_type="own_agent", data={
                "op": "started", "task_id": msg.task_id,
                "call_id": msg.tool_use_id, "description": msg.description,
                "prompt": data.get("prompt") or "",
                "agent_type": data.get("subagent_type"), "model": model})]
        if ((_TaskNotification and isinstance(msg, _TaskNotification))
                or (_TaskUpdated and isinstance(msg, _TaskUpdated))):
            if (msg.task_id not in self._own_agents_running
                    or msg.status not in _OWN_AGENT_END):
                return []
            # The first terminal frame ends it; its report came before
            # (live 2026-12-30). What follows has no run to belong to.
            self._own_agents_running.remove(msg.task_id)
            error = (getattr(msg, "patch", None) or {}).get("error")
            return [self._own_agent_ended(
                msg.task_id, _OWN_AGENT_END[msg.status], error)]
        return []

    @staticmethod
    def _own_agent_ended(task_id: str, status: str, error=None) -> TransportEvent:
        return TransportEvent(event_type="own_agent", data={
            "op": "ended", "task_id": task_id, "status": status,
            "error": error if isinstance(error, str) else ""})

    def _own_agent_steps(self, msg) -> list[TransportEvent]:
        """An own agent's message as steps of its card. Reads the message and
        the run table only: nothing of the worker's own state (its reply, its
        model, its token figures) is touched. ``event`` is the step as the
        worker's own would be."""
        task_id = self._own_agents.get(msg.parent_tool_use_id)
        if task_id not in self._own_agents_running or not isinstance(msg.content, list):
            return []
        steps: list[TransportEvent] = []
        for block in msg.content:
            if isinstance(block, TextBlock):
                # A user message's text is the brief, or the CLI's own words.
                if isinstance(msg, AssistantMessage) and block.text.strip():
                    steps.append(TransportEvent(
                        event_type="message", data={"text": block.text},
                        raw_text=block.text))
            elif isinstance(block, ToolUseBlock):
                steps.append(_tool_use_event(block))
            elif isinstance(block, ThinkingBlock):
                if (block.thinking or "").strip():
                    steps.append(TransportEvent(
                        event_type="thinking", data={"text": block.thinking},
                        raw_text=block.thinking))
            elif isinstance(block, ToolResultBlock):
                steps.append(_tool_result_event(
                    block, _tool_result_text(block.content)))
        return [TransportEvent(event_type="own_agent", data={
            "op": "step", "task_id": task_id, "event": step}) for step in steps]

    #: The wait for the CLI's answer to one ``stop_task``.
    STOP_OWN_AGENT_TIMEOUT_S = 10.0

    async def stop_own_agent(self, task_id: str) -> bool:
        """Stop one own agent; False when it does not run. Its card closes
        from the CLI's terminal frame. Raises when the CLI refuses or does
        not answer in time."""
        if task_id not in self._own_agents_running:
            return False
        await asyncio.wait_for(self._client.stop_task(task_id),
                               self.STOP_OWN_AGENT_TIMEOUT_S)
        return True

    async def _reader_loop(self) -> None:
        """Read the SDK stream for the life of the client (spec 129 §5A).

        Every message is turned into events exactly as the per-dispatch
        consumer did. Attribution: a ``ResultMessage`` closes the pending
        dispatch if one is pending (the "next result answers the dispatch"
        semantic ``receive_response()`` had — the CLI merges queued user
        messages into an in-flight turn, so no matching by id is attempted);
        otherwise it ends a turn the CLI started on its own, emitted as
        ``turn_complete(origin="self")`` with ``cause`` from ``is_error``.

        The closing ``turn_complete`` of a dispatch carries an honest cause:
        ``success`` (final result, ``is_error`` False), ``stopped`` (a
        deliberate ``stop()``/reap, or a newer dispatch superseding it),
        ``error`` (an error result, a stream exception, or the stream ending
        with the dispatch open — external process death).

        A ``MessageParseError`` is raised in the parse step while the SDK's
        reader carries on: it is reported and reading resumes. Any other
        exception ended the SDK reader (spec 098): emit error +
        turn_complete, mark dead, kill the process so the next dispatch
        rebuilds the client with resume.
        """
        dead_reader_error: Exception | None = None
        try:
            while True:
                try:
                    async for msg in self._client.receive_messages():
                        await self._handle_message(msg)
                    break  # "end": the stream closed (process exit / disconnect)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning("SDKTransport: reader error: %s", e)
                    await self._event_queue.put(TransportEvent(
                        event_type="error",
                        data={"error": str(e)},
                        raw_text=f"Error: {e}",
                    ))
                    if isinstance(e, _MessageParseError):
                        continue  # the SDK reader is fine; keep reading
                    # Settled BEFORE turn_complete: the handle's queued-prompt
                    # drain runs on that event and must already see
                    # is_alive() False, or it dispatches into the dead client.
                    if await self._reader_died(e):
                        dead_reader_error = e
                    break
            self._forget_background_agents()
            if self._pending_dispatch:
                logger.warning("SDKTransport: stream ended with a dispatch pending")
                self._close_dispatch("error")
            elif dead_reader_error is not None:
                # Between dispatches: the worker's own turn (if any) is over.
                self._emit_turn_complete(origin="self", cause="error")
        except asyncio.CancelledError:
            if self._pending_dispatch:
                self._close_dispatch("stopped")
            raise
        # After turn_complete, so the turn end reaches the user without
        # waiting on the kill.
        if dead_reader_error is not None:
            await self._kill_after_reader_death(dead_reader_error)
            # The worker is gone, though read_stream() stays open on _alive.
            self._status_changed()

    async def _handle_message(self, msg) -> None:
        self._track_background_task(msg)
        if isinstance(msg, SystemMessage) and getattr(msg, "subtype", None) in ("init", "status"):
            self._on_reported_mode(msg.subtype, (getattr(msg, "data", None) or {}).get("permissionMode"))
        if self._note_user_echo(msg):
            return
        if (self._prompt_start_timer is not None
                and not isinstance(msg, ResultMessage)):
            if (isinstance(msg, SystemMessage)
                    and getattr(msg, "subtype", None) == "init"):
                # A turn opened after the stray result: the prompt's, most
                # likely (its echo comes only with its first output). Its
                # result decides; no clock meanwhile.
                self._cancel_prompt_start_timer()
            else:
                self._arm_prompt_start_timer()
        if (self._steer_echo_timer is not None
                and not isinstance(msg, ResultMessage)):
            if (isinstance(msg, SystemMessage)
                    and getattr(msg, "subtype", None) == "init"):
                # The CLI opened another turn right after the held result
                # (live 2026-12-02: ``init`` follows the result within
                # milliseconds, the steer's echo only with the turn's first
                # output, however long the model thinks first). That turn's
                # result ends the dispatch, echo or not: stop the clock.
                self._cancel_steer_echo_timer()
            else:
                # Other output after the held result: silence is counted
                # from the CLI's last message.
                self._arm_steer_echo_timer()
        for event in self._message_to_events(msg):
            if self._pending_dispatch and event.event_type == "message":
                self._dispatch_text.append(event.raw_text)
            await self._event_queue.put(event)
        if isinstance(msg, ResultMessage):
            origin = getattr(msg, "origin", None)
            self._on_result(
                bool(getattr(msg, "is_error", False)),
                origin_kind=origin.get("kind") if isinstance(origin, dict) else None,
                num_turns=getattr(msg, "num_turns", None))
            self._maybe_ask_mcp_status()

    # Agent-held connectors: Claude Code's own MCP servers, as it reports
    # them. Every turn's init lists them; claude.ai servers are often still
    # ``pending`` there, so one get_mcp_status after such a turn settles it.
    _mcp_pending = False
    _mcp_status_task = None
    #: The whole budget of that one follow-up request.
    MCP_STATUS_BUDGET_S = 10.0

    def _report_mcp_servers(self, mcp_servers) -> None:
        from agent_os.daemon_v2.agent_connectors import claude_servers
        servers = claude_servers(mcp_servers)
        if servers is None:
            return
        self._mcp_pending = any(s["status"] == "pending" for s in servers)
        self._publish_mcp_servers(servers)

    def _maybe_ask_mcp_status(self) -> None:
        """Once per process, after a turn whose init said ``pending``, in the
        background: never delays the turn's end or the next dispatch."""
        if (not self._mcp_pending or self._mcp_status_task is not None
                or self._mcp_servers_sink is None or self._client is None):
            return
        try:
            self._mcp_status_task = asyncio.get_running_loop().create_task(
                self._ask_mcp_status(), name=f"sdk-mcp-status-{id(self)}")
        except RuntimeError:
            pass

    async def _ask_mcp_status(self) -> None:
        from agent_os.daemon_v2.agent_connectors import claude_servers
        try:
            result = await asyncio.wait_for(self._client.get_mcp_status(),
                                            self.MCP_STATUS_BUDGET_S)
        except Exception as exc:  # noqa: BLE001 — display data only
            logger.debug("SDKTransport: get_mcp_status failed (%s)", exc)
            return
        servers = claude_servers(result.get("mcpServers")
                                 if isinstance(result, dict) else None)
        if servers is not None:
            self._publish_mcp_servers(servers)

    def _on_result(self, is_error: bool, *, origin_kind: str | None = None,
                   num_turns: int | None = None) -> None:
        # The result of a turn the CLI ran for something other than a user
        # prompt: ``origin`` names it (claude-agent-sdk: ``None`` or
        # ``human`` for our own prompt; ``task-notification`` for a
        # background job's notification).
        foreign = origin_kind is not None and origin_kind != "human"
        if foreign and num_turns == 0:
            # Live 2026-12-21: on ``--resume`` after the CLI was stopped with
            # a shell running, it first records a leftover "stopped"
            # notification with no model call and sends this empty result.
            # Nothing ran: it is no turn of the worker's, and it does not
            # end a dispatch.
            logger.info("SDKTransport: a %s result with no turn (num_turns=0) "
                        "is not a turn; ignored", origin_kind)
            if self._pending_dispatch and not self._prompt_echo_seen:
                self._arm_prompt_start_timer()
            return
        if not self._pending_dispatch:
            self._emit_turn_complete(
                origin="self", cause="error" if is_error else "success")
            return
        if foreign and not self._prompt_echo_seen:
            # The dispatch's prompt has not been taken in (no echo), so this
            # turn did not answer it: the prompt runs next, and its result
            # closes the dispatch. The turn's rows already carry the
            # dispatch's id (it was pending); its end is not reported apart.
            logger.info("SDKTransport: a %s turn ended before the dispatch's "
                        "prompt was taken in; the dispatch stays open",
                        origin_kind)
            self._arm_prompt_start_timer()
            return
        if self._steers_waiting:
            if self._held_result and not self._held_echo_seen:
                # A second result with no echo since the one we held: the
                # turn the CLI ran after it is over, and holding again would
                # hold for ever (2026-12-02). This result ends the dispatch.
                self._end_hold_without_echo(
                    "error" if is_error else "success",
                    "a second result arrived with no echo in between")
                return
            # A message steered into this dispatch was not taken in before
            # the turn ended: the CLI runs it as its next turn (probe
            # 2026-11-26), which is still this dispatch. Its result ends it.
            self._held_result = True
            self._held_cause = "error" if is_error else "success"
            self._held_echo_seen = False
            self._arm_steer_echo_timer()
            return
        # The main agent's own result ends the dispatch even while its
        # background agents run: they are background jobs
        # (``background_agents``), and the turn the CLI runs when one ends
        # is read live and ends as a self turn.
        self._close_dispatch("error" if is_error else "success")

    def _close_dispatch(self, cause: str) -> None:
        """Emit the pending dispatch's boundary and clear it."""
        self._pending_dispatch = False
        self._steers_waiting = set()
        self._held_result = False
        self._held_echo_seen = False
        self._cancel_steer_echo_timer()
        self._cancel_prompt_start_timer()
        self._prompt_echo_seen = True
        self._emit_turn_complete(origin="dispatch", cause=cause)
        done = self._dispatch_done
        self._dispatch_done = None
        if done is not None and not done.done():
            done.set_result(cause)

    def _emit_turn_complete(self, *, origin: str, cause: str) -> None:
        """Queue is unbounded, so put_nowait never suspends — safe from the
        cancellation path and from a timer callback. The event carries the
        thread's resume identity (session_id + model) so the daemon can
        persist it (TASK-resume-persistence), and ``origin`` so the consume
        loop can tell a dispatch boundary from a self-initiated turn's end."""
        # Spec 224: the entry that closed this turn is where a record fork
        # of it is cut, so a fork made later never holds the next turn.
        self.record_cut = self._last_entry_uuid
        self._event_queue.put_nowait(TransportEvent(
            event_type="turn_complete",
            data={
                "cause": cause,
                "origin": origin,
                "session_id": self._session_id,
                "model": self._last_model,
            },
        ))

    # The SDK reader's own shutdown (send "error", then "end") can still be in
    # flight when the consumer sees the error; allow it this long to finish.
    READER_EXIT_GRACE_S: float = 2.0

    def _sdk_read_task(self):
        """The SDK's background stdout reader, or None when unreachable.

        claude-agent-sdk 0.1.x stores an ``asyncio.Task``; 0.2.x wraps it in
        its own ``TaskHandle`` (``_internal/_task_compat``). Both expose
        ``done()``, which is all the dead-reader check needs, so duck-type on
        that instead of a class — an ``isinstance(asyncio.Future)`` check
        silently disabled this whole path on 0.2.x.
        """
        task = getattr(getattr(self._client, "_query", None), "_read_task", None)
        return task if callable(getattr(task, "done", None)) else None

    async def _reader_died(self, exc: Exception) -> bool:
        """True when ``exc`` ended the SDK's reader.

        Any exception inside the SDK's reader task (a line over
        ``max_buffer_size``, the CLI exiting mid-turn) ends that task for
        good: nothing reads the CLI's stdout again, so a reused client takes
        the next query and never answers (reproduced on spec 098).
        ``is_alive()`` reports the dead reader so the manager rebuilds the
        client with resume. A ``MessageParseError`` is raised in the
        consumer's parse step while the reader carries on, so it never
        qualifies.
        """
        if isinstance(exc, _MessageParseError):
            return False
        task = self._sdk_read_task()
        if task is None:
            return False
        if not task.done():
            # Poll rather than asyncio.wait(): a 0.2.x TaskHandle is not an
            # awaitable Future, and its wait() re-raises the reader's error.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.READER_EXIT_GRACE_S
            while not task.done() and loop.time() < deadline:
                await asyncio.sleep(0.02)
        return task.done()

    async def _kill_after_reader_death(self, exc: Exception) -> None:
        """Kill the claude process behind a dead reader.

        Makes the not-alive verdict true for ``list_active()``, which evicts
        a not-alive adapter without ``stop()`` and would otherwise orphan a
        CLI still holding the session.
        """
        proc = self._proc
        logger.warning(
            "SDKTransport: the SDK message reader died (%s); killing claude "
            "pid=%s — the next dispatch rebuilds the client with resume",
            exc, getattr(proc, "pid", None))
        if proc is None:
            return
        try:
            from agent_os.agent.transports.process_kill import kill_process_tree
            await kill_process_tree(proc, label="sdk")
        except Exception:
            logger.exception("SDKTransport: kill after reader death raised")

    async def read_stream(self) -> AsyncIterator[TransportEvent]:
        """Yield events from the queue. Waits for events while alive."""
        while self._alive:
            try:
                event = await asyncio.wait_for(self._event_queue.get(), timeout=0.5)
                yield event
            except asyncio.TimeoutError:
                continue

    async def stop(self) -> None:
        # Deny any pending approvals
        for request_id, future in list(self._pending_approvals.items()):
            if not future.done():
                future.set_result(False)
        self._pending_approvals.clear()
        self._pending_approval_data.clear()
        for pending in list(self._pending_interactions.values()):
            if not pending["future"].done():
                pending["future"].set_result(None)
        self._status_changed()

        # Cancel the persistent reader BEFORE disconnecting the client. If
        # the order were reversed, the reader would observe a None/closed
        # client mid-iteration and surface a spurious error. A pending
        # dispatch gets its ``stopped`` boundary from the cancellation path.
        reader = self._reader_task
        if reader is not None and not reader.done():
            reader.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(reader, return_exceptions=True),
                    timeout=5.0,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "SDKTransport: reader did not cancel within 5s; "
                    "proceeding with disconnect"
                )
        self._reader_task = None
        if self._pending_dispatch:
            # The reader was cancelled before it ever ran (no body to emit
            # from): the boundary still has to be written.
            self._close_dispatch("stopped")
        self._background_agents = {}
        self._background_tool_ids = {}
        self._own_agents_running = set()

        # 1. Best-effort graceful disconnect. The SDK's Query.close() exits an
        #    anyio task group that was entered in a DIFFERENT task (the one that
        #    connected), so on the daemon's reap/eviction path this raises
        #    "Attempted to exit cancel scope in a different task" — which is
        #    EXPECTED and harmless here. Termination does NOT depend on it
        #    succeeding (FINDINGS-reap-confirmation; Direction B).
        if self._client is not None:
            try:
                await self._client.disconnect()
                logger.debug("SDKTransport.stop: disconnect() returned cleanly")
            except Exception as e:
                logger.debug("SDKTransport.stop: disconnect() best-effort failed "
                             "(expected cross-task): %r", e)

        # 2. Own the kill: terminate the claude process tree ourselves,
        #    independent of the SDK. Snapshots descendants, SIGTERM→SIGKILL,
        #    reaps the parent zombie, never blocks the loop.
        if self._proc is not None:
            try:
                from agent_os.agent.transports.process_kill import kill_process_tree
                outcome = await kill_process_tree(self._proc, label="sdk")
                if not outcome.parent_dead:
                    logger.error("SDKTransport.stop: claude subprocess survived "
                                 "kill; PID may leak")
            except Exception:
                logger.exception("SDKTransport.stop: kill_process_tree raised")

        # 3. Explicitly close subprocess stdio. The leaked SDK task group may
        #    not, so close FDs ourselves to avoid descriptor growth across
        #    dispatch→reap cycles.
        await self._close_subprocess_fds()

        self._client = None
        self._proc = None
        self._raw_proc = None
        self._alive = False
        self._session_id = None

    async def _close_subprocess_fds(self) -> None:
        """Best-effort close of the claude subprocess stdio streams."""
        raw = self._raw_proc
        if raw is None:
            return
        for name in ("stdin", "stdout", "stderr"):
            stream = getattr(raw, name, None)
            if stream is None:
                continue
            try:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()
                    continue
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
            except Exception:
                logger.debug("SDKTransport: closing %s failed", name, exc_info=True)

    def is_alive(self) -> bool:
        # A finished SDK reader means a dead client even though stop() never
        # ran (see _reader_died). read_stream() keeps using _alive so
        # the dying turn's error and turn_complete still drain.
        if not self._alive:
            return False
        task = self._sdk_read_task()
        return task is None or not task.done()

    def _is_attached_file_read(self, tool_name: str, tool_input) -> bool:
        """A read-category tool (Read/Grep/Glob/LS…) aimed at an attached file."""
        if tool_name not in _READ_TOOLS or not isinstance(tool_input, dict):
            return False
        for key in ("file_path", "path", "notebook_path"):
            if self.read_is_granted(tool_input.get(key)):
                return True
        return False

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def respond_to_permission(self, permission_id: str, approved: bool) -> None:
        """Resolve a pending permission request."""
        future = self._pending_approvals.pop(permission_id, None)
        self._pending_approval_data.pop(permission_id, None)
        if future is not None and not future.done():
            future.set_result(approved)
        self._status_changed()

    async def _handle_permission(self, tool_name: str, tool_input: dict, context) -> "PermissionResultAllow | PermissionResultDeny":
        """Called by the SDK when a tool needs permission.

        Emits a permission_request TransportEvent and waits for approval
        via respond_to_permission().
        """
        if self._read_only:
            # What still asks (a read outside the project) is refused: the
            # text that drives this session came from outside.
            return PermissionResultDeny(
                message="This chat may only read the project until the user presses Start.")
        # A question is not a permission: recognised first, in every mode
        # (Claude Code calls this for AskUserQuestion even under Bypass
        # Permissions, live 2026-12-09), it always waits for its answers.
        if tool_name == ASK_USER_QUESTION:
            return await self._ask_user(tool_input if isinstance(tool_input, dict) else {})

        # A file the user attached by its local path: Claude Code asks before
        # reading outside its cwd; the attachment already granted exactly this
        # file, so the read goes through in every mode.
        if self._is_attached_file_read(tool_name, tool_input):
            logger.debug("SDKTransport: allowed %s of an attached file", tool_name)
            return PermissionResultAllow()

        # Orbital's unattended default was refused and the switch to the
        # fallback (Bypass Permissions) is on its way: a request asked in
        # between is answered as that mode would have answered it.
        if self._mode_fallback is not None and not self._mode_fallback.done():
            try:
                await self._mode_fallback
            except Exception:  # noqa: BLE001
                pass
            if self.permission_mode == self._mode_spec.fallback == "bypassPermissions":
                return PermissionResultAllow()

        request_id = str(uuid.uuid4())

        # Create a future for the approval response
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._pending_approvals[request_id] = future
        self._pending_approval_data[request_id] = {
            "request_id": request_id,
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        # The worker now waits on the user, not on the model.
        self._status_changed()

        # Emit permission request event
        event = TransportEvent(
            event_type="permission_request",
            data={
                "request_id": request_id,
                "tool_name": tool_name,
                "tool_input": tool_input,
            },
            raw_text=f"Permission requested: {tool_name}",
        )
        await self._event_queue.put(event)

        # Wait for approval/denial
        try:
            approved = await future
        except asyncio.CancelledError:
            self._pending_approvals.pop(request_id, None)
            self._pending_approval_data.pop(request_id, None)
            self._status_changed()
            return PermissionResultDeny(message="Request cancelled")

        if approved:
            return PermissionResultAllow()
        else:
            return PermissionResultDeny(message="Denied by user")

    async def _ask_user(self, tool_input: dict) -> "PermissionResultAllow | PermissionResultDeny":
        """AskUserQuestion as the one form; the answers go back as the Agent
        SDK documents (allow with ``updated_input`` = the questions plus
        ``answers`` keyed by question text, a multi-select's labels joined
        with ", "). Claude Code offers free text beside every question."""
        questions = [q for q in tool_input.get("questions") or [] if isinstance(q, dict)]
        fields = []
        for index, q in enumerate(questions):
            field: dict = {"id": f"q{index}", "label": str(q.get("question") or "")}
            if q.get("header"):
                field["header"] = str(q["header"])
            field["type"] = "multi" if q.get("multiSelect") else "choice"
            field["required"] = True
            field["other"] = True
            field["options"] = []
            for option in q.get("options") or []:
                if isinstance(option, dict) and option.get("label"):
                    item = {"id": str(option["label"]), "label": str(option["label"])}
                    if option.get("description"):
                        item["description"] = str(option["description"])
                    field["options"].append(item)
            fields.append(field)
        form = {"title": "", "fields": fields}
        interaction_id = str(uuid.uuid4())
        future = asyncio.get_running_loop().create_future()
        prompt = " / ".join(f["label"] for f in fields if f["label"])
        data = {"interaction_id": interaction_id, "kind": "question",
                "method": ASK_USER_QUESTION, "prompt": prompt, "form": form}
        self._pending_interactions[interaction_id] = {"future": future, "data": data}
        self._status_changed()
        await self._event_queue.put(TransportEvent(
            event_type="interaction_required", data=data, raw_text=prompt))
        try:
            answers = await future
        except asyncio.CancelledError:
            return PermissionResultDeny(message="Request cancelled")
        finally:
            self._pending_interactions.pop(interaction_id, None)
            self._status_changed()
        if answers is None:
            return PermissionResultDeny(message="The user declined to answer.")
        by_text = {}
        for field in fields:
            value = answers.get(field["id"])
            if value is None:
                continue
            by_text[field["label"]] = ", ".join(value) if isinstance(value, list) else value
        return PermissionResultAllow(updated_input={
            "questions": tool_input.get("questions") or [], "answers": by_text})

    async def respond_to_interaction(self, interaction_id: str, *, text=None,
                                     selection=None, accepted: bool | None = None,
                                     answers: dict | None = None) -> None:
        """Answer an open AskUserQuestion. ``accepted=False`` declines it.
        Raises ``ValueError`` (the question stays open) when a question is
        left unanswered."""
        from agent_os.agent.transports.user_form import missing_required, resolve_answers
        pending = self._pending_interactions.get(interaction_id)
        if pending is None:
            raise KeyError(f"unknown question: {interaction_id}")
        future = pending["future"]
        if future.done():
            return
        if accepted is False or (isinstance(selection, str)
                                 and selection.lower() in ("cancel", "decline")):
            future.set_result(None)
            return
        form = pending["data"]["form"]
        resolved = resolve_answers(form, answers=answers, text=text, selection=selection)
        missing = missing_required(form, resolved)
        if missing:
            raise ValueError("not answered: " + "; ".join(missing)
                             + ". Answer every question (selection={\"<field id>\": value}).")
        future.set_result(resolved)

    def _message_to_events(self, msg) -> list[TransportEvent]:
        """Convert SDK message types to TransportEvents."""
        events = []

        if (isinstance(msg, (AssistantMessage, UserMessage))
                and getattr(msg, "parent_tool_use_id", None)):
            # A message of one of Claude Code's own sub-agents (the Agent
            # tool): the CLI labels each with the main agent's Agent call id
            # (live-captured 2026-11-22). Not the worker's: no chat row, not
            # the dispatch's reply, and its model and token figures are not
            # the worker's. The main agent's Agent call, the launch ack and
            # its later summary carry no parent and still show. Spec 241: it
            # is a step of that agent's card, a separate event type.
            return self._own_agent_steps(msg)

        if isinstance(msg, AssistantMessage):
            entry_uuid = getattr(msg, "uuid", None)
            if isinstance(entry_uuid, str) and entry_uuid:
                self._last_entry_uuid = entry_uuid
            # Thread-identity capture: the model actually serving this thread
            # (persisted with the resume record; must match on resume).
            # ``<synthetic>`` marks CLI-generated messages (interrupts, API
            # errors), not a model that served the thread.
            model = getattr(msg, "model", None)
            if model and model != "<synthetic>":
                self._last_model = model
            # Spec 181: one API request's usage = what that request put in
            # the window (the result's usage sums the turn's requests).
            msg_usage = getattr(msg, "usage", None)
            if isinstance(msg_usage, dict):
                self._last_request_tokens = sum(int(msg_usage.get(k, 0) or 0) for k in (
                    "input_tokens", "cache_read_input_tokens",
                    "cache_creation_input_tokens", "output_tokens"))
                if self._record_fork is not None:
                    # One id per request, however many messages carry it.
                    self._record_fork.setdefault("requests", set()).add(
                        getattr(msg, "message_id", None) or entry_uuid)
                if self._record_fork is not None and not self._record_fork.get("logged"):
                    # Spec 224: the fork's first call, the one the parent's
                    # cache should serve; the fork's file is deleted after.
                    self._record_fork["logged"] = True
                    logger.info("record fork %s first call: cache read %s, cache write %s, "
                                "input %s", self._record_fork.get("session_id"),
                                msg_usage.get("cache_read_input_tokens"),
                                msg_usage.get("cache_creation_input_tokens"),
                                msg_usage.get("input_tokens"))
            api_error = getattr(msg, "error", None)
            if api_error:
                # Spec 197: a CLI-generated API error message (model
                # ``<synthetic>``). Its text arrives again as the result's
                # error, so it goes to the error path only: no reply bubble
                # that is the error, shown a second time.
                if api_error == "rate_limit":
                    self._turn_limited = True
                    self._turn_limit_signals.append("assistant error rate_limit")
                self._held_error_text.extend(
                    b.text for b in msg.content
                    if isinstance(b, TextBlock) and b.text)
                return events
            for block in msg.content:
                if isinstance(block, TextBlock):
                    events.append(TransportEvent(
                        event_type="message",
                        data={"text": block.text},
                        raw_text=block.text,
                    ))
                elif isinstance(block, ToolUseBlock):
                    if block.name == "TodoWrite" and isinstance(block.input, dict):
                        # Its result reads "Todos have been modified": the
                        # row shows the checklist instead (the worker's plan).
                        self._todo_inputs[block.id] = block.input.get("todos") or []
                    elif block.name in _TASK_TOOLS and isinstance(block.input, dict):
                        self._task_calls[block.id] = (block.name, block.input)
                    elif block.name in ("Agent", "Task") and block.input.get("model"):
                        self._agent_call_models[block.id] = block.input["model"]
                    events.append(_tool_use_event(block))
                elif isinstance(block, ThinkingBlock):
                    # Spec 100: display-only. Most blocks arrive with empty
                    # text (the model omits it), and an empty row is noise.
                    text = block.thinking or ""
                    if text.strip():
                        events.append(TransportEvent(
                            event_type="thinking",
                            data={"text": text},
                            raw_text=text,
                        ))

        elif isinstance(msg, UserMessage):
            # Batch 1118: a built-in the user ran (/compact) answers only in
            # a user frame wrapped in <local-command-stdout|stderr>; that is
            # the command's reply. Skipped when the turn already has text
            # (commands like /context also answer as assistant text).
            if isinstance(msg.content, str):
                match = _LOCAL_COMMAND_OUTPUT_RE.fullmatch(msg.content.strip())
                text = match.group(2).strip() if match else ""
                if text and not self._dispatch_text:
                    events.append(TransportEvent(
                        event_type="message", data={"text": text}, raw_text=text))
            # Spec 100: tool results come back as a user turn. Paired with
            # their tool_use by id; display-only (never the turn's summary).
            if isinstance(msg.content, list):
                results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
                # The structured result is the message's, so it is a call's
                # own only when the message answers one call.
                structured = (getattr(msg, "tool_use_result", None)
                              if len(results) == 1 else None)
                for block in msg.content:
                    if isinstance(block, ToolResultBlock):
                        content = _tool_result_text(block.content)
                        task_call = self._task_calls.pop(block.tool_use_id, None)
                        todos = self._todo_inputs.pop(block.tool_use_id, None)
                        if todos is not None and not block.is_error:
                            from agent_os.agent.transports.plan_row import checklist
                            content = checklist([t for t in todos if isinstance(t, dict)]) or content
                        events.append(_tool_result_event(block, content))
                        if task_call is not None and not block.is_error:
                            row = self._task_result(*task_call, content, structured,
                                                    block.tool_use_id)
                            if row is not None:
                                events.append(row)

        elif isinstance(msg, ResultMessage):
            # Spec 222: the next turn's task changes open a new Plan row.
            self._task_plan_row_id = None
            self._session_id = getattr(msg, 'session_id', None)
            # Display-only usage capture (P3-B). Never affects enforcement
            # (guard counts management only) and never raises — a capture
            # failure must not break or delay the turn.
            self._capture_usage(msg)
            held, self._held_error_text = self._held_error_text, []
            limited, self._turn_limited = self._turn_limited, False
            signals, self._turn_limit_signals = self._turn_limit_signals, []
            error_text = msg.result or "\n".join(held)
            if msg.is_error and error_text:
                data = {"error": error_text}
                # Spec 197: structured signals only. ``api_error_status`` 429
                # is the CLI's own "rate limited" (also a gateway's cooldown:
                # it only colours a dot and reorders Orbital's picks, and the
                # next success clears it).
                status = getattr(msg, "api_error_status", None)
                if limited or status == 429:
                    data["reason"] = "usage_limit"
                    # One line for a real-account check (spec 197 U1): which
                    # structured signals this failing turn carried.
                    logger.info(
                        "SDKTransport: usage-limit turn: signals=%s api_error_status=%s "
                        "terminal_reason=%s", signals or ["none"], status,
                        getattr(msg, "terminal_reason", None))
                events.append(TransportEvent(
                    event_type="error",
                    data=data,
                    raw_text=f"Error: {error_text}",
                ))
            elif held:
                # No error came after all: the text was what the turn said.
                events.extend(TransportEvent(
                    event_type="message", data={"text": t}, raw_text=t)
                    for t in held)

        elif isinstance(msg, SystemMessage):
            # BACKLOG 005 §4a — eager resume identity. The CLI's ``init``
            # system message carries the upstream session id and arrives BEFORE
            # the first user-visible chunk of the turn (and well before the
            # turn-closing ResultMessage). Capture it now and surface a
            # ``thread_started`` event so the daemon persists the resume record
            # from turn 1, not only after the turn completes. A concurrent
            # @-mention/dispatch into the same chat session then finds the
            # record even mid-turn. Emitted once per distinct session id (init
            # is sent once; the guard also covers any later system frame that
            # re-states the same id).
            #
            # Gate on subtype == "init" specifically: TaskStarted/TaskProgress/
            # TaskNotification subclass SystemMessage and ALSO carry
            # data["session_id"], so a bare isinstance match would let a
            # mid-turn task frame masquerade as a thread start. Only the genuine
            # init frame establishes the resume identity.
            data = getattr(msg, "data", None) or {}
            sid = data.get("session_id")
            if getattr(msg, "subtype", None) == "init":
                self._report_mcp_servers(data.get("mcp_servers"))
            if (getattr(msg, "subtype", None) == "init"
                    and sid and self._session_id != sid):
                self._session_id = sid
                self._publish_thread(sid)
                events.append(TransportEvent(
                    event_type="thread_started",
                    data={"session_id": sid, "model": self._last_model},
                    raw_text="",
                ))
            events.extend(self._own_agent_task_events(msg))

        elif isinstance(msg, _RateLimitEvent):
            # Spec 099: the account's subscription quota, sent on every turn.
            # Straight to the quota store (display-only, never raises) and NO
            # TransportEvent: an unmapped event type would default to a
            # "response" chunk and land in the transcript and chat.
            from agent_os.daemon_v2.quota_store import publish_claude_rate_limit
            publish_claude_rate_limit(msg.rate_limit_info,
                                      getattr(self, "quota_key", None) or "claude-code")
            info = msg.rate_limit_info
            if (getattr(info, "status", None) == "rejected"
                    and getattr(info, "overage_status", None)
                    not in ("allowed", "allowed_warning")):
                self._turn_limited = True
                self._turn_limit_signals.append(
                    f"rate_limit_event rejected resets_at={getattr(info, 'resets_at', None)}")

        return events

    # ── Spec 222: Claude Code's task list as the worker's plan ────────────

    def _task_result(self, name: str, tool_input: dict, text: str, structured,
                     tool_id: str) -> "TransportEvent | None":
        """Apply one answered task call to the kept list; the Plan row with
        the whole list when it changed, else None. Never raises."""
        try:
            if not self._tasks_seeded:
                self._seed_tasks()
            if not self._apply_task_call(name, tool_input, text, structured):
                return None
            entries = [self._tasks[k] for k in sorted(self._tasks, key=_task_order)]
            if not entries:
                return None
            if self._task_plan_row_id is None:
                self._task_plan_row_id = f"plan-{tool_id}"
            from agent_os.agent.transports.plan_row import plan_row_event
            return plan_row_event(entries, self._task_plan_row_id)
        except Exception:  # noqa: BLE001 — the plan is display-only
            logger.warning("SDKTransport: task list update failed", exc_info=True)
            return None

    def _apply_task_call(self, name: str, tool_input: dict, text: str, structured) -> bool:
        from agent_os.agent.transports.plan_row import plan_status
        data = structured if isinstance(structured, dict) else {}
        if name == "TaskCreate":
            task = data.get("task") if isinstance(data.get("task"), dict) else {}
            task_id = task.get("id")
            if task_id is None:
                match = _TASK_CREATED_RE.match(text.strip())
                task_id = match.group(1) if match else None
            subject = task.get("subject") or tool_input.get("subject")
            if task_id is None or not isinstance(subject, str):
                return False
            self._tasks[str(task_id)] = {"content": subject, "status": "pending"}
            return True
        if name == "TaskUpdate":
            if data.get("success") is False:
                return False
            key = str(tool_input.get("taskId", data.get("taskId")))
            task = self._tasks.get(key)
            if task is None:
                # A task this worker never saw: no list built on a guess.
                return False
            status, subject = tool_input.get("status"), tool_input.get("subject")
            if status == "deleted":
                del self._tasks[key]
                return True
            changed = False
            if isinstance(status, str) and status:
                task["status"] = plan_status(status)
                changed = True
            if isinstance(subject, str) and subject.strip():
                task["content"] = subject
                changed = True
            return changed
        if name == "TaskList":
            listed = data.get("tasks")
            if isinstance(listed, list):
                rows = [(t.get("id"), t.get("subject"), t.get("status"))
                        for t in listed if isinstance(t, dict)]
            else:
                rows = [(m.group(1), m.group(3), m.group(2))
                        for m in map(_TASK_LIST_LINE_RE.match, text.splitlines()) if m]
                if not rows:
                    return False
            self._tasks = {str(i): {"content": s, "status": plan_status(st)}
                           for i, s, st in rows
                           if i is not None and isinstance(s, str) and st != "deleted"}
            return True
        if name == "TaskGet":
            task = data.get("task")
            if not (isinstance(task, dict) and task.get("id") is not None
                    and isinstance(task.get("subject"), str) and task.get("status")):
                return False
            if task["status"] == "deleted":
                return self._tasks.pop(str(task["id"]), None) is not None
            self._tasks[str(task["id"])] = {"content": task["subject"],
                                            "status": plan_status(task["status"])}
            return True
        return False

    def _seed_tasks(self) -> None:
        """A resumed session's tasks, read back once from where Claude Code
        keeps them (``<config dir>/tasks/<session id>/<id>.json``, live
        2.1.345), so the first row after a restart is the whole list."""
        self._tasks_seeded = True
        sid = self._session_id or self._resume_session_id
        if not self._resume_session_id or not sid or os.path.basename(sid) != sid:
            return
        root = (self._claude_config_dir or os.environ.get("CLAUDE_CONFIG_DIR")
                or os.path.join(os.path.expanduser("~"), ".claude"))
        folder = os.path.join(root, "tasks", sid)
        from agent_os.agent.transports.plan_row import plan_status
        try:
            names = [n for n in os.listdir(folder)
                     if n.endswith(".json") and not n.startswith(".")]
        except OSError:
            return
        for name in names:
            try:
                with open(os.path.join(folder, name), encoding="utf-8") as fh:
                    task = json.load(fh)
            except (OSError, ValueError):
                continue
            if (isinstance(task, dict) and task.get("id") is not None
                    and isinstance(task.get("subject"), str)
                    and task.get("status") != "deleted"):
                self._tasks.setdefault(str(task["id"]), {
                    "content": task["subject"], "status": plan_status(task.get("status"))})

    def _note_reported_context(self, msg) -> None:
        """Spec 181: remember ``(window, in use)`` as Claude Code reported them
        on this result: the window from ``modelUsage[*].contextWindow`` (the
        smallest, if several models served the turn), the use from the turn's
        last API request (``AssistantMessage.usage``; the result's own usage
        is the sum over the turn's requests, not what the window holds).
        Absent or malformed → left as it was."""
        model_usage = getattr(msg, "model_usage", None)
        if not isinstance(model_usage, dict):
            return
        windows = [m.get("contextWindow") for m in model_usage.values()
                   if isinstance(m, dict)]
        windows = [w for w in windows if isinstance(w, int) and w > 0]
        used = getattr(self, "_last_request_tokens", None)
        if not windows or not isinstance(used, int):
            return
        self.reported_context = (min(windows), max(0, used))

    def _capture_usage(self, msg) -> None:
        """Append one ``subagent:claude-code`` ledger event for a result message.

        Display-only (Budget Piece 3 Part B): the captured tokens/cost are shown
        in the cost view but NEVER counted toward budget enforcement (the guard
        passes ``sources=["management"]``; the P3-A pinned regression proves
        isolation). NEVER raises: wrapped in the same never-break pattern as
        ``append_event`` so a capture error cannot fail or delay a turn.

        The SDK ``ResultMessage.usage`` dict follows Anthropic's additive usage
        semantics (``input_tokens`` excludes the cache fields), so we normalize
        with ``ProviderSemantics.ANTHROPIC``. ``total_cost_usd`` is the CLI
        process's RUNNING total for the session, not this turn's cost, so the
        recorded ``reported_cost`` is its increase since the previous result
        (never recomputed from our rates). A total below the last one means a
        process we did not see restart, counted from zero. No increase, or
        absent/zero (subscription auth) → tokens only, no reported_cost.

        A one-off question (``_ephemeral``) is counted only when it names the
        project it is for (``ledger_workspace``): the folder it runs in is
        thrown away.
        """
        if self._ephemeral and not self.ledger_workspace:
            return
        try:
            usage = getattr(msg, "usage", None)
            if not isinstance(usage, dict):
                return  # no usage on this result; nothing to capture
            self._note_reported_context(msg)
            if self._record_fork is not None:
                self._count_record_usage(usage)
            # Lazy import: budget.normalize -> providers.types pulls the agent
            # package __init__; a module-level import here risks a cycle and is
            # paid only once per turn-final result.
            from agent_os.agent.providers.types import TokenUsage
            from agent_os.budget.normalize import (
                ProviderSemantics,
                normalize_usage,
            )
            from agent_os.budget.ledger import (
                SOURCE_SUBAGENT_CLAUDE_CODE,
                LedgerEvent,
                append_event,
            )

            token_usage = TokenUsage(
                input_tokens=int(usage.get("input_tokens", 0) or 0),
                output_tokens=int(usage.get("output_tokens", 0) or 0),
                cache_read_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
                cache_write_tokens=int(
                    usage.get("cache_creation_input_tokens", 0) or 0),
            )
            normalized = normalize_usage(token_usage, ProviderSemantics.ANTHROPIC)

            # Summing the running total verbatim overstated a long session
            # ~5x (spend() adds reported_cost across rows).
            reported_cost = None
            reported_cost_currency = None
            cost = getattr(msg, "total_cost_usd", None)
            if isinstance(cost, (int, float)) and cost > 0:
                increase = (cost - self._session_cost_seen
                            if cost >= self._session_cost_seen else cost)
                self._session_cost_seen = float(cost)
                if increase > 0:
                    reported_cost = float(increase)
                    reported_cost_currency = "USD"

            # ResultMessage carries no model attribute; attribution comes from
            # the last AssistantMessage's model, then a sentinel.
            model = self._last_model or "unknown"
            append_event(
                self.ledger_workspace or self._workspace,
                LedgerEvent(
                    # A record fork's usage is its parent session's (spec 224).
                    session_id=((self._record_fork or {}).get("ledger_session_id")
                                or self._session_id or ""),
                    source=SOURCE_SUBAGENT_CLAUDE_CODE,
                    provider="anthropic",
                    model=model,
                    usage=normalized,
                    reported_cost=reported_cost,
                    reported_cost_currency=reported_cost_currency,
                ),
            )
        except Exception:  # noqa: BLE001 — capture must never break a turn
            logger.warning(
                "SDKTransport: sub-agent usage capture failed (session=%s); "
                "continuing without it.", self._session_id, exc_info=True)


# Claude Code's question tool (Agent SDK "Handle approvals and user input").
ASK_USER_QUESTION = "AskUserQuestion"


def _task_order(task_id: str):
    """Claude Code numbers its tasks; order them by number."""
    return (0, int(task_id), "") if task_id.isdigit() else (1, 0, task_id)


def _tool_use_event(block) -> TransportEvent:
    return TransportEvent(
        event_type="tool_use",
        data={"tool_name": block.name, "tool_id": block.id,
              "tool_input": block.input},
        raw_text=f"[Using tool: {block.name}]")


def _tool_result_event(block, content: str) -> TransportEvent:
    return TransportEvent(
        event_type="tool_result",
        data={"tool_call_id": block.tool_use_id, "content": content,
              "is_error": bool(block.is_error)})


def _tool_result_text(content) -> str:
    """A ToolResultBlock's content as text: a string as-is, the text parts of
    a content list joined, anything else (images, None) as empty."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content
            if isinstance(part, dict) and part.get("type") == "text")
    return ""
