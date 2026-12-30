# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Agent lifecycle management — the central orchestrator.

Wires Components A-E together per project and manages the agent loop lifecycle.
"""

import asyncio
import dataclasses
import glob
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from agent_os.agent.providers.types import is_rejected_credential
from agent_os import people
from agent_os.agent import asks as asks_mod
from agent_os.agent import topic_move, topics
from agent_os.agent.context import (
    ASK_CARD_KIND, MEMORY_TASK_EVENT, MEMORY_TIDY_KIND, OWN_AGENT_KIND, WORKER_RESULT_KIND,
    ContextManager,
    ask_card_row,
)
from agent_os.agent.loop import (
    AgentLoop,
    MEMORY_RECORD_KIND,
    build_worker_memory_record_text,
    classify_written_path,
    maybe_raise_unsandboxed_run,
    project_goals_missing,
    user_texts,
)
from agent_os.agent.prompt_builder import PromptBuilder, PromptContext
from agent_os.agent.providers.openai_compat import LLMProvider
from agent_os.agent.session import REWOUND_DIRNAME, Session, persist_user_row
from agent_os.agent.supervisor import (
    MANAGER_SEAT, read_state as read_supervisor_state, says_on, seat_of,
    step as supervisor_step,
)
from agent_os.agent.tools.registry import ToolRegistry
from agent_os.agent.project_paths import ProjectPaths
from agent_os.agent.workspace_files import WorkspaceFileManager, run_session_end_routine
from agent_os.agents.setup_engine import StaleOkView
from agent_os.config.provider_registry import ProviderRegistry
from agent_os.daemon_v2.default_skills_installer import install_default_skills
from agent_os.daemon_v2.autonomy import (
    UNSANDBOXED_RUN_DECISIONS,
    UNSANDBOXED_RUN_KIND,
    AutonomyInterceptor,
)
from agent_os.daemon_v2.sub_agent_visibility import (
    resolve_visible_sub_agent_slugs, worker_ready,
)
from agent_os.daemon_v2.session_index import read_session_f1, resolve_session_uuid
from agent_os.utils.text_io import read_text_lenient_raising
from agent_os.utils.file_lock import (
    FileLockError,
    retry_session_lock,
    retry_session_lock_sync,
    session_lock,
)
from agent_os.daemon_v2.provider_errors import (
    ProviderConfigError,
    classify_llm_error,
)
from agent_os.daemon_v2.settings_store import card_display_name, resolve_preferences_path
from agent_os.daemon_v2.topic_keeper import TopicKeeper
from agent_os.daemon_v2.models import (
    AgentConfig,
    SessionKey,
    detect_os,
    make_session_key,
    resolve_session_id,
    safe_mode_enabled,
)

# Spec 117 — terminal rows that must wake an idle-after-turn management loop,
# alongside the sub-agent terminals of spec 091 §4: the result of a command
# the user let run outside the sandbox is an answer the agent is waiting on.
# Spec 134 Part B: a background job group ending (``job_terminal``) or its
# 15-minute check-in (``job_checkin``) wakes the session the same way.
# Spec 195: a worker's question (``interaction_required``) wakes a mid-turn
# manager too; the observer stamps ``suppress_wake`` on questions from a
# pinned or worker-dispatched turn, which are not the manager's to answer.
_WAKE_EVENTS = frozenset({"sub_agent_terminal", "unsandboxed_run",
                          "job_terminal", "job_checkin",
                          "interaction_required"})


def _pinned_now(session) -> bool:
    """Spec 195: the session is pinned to a worker right now (the user is
    talking to it), so Orbital takes no turn. ``isinstance``: a stray
    non-str attribute (a mock) never reads as pinned."""
    target = getattr(session, "pinned_target", None)
    return isinstance(target, str) and bool(target)

# Spec 112 A6 (pinned workers): transports whose event stream reports tool
# names AND paths, so the daemon can list what the turn changed. Pipe / PTY
# transports only yield parsed text and are deliberately absent. Matched by
# class name so this module never imports the SDK-gated transport modules.
_WORKER_RECORD_TRANSPORTS = frozenset({
    "SDKTransport",      # claude-code SDK stream (Edit/Write/MultiEdit file_path)
    "CodexTransport",    # codex app-server (fileChange changes[].path)
    "ACPSDKTransport",   # ACP agents (raw_input path)
    "PiRPCTransport",    # pi --mode rpc (edit/write path)
})


def worker_transport_records(transport) -> bool:
    """Whether a pinned worker on this transport gets a record turn."""
    return transport is not None and type(transport).__name__ in _WORKER_RECORD_TRANSPORTS


_WORKER_FILE_TOOL_HINTS = ("edit", "write", "patch", "filechange", "create_file", "save_file")


def _worker_tool_paths(name: str, arguments) -> list[str]:
    """Paths an edit-like worker tool call targeted, across transport shapes."""
    lowered = (name or "").lower()
    if not any(h in lowered for h in _WORKER_FILE_TOOL_HINTS):
        return []
    if not isinstance(arguments, dict):
        return []
    paths: list[str] = []
    for key in ("file_path", "filePath", "path", "notebook_path"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            paths.append(value.strip())
    changes = arguments.get("changes")
    if isinstance(changes, list):
        for c in changes:
            if isinstance(c, dict) and isinstance(c.get("path"), str) and c["path"].strip():
                paths.append(c["path"].strip())
    # An ``apply_patch`` call whose only argument is the patch text (GitHub
    # Copilot CLI over ACP): the paths are the patch's file headers.
    patch = arguments.get("input")
    if "patch" in lowered and isinstance(patch, str):
        paths.extend(m.strip() for m in _PATCH_FILE_HEADER_RE.findall(patch) if m.strip())
    return paths


_PATCH_FILE_HEADER_RE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", re.MULTILINE)


def worker_turn_changed_files(tool_rows: list[dict], workspace: str,
                              cwd: str | None = None) -> tuple[list[str], bool]:
    """``(changed workspace files, wrote a memory file)`` for one worker turn,
    from the transcript's tool rows (``name`` + ``arguments``; ``tool_name``
    accepted too). Paths are shown relative to the workspace (``cwd``, the
    session's worktree, when it works in one); duplicates collapse; anything
    under orbital/ is never listed."""
    shown_base = cwd or workspace
    changed: list[str] = []
    wrote_memory = False
    for row in tool_rows or []:
        if not isinstance(row, dict):
            continue
        name = row.get("name") or row.get("tool_name") or ""
        for path in _worker_tool_paths(name, row.get("arguments")):
            kind = classify_written_path(workspace, path)
            if kind == "memory":
                wrote_memory = True
                continue
            if kind != "workspace":
                continue
            shown = path
            if os.path.isabs(shown) and shown_base:
                try:
                    shown = os.path.relpath(shown, shown_base).replace(os.sep, "/")  # POSIX form on every platform (the row text is prompt bytes)
                except ValueError:
                    pass
            if shown not in changed:
                changed.append(shown)
    return changed, wrote_memory


def worker_record_since(rows, handle: str) -> float | None:
    """Spec 224 B1: where a pinned worker's record window starts — the last
    ``[Orbital memory]`` message the session sent it, else the session's
    first message to it (the turns today's tool list covers too). None when
    neither is found: the message then names the tool list alone.

    Only a fallback: the window starts at the first unrecorded turn when
    the session's dispatch markers name one (``_record_window_start``); a
    fork's record leaves no row here, so this is never used once a fork
    has recorded the session."""
    from agent_os.agent.record_files import iso_epoch
    first = last_record = None
    for row in rows or ():
        if (not isinstance(row, dict) or row.get("role") != "user"
                or row.get("target") != handle):
            continue
        t = iso_epoch(row.get("timestamp"))
        if t is None:
            continue
        if first is None:
            first = t
        if row.get("_kind") == MEMORY_RECORD_KIND:
            last_record = t
    return last_record if last_record is not None else first


def _terminal_handle(meta: dict, content) -> str | None:
    """The worker a lifecycle row is about: ``_meta.handle`` when stamped,
    else the second token of its ``[Sub-agent] <handle> …`` marker text."""
    handle = meta.get("handle")
    if isinstance(handle, str) and handle:
        return handle
    display = meta.get("display_content") or content or ""
    if isinstance(display, str) and display.startswith("[Sub-agent] "):
        token = display[len("[Sub-agent] "):].split(" ", 1)[0]
        if token and token != "Message":
            return token
    return None
from agent_os.people import tool as person_tool
from agent_os.queue.dispatcher import QueueDispatcher
from agent_os.queue.store import QueueStore

logger = logging.getLogger(__name__)


#: ``Session.load`` takes the session file lock non-blocking. On Windows the
#: sentinel lock is per file descriptor, so a worker-thread read (recap build,
#: hydrate-on-inject) can collide with the loop thread's own append on the
#: same session and fail with ``FileLockError`` even though the writer holds
#: it for milliseconds (spec 127 V2 run, 2026-10-22: "recap build failed —
#: dispatching without"). Reads retry over a short window before giving up.
_SESSION_LOAD_LOCK_ATTEMPTS = 20
_SESSION_LOAD_LOCK_BACKOFF_S = 0.05


def _load_session_with_lock_retry(target: str,
                                  *, attempts: int = _SESSION_LOAD_LOCK_ATTEMPTS,
                                  backoff_s: float = _SESSION_LOAD_LOCK_BACKOFF_S):
    """``Session.load(target)`` that waits out a transiently held file lock."""
    last: FileLockError | None = None
    for i in range(max(1, attempts)):
        try:
            return Session.load(target)
        except FileLockError as exc:
            last = exc
            if i + 1 < attempts:
                time.sleep(backoff_s)
    assert last is not None
    raise last


def _sanitize_project_name(name: str) -> str:
    """Sanitize project name for use in filenames."""
    s = re.sub(r'[^\w-]', '_', name.lower())
    s = re.sub(r'_+', '_', s).strip('_')
    return s[:30] if s else 'project'


def resolve_user_file_paths(global_settings) -> tuple[str, str]:
    """``(global preferences path, user memory path)`` from Global Settings.

    The one resolution for the manager's AgentConfig and the worker prompt.
    Both default to the ~/orbital siblings when Global Settings leaves them
    unset. The isinstance guard keeps duck-typed settings stores in tests
    (MagicMock) from leaking non-string paths into the prompt layer. The
    memory path is "" when the toggle is off — the single gate for the
    remember_about_user tool and every prompt that names the file.
    """
    prefs_path = resolve_preferences_path(global_settings)
    memory_enabled = getattr(global_settings, "user_memory_enabled", True) if global_settings else True
    if memory_enabled is False:
        memory_path = ""
    else:
        memory_path = getattr(global_settings, "user_memory_path", None) if global_settings else None
        if not isinstance(memory_path, str) or not memory_path:
            memory_path = os.path.join(os.path.expanduser("~"), "orbital", "user_memory.md")
    return prefs_path, memory_path


# Spec 124 §3.7: how long the pass waits for the triggering run's first LLM
# call to finish before starting the Memory turn (the call that primes the
# provider's prefix cache). Generous: a long first call is exactly the case
# where sharing the prefix pays.
_MEMORY_TURN_PREFIX_WAIT_S = 300.0


def _is_memory_session(session) -> bool:
    """Spec 124 §3.7: a session born with origin ``memory`` is the project's
    Memory session — the pass's own session, run beside the slot."""
    return getattr(session, "origin", None) == "memory"


@dataclass
class ProjectHandle:
    session: object
    loop: object
    provider: object
    registry: object
    context_manager: object
    interceptor: object
    task: asyncio.Task | None
    trigger_source: str | None = None
    # Spec 155: the automation that started this run (its name), so a
    # trigger is held only while its OWN previous run is live — other
    # sessions of the project run beside it.
    trigger_name: str | None = None
    config_snapshot: dict = field(default_factory=dict)
    started_at: str = ""
    # Wall-clock of the last USER interaction (or system-initiated session
    # work) on this handle — message, approval, deny, loop resume. NOT
    # updated by the agent loop's own chatter (tool calls, LLM responses).
    # Drives idle eviction; ephemeral (never persisted — a daemon restart
    # drops all handles anyway). See ``_evict_idle_once``.
    last_activity: float = field(default_factory=time.time)
    # Spec 091 §4: set when ``inject_system_message`` defers a wake-eligible
    # sub-agent terminal while this handle's loop is running. The loop's own
    # ``finally`` drains the deferred buffer before ``_on_loop_done`` runs, so
    # the done-callback cannot find the row there — the wake has to be
    # decided at defer time. Consumed by ``_on_loop_done``.
    wake_after_turn: bool = False


class AgentManager:
    """Central orchestrator for management agent per project."""

    def __init__(self, project_store, ws_manager, sub_agent_manager,
                 activity_translator, process_manager, platform_provider=None,
                 registry=None, setup_engine=None, settings_store=None,
                 credential_store=None, browser_manager=None, user_credential_store=None,
                 trigger_manager=None, provider_registry=None, connector_manager=None,
                 calendar_hub=None):
        self._project_store = project_store
        self._ws = ws_manager
        self._sub_agent_manager = sub_agent_manager
        self._activity_translator = activity_translator
        self._process_manager = process_manager
        self._platform_provider = platform_provider
        self._registry = registry
        self._setup_engine = setup_engine
        self._settings_store = settings_store
        self._credential_store = credential_store
        self._browser_manager = browser_manager
        self._user_credential_store = user_credential_store
        self._trigger_manager = None  # set after TriggerManager is created
        self._file_history = None  # spec 065, set by the app factory
        self._provider_registry = provider_registry or ProviderRegistry()
        self._connector_manager = connector_manager
        self._calendar_hub = calendar_hub
        # ``_handles`` is keyed by ``SessionKey == (project_id, session_id)``
        # so multiple chat sessions within the same project can each own a
        # distinct loop / session / context-manager bundle. Single-loop
        # callers route through ``DEFAULT_SESSION_ID`` automatically via
        # ``_resolve_session_id`` + ``make_session_key``.
        self._handles: dict[SessionKey, ProjectHandle] = {}
        # (project, session) → which asks its workers wrote (asks.AskAuthor),
        # from the first pinned send on.
        self._worker_ask_authors: dict[tuple[str, str], asks_mod.AskAuthor] = {}
        # (project_id, answers) → the asks reopened; set by the routes, which
        # own the ASKS.md writes of the user's actions.
        self.on_answers_withdrawn = None
        if process_manager is not None:
            process_manager.on_worker_tool = self._note_worker_ask_call
        # ``_idle_poll_tasks`` is keyed by ``SessionKey`` so each session in
        # a project has its own poll task. Under the single-slot invariant
        # only one entry per project is ever alive at a time, but keying by
        # SessionKey keeps state aligned with ``_handles`` and prevents a
        # second session from silently overwriting the first's poll task if
        # the slot ever races.
        self._idle_poll_tasks: dict[SessionKey, asyncio.Task] = {}
        # Hands-off network-approval auto-deny timers, keyed by tool_call_id
        # (same identity ``AutonomyInterceptor._pending_approvals`` uses).
        # See ``_maybe_schedule_network_approval_timeout``.
        self._network_approval_timers: dict[str, asyncio.Task] = {}
        # Per-session record of the most recent terminal event (error /
        # stopped / new_session). Lives outside `_handles` so it survives
        # handle pop on /stop. Cleared by `_clear_last_terminal_event`
        # whenever a session transitions out of a terminal state (next
        # successful inject). Exposed via `list_sessions` so the frontend
        # can render a persistent warning glyph across WS disconnects and
        # page reloads. See TASK-state-model-alignment-fixes.md §2.4.
        self._last_terminal_events: dict[SessionKey, dict] = {}
        # Spec 222 §5.6: when Orbital's current run in a session began (ISO,
        # UTC). Set when a run starts, kept across an approval pause (the
        # same turn resumes), dropped when the run ends. In memory only.
        self._turn_started_at: dict[SessionKey, str] = {}
        # Spec 124 §3.7 follow-up (2026-10-21): every Memory session this
        # daemon has started, by key. Never pruned (a handful per lifetime):
        # ``_broadcast`` drops every event addressed to one of them, so the
        # hidden session never shows the project as running, never disables
        # the composer, and never feeds the chat's live activity.
        self._memory_session_keys: set[SessionKey] = set()
        # Spec 112 A6 (pinned workers): ``(project_id, session_id, handle)``
        # whose NEXT dispatch is the daemon's memory reminder. Its dispatch
        # marker and its terminal row get ``_kind: memory_record`` and the
        # terminal clears the key, so the reminder never asks again.
        self._worker_memory_records: set[tuple[str, str | None, str]] = set()
        # Spec 167: the subset of those reminders sent while the project had
        # no goals (they ask for the draft). When such a reminder's terminal
        # lands and the goals file exists, the daemon posts the confirm card.
        # Batch 1110 item 8: the project store carries the same fact as
        # ``goals_draft_pending`` (``_stamp_goals_pending``), so a daemon
        # restart in between, or a run whose record turn never ran, still
        # ends with the card.
        self._worker_goals_drafts: set[tuple[str, str | None, str]] = set()
        # Spec 221 §4.5: INDEX as it was when a reminder turn was sent, keyed
        # like ``_worker_memory_records``; its terminal keeps the archive lines.
        self._worker_index_before: dict[tuple[str, str | None, str], str] = {}
        # Spec 129 §5E: one asyncio.Lock per session key around every
        # daemon-internal hydrate of a disk-only session, so the daemon
        # never contends with itself on the session file's advisory lock
        # (the terminal-event inject and the memory reminder's persist
        # loaded the same JSONL 28 ms apart, 2026-10-22). See
        # ``_hydration_lock``.
        self._hydration_locks: dict[SessionKey, asyncio.Lock] = {}
        # Spec 171 A2: the sessions whose ``start_agent`` is past its guard
        # but has not registered its handle yet. See ``_start_reservations``.
        self._starting: dict[SessionKey, asyncio.Event] = {}
        # Strong references for fire-and-forget tasks this manager starts
        # (the event loop only holds tasks weakly — an unreferenced task can
        # be garbage-collected mid-flight with "Task was destroyed but it is
        # pending"). Entries remove themselves on completion.
        self._background_tasks: set[asyncio.Task] = set()
        self._sleep_handle: object | None = None
        # Queue infrastructure (per project)
        self._queue_stores: dict[str, QueueStore] = {}
        self._dispatchers: dict[str, QueueDispatcher] = {}
        # Idle-eviction sweep task (started via ``start_eviction``, cancelled
        # in ``shutdown``). None until started.
        self._eviction_task: asyncio.Task | None = None
        # ``agents.cli_updates.CliUpdates``, wired at app startup: the idle
        # sweep stops the unused workers its waiting updates need gone.
        self._agent_updates = None
        # Spec 134 Part B: the daemon's JobRegistry (wired in _assemble_app).
        self._job_registry = None
        # ── Cross-project read scope (Spec 12 §2a/§2c) ─────────────────────
        # Per-session scope record, keyed by SessionKey:
        #   {"mode": "all"|"selected"|"off", "selected_project_ids": [str]}.
        # Absent → default (scratch: "all"; normal project: "off"). In-memory:
        # scope resets to default on daemon restart, matching "new sessions
        # default to all-projects ON". Only settable on the scratch project.
        self._session_scopes: dict[SessionKey, dict] = {}
        # Which cross-project read-portal PATHS we've granted for each scratch
        # session's scope (keyed by SessionKey). Lets a scope narrowing revoke
        # exactly the portals that dropped out, without touching the workspace's
        # own read_write portal.
        self._scratch_read_portals: dict[SessionKey, set[str]] = {}

        # ── Disk-session scan cache (bug #48) ──────────────────────────────
        # ``_disk_session_entries`` re-parses every idle session's full JSONL
        # on every call, and it is called on every session switch and on every
        # agent.status broadcast. Idle sessions don't change, so memoize each
        # file's derived entry keyed on its mtime: (sessions_dir, fname) ->
        # (st_mtime, entry | None), where None records a "skip this file"
        # verdict (empty/meta-only log, or a fanout worker thread). Deleted
        # files need no eviction — os.listdir stops returning them, so the
        # stale key is simply never looked up again. Runs under
        # asyncio.to_thread, so concurrent calls may interleave; get/set of
        # immutable tuples is atomic enough under the GIL, and the worst
        # interleaving is a redundant re-parse.
        self._disk_entry_cache: dict[tuple[str, str], tuple[float, dict | None]] = {}

        # ── Persistent session index (spec 066 phase 2) ────────────────────
        # One rebuildable SQLite index per sessions dir (realpath -> index),
        # built in the background from daemon startup
        # (``start_session_index_builds``). Until a dir's index is ready the
        # list is served by the scan + ``_disk_entry_cache`` above, unchanged.
        # ``_session_index_autostart`` is set only by that startup call, so a
        # project added later gets its index built on first listing too —
        # and a bare AgentManager (unit tests) never grows one on its own.
        self._session_indexes: dict[str, "SessionIndex"] = {}
        self._session_index_lock = threading.Lock()
        self._session_index_autostart = False

    @staticmethod
    def _resolve_session_id(session_id: str | None) -> str | None:
        """Internal-class None-policy (seam 3 / D1): PASSTHROUGH.

        For internal/back-compat paths (broadcast, loop-done, stop, etc.) a
        ``None`` session_id is passed through unchanged. ``make_session_key``
        then yields ``(project_id, None)`` which matches no live handle, so the
        path degrades to a handle-miss / no-op (or a None-stamped broadcast that
        the frontend's strict session routing drops). This is the SAFE-degrade
        default — never a crash, never a "default" phantom session. Callers that
        must resolve None to a concrete session use ``_sid_read`` (read/affect →
        holder) or ``_sid_inject`` (inject → persistent chat) instead.
        """
        return resolve_session_id(session_id, on_none=lambda: None)

    def _sid_read(self, project_id: str, session_id: str | None) -> str | None:
        """Read/affect None-policy (seam 3 / D1): None → a running session of
        the project (``current_holder_session_id``, the legacy default for
        callers that name no session); if none, None (→ handle-miss →
        idle/no-op). NEVER mints.

        Used by stop/cancel, approve/deny, pending-approval, autonomy, etc. —
        "act on the running session when none is named." The web client
        always names its session (spec 155).
        """
        return resolve_session_id(
            session_id,
            on_none=lambda: self.current_holder_session_id(project_id),
        )

    def _sid_inject(self, project_id: str, session_id: str | None) -> str | None:
        """Inject (start-work) None-policy (seam 3 / D1): None → the project's
        persistent chat session (lazy-mint via the single funnel). This is the
        ONLY path that may mint.
        """
        return resolve_session_id(
            session_id,
            on_none=lambda: self._resolve_inject_none(project_id),
        )

    def _resolve_inject_none(self, project_id: str) -> str:
        """Resolve inject(None): the persistent chat-origin session, always
        (single mint funnel). Spec 155 B14: sessions run in parallel, so "the
        running session" is no longer a safe guess for session-less input —
        it could be a queue attempt or another chat. The queue names its
        attempt session explicitly."""
        return self._ensure_chat_session(project_id)

    # ── Cross-project read scope (Spec 12 §2a/§2c) ─────────────────────────

    def get_session_scope(self, project_id: str, session_id: str | None) -> dict:
        """Return the session's cross-project read-scope record.

        Falls back to the project-level default when the session has no explicit
        record: the scratch project defaults to ``"all"`` (Quick Tasks reads
        every project by default), a normal project to ``"off"`` (single-root).
        """
        stored = self._session_scopes.get(make_session_key(project_id, session_id))
        if stored is not None:
            return {
                "mode": stored.get("mode", "off"),
                "selected_project_ids": list(stored.get("selected_project_ids", [])),
            }
        project = self._project_store.get_project(project_id) if self._project_store else None
        is_scratch = bool(project and project.get("is_scratch"))
        return {"mode": "all" if is_scratch else "off", "selected_project_ids": []}

    def session_search_scope(self, project_id: str, session_id: str | None):
        """What ``list_sessions`` / ``read_session`` cover for one chat: every
        project of this installation and the chats outside any. Asked on every
        call, by the manager's own tools and by the seat-holding worker's
        (``DispatchServer``): the one place that decides it, so a chat that
        must see less is narrowed here and nowhere else.

        Less than everything:

        - the project's Memory session: it writes one project's memory;
        - a Safe mode project: its agent stays inside the project;
        - a chat outside any project whose access chip was set to fewer
          projects.

        Never in it: Memory sessions and fanout worker threads (each project's
        ``list_sessions`` leaves them out).
        """
        from agent_os.agent.tools.sessions_tool import NO_PROJECT, SearchProject, SearchScope

        def entry(project: dict) -> SearchProject | None:
            pid, workspace = project.get("project_id"), project.get("workspace")
            if not pid or not isinstance(workspace, str) or not workspace:
                return None
            name = (NO_PROJECT if project.get("is_scratch")
                    else project.get("name") or project.get("agent_name") or pid)
            return SearchProject(
                project_id=pid, name=str(name), workspace=workspace,
                list_sessions=lambda: self.list_sessions(pid),
                open_imported=lambda sid: self.materialize_imported_session(pid, sid),
                read_imported=lambda sid: self.read_imported_session(pid, sid))

        store = self._project_store
        own = (store.get_project(project_id) if store is not None else None) or {}
        own = {**own, "project_id": project_id}
        limited = None
        keep = None   # None: every project; else the ids besides the chat's own
        key = make_session_key(project_id, session_id)
        if key in getattr(self, "_memory_session_keys", ()):
            limited, keep = "Only this project's sessions are covered here.", set()
        elif own.get("is_scratch"):
            access = self.get_session_scope(project_id, session_id)
            if access.get("mode") != "all":
                keep = (set(access.get("selected_project_ids") or [])
                        if access.get("mode") == "selected" else set())
                limited = ("Only the projects the user gave this chat access to are "
                           "covered; they can change that with the access button "
                           "above the chat.")
        elif safe_mode_enabled(own):
            limited, keep = ("Only this project's sessions are covered: Safe mode is "
                             "on in this project."), set()
        others = [] if keep == set() or store is None else [
            p for p in store.list_projects()
            if p.get("project_id") != project_id
            and (keep is None or p.get("project_id") in keep)]
        projects = tuple(e for e in map(entry, [own, *others]) if e is not None)
        return SearchScope(projects=projects, current_id=project_id, limited=limited)

    def set_session_scope(self, project_id: str, session_id: str | None,
                          mode: str, selected_project_ids: list[str]) -> dict:
        """Persist (in-memory) a session's scope and re-sync its sandbox portals.

        Caller (the API route) is responsible for the 409 (non-scratch) and 422
        (unknown project id) validation; this method assumes a valid request.
        The read-root callable handed to the file tools reads ``_session_scopes``
        live, so the change takes effect on the next tool call — no restart.
        """
        record = {"mode": mode, "selected_project_ids": list(selected_project_ids)}
        self._session_scopes[make_session_key(project_id, session_id)] = record
        project = self._project_store.get_project(project_id) if self._project_store else None
        if project and project.get("is_scratch"):
            self._sync_scratch_read_portals(
                project_id, session_id, project.get("workspace") or ""
            )
        return dict(record)

    # ------------------------------------------------------------------
    # Session worktree (2026-12-03): a session's working folder
    # ------------------------------------------------------------------

    @staticmethod
    def _working_dir_of(workspace: str, session) -> str:
        """The working folder of ``session``: its worktree path when it has
        one that still exists, else the project folder ``workspace``."""
        return AgentManager._worktree_dir(workspace, getattr(session, "worktree", None))

    @staticmethod
    def _worktree_dir(workspace: str, wt) -> str:
        path = wt.get("path") if isinstance(wt, dict) else None
        if isinstance(path, str) and path and workspace and os.path.isdir(path):
            return path
        return workspace

    @staticmethod
    def _worktree_entry(wt) -> dict:
        """The session list's ``worktree`` field (path + branch), or nothing."""
        if not isinstance(wt, dict) or not isinstance(wt.get("path"), str):
            return {}
        return {"worktree": {"path": wt["path"], "branch": wt.get("branch")}}

    def session_worktree(self, project_id: str, session_id: str | None, *,
                         workspace: str | None = None) -> dict | None:
        """The ``worktree`` meta of a session (live handle first, else the
        head of its log), or None. Cheap: one line of the log at most.
        ``workspace``: the project folder when the caller has it already."""
        if not session_id:
            return None
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is not None and getattr(handle, "session", None) is not None:
            wt = getattr(handle.session, "worktree", None)
            return wt if isinstance(wt, dict) else None
        if workspace is None:
            project = self._project_store.get_project(project_id) if self._project_store else None
            workspace = (project or {}).get("workspace") or ""
        if not workspace or not re.fullmatch(r"[A-Za-z0-9._-]+", session_id):
            return None
        # Cached once the log exists: the key is written with the log's first
        # line and never changes after, so a cached answer cannot go stale.
        cache = self.__dict__.setdefault("_worktree_meta_cache", {})
        key = (project_id, session_id)
        if key in cache:
            return cache[key]
        from agent_os.agent.session import read_session_start
        path = os.path.join(ProjectPaths(workspace).sessions_dir, f"{session_id}.jsonl")
        start = read_session_start(path)
        wt = (start or {}).get("worktree")
        wt = wt if isinstance(wt, dict) and isinstance(wt.get("path"), str) else None
        if start is not None:
            cache[key] = wt
        return wt

    def session_working_dir(self, project_id: str, session_id: str | None) -> str:
        """Where a session works: its worktree, else the project folder.
        The one resolver every working-folder consumer reads (the file tools'
        read roots, worker launch cwd, the files panel)."""
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        if not workspace or (project or {}).get("is_scratch"):
            return workspace
        return self._worktree_dir(workspace, self.session_worktree(project_id, session_id))

    def worktree_options(self, project_id: str) -> dict:
        """The composer's working-folder choices (blocking: runs git)."""
        from agent_os.daemon_v2 import worktrees
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        if not workspace or (project or {}).get("is_scratch"):
            return {"available": False}
        return worktrees.worktree_options(workspace)

    def prepare_session_worktree(self, project_id: str, session_id: str | None,
                                 choice: dict, first_message: str | None) -> dict | None:
        """The ``worktree`` meta for a session being created with ``choice``
        (``{"new": true}`` or ``{"path": <existing checkout>}``), creating the
        worktree for ``new``. None for no choice. Blocking (git): call off
        the event loop. Raises ``worktrees.WorktreeError`` / ``ValueError``."""
        from agent_os.daemon_v2 import worktrees
        if not isinstance(choice, dict):
            return None
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        if not workspace or (project or {}).get("is_scratch"):
            return None
        if choice.get("new"):
            data_dir = getattr(self._project_store, "_data_dir", None)
            if not isinstance(data_dir, str) or not data_dir:
                raise worktrees.WorktreeError("no data folder for worktrees")
            return worktrees.create_worktree(
                workspace, data_dir=data_dir, project_id=project_id,
                first_message=first_message, session_id=session_id or project_id)
        path = choice.get("path")
        if isinstance(path, str) and path:
            meta = worktrees.existing_worktree_meta(workspace, path)
            if meta is None:
                raise ValueError("not a worktree of this project's repository")
            return meta
        return None

    def session_has_messages(self, project_id: str, session_id: str | None) -> bool:
        """The session already exists (live, or its log is on disk): its
        working folder is fixed."""
        if not session_id:
            return False
        if self._handles.get(make_session_key(project_id, session_id)) is not None:
            return True
        return self._resolve_session_uuid_on_disk(project_id, session_id) is not None

    # ------------------------------------------------------------------
    # Supervisor mode (agent/supervisor.py)
    # ------------------------------------------------------------------

    async def supervise_message(self, project_id: str, session_id: str | None,
                                target: str | None, requested: bool | None,
                                *, alone: bool = False) -> tuple[str, dict | None]:
        """``(block, state)`` for one user message. ``block`` goes at the end
        of the message as the model receives it (empty: nothing to add);
        ``state`` is what to store once the message went out
        (``store_supervisor``; None: unchanged), so a refused send leaves
        the next one its line. ``requested`` is the toggle as the send
        carried it; None keeps the session's stored state. ``alone``: a message that takes no line; only
        the toggle is read."""
        if not session_id:
            return "", None
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is not None:
            stored = getattr(handle.session, "supervisor", None)
        else:
            def _read():
                from agent_os.agent.session import read_session_start
                found = self._resolve_session_uuid_on_disk(project_id, session_id)
                return (read_session_start(found[1]) or {}).get("supervisor") if found else None
            stored = await asyncio.to_thread(_read)
        state = read_supervisor_state(stored)
        on = state["on"] if requested is None else requested
        seat = seat_of(target)
        if alone:
            return "", (None if on == state["on"] else {**state, "on": on})
        block, told = supervisor_step(state, on=on, seat=seat)
        new = {"on": on, "told": told}
        return block, (None if new == state else new)

    async def store_supervisor(self, project_id: str, session_id: str,
                               state: dict) -> None:
        """Stamp ``supervise_message``'s state on the session the message
        went into. Never raises: the message is already out."""
        try:
            await retry_session_lock(
                lambda: self.patch_session(project_id, session_id, supervisor=state))
        except Exception:  # noqa: BLE001
            logger.warning("supervisor state of %s/%s not stored", project_id,
                           session_id, exc_info=True)

    def remove_session_worktree(self, project_id: str, worktree: dict | None, *,
                                except_session: str | None = None,
                                force: bool = False) -> str:
        """Deleting never loses work: remove an Orbital-made worktree only
        when it is clean and merged or pushed, and no other session of the
        project works in it. ``force`` (the delete dialog's "Also delete
        this worktree", ticked by the user): remove it even with unfinished
        work — still only an Orbital-made worktree no other session works
        in. Returns the verdict. Blocking (git)."""
        from agent_os.daemon_v2 import worktrees
        if not isinstance(worktree, dict) or worktree.get("orbital") is not True:
            return "not_orbital"
        path = worktree.get("path")
        for other in self._sessions_in_folder(project_id, path):
            if other != except_session:
                return "in_use"
        verdict = worktrees.remove_worktree(worktree)
        if force and verdict in ("dirty", "unmerged"):
            verdict = worktrees.force_remove_worktree(worktree)
        logger.info("session worktree %s: %s%s", path, verdict, " (forced)" if force else "")
        return verdict

    def session_worktree_state(self, project_id: str, session_id: str) -> dict | None:
        """The delete dialog's worktree line for a session:
        ``worktrees.worktree_state`` of its stored worktree, or None when
        there is nothing to say (no session, no worktree, not Orbital-made,
        folder gone, no git, or another session of the project works in it
        too — then deleting this one never removes it). Blocking (git)."""
        from agent_os.agent.session import read_session_start
        from agent_os.daemon_v2 import worktrees
        resolved = self._resolve_session_uuid_on_disk(project_id, session_id)
        if resolved is None:
            return None
        stem, jsonl_path = resolved
        wt = (read_session_start(jsonl_path) or {}).get("worktree")
        if not isinstance(wt, dict) or wt.get("orbital") is not True:
            return None
        if any(other != stem for other in self._sessions_in_folder(project_id, wt.get("path"))):
            return None
        return worktrees.worktree_state(wt)

    def _sessions_in_folder(self, project_id: str, path) -> list[str]:
        """Session ids of the project whose worktree path is ``path``."""
        if not isinstance(path, str) or not path:
            return []
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        if not workspace:
            return []
        from agent_os.agent.session import read_session_start
        want = os.path.normcase(os.path.realpath(path))
        out: list[str] = []
        sessions_dir = ProjectPaths(workspace).sessions_dir
        try:
            names = os.listdir(sessions_dir)
        except OSError:
            return []
        for name in names:
            if not name.endswith(".jsonl"):
                continue
            wt = (read_session_start(os.path.join(sessions_dir, name)) or {}).get("worktree")
            p = wt.get("path") if isinstance(wt, dict) else None
            if isinstance(p, str) and os.path.normcase(os.path.realpath(p)) == want:
                out.append(name[:-len(".jsonl")])
        return out

    def remove_project_worktrees(self, project_id: str) -> dict[str, str]:
        """Project delete: the same rule for every Orbital-made worktree of
        its sessions (clean + merged/pushed goes; anything else stays)."""
        from agent_os.agent.session import read_session_start
        from agent_os.daemon_v2 import worktrees
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        out: dict[str, str] = {}
        if not workspace:
            return out
        sessions_dir = ProjectPaths(workspace).sessions_dir
        try:
            names = os.listdir(sessions_dir)
        except OSError:
            return out
        for name in names:
            if not name.endswith(".jsonl"):
                continue
            wt = (read_session_start(os.path.join(sessions_dir, name)) or {}).get("worktree")
            if isinstance(wt, dict) and wt.get("orbital") is True and isinstance(wt.get("path"), str) \
                    and wt["path"] not in out:
                out[wt["path"]] = worktrees.remove_worktree(wt)
        return out

    def _compute_scope_roots(self, project_id: str,
                             session_id: str | None, *,
                             include_portals: bool = False,
                             ) -> tuple[list[str], dict[str, str]]:
        """Read roots + labels for a session's file tools.

        Returns ``([primary_workspace, *in_scope_project_workspaces], labels)``
        where ``labels`` maps each SECONDARY root's realpath to its project name
        (for the ``[project: <name>]`` prefix). For a normal project — or a
        scratch session scoped ``off`` — the list is just ``[workspace]`` and
        labels are empty (byte-identical single-root behavior).

        ``include_portals`` (spec 117 D7): in SAFE mode, append the folders
        the user granted to this project through the access card (the
        provider's portals under the workspace scope, read and read-write)
        as secondary roots, labelled by their path, so read/grep/glob can
        read what the shell can. Off by default: the scratch portal sync
        reads the plain list, and re-granting a portal onto itself as a
        read-only portal would downgrade a read-write grant. An open project
        gets no portals here — its read tools are open anyway.
        """
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        # Session worktree: the session's working folder is its primary root.
        primary = workspace
        if project and not project.get("is_scratch") and session_id:
            primary = self.session_working_dir(project_id, session_id)
        roots: list[str] = [primary]
        labels: dict[str, str] = {}
        if project and project.get("is_scratch"):
            scope = self.get_session_scope(project_id, session_id)
            mode = scope.get("mode", "all")
            selected = set(scope.get("selected_project_ids", []))
            if mode != "off":
                for p in (self._project_store.list_projects() if self._project_store else []):
                    pid = p.get("project_id")
                    if pid == project_id or p.get("is_scratch"):
                        continue
                    if mode == "all" or pid in selected:
                        ws = p.get("workspace")
                        if ws:
                            roots.append(ws)
                            labels[os.path.realpath(ws)] = (
                                p.get("name") or p.get("agent_name") or pid
                            )
        if include_portals and workspace and safe_mode_enabled(project):
            for path in self._portal_paths_for_project(workspace):
                real = os.path.realpath(path)
                if any(real == os.path.realpath(r) for r in roots):
                    continue  # the workspace lists itself as a portal
                roots.append(path)
                labels[real] = path
        return roots, labels

    def _scope_memory_roots(self, project_id: str, session_id: str | None) -> list[str]:
        """The in-scope PROJECT roots whose memory files a session may read
        (2026-11-07): a Quick Tasks session's scope chip selection, never a
        granted folder; empty for a normal project. The read tools allow
        exactly ``_path_utils.SECONDARY_MEMORY_FILES`` under these roots."""
        return self._compute_scope_roots(project_id, session_id)[0][1:]

    def _read_roots_with_attached(self, project_id: str, session_id: str | None,
                                  roots: list[str]) -> list[str]:
        """``roots`` plus the files the user attached by local path in this
        project (``attachment_grants``). After a daemon restart the grants
        are re-read once from this session's own rows."""
        from agent_os.daemon_v2 import attachment_grants
        try:
            handle = self._handles.get(make_session_key(project_id, session_id)) \
                if session_id is not None else None
            session = getattr(handle, "session", None)
            if session is not None and hasattr(session, "get_messages"):
                attachment_grants.hydrate_from_messages(
                    project_id, session_id, session.get_messages())
        except Exception:
            logger.debug("attachment grant hydrate failed for %s/%s",
                         project_id, session_id, exc_info=True)
            session = None
        extra = sorted(attachment_grants.granted(project_id))
        # Session worktree: the read tool also reaches the project folder —
        # its orbital/ (memory, archives) and the uploads/ the composer's
        # attachments land in. Read only, and only the read tool.
        store = getattr(self, "_project_store", None)
        if session_id and roots and store is not None:
            project = store.get_project(project_id)
            ws = (project or {}).get("workspace") or ""
            if ws and os.path.realpath(roots[0]) != os.path.realpath(ws):
                for extra_root in (os.path.join(ws, "orbital"), ws):
                    if extra_root not in roots and extra_root not in extra:
                        extra.append(extra_root)
        # Spec 180 (owner decision 11): a session moved here may read the
        # folders it came from — read only, this session only, derived from
        # its own ``session_moved`` rows.
        if session is not None and hasattr(session, "get_messages"):
            try:
                for row in session.get_messages():
                    meta = row.get("_meta") if isinstance(row, dict) else None
                    if (row.get("role") == "system" and isinstance(meta, dict)
                            and meta.get("event") == "session_moved"):
                        ws = (meta.get("from") or {}).get("workspace")
                        if (isinstance(ws, str) and ws and os.path.isdir(ws)
                                and ws not in roots and ws not in extra):
                            extra.append(ws)
            except Exception:
                logger.debug("moved-from read roots failed for %s/%s",
                             project_id, session_id, exc_info=True)
        # Shared skills the prompt lists (Orbital's global folder, the
        # user's ~/.agents, ~/.claude, ~/.codex skill folders): in safe mode
        # each folder ITSELF (realpath, never its parent) is a read-only root
        # of the read tool, when it exists and (home folders) while one of
        # its skills is switched on. Not a grep/glob root.
        try:
            if self._project_safe_mode(project_id):
                from agent_os.agent.skill_catalog import shared_read_roots
                for real in shared_read_roots():
                    if real not in roots and real not in extra:
                        extra.append(real)
        except Exception:
            logger.debug("shared skill read roots failed for %s", project_id,
                         exc_info=True)
        if not extra:
            return roots
        return [*roots, *extra]

    def _portal_paths_for_project(self, workspace: str) -> list[str]:
        """The provider's granted portals under ``workspace``'s scope (D7)."""
        provider = self._platform_provider
        accessor = getattr(provider, "portal_paths_for_scope", None)
        if provider is None or not callable(accessor):
            return []
        try:
            portals = accessor(os.path.realpath(workspace)) or {}
        except Exception:
            logger.warning("portal lookup failed for %s", workspace, exc_info=True)
            return []
        return [str(path) for path in portals]

    def granted_folders(self, project_id: str) -> list[dict]:
        """Spec 117 wire shape: the folders granted to this project through
        the access card — ``[{path, mode: "read_only" | "read_write"}]`` from
        the provider's portals under the workspace scope (the same set D7
        hands the read tools). The workspace itself is never listed."""
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace") or ""
        provider = self._platform_provider
        accessor = getattr(provider, "portal_paths_for_scope", None)
        if not workspace or provider is None or not callable(accessor):
            return []
        try:
            portals = accessor(os.path.realpath(workspace)) or {}
        except Exception:
            logger.warning("portal lookup failed for %s", workspace, exc_info=True)
            return []
        ws_real = os.path.realpath(workspace)
        out: list[dict] = []
        for path, mode in portals.items():
            if os.path.realpath(str(path)) == ws_real:
                continue
            out.append({
                "path": str(path),
                "mode": "read_write" if mode == "read_write" else "read_only",
            })
        return out

    # ── Spec 117 — the project's safe-mode switch, read per call ──────────

    def _language_signals(self) -> dict | None:
        """What Orbital knows of the user's language, for onboarding prompts
        (``onboarding.user_language``). None when the settings are unreadable."""
        try:
            from agent_os.onboarding.user_language import signals_from_settings
            store = self._settings_store
            return signals_from_settings(store.get() if store is not None else None)
        except Exception:
            return None

    def _project_safe_mode(self, project_id: str) -> bool:
        """``True`` → spec-077 sandbox; ``False`` → open. Absent key = on."""
        if self._project_store is None:
            return True
        try:
            return safe_mode_enabled(self._project_store.get_project(project_id))
        except Exception:
            return True

    def _project_unsandboxed_executables(self, project_id: str) -> list[str]:
        """The executables the user answered "always allow" for (D5)."""
        if self._project_store is None:
            return []
        try:
            project = self._project_store.get_project(project_id) or {}
            return list(project.get("unsandboxed_executables") or [])
        except Exception:
            return []

    def _scope_projects_for_prompt(self, project_id: str,
                                   session_id: str | None) -> list[dict]:
        """[{name, path}] for the prompt's Cross-Project Read Access section —
        secondary read roots only, in root order (Spec 12 §2a)."""
        roots, labels = self._compute_scope_roots(project_id, session_id)
        out: list[dict] = []
        for ws in roots[1:]:
            rp = os.path.realpath(ws)
            out.append({"name": labels.get(rp, rp), "path": rp})
        return out

    def _sync_scratch_read_portals(self, project_id: str, session_id: str | None,
                                   scratch_workspace: str) -> None:
        """Grant/revoke read-only sandbox portals to match the session's scope.

        Portals are keyed by the scratch workspace realpath (the scope), so the
        scratch session's SHELL can cross-project read exactly what its file
        tools can. Narrowing scope revokes only the dropped portals; the
        workspace's own read_write portal (granted at start) is untouched.
        """
        if self._platform_provider is None or not scratch_workspace:
            return
        scope_key = os.path.realpath(scratch_workspace)
        roots, _ = self._compute_scope_roots(project_id, session_id)
        desired = {os.path.realpath(r) for r in roots[1:]}
        sk = make_session_key(project_id, session_id)
        previous = self._scratch_read_portals.get(sk, set())
        for path in previous - desired:
            try:
                self._platform_provider.revoke_folder_access(path, scope=scope_key)
            except Exception:
                logger.warning("failed to revoke scratch read portal %s", path, exc_info=True)
        for path in desired:
            try:
                self._platform_provider.grant_folder_access(path, "read", scope=scope_key)
            except Exception:
                logger.warning("failed to grant scratch read portal %s", path, exc_info=True)
        self._scratch_read_portals[sk] = desired

    def _ensure_chat_session(self, project_id: str) -> str:
        """THE single chat-session funnel (seam 3 / D1).

        Returns the project's persistent chat session uuid: the most-recent
        chat-origin session if any exist (defensive — degrades gracefully if the
        at-most-one invariant was ever violated, e.g. by explicit "+ new
        session"), else lazy-mints exactly one via ``new_session`` (the only
        auto-mint of a chat session; "at most one" is enforced by minting only
        when zero exist).
        """
        chat_sessions = [
            s for s in self.list_sessions(project_id)
            if s.get("origin", "chat") == "chat"
        ]
        if chat_sessions:
            # Most-recent by last_activity_at (None sorts last/oldest).
            def _ts(s):
                la = s.get("last_activity_at")
                try:
                    from datetime import datetime
                    return datetime.fromisoformat(la) if la else datetime.min
                except Exception:
                    return None
            chat_sessions.sort(key=lambda s: (s.get("last_activity_at") or ""), reverse=True)
            return chat_sessions[0]["session_id"]
        # Zero chat-origin sessions → lazy-mint exactly one (the at-most-one
        # invariant: we mint only when none exist).
        return self._mint_session_uuid(project_id)

    def _mint_session_uuid(self, project_id: str) -> str:
        """Mint a fresh canonical session uuid (sync; no file, no handle).

        Shared by ``new_session`` (the explicit "+ new session" / queue path)
        and ``_ensure_chat_session`` (the lazy chat funnel) so there is a single
        uuid-minting primitive.
        """
        project = self._project_store.get_project(project_id) if self._project_store else None
        project_name = (project or {}).get("name", "")
        sanitized = _sanitize_project_name(project_name)
        # Telemetry sessions counter + ``first_session`` milestone (spec 063
        # §3, moved here by spec 111 A3). This primitive is the one place every
        # session identity is born: ``new_session`` (the button, the cold-start
        # scan, the workbench spawn, the queue dispatcher), the lazy chat funnel
        # (``_ensure_chat_session`` — the chat-first user who never clicks
        # "+ new session") and ``_start_loop``'s own neither-session-nor-id
        # branch. The emit used to sit in ``new_session`` only, so the two
        # other mints reached ``first_turn`` with ``first_session`` still
        # False (13 installs in the 2026-10-13 audit). Counters only — no ids.
        from agent_os import telemetry

        telemetry.emit("session_created")
        telemetry.latch("first_session")
        return f"{sanitized}_{uuid4().hex[:8]}"

    def _broadcast(self, project_id: str, payload: dict,
                   session_id: str | None = None) -> None:
        """Wrap ``self._ws.broadcast`` to stamp additive ``session_id`` and
        ``project_id`` fields.

        The existing project-keyed subscription model is unchanged — every
        client subscribed to ``project_id`` still receives the payload.
        The new field lets multi-loop-aware clients filter by session
        without breaking single-loop clients (which simply ignore the
        extra field). When ``session_id`` is omitted at the call site,
        ``DEFAULT_SESSION_ID`` is stamped so consumers can rely on the
        field being present on every payload.
        """
        sid = self._resolve_session_id(session_id)
        # getattr: a few tests build the manager without __init__.
        if sid is not None and make_session_key(project_id, sid) in getattr(
                self, "_memory_session_keys", ()):
            return      # the Memory session is hidden: nothing about it reaches a client
        # Don't overwrite a session_id already set by the caller (rare,
        # but cleaner than special-casing): the call site's choice wins.
        payload.setdefault("session_id", sid)
        # Same treatment for project_id: routing is by subscription, so the
        # field was absent from most payloads — and the frontend filters WS
        # events on it, silently dropping every event that lacked it.
        payload.setdefault("project_id", project_id)
        self._ws.broadcast(project_id, payload)

    def _prevent_sleep_if_needed(self) -> None:
        """Prevent system sleep when the first agent starts."""
        if self._sleep_handle is None and self._platform_provider is not None:
            try:
                self._sleep_handle = self._platform_provider.prevent_sleep(
                    "Orbital: agent(s) running"
                )
            except Exception:
                logger.warning("Failed to prevent sleep")

    def _allow_sleep_if_idle(self) -> None:
        """Re-allow system sleep when no agents are running."""
        if self._sleep_handle is not None and self._platform_provider is not None:
            has_running = any(
                h.task is not None and not h.task.done()
                for h in self._handles.values()
            )
            if not has_running:
                try:
                    self._platform_provider.allow_sleep(self._sleep_handle)
                except Exception:
                    logger.warning("Failed to allow sleep")
                self._sleep_handle = None

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Graceful shutdown: stop all agents and project dispatchers, then exit.

        No state is persisted — the session JSONLs on disk are the only source
        of truth, and the daemon never auto-resumes anything on next start."""
        logger.info("AgentManager shutdown: stopping %d agent(s)", len(self._handles))
        # Every live worker's process tree, captured before the handle loop's
        # stops clear the transports' process references, so the sub-agent
        # shutdown below can confirm none of them outlives the daemon.
        sam = self._sub_agent_manager
        worker_procs = None
        if sam is not None:
            try:
                worker_procs = sam.snapshot_worker_procs()
            except Exception:
                logger.warning("AgentManager shutdown: worker snapshot failed", exc_info=True)

        # Stop the idle-eviction sweep so it doesn't race the teardown below.
        if self._eviction_task is not None and not self._eviction_task.done():
            self._eviction_task.cancel()
            try:
                await self._eviction_task
            except (asyncio.CancelledError, Exception):
                pass
            self._eviction_task = None

        # Append shutdown marker to each active session
        for (pid, sid), handle in list(self._handles.items()):
            try:
                if hasattr(handle.session, 'append'):
                    handle.session.append({
                        "role": "system",
                        "type": "daemon_shutdown",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
            except Exception:
                logger.warning(
                    "Failed to append shutdown marker for project %s session %s",
                    pid, sid,
                )

        # Stop all running agents with a timeout
        stop_tasks = []
        for pid, sid in list(self._handles.keys()):
            stop_tasks.append(self.stop_agent(pid, session_id=sid))
        if stop_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*stop_tasks, return_exceptions=True),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("AgentManager shutdown timed out after %.1fs", timeout)

        # Workers in sessions that never had a manager handle (keyless pinned
        # sends, worker onboarding, import scans) and anything the loop above
        # left alive: SubAgentManager stops and confirms them.
        if sam is not None:
            try:
                await sam.shutdown(timeout, procs=worker_procs)
            except Exception:
                logger.warning("AgentManager shutdown: sub-agent shutdown failed",
                               exc_info=True)

        # Shut down all project dispatchers. They are project-scoped and outlive
        # individual agents, so the handle-based teardown above does not reach
        # them — sweep _dispatchers directly.
        for pid, dispatcher in list(self._dispatchers.items()):
            try:
                await dispatcher.shutdown()
            except Exception:
                logger.warning(
                    "dispatcher shutdown failed for %s during daemon shutdown",
                    pid, exc_info=True,
                )
        self._dispatchers.clear()
        logger.info("AgentManager shutdown complete")

    def _record_approval_decision(self, project_id: str, tool_name: str,
                                   tool_args: dict, decision: str,
                                   deny_reason: str | None = None,
                                   *, session_id: str | None = None) -> None:
        """Append approval/denial record to {workspace}/orbital/approval_history.jsonl."""
        from agent_os.agent.project_paths import ProjectPaths
        session_id = self._resolve_session_id(session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return
        # Derive workspace from config snapshot
        workspace = handle.config_snapshot.get('workspace')
        if not workspace:
            return
        pp = ProjectPaths(workspace)
        os.makedirs(pp.orbital_dir, exist_ok=True)
        history_file = pp.approval_history
        args_hash = hashlib.sha256(json.dumps(tool_args, sort_keys=True).encode()).hexdigest()[:12]
        record = {
            "tool": tool_name,
            "args_hash": args_hash,
            "decision": decision,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if deny_reason:
            record["deny_reason"] = deny_reason
        try:
            with open(history_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            logger.warning("Failed to write approval history for project %s", project_id)

    def validate_provider_config(self, config: AgentConfig) -> None:
        """Raise ProviderConfigError if an LLM provider cannot be constructed
        from ``config``. Used by routes to validate BEFORE minting a session
        (cold-start scan) so a credential failure never leaves an orphan."""
        self._build_llm_providers(config)

    def _build_llm_providers(self, config: AgentConfig):
        """Construct (provider, fallback_providers, utility_provider, model_info)
        from an AgentConfig. Single construction site shared by start_agent
        (fresh session) and _start_loop (hot-resume live-resolve).

        Raises:
            ProviderConfigError(code="missing_api_key"): when the resolved
                credential card carries no key — checked here (not left to the
                SDK client constructor) so every start path gets a typed,
                frontend-translatable error instead of an SDK-version-dependent
                OpenAIError.
        """
        api_key = config.api_key
        if not api_key:
            raise ProviderConfigError(
                "missing_api_key",
                "No LLM API key configured for this project or globally",
            )
        model_info = self._provider_registry.get_model_info(config.provider, config.model)
        # Registry-driven static headers (e.g. TokenDance attribution, Spec 47 §3e)
        def _headers_for(provider_key: str) -> dict | None:
            return self._provider_registry.get_provider_data(provider_key).get("extra_headers")

        # Registry per-conversation routing header (OpenCode Go's
        # x-opencode-session); the loop binds the live session id to it.
        def _session_header_for(provider_key: str) -> str | None:
            return self._provider_registry.get_provider_data(provider_key).get("session_header")

        # Registry ``session_scope`` (spec 140): "project" lets a trigger loop
        # route by project instead of by session.
        def _session_scope_for(provider_key: str) -> str | None:
            return self._provider_registry.get_provider_data(provider_key).get("session_scope")

        # Registry route flags + sign-in cards (spec 1123): a provider with
        # ``auth: "oauth"`` gets the card's shared token source, so manager,
        # utility and fallback clients on one card refresh through one lock.
        def _route_kw(provider_key: str, card_id: str) -> dict:
            return self._route_kwargs(provider_key, card_id)

        # Per-model endpoint override (registry ``sdk``/``base_url``). An
        # aggregator serves different models over different wire protocols
        # under one key — OpenCode Go puts minimax-m3 on Anthropic /messages
        # and deepseek-v4-pro on OpenAI /chat/completions — so the protocol
        # can only be resolved once the model is known. None (every model of
        # every single-protocol provider) inherits the config, leaving the
        # Custom/self-hosted escape hatch and user-typed endpoints untouched.
        provider = LLMProvider(
            config.model, api_key,
            model_info.base_url or config.base_url,
            sdk=model_info.sdk or config.sdk,
            max_output=model_info.max_output,
            capabilities=model_info.capabilities,
            reasoning=model_info.reasoning,
            provider=config.provider,
            extra_headers=_headers_for(config.provider),
            session_header=_session_header_for(config.provider),
            session_scope=_session_scope_for(config.provider),
            **_route_kw(config.provider, getattr(config, "card_id", "")),
        )

        fallback_providers = []
        for fb in config.llm_fallback_models:
            fb_key = fb.api_key or api_key
            fb_info = self._provider_registry.get_model_info(
                getattr(fb, 'provider', 'custom'), fb.model,
            )
            fallback_providers.append(
                LLMProvider(fb.model, fb_key,
                            fb_info.base_url or fb.base_url,
                            sdk=fb_info.sdk or fb.sdk,
                            max_output=fb_info.max_output,
                            capabilities=fb_info.capabilities,
                            reasoning=fb_info.reasoning,
                            provider=getattr(fb, 'provider', 'custom'),
                            extra_headers=_headers_for(getattr(fb, 'provider', 'custom')),
                            session_header=_session_header_for(getattr(fb, 'provider', 'custom')),
                            session_scope=_session_scope_for(getattr(fb, 'provider', 'custom')),
                            **_route_kw(getattr(fb, 'provider', 'custom'),
                                        getattr(fb, 'card_id', '')))
            )

        if config.utility_model:
            utility_info = self._provider_registry.get_model_info(config.provider, config.utility_model)
            utility_provider = LLMProvider(
                config.utility_model, config.api_key,
                utility_info.base_url or config.base_url,
                sdk=utility_info.sdk or config.sdk,
                reasoning=utility_info.reasoning,
                provider=config.provider,
                extra_headers=_headers_for(config.provider),
                session_header=_session_header_for(config.provider),
                session_scope=_session_scope_for(config.provider),
                **_route_kw(config.provider, getattr(config, "card_id", "")),
            )
        else:
            utility_provider = provider

        return provider, fallback_providers, utility_provider, model_info

    def _build_auth_fallback_provider(self, config: AgentConfig):
        """Construct the LLMProvider for the spec-072 auth-fallback rung, or
        None when the config carries none. Built exactly like the primary
        (registry model info, registry static headers) but kept OUT of
        ``_build_llm_providers``' return tuple so its four-element contract —
        and every unpacking call site — stays unchanged. The loop holds it
        aside and appends it to the rotation only after a 401/403."""
        af = getattr(config, "auth_fallback", None)
        if af is None:
            return None
        af_info = self._provider_registry.get_model_info(af.provider, af.model)
        return LLMProvider(
            af.model, af.api_key,
            af_info.base_url or af.base_url,
            sdk=af_info.sdk or af.sdk,
            max_output=af_info.max_output,
            capabilities=af_info.capabilities,
            reasoning=af_info.reasoning,
            provider=af.provider,
            extra_headers=self._provider_registry.get_provider_data(
                af.provider).get("extra_headers"),
            session_header=self._provider_registry.get_provider_data(
                af.provider).get("session_header"),
            session_scope=self._provider_registry.get_provider_data(
                af.provider).get("session_scope"),
            **self._route_kwargs(af.provider, getattr(af, "card_id", "")),
        )

    def _route_kwargs(self, provider_key: str, card_id: str) -> dict:
        """LLMProvider kwargs from the registry's route flags for a card."""
        data = self._provider_registry.get_provider_data(provider_key) or {}
        kw: dict = {}
        if data.get("system_role"):
            kw["system_role"] = data["system_role"]
        if data.get("stream_only"):
            kw["stream_only"] = True
        if data.get("auth") == "oauth" and card_id and self._settings_store is not None:
            tokens = getattr(self._settings_store, "tokens", None)
            if tokens is not None:
                kw["token_source"] = tokens.token_source(card_id)
        return kw

    @staticmethod
    def _provider_config_changed(handle, cfg: AgentConfig) -> bool:
        """True when the session's current LLM clients no longer match the
        project's CURRENT config (card, provider/model/base_url/sdk, utility
        model, or fallback list) — i.e. a hot resume must rebuild them."""
        p = handle.provider
        # Spec 082: the card is the identity of the whole setup, so a switch
        # to a different card rebuilds even when the two cards happen to
        # agree on provider and model (different key, different endpoint).
        # The resolved key is compared too, so re-keying a card in place —
        # which never changes the id — still takes effect on the next turn.
        snapshot_card = (getattr(handle, "config_snapshot", None) or {}).get("card_id")
        if snapshot_card != cfg.card_id:
            return True
        if getattr(p, "api_key", None) != cfg.api_key:
            return True
        if (getattr(p, "model", None) != cfg.model
                or getattr(p, "provider", None) != cfg.provider
                or getattr(p, "base_url", None) != cfg.base_url
                or getattr(p, "sdk", None) != cfg.sdk):
            return True
        loop = handle.loop
        fb_models = [
            getattr(fb, "model", None)
            for fb in (getattr(loop, "_fallback_providers", None) or [])
        ]
        if fb_models != [fb.model for fb in cfg.llm_fallback_models]:
            return True
        utility = getattr(loop, "_utility_provider", None)
        if utility is not None:
            expected_utility = cfg.utility_model or cfg.model
            if getattr(utility, "model", None) != expected_utility:
                return True
        # Spec 072: the auth-fallback rung must track global-settings changes
        # too, or a hot resume keeps offering a stale global default after a
        # 401. Identity fields only (provider/model/key) — base_url and sdk
        # get registry-overridden at client-build time, so comparing them
        # against the raw config would rebuild on every resume.
        auth_p = getattr(loop, "_auth_fallback_provider", None)
        cfg_af = getattr(cfg, "auth_fallback", None)
        if (auth_p is None) != (cfg_af is None):
            return True
        if cfg_af is not None and (
                getattr(auth_p, "model", None) != cfg_af.model
                or getattr(auth_p, "provider", None) != cfg_af.provider
                or getattr(auth_p, "api_key", None) != cfg_af.api_key):
            return True
        return False

    def _new_session_object(self, config: AgentConfig, session_id: str, *,
                            queue_state: str = "chat",
                            cold_start: bool = False) -> "Session":
        """Construct (do NOT write) a fresh Session for ``session_id``.

        Seam 3 / D1+D2: the canonical id IS the storage stem. ``session_id`` is
        already resolved by the caller (explicit, or freshly minted), so the
        JSONL stem == session_id == handle key — one value, no dual-id split.
        Origin is derived from the queue context: the QueueDispatcher injects
        with ``queue_state="running"``, everything else is user chat.

        Extracted so ``start_agent`` and the inject write-ahead path
        (``_start_with_persisted_message``) mint identical sessions — the two
        differ only in *when* they mint, and a drift in provider/model/origin
        metadata between them would be invisible until a post-mortem read the
        wrong ``session_start`` meta.

        No file is created here: ``Session.new`` defers the ``session_start``
        meta and the first physical write happens on the first ``append``.
        """
        session = Session.new(
            session_id, config.workspace,
            session_id=session_id,
            provider=config.provider,
            model=config.model,
            sdk=config.sdk,
            fallback_models=[fb.model for fb in config.llm_fallback_models],
            origin=(
                "cold_start" if cold_start
                else ("queue" if queue_state == "running" else "chat")
            ),
        )
        # Spec 082 D13 — the session pins the CARD it started on, so the chat
        # header names the credential the turn actually ran with and a
        # post-mortem can tell two same-model sessions apart. Stamped through
        # the meta helper (rather than as Session.new arguments) because the
        # session_start row already has several writers and they all have to
        # share one read-modify-write.
        if config.card_id or config.card_name:
            session._apply_meta_fields(
                card_id=config.card_id, card_name=config.card_name,
            )
        self._stamp_session_models(session, getattr(config, "session_models", None))
        return session

    # ------------------------------------------------------------------
    # 2026-12-26: a session's own models
    # ------------------------------------------------------------------

    def _models_for_session(self, project: dict, project_id: str,
                            session_id: str | None = None) -> dict:
        """``{"card_id", "sub_agent_params"}`` for the session.

        The card, first match: the session's own; a pick made before its
        first message; for a session from before models were per session, what
        the project ran on then (``session_model_base``); the project's
        latest pick, which every new session starts on. A deleted card reads
        as the project's. ``sub_agent_params`` is always the project's latest:
        it only stamps new sessions (``SubAgentManager.session_params``
        answers for an existing one). Reads at most one log head."""
        from agent_os.daemon_v2.sub_agent_config_store import clean_worker_params
        latest = project.get("card_id")
        out = {"card_id": latest,
               "sub_agent_params": clean_worker_params(project.get("sub_agent_params"))}
        if not session_id:
            return out
        card_ref, known = latest, False
        handle = self._handles.get(make_session_key(project_id, session_id))
        session = getattr(handle, "session", None)
        old_session = False
        if session is not None:
            if getattr(session, "manager_card_set", False) is True:
                card_ref, known = session.manager_card_id, True
            else:
                old_session = getattr(session, "origin", None) != "memory"
        elif project.get("workspace"):
            from agent_os.agent.session import read_session_start
            start = read_session_start(os.path.join(
                ProjectPaths(project["workspace"]).sessions_dir, f"{session_id}.jsonl"))
            if start is not None:
                if "manager_card_id" in start:
                    card_ref, known = start["manager_card_id"] or None, True
                else:
                    # The Memory session is the daemon's own: always current.
                    old_session = start.get("origin") != "memory"
        if not known:
            picks = self.__dict__.get("_unsaved_session_cards") or {}
            base = project.get("session_model_base")
            if (project_id, session_id) in picks:
                card_ref = picks[(project_id, session_id)]
            elif old_session and isinstance(base, dict):
                card_ref = base.get("card_id")
        if card_ref and card_ref != latest and (
                self._settings_store is None
                or self._settings_store.resolve_card(card_ref) is None):
            card_ref = latest
        out["card_id"] = card_ref
        return out

    @staticmethod
    def _stamp_session_models(session, models) -> None:
        """Give a session being created its own models (one meta line)."""
        if not isinstance(models, dict):
            return
        session.set_manager_card(models.get("card_id"))
        session.own_sub_agent_params(models.get("sub_agent_params") or {})

    def session_card_id(self, project_id: str, session_id: str) -> str | None:
        """The card Orbital runs on in this session (None = the default)."""
        project = self._project_store.get_project(project_id) or {}
        return self._models_for_session(project, project_id, session_id)["card_id"]

    def set_session_card(self, project_id: str, session_id: str,
                         card_id: str | None) -> bool:
        """Pick the card for one session; its next turn uses it. False when
        the session has no file yet: the pick is held for its first message.
        Blocking disk I/O."""
        try:
            self.patch_session(project_id, session_id, manager_card=card_id)
            return True
        except FileNotFoundError:
            self.__dict__.setdefault("_unsaved_session_cards", {})[
                (project_id, session_id)] = card_id
            return False

    def _wire_session_observers(self, session: "Session", project_id: str,
                                session_id: str) -> None:
        """Attach the WS observers to ``session``. Idempotent (plain
        assignment of freshly-built closures), so the inject write-ahead can
        wire them early — the user row must fire the canonical
        ``chat.user_message`` echo the frontend dedups its optimistic bubble
        against — and ``start_agent`` can re-wire them without consequence.
        """
        if _is_memory_session(session):
            # Spec 124 §3.7 follow-up: the Memory session is hidden. Nothing
            # it does is a live event — no stream deltas, no activity rows,
            # no user-row echo — so its observers are silent, and its key is
            # registered so ``_broadcast`` drops whatever else names it.
            self._register_memory_session(project_id, session_id)
            session.on_append = lambda _msg: None
            session.on_stream = lambda _chunk: None
            session.on_queue_drained = lambda _nonces: None
            return
        session.on_append = self._on_message(project_id, session_id)
        session.on_stream = self._on_stream(project_id, session_id)
        session.on_queue_drained = self._on_queue_drained(project_id, session_id)
        session.on_asks_changed = lambda: self._broadcast(project_id, {
            "type": "workbench.changed", "project_id": project_id,
        }, session_id=session_id)

    def _touch_card(self, config: AgentConfig) -> None:
        """Stamp ``last_used_at`` on the card this run resolved to (§3.5).

        Once per run, at the start of one — that is what makes the card list's
        recency order mean "what I actually work with". Never fatal: a
        settings write that fails must not stop an agent from starting.
        """
        store = self._settings_store
        if store is None or not getattr(config, "card_id", ""):
            return
        try:
            store.touch_card_used(config.card_id)
        except Exception:
            logger.warning(
                "could not stamp last_used_at on card %s", config.card_id,
                exc_info=True,
            )

    async def start_agent(self, project_id: str, config: AgentConfig,
                          initial_message: str | None = None,
                          trigger_source: str | None = None,
                          trigger_name: str | None = None,
                          initial_nonce: str | None = None,
                          session_id: str | None = None,
                          queue_state: str = "chat",
                          session: "Session | None" = None,
                          cold_start: bool = False,
                          cold_start_skeleton: str | None = None,
                          layer1_rows: list[tuple[str, str]] | None = None,
                          cache_session_id: str | None = None,
                          trigger_id: str | None = None) -> None:
        """Wire all components and start the loop.

        ``trigger_id`` (1130 item 4): the automation that started this run;
        the PROJECT_STATE entries the run writes carry it, and its record
        turn names what the same automation's earlier runs wrote.

        ``layer1_rows`` / ``cache_session_id`` are for the Memory session
        (spec 124 §3.7, ``run_memory_turn``): the triggering run's Layer-1
        rows, injected byte-for-byte, and that run's session id, which the
        gateway session header carries so the provider prefix is shared.

        ``session_id`` is the canonical session id (seam 3 / D1+D2: id == uuid
        == handle key, no "default" sentinel). Resolution:
          - a hydrated ``session`` was passed → key by ``session.session_uuid``;
          - an explicit ``session_id`` was passed → it IS the canonical id/stem;
          - neither → mint a fresh uuid (the session is identified by it).
        The pure-create branch below sets ``session_uuid = session_id`` so the
        JSONL stem, the handle key, and the stamped/holder id are ONE value
        (eliminating the dual-id split that was the seam-3 root cause).

        ``self._handles`` is keyed by ``SessionKey == (project_id, session_id)``.
        """
        if session is not None:
            session_id = session.session_uuid
        elif session_id is None:
            session_id = self._mint_session_uuid(project_id)
        sk = make_session_key(project_id, session_id)
        # Guard: check if already running
        handle = self._handles.get(sk)
        if handle is not None:
            if handle.task is not None and not handle.task.done():
                raise ValueError("Agent already running for this project")
            # Stale handle: clean up
            del self._handles[sk]
        # Spec 171 A2: the setup below awaits (the folder grant, connector
        # reflection) before the handle is stored, so the guard above alone
        # let a second start of this session through and both registered —
        # two loops on one session. The reservation is taken before the first
        # await and held until the handle is stored (or the start failed).
        starting = self._start_reservations()
        if sk in starting:
            raise ValueError("Agent already running for this project")
        reservation = starting[sk] = asyncio.Event()
        try:
            await self._start_agent_reserved(
                project_id, config, session_id=session_id, sk=sk,
                initial_message=initial_message, trigger_source=trigger_source,
                trigger_name=trigger_name, initial_nonce=initial_nonce,
                queue_state=queue_state, session=session,
                cold_start=cold_start, cold_start_skeleton=cold_start_skeleton,
                layer1_rows=layer1_rows, cache_session_id=cache_session_id,
                trigger_id=trigger_id,
            )
        finally:
            if starting.get(sk) is reservation:
                del starting[sk]
            reservation.set()

    def _start_reservations(self) -> dict[SessionKey, asyncio.Event]:
        """Starts in flight, by session key (``start_agent``). Lazily built
        so an AgentManager constructed without ``__init__`` (tests) has it."""
        starting = getattr(self, "_starting", None)
        if starting is None:
            starting = self._starting = {}
        return starting

    async def _wait_for_start_in_flight(self, sk: SessionKey) -> bool:
        """Wait out a ``start_agent`` of ``sk`` that is in flight. True when
        there was one: the caller then re-reads the handle (it is live now,
        or the start failed and the session is free again)."""
        reservation = self._start_reservations().get(sk)
        if reservation is None:
            return False
        await reservation.wait()
        return True

    async def _start_agent_reserved(self, project_id: str, config: AgentConfig, *,
                                    session_id: str, sk: SessionKey,
                                    initial_message: str | None,
                                    trigger_source: str | None,
                                    trigger_name: str | None,
                                    initial_nonce: str | None,
                                    queue_state: str,
                                    session: "Session | None",
                                    cold_start: bool,
                                    cold_start_skeleton: str | None,
                                    layer1_rows: list[tuple[str, str]] | None,
                                    cache_session_id: str | None,
                                    trigger_id: str | None = None) -> None:
        """The body of ``start_agent``, run while it holds the session's
        start reservation."""
        # Spec 155: sessions of one project run in parallel — there is no
        # cross-session slot any more. The only guard is "already running for
        # this session" above. Spec 124 §3.7: the Memory session (origin
        # "memory") is single-flight per project through memory_editor.claim.
        is_memory = _is_memory_session(session)
        if is_memory:
            self._register_memory_session(project_id, session_id)

        # 5. Session + 5b. write-ahead of the caller's initial message (#59).
        #
        # Deliberately the FIRST thing past the guards, ahead of ~450 lines of
        # provider construction, sandbox wiring and prompt assembly. The whole
        # bug was that the user's text lived only in this argument until
        # AgentLoop.run() appended it — the last thing this method schedules —
        # so a provider stall or a 401 in the setup window destroyed it with no
        # JSONL row, no session, no error. Nothing between here and the loop
        # touches the session object, so minting it early costs nothing and
        # buys durability for every caller that passes a message: POST
        # /agents/start, the trigger manager, and the queue dispatcher.
        #
        # The auto-start inject paths persist even earlier — before they call
        # us at all — and therefore hand us a session that already carries the
        # row and initial_message=None. Either way the write goes through the
        # one shared writer, and run() appends nothing, so a message is
        # persisted exactly once.
        if session is None:
            session = self._new_session_object(
                config, session_id, queue_state=queue_state,
                cold_start=cold_start,
            )
        # 6-7. Observers. Wired before the write so the user row fires the
        # canonical chat.user_message echo the frontend dedups against.
        self._wire_session_observers(session, project_id, session_id)
        if initial_message is not None:
            persist_user_row(session, initial_message, initial_nonce)

        # Session worktree (2026-12-03): the one place a session's working
        # folder is resolved for its run. A session without one keeps the
        # project folder, and ``config`` is passed on untouched.
        working_dir = self._working_dir_of(config.workspace, session)
        if working_dir != config.workspace:
            config = dataclasses.replace(config, working_dir=working_dir)

        if not config.is_scratch:
            await asyncio.to_thread(topic_move.first_use, config.workspace)

        # Guard: check platform capabilities (skip for NullProvider / no isolation)
        if self._platform_provider is not None:
            caps = self._platform_provider.get_capabilities()
            if caps.isolation_method != "none" and not caps.setup_complete:
                logger.warning("Sandbox not configured — agent will run without isolation")
            if caps.isolation_method != "none":
                # Off the event loop: on Windows this is icacls over the
                # workspace plus a W3 pass over its repositories, and on a
                # large imported tree that held the loop — chat, UI, every
                # other session — for 1016 s (feedback row 4, 2026-11-07).
                #
                # Portals are per-scope (Spec 12 §2b): a project's own workspace
                # grant is keyed by its own workspace realpath, so it never
                # leaks into another project's Seatbelt profile.
                await asyncio.to_thread(
                    self._platform_provider.grant_folder_access,
                    config.workspace, "read_write",
                    scope=os.path.realpath(config.workspace),
                )
                # A worktree session's working folder: read-write under its
                # OWN scope, like a project's own folder — never listed in the
                # project's Folder access, never in another session's profile.
                if config.working_dir:
                    await asyncio.to_thread(
                        self._platform_provider.grant_folder_access,
                        config.working_dir, "read_write",
                        scope=os.path.realpath(config.working_dir),
                    )
                # Quick Tasks (scratch) also gets read-only portals for every
                # in-scope project workspace so its SHELL can cross-project read
                # exactly what its file tools can (Spec 12 §2a).
                if config.is_scratch:
                    await asyncio.to_thread(
                        self._sync_scratch_read_portals,
                        project_id, session_id, config.workspace,
                    )

        # 1. Providers (centralized API key resolution) — shared with the
        # hot-resume live-resolve in _start_loop.
        provider, fallback_providers, utility_provider, model_info = (
            self._build_llm_providers(config)
        )
        # Spec 072: the global-default rung the loop may rotate to after a
        # 401/403 rejects the project key. None when nothing different exists.
        auth_fallback_provider = self._build_auth_fallback_provider(config)

        # 2. Tool registry
        registry = ToolRegistry(user_credential_store=self._user_credential_store)
        self._register_tools(registry, config, project_id,
                             vision_enabled=model_info.capabilities.vision,
                             session_id=session_id,
                             context_window=model_info.context_window)

        # Reflect enabled connectors' remote tools into the registry (spec 011
        # §0.9 — per-project enablement gates reflection; unknown tools fail
        # closed to write/approval inside the shims). A dead or unreachable
        # connector must not brick agent start — the agent just runs without
        # those tools this session.
        # Connectors shared across agents: the manager is the agent ``orbital``;
        # a connector whose access leaves it out is skipped. The names of the
        # write-classified ones go to the interceptor (one approval rule).
        connector_writes: frozenset[str] = frozenset()
        if getattr(config, "enabled_connectors", None) and self._connector_manager is not None:
            from agent_os.connectors import register_connector_tools
            from agent_os.daemon_v2.connector_sharing import MANAGER_AGENT_ID
            try:
                shared = getattr(self._connector_manager, "shared_ids", None)
                enabled = (await asyncio.to_thread(
                    shared, config.enabled_connectors, MANAGER_AGENT_ID)
                    if shared is not None else config.enabled_connectors)
                shims = await register_connector_tools(
                    registry, self._connector_manager, enabled)
                connector_writes = frozenset(
                    s.name for s in (shims or []) if getattr(s, "is_write", True))
            except Exception as exc:
                logger.warning("connector tool reflection failed for %s: %s",
                               project_id, exc)

        # Spec 226: offered while a person is connected, else absent.
        if people.connected() and not is_memory:
            registry.register(person_tool.SendToPersonTool(project_id, session_id),
                              available=people.connected)

        # 3. Prompt builder
        prompt_builder = PromptBuilder(workspace=config.workspace)

        # 4. Build prompt context
        # Prefer enabled_sub_agents (new), fall back to enabled_agents (legacy),
        # else auto-detect installed sub-agents — then subtract the project's
        # disabled_sub_agents denylist so a disabled sub-agent never appears in
        # the orchestrator's prompt (the auto-detect branch previously ignored
        # the denylist on the /agents/start path).
        sub_agent_slugs = resolve_visible_sub_agent_slugs(
            enabled_sub_agents=config.enabled_sub_agents,
            disabled_sub_agents=config.disabled_sub_agents,
            # Stale-ok: start_agent runs on the loop, and the config build it
            # follows has just filled the cache (spec 101).
            setup_engine=(StaleOkView(self._setup_engine)
                          if self._setup_engine is not None else None),
            enabled_agents_legacy=config.enabled_agents,
        )
        enabled_agents_detail = []
        for slug in sub_agent_slugs:
            if self._registry is not None:
                manifest = self._registry.get(slug)
                if manifest:
                    enabled_agents_detail.append({
                        "handle": slug,
                        "display_name": manifest.name,
                        "type": manifest.runtime.adapter,
                        "skills": manifest.capabilities.skills,
                        "routing_hint": manifest.capabilities.routing_hint,
                    })
                    continue
            # Fallback: no registry or slug not found in registry
            enabled_agents_detail.append({
                "handle": slug, "display_name": slug, "type": "cli",
            })
        logger.info("Enabled sub-agents for project %s: %s", project_id, [a["handle"] for a in enabled_agents_detail])
        base_prompt_context = PromptContext(
            workspace=config.workspace,
            model=config.model,
            autonomy=config.autonomy,
            enabled_agents=enabled_agents_detail,
            tool_names=registry.tool_names(),
            os_type=detect_os(),
            datetime_now=datetime.now().isoformat(),
            project_name=config.project_name,
            project_instructions=config.project_instructions,
            sub_agent_deployment_instructions=(
                config.sub_agent_deployment_instructions
            ),
            is_scratch=config.is_scratch,
            agent_name=config.agent_name,
            global_preferences_path=config.global_preferences_path,
            user_memory_path=config.user_memory_path,
            trigger_source=trigger_source,
            trigger_name=trigger_name,
            vision_enabled=model_info.capabilities.vision,
            project_id=project_id,
            cold_start=cold_start,
            # Spec 117 D3: the FOCUS rule follows the switch (absent key = on).
            # Kept current on a live flip by on_safe_mode_changed.
            safe_mode=self._project_safe_mode(project_id),
            language_signals=self._language_signals(),
            working_dir=config.working_dir,
            working_base_branch=((getattr(session, "worktree", None) or {}).get("base_branch")
                                 if config.working_dir else None),
        )

        # 4b. Reconcile default skills for legacy projects that never had them
        # installed (or the first-install failed). The installer short-circuits
        # on the persistent ``default_skills_reconciled`` flag, so the common
        # path is a dict lookup and no disk I/O. Failures must not block agent
        # start — the flag stays False and we will retry on the next start.
        if self._project_store.get_project(project_id) is not None:
            try:
                install_default_skills(self._project_store, project_id)
            except Exception:
                logger.error(
                    "default skills reconcile failed for project %s; continuing agent start",
                    project_id, exc_info=True,
                )

        # (Steps 5-7 — session construction, observer wiring and the #59
        # write-ahead — were hoisted above the platform/provider block so the
        # user's message reaches disk before anything that can stall or fail.)

        # 8. Workspace files
        workspace_files = WorkspaceFileManager(config.workspace)
        workspace_files.ensure_dir()

        # 9. Context manager
        # Bind session_id into the lambda explicitly so the captured value
        # tracks the session this loop owns rather than a late-binding
        # closure on a mutable name.
        _sid_for_provider = session_id
        context_manager = ContextManager(
            session, prompt_builder, base_prompt_context,
            model_context_limit=model_info.context_window,
            workspace_files=workspace_files,
            sub_agent_provider=lambda: self._sub_agent_manager.list_active(
                project_id, session_id=_sid_for_provider,
            ),
            scope_projects_provider=(
                (lambda: self._scope_projects_for_prompt(project_id, _sid_for_provider))
                if config.is_scratch else None
            ),
            sub_agent_deployment_instructions_provider=lambda: (
                (self._project_store.get_project(project_id) or {}).get(
                    "sub_agent_deployment_instructions", ""
                ) or ""
            ),
            # The same switch the permission tools' availability reads, so the
            # prompt and the offered tools agree on every call.
            safe_mode_provider=lambda: self._project_safe_mode(project_id),
        )

        # 10. Interceptor
        interceptor = AutonomyInterceptor(
            config.autonomy, self._ws, project_id,
            user_credential_store=self._user_credential_store,
            session_id=session_id,
            safe_mode_cb=lambda: self._project_safe_mode(project_id),
            connector_writes=connector_writes,
        )

        # Push this project's TOFU network grants to the platform provider so
        # the management agent's own proxy sees them too, not just bare
        # defaults (previously only sub-agent starts applied approved_domains).
        self._apply_network_rules(project_id)

        # 11. Session-end callback.
        # Providers are resolved at CALL time from the live handle (not
        # closure-captured from session start) so the record turn / state
        # refresh runs on the provider the project CURRENTLY configures —
        # _start_loop may have live-resolved a switch since this session began.
        def _live_providers():
            h = self._handles.get(sk)
            if h is not None:
                live = h.provider
                util = getattr(h.loop, "_utility_provider", None) or live
                return live, util
            return provider, utility_provider

        async def session_end_callback():
            # Spec 013: finish any in-flight background consolidation before
            # the final synchronous one — never two passes at once.
            # NOTE (reviewer finding C): this callback is currently NOT invoked
            # by the production loop (the on_session_end invocation was removed
            # — see loop.py:1422); live teardown goes through terminate(),
            # which CANCELS the in-flight pass — safe because consolidation is
            # discardable (spec 013 Fact 3). This drain is future-proofing for
            # a re-wired session boundary, not the live guarantee.
            h = self._handles.get(sk)
            if h is not None and h.loop is not None:
                await h.loop.drain_refresh()
            live_provider, live_utility = _live_providers()
            await run_session_end_routine(
                session=session,
                provider=live_provider,
                workspace_files=workspace_files,
                utility_provider=live_utility,
                session_uuid=session.session_uuid,
                project_id=project_id,
                list_sessions=lambda: self.list_sessions(project_id),
                run_turn=_memory_turn_runner("session_end"),
                trigger="session_end",
                on_pass_done=lambda result: self._append_memory_tidy_row(
                    session, trigger="session_end", result=result),
            )

        def _memory_turn_runner(trigger_name: str):
            """The pass's LLM step (spec 124 §3.7): one turn of the project's
            Memory session. While THIS run is still live its Layer-1 rows
            are handed over byte-for-byte (and its session id for the
            gateway's routing header) so the first call rides this run's
            prefix; otherwise the Memory session renders the files itself."""
            async def run_turn(task_text: str):
                # The prefix only exists on the provider once THIS run's
                # first call has been served (the trigger fires inside that
                # call's prepare()). Wait for it, bounded; a run that ends
                # first just means the Memory session renders from disk.
                await self._wait_for_first_call(sk, _MEMORY_TURN_PREFIX_WAIT_S)
                h = self._handles.get(sk)
                live = (h is not None and h.loop is not None
                        and bool(getattr(h.loop, "is_running", False)))
                rows = None
                if live:
                    snap = getattr(h.context_manager, "layer1_snapshot", None)
                    rows = snap() if callable(snap) else None
                return await self.run_memory_turn(
                    project_id, task_text, trigger=trigger_name,
                    layer1_rows=rows or None,
                    cache_session_id=session.session_uuid if live else None,
                )
            return run_turn

        # 11a. Memory-pass callback (over-budget / agent-decided /
        # token-pressure triggers) — runs the memory editor then the size
        # floor. Broadcasts state_refresh.lifecycle events so the frontend can
        # show an inline status indicator.
        async def session_end_refresh_callback(trigger_name: str) -> str | None:
            from datetime import datetime, timezone
            ts = datetime.now(timezone.utc).isoformat()
            # Phones run an older UI whose trigger enum predates over_budget:
            # the automatic trigger rides as the one it replaced.
            wire_trigger = trigger_name if trigger_name in (
                "agent_decided", "agent_decided_coalesced", "token_pressure",
            ) else "turn_count"
            self._broadcast(project_id, {
                "type": "state_refresh.lifecycle",
                "project_id": project_id,
                "status": "in_progress",
                "trigger": wire_trigger,
                "timestamp": ts,
            }, session_id=session_id)
            try:
                live_provider, live_utility = _live_providers()
                # The outcome ("edited" / "no_change" / "backstop_only" / ...)
                # goes back to AgentLoop._run_refresh (hygiene flag + status
                # line). Exceptions re-raise; the loop records "failed".
                outcome = await run_session_end_routine(
                    session=session,
                    provider=live_provider,
                    workspace_files=workspace_files,
                    utility_provider=live_utility,
                    session_uuid=session.session_uuid,
                    bypass_idempotency=True,
                    project_id=project_id,
                    list_sessions=lambda: self.list_sessions(project_id),
                    # An explicit schedule_checkpoint request runs even under budget.
                    force=trigger_name in ("agent_decided", "agent_decided_coalesced"),
                    run_turn=_memory_turn_runner(trigger_name),
                    trigger=trigger_name,
                    on_pass_done=lambda result: self._append_memory_tidy_row(
                        session, trigger=trigger_name, result=result),
                )
                self._broadcast(project_id, {
                    "type": "state_refresh.lifecycle",
                    "project_id": project_id,
                    "status": "done",
                    "trigger": wire_trigger,
                    "outcome": outcome,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }, session_id=session_id)
                logger.info(
                    "State refresh complete (project=%s trigger=%s outcome=%s)",
                    project_id, trigger_name, outcome,
                )
                return outcome
            except asyncio.TimeoutError:
                self._broadcast(project_id, {
                    "type": "state_refresh.lifecycle",
                    "project_id": project_id,
                    "status": "skipped",
                    "trigger": wire_trigger,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }, session_id=session_id)
                logger.warning(
                    "State refresh timed out (skipped) (project=%s trigger=%s)",
                    project_id, trigger_name,
                )
                raise
            except Exception:
                self._broadcast(project_id, {
                    "type": "state_refresh.lifecycle",
                    "project_id": project_id,
                    "status": "failed",
                    "trigger": wire_trigger,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }, session_id=session_id)
                logger.exception(
                    "State refresh failed (project=%s trigger=%s)",
                    project_id, trigger_name,
                )
                raise

        # 11b. LIVE budget config resolver (Budget Piece 2).
        #
        # The loop's pre-flight guard reads the project's budget settings FRESH
        # on every evaluation through this callable — never a session-start
        # snapshot (the B5 fix: a limit raised mid-session takes effect on the
        # next guard tick without a restart). It returns the CURRENT project
        # config's budget fields plus the daemon-level fx_rates from settings.
        # Budget Piece 2 deleted the legacy dollar-cost accumulator
        # (budget_spent_usd / on_cost_update / cost_per_1k_* / the dollar→token
        # derivation) — the token ledger is now the single source of recorded
        # spend, and this guard is the single dollar-budget enforcement point.
        def get_budget_config() -> dict:
            # Delegate to the shared builder so the loop's pre-flight guard and
            # the dispatcher's lazy budget auto-resume (P2-D) read the SAME live
            # config (project budget fields + daemon fx_rates) — one source, no
            # drift between the two guard call sites.
            return self.build_budget_config(project_id)

        # 11c. Budget threshold/trip emitter sink (Budget Piece 2 — Task E).
        #
        # The loop calls this after each ledger append (the causal moment a
        # spend crosses 80%/100% of the window limit). It routes a CODES-ONLY
        # event through the SAME WS broadcast path every other event uses; the
        # phone push broadcast hook (agent_os/phone_push, spec 211) sends
        # ``budget.threshold`` / ``budget.exhausted`` as Tier-1. No subscribed
        # phone -> the hook is a silent no-op.
        def emit_budget_event(payload: dict) -> None:
            try:
                self._broadcast(project_id, dict(payload), session_id=session_id)
            except Exception:  # noqa: BLE001 — emission must never break the loop
                logger.warning(
                    "budget event broadcast failed (project=%s)",
                    project_id, exc_info=True,
                )

        # 11d. Credential-health sink (spec 082 §3.5). The loop calls this
        # only for 401/402/403 on the primary rung; we translate the status
        # into the card's stable ``last_error`` code so the card list can say
        # "402 insufficient credits, 22:53" instead of the user rediscovering
        # it in daemon.log. Nothing is disabled or switched (spec 072 D2).
        card_id_for_health = config.card_id

        def record_credential_error(status: int, message: str,
                                    code: str | None = None) -> None:
            if not card_id_for_health or self._settings_store is None:
                return
            if code:
                pass  # the provider layer already named it (needs_signin, not_eligible)
            elif is_rejected_credential(status, message):
                code = "invalid_api_key"
            else:
                code = "insufficient_credits" if status == 402 else "provider_error"
            try:
                self._settings_store.record_card_health(
                    card_id_for_health,
                    error={
                        "status": status, "code": code, "message": message,
                        "at": datetime.now(timezone.utc).isoformat(),
                    },
                )
            except Exception:
                logger.warning(
                    "could not record credential error on card %s",
                    card_id_for_health, exc_info=True,
                )

        # 12. Loop
        from agent_os.agent import memory_editor as _memory_editor
        loop = AgentLoop(
            session, provider, registry, context_manager, interceptor,
            utility_provider=utility_provider,
            fallback_providers=fallback_providers,
            auth_fallback_provider=auth_fallback_provider,
            max_iterations=config.max_iterations,
            # PURE token safety-net cap (NOT budget-derived; the dollar→token
            # path was deleted in Piece 2). config.token_budget defaults to the
            # 100M safety net.
            token_budget=config.token_budget,
            get_budget_config=get_budget_config,
            # A session with no project (Quick Tasks, the hidden scratch
            # project) keeps no project memory, so no memory pass runs for it
            # (2026-11-29); with no callback the loop's checkpoint, over-budget
            # and coalesced triggers are all inert.
            on_session_end=None if config.is_scratch else session_end_callback,
            # The Memory session never schedules a pass of its own (spec 124
            # §3.7): its over-budget writes are the pass.
            on_session_end_refresh=(
                None if (is_memory or config.is_scratch) else session_end_refresh_callback
            ),
            # Per-project token ledger root: resolved by ProjectPaths to
            # {workspace}/orbital/ledger/usage.jsonl. Also the dir the
            # pre-flight guard reads ledger spend from.
            project_dir=config.workspace,
            # Budget threshold/trip emitter sink (Task E) — routes codes-only
            # events through the WS broadcast → relay forward path.
            on_budget_event=emit_budget_event,
            # Card health sink (spec 082 §3.5) — 401/402/403 only.
            on_credential_error=record_credential_error,
            # Spec 124 §3.7 — the Memory session: no record turn, edit/write
            # confined to orbital/*.md, the turn ends at the tool cap.
            memory_record_enabled=not is_memory,
            # Spec 226: a request's session reads until Start is pressed.
            tool_guard=(_memory_editor.memory_tool_guard(config.workspace) if is_memory
                        else person_tool.read_only_guard(session_id)),
            tool_call_cap=_memory_editor.EDITOR_MAX_CALLS if is_memory else None,
            # Spec 140: a trigger-started manager session routes by project on
            # a project-scoped provider (OpenCode Go), so repeat fires land on
            # the warm upstream. Chat/memory sessions keep the session uuid.
            routing_project_id=project_id if (trigger_source and not is_memory) else None,
        )
        if is_memory:
            loop._cache_session_id = cache_session_id
            self._apply_memory_session_traits(
                [provider, utility_provider, auth_fallback_provider, *fallback_providers],
                cache_session_id,
            )
            if layer1_rows:
                adopt = getattr(context_manager, "adopt_layer1_snapshot", None)
                if callable(adopt):
                    adopt(layer1_rows)

        # 12-queue. When the dispatcher starts a session to run a queue item it
        # passes queue_state="running" so the loop enforces the queue
        # completion contract (an approval-required tool call becomes a block
        # signal) from its very first turn. Set before the task is created so
        # there is no race with the first iteration. Default "chat" leaves
        # interactive (user) sessions unchanged — they reach this via inject.
        if hasattr(loop, "_queue_state"):
            loop._queue_state = queue_state
        # 1130 item 4: an automation's run stamps its PROJECT_STATE entries.
        if trigger_source and trigger_id and not is_memory:
            loop.trigger_id = trigger_id
        # Spec 167: the record turn that creates the goals file gets the card.
        loop.on_goals_created = self._goals_confirm_hook(project_id, session_id)
        # Spec 224 B1: the id the version history credits this session's writes to.
        loop.history_session_id = session_id
        self._note_goals_state_at_run_start(project_id, loop)

        # 13. Store handle
        project_handle = ProjectHandle(
            session=session,
            loop=loop,
            provider=provider,
            registry=registry,
            context_manager=context_manager,
            interceptor=interceptor,
            task=None,
            trigger_source=trigger_source,
            trigger_name=trigger_name if trigger_source else None,
            config_snapshot={
                "workspace": config.workspace,
                "working_dir": config.cwd,
                "model": config.model,
                "autonomy": config.autonomy.value if hasattr(config.autonomy, 'value') else str(config.autonomy),
                "provider": config.provider,
                "sdk": config.sdk,
                "card_id": config.card_id,
                "card_name": config.card_name,
                "fallback_models": [fb.model for fb in config.llm_fallback_models],
            },
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        self._handles[sk] = project_handle
        self._touch_card(config)

        # 10b. Cold-start: inject the Stage-1 skeleton inventory as system
        # context so the agent plans Stage-2 reads against measured sizes.
        # Persisted in the session JSONL; it becomes the loop's first context.
        if cold_start and cold_start_skeleton:
            session.append_system(cold_start_skeleton)

        # 11. Start loop task. No message rides the coroutine (bug #59): it is
        # already on disk, so a task that never gets an execution slice — or a
        # supersede that cancels it first — can no longer destroy user content.
        task = asyncio.create_task(loop.run())
        task.add_done_callback(self._on_loop_done(project_id, session_id=session_id))
        project_handle.task = task
        self._mark_turn_start(sk, fresh=True)

        # 14. Broadcast running
        status_event = {
            "type": "agent.status",
            "project_id": project_id,
            "status": "running",
            "source": "management",
        }
        if trigger_source:
            status_event["trigger_source"] = trigger_source
        self._broadcast(project_id, status_event, session_id=session_id)

        # 15. Prevent system sleep while an agent is active.
        self._prevent_sleep_if_needed()

        # 16. Ensure the project's queue dispatcher exists (idempotent). The
        # dispatcher is project-scoped and normally created at daemon startup /
        # project creation; this call is a harmless no-op when it already
        # exists, and a safety net for agents started before it was created.
        await self._ensure_dispatcher(project_id, config.workspace)

    def _register_tools(self, registry: ToolRegistry, config: AgentConfig,
                        project_id: str = "", vision_enabled: bool = False,
                        *, session_id: str | None = None,
                        context_window: int | None = None) -> None:
        """Register all tools. Imports are deferred to avoid circular deps at module level."""
        # Queue signal tools — registered in every session; AgentLoop offers
        # them, and honours a call, only while the session runs a queue item
        # (``AgentLoop.runs_queue_item``). Detection happens at response-
        # parsing time in AgentLoop, before tool dispatch, so these classes'
        # execute() serves only as a defensive fallback path.
        try:
            from agent_os.agent.tools.queue_signals import (
                MarkTaskBlockedTool,
                MarkTaskCompleteTool,
            )
            registry.register(MarkTaskCompleteTool())
            registry.register(MarkTaskBlockedTool())
        except ImportError:
            logger.warning("queue signal tools failed to register", exc_info=True)
        # Spec 073 — user-level memory writer. Main management loop only
        # (including scratch/Quick Tasks); fanout workers register through
        # build_worker_deps and never get this — they don't talk to the user.
        # config.user_memory_path is "" when the Global Settings toggle is
        # off, so the tool and the "## About the User" prompt section appear
        # and disappear together (no dangling affordance).
        if config.user_memory_path:
            try:
                from agent_os.agent.tools.remember_user import RememberAboutUserTool
                registry.register(RememberAboutUserTool(
                    user_memory_path=config.user_memory_path,
                    project_name=config.project_name or config.agent_name or "unknown",
                ))
            except ImportError:
                pass
        # Cross-project read scope (Spec 12 §2a): scratch (Quick Tasks) sessions
        # read across in-scope project workspaces; Write/Edit stay single-root.
        # Callables so a mid-session scope change applies on the next tool call.
        # None for normal projects → byte-identical single-root behavior.
        # Spec 117 D7: every project's read tools also see the portals the
        # user granted (safe mode), through the same callable; the LLM-facing
        # text stays single-root for a normal project (``cross_project``).
        # D3: ``open_reads`` follows the project's switch per call.
        read_roots_cb = lambda: self._compute_scope_roots(
            project_id, session_id, include_portals=True)[0]
        root_labels_cb = lambda: self._compute_scope_roots(
            project_id, session_id, include_portals=True)[1]
        memory_roots_cb = lambda: self._scope_memory_roots(project_id, session_id)
        open_reads_cb = lambda: not self._project_safe_mode(project_id)
        safe_mode_cb = lambda: self._project_safe_mode(project_id)
        unsandboxed_cb = lambda: self._project_unsandboxed_executables(project_id)
        cross_project = bool(config.is_scratch)
        # Files the user attached by local path (desktop app) are readable by
        # the read tool even in safe mode: each one is an exact-file root.
        # Read only, and only the read tool — grep/glob would walk them as
        # search roots on every call.
        file_read_roots_cb = lambda: self._read_roots_with_attached(
            project_id, session_id, read_roots_cb())
        # Session worktree: the file tools work in the session's working
        # folder; orbital/ paths go to the project folder (``memory_home``).
        # Without a worktree both are the project folder, as before.
        cwd = config.cwd
        home = {"memory_home": config.workspace} if config.working_dir else {}
        try:
            from agent_os.agent.tools.read import ReadTool
            # context_window sizes the read cap to the active model — same
            # model_info.context_window ContextManager uses.
            registry.register(ReadTool(workspace=cwd,
                                       read_roots=file_read_roots_cb,
                                       context_window=context_window,
                                       open_reads=open_reads_cb,
                                       cross_project=cross_project,
                                       memory_roots=memory_roots_cb, **home))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.write import WriteTool
            registry.register(WriteTool(workspace=cwd, session_id=session_id, **home))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.edit import EditTool
            registry.register(EditTool(workspace=cwd, session_id=session_id, **home))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.glob_tool import GlobTool
            registry.register(GlobTool(workspace=cwd,
                                       read_roots=read_roots_cb, root_labels=root_labels_cb,
                                       open_reads=open_reads_cb,
                                       cross_project=cross_project,
                                       memory_roots=memory_roots_cb, **home))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.grep_tool import GrepTool
            registry.register(GrepTool(workspace=cwd,
                                       read_roots=read_roots_cb, root_labels=root_labels_cb,
                                       open_reads=open_reads_cb,
                                       cross_project=cross_project,
                                       memory_roots=memory_roots_cb, **home))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.sessions_tool import session_tools
            # The seat-holding worker gets the same two over the dispatch MCP
            # endpoint (dispatch_tools), built by the same factory.
            for tool in session_tools(
                scope=lambda: self.session_search_scope(project_id, session_id),
                current_session_id=session_id,
            ):
                registry.register(tool)
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.shell import ShellTool
            registry.register(ShellTool(
                workspace=config.workspace,
                os_type=detect_os(),
                platform_provider=self._platform_provider,
                project_id=project_id,
                safe_mode_cb=safe_mode_cb,
                unsandboxed_cb=unsandboxed_cb,
                # Spec 134 Part B: ``background: true`` for the manager only.
                # A fanout worker is one-shot and reaped at its join, so a job
                # outliving it would wake a session that never started it.
                jobs=getattr(self, "_job_registry", None),
                session_id=session_id,
                cwd=config.working_dir or None,
            ))
        except ImportError:
            pass
        # The permission tools exist only while safe mode is on: with it off
        # there is no portal or allowlist to ask for. Read per call, like the
        # shell and read tools, so a flip applies from the next model call;
        # the prompt reads the same switch (ContextManager safe_mode_provider).
        try:
            from agent_os.agent.tools.request_access import RequestAccessTool
            registry.register(RequestAccessTool(), available=safe_mode_cb)
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.request_network_access import RequestNetworkAccessTool
            registry.register(RequestNetworkAccessTool(safe_mode_cb=safe_mode_cb),
                              available=safe_mode_cb)
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.agent_message import AgentMessageTool
            registry.register(AgentMessageTool(sub_agent_manager=self._sub_agent_manager, project_id=project_id, depth=0, session_id=session_id))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.fanout import FanoutTool
            registry.register(FanoutTool(sub_agent_manager=self._sub_agent_manager, project_id=project_id, session_id=session_id, depth=0))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.browser import BrowserTool
            if self._browser_manager is not None:
                registry.register(BrowserTool(
                    browser_manager=self._browser_manager,
                    project_id=project_id,
                    workspace=config.workspace,
                    autonomy_preset=config.autonomy.value if hasattr(config.autonomy, 'value') else str(config.autonomy),
                    user_credential_store=self._user_credential_store,
                    vision_enabled=vision_enabled,
                    # Spec 155 §5.4: this session's own pages.
                    session_id=session_id,
                ))
        except ImportError:
            logger.warning("BrowserTool not available (playwright not installed)")
        try:
            from agent_os.agent.tools.request_credential import RequestCredentialTool
            if self._user_credential_store is not None:
                registry.register(RequestCredentialTool(
                    credential_store=self._user_credential_store,
                ))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.notify import NotifyTool
            ws = getattr(self, '_ws', None)
            if ws is not None:
                registry.register(NotifyTool(
                    ws_manager=ws,
                    project_id=project_id,
                    session_id=session_id,
                ))
        except ImportError:
            pass
        try:
            # One tool, four actions (2026-12-03; it replaced the four per-action
            # trigger tools, see tools/triggers.py).
            from agent_os.agent.tools.triggers import TriggerTool
            registry.register(TriggerTool(
                project_id=project_id,
                project_store=self._project_store,
                trigger_manager=self._trigger_manager,
            ))
        except ImportError:
            pass
        try:
            from agent_os.agent.tools.calendar_read import CalendarReadTool
            calendar_hub = getattr(self, "_calendar_hub", None)
            if calendar_hub is not None:
                registry.register(CalendarReadTool(
                    calendar_hub=calendar_hub,
                    project_id=project_id,
                ))
        except ImportError:
            pass

    def build_worker_deps(self, project_id: str, session_id: str, *,
                          card: str | None = None) -> "WorkerDeps":
        """Build the ``WorkerDeps`` bundle a fanout batch (spec 009, W2/W3)
        shares across every ``NativeWorkerAdapter`` it constructs.

        NOT wired into ``SubAgentManager`` here — a later task assigns this
        method (bound) to ``SubAgentManager._worker_deps_factory``.

        Provider: reuses the calling session's ALREADY-CONSTRUCTED utility
        provider (``AgentLoop._utility_provider``, set from
        ``_build_llm_providers`` at ``start_agent`` time — itself already
        "project's utility_model when set, else the main model", spec 009
        §0.5-4) when the session has a live handle, instead of
        re-authenticating here. ``dispatch_fanout`` is only ever invoked from
        inside that very session's running loop (the fanout tool call), so in
        production this branch always applies; the from-scratch fallback
        below exists for callers/tests with no live handle and intentionally
        reuses ``_build_agent_config_from_project`` + ``_build_llm_providers``
        rather than duplicating credential/model resolution.

        ``card`` (batch 1214: a seat-holder's Orbital worker) names one saved
        credential card; the worker then runs on that card's model, built by
        the same fallback path with the card's LLM fields in place of the
        project's (no utility model, no fallback chain). An unknown name
        raises ``LookupError``.

        Tool registry: a minimal, restricted set — read/write/edit/grep/glob/
        shell — EXCLUDING request_credential (a worker can't pause for user
        input), agent_message and fanout (no recursive fanout in v1).
        ``browser`` IS included, but only when ``self._browser_manager`` is
        set: a fresh, anonymous (no credential store, no vision), hands-off
        ``BrowserTool`` keyed to the worker's own ``worker:<fanout>-<i>``
        handle (Plan 3 Task 1's ``BrowserManager`` worker-scope routing
        isolates it onto its own context/browser — never the management
        agent's). Wrapped in ``ScopedToolRegistry`` when the per-task
        ``files_scope`` (``allowed``/``forbidden``) is given; the browser
        tool is registered before that wrap, so it survives it (that
        wrapper only gates path-bearing write tools and delegates
        ``tool_names()`` straight through — see ``scoped_registry.py``).
        """
        from agent_os.agent.tools.edit import EditTool
        from agent_os.agent.tools.glob_tool import GlobTool
        from agent_os.agent.tools.grep_tool import GrepTool
        from agent_os.agent.tools.read import ReadTool
        from agent_os.agent.tools.scoped_registry import ScopedToolRegistry
        from agent_os.agent.tools.shell import ShellTool
        from agent_os.agent.tools.write import WriteTool
        from agent_os.daemon_v2.native_worker import WorkerDeps

        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "")
        # Session worktree: fanout workers work where their session works.
        cwd = (self._worktree_dir(workspace, self.session_worktree(
            project_id, session_id, workspace=workspace))
               if workspace and not (project or {}).get("is_scratch") else workspace)
        home = ({"memory_home": workspace}
                if workspace and cwd and os.path.realpath(cwd) != os.path.realpath(workspace) else {})

        sk = make_session_key(project_id, session_id)
        handle = self._handles.get(sk)
        utility_provider = getattr(getattr(handle, "loop", None), "_utility_provider", None)
        if card:
            chosen = next((c for c in self._runnable_cards()
                           if card_display_name(c).casefold() == card.casefold()), None)
            if chosen is None:
                raise LookupError(f"no saved model named {card!r}")
            config = dataclasses.replace(
                self._build_agent_config_from_project(project_id, session_id),
                utility_model=None, llm_fallback_models=[], auth_fallback=None,
                **self._card_llm_fields(chosen))
            provider, _, _, _ = self._build_llm_providers(config)
            workspace = workspace or config.workspace
        elif utility_provider is not None:
            provider = utility_provider
        else:
            config = self._build_agent_config_from_project(project_id, session_id)
            _, _, provider, _ = self._build_llm_providers(config)
            workspace = workspace or config.workspace

        platform_provider = self._platform_provider

        # Cross-project read scope (Spec 12 §2a) for WORKERS: a scratch
        # (Quick Tasks) fanout inherits the PARENT session's read scope so a
        # dispatched investigation can actually read the projects the manager
        # can. write/edit stay single-root (and ScopedToolRegistry clamps them
        # per task on top). Callables — a mid-batch scope change applies on
        # the worker's next tool call, mirroring _register_tools.
        # Spec 117: workers (native fanout) follow the project's switch the
        # same way the manager does — same callables, same per-call reads.
        read_roots_cb = lambda: self._compute_scope_roots(
            project_id, session_id, include_portals=True)[0]
        root_labels_cb = lambda: self._compute_scope_roots(
            project_id, session_id, include_portals=True)[1]
        memory_roots_cb = lambda: self._scope_memory_roots(project_id, session_id)
        open_reads_cb = lambda: not self._project_safe_mode(project_id)
        safe_mode_cb = lambda: self._project_safe_mode(project_id)
        unsandboxed_cb = lambda: self._project_unsandboxed_executables(project_id)
        cross_project = bool(project and project.get("is_scratch"))

        def make_tool_registry(allowed, forbidden, worker_handle):
            registry = ToolRegistry()
            # context_window is deliberately NOT threaded here: this path
            # reaches for the parent's *utility* provider first and only
            # builds config/model_info in the fallback branch, so there is no
            # single model window that covers both. None → the 100_000-char
            # default, i.e. exactly what workers had before. Thread it if
            # worker reads ever need to scale with the model.
            registry.register(ReadTool(workspace=cwd, read_roots=read_roots_cb,
                                       context_window=None, open_reads=open_reads_cb,
                                       cross_project=cross_project,
                                       memory_roots=memory_roots_cb, **home))
            registry.register(WriteTool(workspace=cwd, session_id=session_id,
                                        worker=worker_handle, **home))
            registry.register(EditTool(workspace=cwd, session_id=session_id,
                                       worker=worker_handle, **home))
            registry.register(GlobTool(workspace=cwd,
                                       read_roots=read_roots_cb, root_labels=root_labels_cb,
                                       open_reads=open_reads_cb, cross_project=cross_project,
                                       memory_roots=memory_roots_cb, **home))
            registry.register(GrepTool(workspace=cwd,
                                       read_roots=read_roots_cb, root_labels=root_labels_cb,
                                       open_reads=open_reads_cb, cross_project=cross_project,
                                       memory_roots=memory_roots_cb, **home))
            registry.register(ShellTool(
                workspace=workspace,
                os_type=detect_os(),
                platform_provider=platform_provider,
                project_id=project_id,
                safe_mode_cb=safe_mode_cb,
                unsandboxed_cb=unsandboxed_cb,
                cwd=cwd if home else None,
            ))
            if self._browser_manager is not None:
                try:
                    from agent_os.agent.tools.browser import BrowserTool
                    from agent_os.daemon_v2.native_worker import _sanitize_for_filename
                    registry.register(BrowserTool(
                        browser_manager=self._browser_manager,
                        project_id=worker_handle,          # "worker:<fanout>-<i>" scope — the
                                                            # BrowserManager routing key; keep
                                                            # the ":" prefix intact here.
                        workspace=workspace,
                        autonomy_preset="hands_off",       # workers always run hands-off
                        # ":" is reserved in Windows path components and
                        # capture_screenshot() mkdirs screenshots_dir/namespace
                        # unconditionally on every action — sanitize, unlike
                        # project_id above which must stay the raw routing key.
                        screenshot_namespace=_sanitize_for_filename(worker_handle),
                        user_credential_store=None,        # workers browse anonymously
                        vision_enabled=False,
                    ))
                except ImportError:
                    pass
            if allowed is not None or forbidden is not None:
                return ScopedToolRegistry(registry, allowed, forbidden, workspace=cwd)
            return registry

        return WorkerDeps(
            provider=provider,
            workspace=workspace,
            project_id=project_id,
            parent_session_id=session_id,
            make_tool_registry=make_tool_registry,
            # Live drill-in streaming (see WorkerDeps.broadcast): worker
            # deltas are addressed to each worker's own session_uuid, so the
            # main chat pane (strict viewed-session filter) never sees them.
            broadcast=(self._ws.broadcast if self._ws is not None else None),
            # Tears down the worker's isolated browser context (Plan 3 Task 1)
            # when its turn ends / it is stopped. None when no browser
            # manager exists — mirrors the `browser` tool's own gating above.
            close_browser_scope=(
                self._browser_manager.close_worker_scope
                if self._browser_manager is not None
                else None
            ),
        )

    def has_handle(self, project_id: str) -> bool:
        """Return True if an agent handle exists for the project.

        Distinct from ``is_running``: a handle may exist with a finished task
        (loop idle but session alive). Callers that need to know whether the
        agent is actively executing should use ``is_running``; callers that
        need to know whether the agent has *ever* been started in this
        process (i.e. whether the dispatcher and other lifecycle components
        exist) should use this.

        F7 note: handles are keyed by ``(project_id, session_id)`` since
        the multi-session foundation (#22). For queue auto-start the check
        is project-level: any handle keyed under ``project_id`` counts.
        """
        return any(pid == project_id for (pid, _sid) in self._handles.keys())

    # ------------------------------------------------------------------
    # Keyless mode: can Orbital's own agent run here, and who answers a new
    # session (the project's sticky pin)
    # ------------------------------------------------------------------

    def manager_ready(self, project_id: str) -> bool:
        """Whether the management agent has a key to run with in this project.

        The credential half of ``_build_agent_config_from_project`` and
        nothing else: project ``card_id`` → global default card (the
        ``AGENT_OS_API_KEY`` env card while it exists) → a non-empty key.
        Builds no provider, never raises, makes no network call, and asks the
        settings store's cached ``has_key`` so a list of project rows costs
        one Keychain read per card, not one per row. A project pointing at a
        deleted card with no default to fall back on is not ready (the start
        path raises ``missing_card`` there).
        """
        project = (self._project_store.get_project(project_id)
                   if self._project_store is not None else None)
        store = self._settings_store
        if project is None or store is None:
            return False
        try:
            card_ref = project.get("card_id")
            card = store.resolve_card(card_ref) if card_ref else None
            if card is None:
                card = store.default_card()
            if card is None:
                return False
            has_key = getattr(store, "has_key", None)
            if callable(has_key):
                return bool(has_key(card.id))
            return bool(store.key_for(card.id))
        except Exception:
            logger.warning("manager_ready(%s): credential lookup failed",
                           project_id, exc_info=True)
            return False

    def available_worker_slugs(self, project_id: str, *,
                               project: dict | None = None,
                               wait: bool = True) -> list[str]:
        """Worker slugs a pinned send in this project could reach right now.

        Same per-agent test the dispatch gate (``SubAgentManager``) and
        ``/agents/available``'s ``ready`` apply — installed, dependencies met,
        signed in (``credentials_configured``), not below the version floor —
        minus the project's ``disabled_sub_agents``. In the setup engine's
        registry order. Stale-ok (spec 101): an expired probe result is served
        while a background sweep refreshes it.

        ``wait=False`` never runs the check on a cold cache: it answers from
        the last result, or ``[]`` while the first one runs in the background
        (for routes that must answer at once).
        """
        if project is None:
            project = (self._project_store.get_project(project_id)
                       if self._project_store is not None else None)
        engine = self._setup_engine
        if project is None or engine is None:
            return []
        disabled = set(project.get("disabled_sub_agents") or [])
        out: list[str] = []
        try:
            statuses = (engine.check_all(allow_stale=True) if wait
                        else engine.check_all_cached() or [])
            for status in statuses:
                if worker_ready(status) and status.slug not in disabled:
                    out.append(status.slug)
        except Exception:
            logger.warning("available_worker_slugs(%s): setup check failed",
                           project_id, exc_info=True)
            return []
        return out

    # The keyless first choice when nothing is remembered; every other ready
    # agent follows in registry order.
    _KEYLESS_FIRST_CHOICE = ("claude-code", "codex")

    def effective_pinned_target(self, project_id: str, *,
                                ready: bool | None = None,
                                wait: bool = True) -> str | None:
        """The slug a NEW session in this project starts pinned to, or None.

        The project's ``default_pinned_target`` when that worker is available
        here; otherwise, only when the management agent cannot run
        (``manager_ready`` false), the first available worker by
        ``_KEYLESS_FIRST_CHOICE`` then registry order — a keyless
        project must never start a session on an agent that cannot answer;
        otherwise None (Orbital). Computed on read, never persisted.
        ``ready`` lets a caller that already resolved ``manager_ready`` skip
        the second lookup. ``wait`` as in :meth:`available_worker_slugs`.
        """
        project = (self._project_store.get_project(project_id)
                   if self._project_store is not None else None)
        if project is None:
            return None
        default = project.get("default_pinned_target") or None
        if default is None:
            if ready is None:
                ready = self.manager_ready(project_id)
            if ready:
                return None
        available = self.available_worker_slugs(project_id, project=project, wait=wait)
        # Orbital's own pick, on purpose (owner, 2026-12-19): Claude Code,
        # then Codex, then the rest in registry order (manifest file names,
        # so "antigravity" used to win by the alphabet). A stable sort.
        rank = self._KEYLESS_FIRST_CHOICE
        ordered = sorted(available, key=lambda s: rank.index(s) if s in rank else len(rank))
        # Spec 197: Orbital's own pick passes over an agent limited until a
        # KNOWN future reset while another is ready (a stable partition; all
        # limited = today's order). The remembered default is not rewritten:
        # it yields here and comes back by itself after the reset.
        from agent_os.daemon_v2.quota_store import avoids, prefer_not_limited
        preferred = prefer_not_limited(ordered)
        if default is not None and default in available and not (
                avoids(default) and not avoids(preferred[0])):
            return default
        if ready is None:
            ready = self.manager_ready(project_id)
        if not ready and preferred:
            return preferred[0]
        return None

    def set_default_pinned_target(self, project_id: str,
                                  target: str | None) -> None:
        """Remember ``target`` as the project's sticky pin (last choice wins).

        Called by the session pin PATCH on the event loop, after the session
        meta write succeeded (that write runs in a worker thread; the project
        store has no lock for its dict, so this write stays on the loop).
        """
        if self._project_store is None:
            return
        project = self._project_store.get_project(project_id)
        if project is None:
            return
        target = target or None
        if project.get("default_pinned_target") == target:
            return
        self._project_store.update_project(
            project_id, {"default_pinned_target": target})

    def _build_agent_config_from_project(self, project_id: str,
                                         session_id: str | None = None) -> AgentConfig:
        """Construct an AgentConfig for ``project_id`` from the project store.

        ``session_id``: the session it is for, whose own card is used
        (``_models_for_session``). None: a session about to be created, or no
        session at all — the project's latest pick.

        The single derivation site for EVERY path that starts an agent for a
        project — chat/inject auto-start, the queue items route, scheduled and
        file-watch triggers, the ``/agents/start`` route, cold-start scan, and
        hot-resume live-resolve. Autonomy resolution, sub-agent availability,
        API key/model/base_url/provider resolution through the credential and
        settings stores, and the fallback chain all run here and only here.

        That is a hard invariant, not a convenience: when the trigger path
        carried its own copy it resolved each LLM field independently and
        paired a project's stale ``base_url`` snapshot with the current global
        key, so every scheduled run 401'd while chat on the same project and
        session worked. ``tests/unit/test_agent_config_parity.py`` pins the
        parity. Callers needing extra fields set them on the returned
        dataclass — they must not re-derive anything resolved here.

        Since spec 082 the LLM half is a single credential-card lookup
        (§3.4): provider, model, key, endpoint and sdk all come from ONE card,
        so no caller — and no branch here — can pair a key with another
        provider's endpoint.

        Raises:
            KeyError: if no project exists for ``project_id``.
            ProviderConfigError("missing_card"): if the project points at a
                card that no longer exists and there is no default card.
        """
        from agent_os.agent.prompt_builder import Autonomy

        project = self._project_store.get_project(project_id)
        if project is None:
            raise KeyError(f"No project found for '{project_id}'")

        autonomy_str = project.get("autonomy", "hands_off")
        try:
            autonomy = Autonomy(autonomy_str)
        except ValueError:
            autonomy = Autonomy.HANDS_OFF

        # Available sub-agents = installed minus the project's
        # disabled_sub_agents denylist. Legacy ``enabled_sub_agents`` is
        # informational-only in v1. This runs at every turn start: it reads
        # the cached sweep however old (specs 101 and 200), and asks for the
        # no-process file lookup that re-checks only an agent whose binary
        # or credential file appeared or changed. Neither waits on a probe.
        disabled = set(project.get("disabled_sub_agents", []) or [])
        if self._setup_engine is not None:
            available = self._setup_engine.check_all(allow_stale=True)
            notice = getattr(self._setup_engine, "notice_file_changes", None)
            if callable(notice):
                try:
                    notice()
                except Exception:  # noqa: BLE001 — the lookup is best-effort
                    logger.warning("agent file lookup failed to start", exc_info=True)
            enabled_sub_agents = [
                a.slug for a in available
                if a.installed and a.slug != "built-in"
                and a.slug not in disabled
            ]
        else:
            enabled_sub_agents = [
                s for s in (project.get("enabled_sub_agents") or [])
                if s not in disabled
            ]

        # Spec 082 §3.4 — the LLM half of this config is ONE card lookup.
        # What stood here was a merge: model, provider, key, endpoint and sdk
        # each resolved independently from the project row and global
        # settings, after which the code had to guess which half belonged
        # with which. On 2026-09-03 that guess paired an OpenCode Go model
        # with an OpenRouter endpoint and key on `launch-vid` and every run
        # died on OpenRouter's 402 credit pre-flight. A credential card IS
        # the whole working setup (provider + endpoint + key + model), so
        # there is nothing left to pair wrongly — and the resolved values
        # below still land on AgentConfig verbatim, which is why
        # _build_llm_providers and the loop did not change.
        global_settings = self._settings_store.get() if self._settings_store else None
        cards = self._settings_store

        from agent_os.daemon_v2.models import FallbackModelEntry
        from agent_os.daemon_v2.settings_store import resolve_card_endpoint

        card = None
        session_models = self._models_for_session(project, project_id, session_id)
        card_ref = session_models["card_id"]
        if cards is not None:
            card = cards.resolve_card(card_ref) if card_ref else None
            if card is None:
                card = cards.default_card()
                if card is None and card_ref:
                    raise ProviderConfigError(
                        "missing_card",
                        "This project points at a credential card that no "
                        "longer exists, and there is no default card to fall "
                        "back to.",
                    )

        if card is not None:
            llm = self._card_llm_fields(card)
            provider, model, api_key = llm["provider"], llm["model"], llm["api_key"]
            base_url, sdk = llm["base_url"], llm["sdk"]
            card_id, card_name = llm["card_id"], llm["card_name"]
        else:
            # Nothing configured yet (fresh install, no cards at all). The
            # empty key is what surfaces the typed "missing_api_key" from
            # _build_llm_providers on the first start attempt — the same
            # error, from the same place, as before cards existed.
            provider, model, api_key = "custom", "", ""
            base_url, sdk = None, "openai"
            card_id, card_name = "", ""

        # Fallback chain: project-level > global-level > empty. Resolved here
        # rather than per-caller because every start path deserves the same
        # chain — it used to live only in the /agents/start route, so a
        # trigger fire, a queue auto-start, an inject auto-start and a
        # cold-start scan all ran with no fallback at all and died on the
        # first transient the primary threw. Entries are card references now;
        # a rung whose card was deleted is SKIPPED rather than guessed at.
        raw_fallbacks = project.get("llm_fallback_models")
        if not raw_fallbacks and global_settings:
            raw_fallbacks = [
                fb.model_dump() for fb in (global_settings.llm.fallback_models or [])
            ]
        fallback_models = []
        for fb in (raw_fallbacks or []):
            if not isinstance(fb, dict):
                continue
            fb_card = cards.resolve_card(fb.get("card_id")) if cards else None
            if fb_card is None:
                continue
            fb_base, fb_sdk = resolve_card_endpoint(fb_card, self._provider_registry)
            fallback_models.append(FallbackModelEntry(
                provider=fb_card.provider, model=fb_card.model,
                base_url=fb_base, sdk=fb_sdk,
                api_key=cards.key_for(fb_card.id), card_id=fb_card.id,
            ))

        # Spec 072 — auth-fallback rung, now keyed on CARD IDENTITY (spec 082
        # D8). Snapshot the DEFAULT card wholesale (its provider/endpoint/key
        # pairing is internally consistent by construction) and attach it only
        # when this project resolved to a DIFFERENT card. The old test
        # compared key strings, which reads two cards that legitimately share
        # one key (D2) as "nothing to fall back to". The loop reaches this
        # rung only after a 401/403 rejects the primary key, posts a chat
        # notice, and nothing is persisted.
        auth_fallback = None
        if cards is not None and card is not None:
            default_card = cards.default_card()
            if (default_card is not None and default_card.id != card.id
                    and default_card.model):
                g_key = cards.key_for(default_card.id)
                if g_key:
                    g_base, g_sdk = resolve_card_endpoint(
                        default_card, self._provider_registry,
                    )
                    auth_fallback = FallbackModelEntry(
                        provider=default_card.provider,
                        model=default_card.model,
                        base_url=g_base, api_key=g_key, sdk=g_sdk,
                        card_id=default_card.id,
                    )

        # Spec 073 §2.1 — user-scoped file paths. global_preferences_path was
        # declared on AgentConfig and read into PromptContext, but this (only)
        # construction site never assigned it, so the "## Global User
        # Preferences" section silently never rendered.
        prefs_path, memory_path = resolve_user_file_paths(global_settings)

        return AgentConfig(
            session_models=session_models,
            workspace=project["workspace"],
            model=model,
            api_key=api_key,
            base_url=base_url,
            autonomy=autonomy,
            sdk=sdk,
            provider=provider,
            global_preferences_path=prefs_path,
            user_memory_path=memory_path,
            project_name=project.get("name", ""),
            project_instructions=project.get("instructions", ""),
            sub_agent_deployment_instructions=(project.get(
                "sub_agent_deployment_instructions", ""
            ) or ""),
            enabled_sub_agents=enabled_sub_agents or [],
            disabled_sub_agents=list(disabled),
            # Spec 011: never carried here since the field was added (02b9473e),
            # so the manager's connector reflection never ran.
            enabled_connectors=[c for c in (project.get("enabled_connectors") or [])
                                if isinstance(c, str)],
            is_scratch=project.get("is_scratch", False),
            agent_name=project.get("agent_name", project.get("name", "")),
            agent_slug=project.get("agent_slug", "built-in"),
            agent_credentials=project.get("agent_credentials", {}),
            llm_fallback_models=fallback_models,
            auth_fallback=auth_fallback,
            card_id=card_id,
            card_name=card_name,
            budget_limit_usd=project.get("budget_limit_usd"),
            budget_action=project.get("budget_action", "pause"),
            # Spec 117 — informational on the config; the tools read the
            # switch live from the store per call.
            safe_mode=safe_mode_enabled(project),
            unsandboxed_executables=list(project.get("unsandboxed_executables") or []),
            pending_unsandboxed_runs=list(project.get("pending_unsandboxed_runs") or []),
        )

    def _card_llm_fields(self, card) -> dict:
        """The LLM half of an ``AgentConfig`` from ONE credential card (spec
        082 §3.4): provider, model, key, endpoint, sdk and the card's id and
        name. The single place a card turns into config fields."""
        from agent_os.daemon_v2.settings_store import resolve_card_endpoint
        provider, model = card.provider, card.model
        # The registry's per-model endpoint override still wins over the
        # card: an aggregator serves different models over different wire
        # protocols under one key, so the protocol is only knowable once
        # the model is.
        info = self._provider_registry.get_model_info(provider, model)
        card_base, card_sdk = resolve_card_endpoint(card, self._provider_registry)
        return {"provider": provider, "model": model,
                "api_key": self._settings_store.key_for(card.id),
                "base_url": info.base_url or card_base, "sdk": info.sdk or card_sdk,
                "card_id": card.id, "card_name": card.name}

    def _runnable_cards(self) -> list:
        """Saved cards an Orbital worker can run on: a model and a key. The
        env card first, then the store's order; one card per name."""
        store = self._settings_store
        if store is None or not callable(getattr(store, "list_cards", None)):
            return []
        has_key = getattr(store, "has_key", None)
        out, seen = [], set()
        for card in store.list_cards():
            name = card_display_name(card)
            if not card.model or name.casefold() in seen:
                continue
            if not (has_key(card.id) if callable(has_key) else store.key_for(card.id)):
                continue
            seen.add(name.casefold())
            out.append(card)
        return out

    def orbital_worker_models(self, project_id: str) -> list[str] | None:
        """Batch 1214: the names of the saved models a seat-holder may start
        an Orbital worker on, or None when no model resolves for this project
        (the keyless test is ``manager_ready``'s), so the built-in agent is
        not offered at all. Wired to ``SubAgentManager._orbital_worker_models``."""
        if not self.manager_ready(project_id):
            return None
        try:
            return [card_display_name(c) for c in self._runnable_cards()]
        except Exception:  # noqa: BLE001 — a failed read offers the default only
            logger.warning("orbital_worker_models(%s): card list failed",
                           project_id, exc_info=True)
            return []

    def user_file_paths(self) -> tuple[str, str]:
        """The user's own files as the manager's config resolves them, read
        live from Global Settings. Wired to ``SubAgentManager._user_files_resolver``
        so workers are named the same files. Blocking (reads the settings file)."""
        settings = self._settings_store.get() if self._settings_store else None
        return resolve_user_file_paths(settings)

    async def _abuild_agent_config_from_project(
            self, project_id: str, session_id: str | None = None) -> AgentConfig:
        """``_build_agent_config_from_project`` off the event loop (spec 101).

        The build can block for seconds: a cold ``check_all()`` probes every
        agent CLI by subprocess, and each card key is a Keychain read. On the
        loop that froze every request of every project. The build only reads
        (project row, settings file, Keychain, setup cache), so a worker
        thread is safe. Callers re-check handle state after the await, since
        another request may have started this session meanwhile.
        """
        args = (project_id,) if session_id is None else (project_id, session_id)
        return await asyncio.to_thread(self._build_agent_config_from_project, *args)

    async def ensure_agent_started(self, project_id: str) -> bool:
        """Start the agent for ``project_id`` if it is not already running.

        Used by the queue items route to auto-start an agent when a queue
        item is added to a project with no live agent. Unlike
        ``inject_message`` Case 3, this does NOT pass an initial_message —
        the queue dispatcher's ``_run`` loop picks up the new item via the
        store and wraps it with a ``[QUEUE ITEM]`` header before injection.

        Returns:
            True if a new agent was started, False if a handle already
            existed (no-op in that case).

        Raises:
            KeyError: if no project exists for ``project_id``.
        """
        if self.has_handle(project_id):
            return False
        config = await self._abuild_agent_config_from_project(project_id)
        if self.has_handle(project_id):
            return False
        await self.start_agent(project_id, config)
        return True

    async def inject_system_message(self, project_id: str, content: str,
                                    *, session_id: str | None = None,
                                    meta: dict | None = None,
                                    kind: str | None = None) -> str:
        """Inject a system message into the management agent's session.

        Used by the lifecycle observer for sub-agent state notifications.
        If the management agent is idle, appends directly and starts a new loop.
        If the loop is running, defers the message for safe insertion after the
        current tool batch completes (avoids breaking assistant→tool sequences).

        ``session_id`` selects which chat session within the project to
        target; defaults to the single-loop default session.

        ``meta``, when provided, is stamped onto the appended/deferred
        message as ``_meta`` (e.g. ``{"display_content": ...}`` for the
        fanout join summary — the UI renders the trimmed display copy while
        the LLM still sees the full ``content``).

        ``meta["suppress_wake"]`` (spec 074) is the OPT-IN append-without-wake
        flag: the row still lands in the session JSONL (durable, readable by
        the next management turn) but never starts/hot-resumes the management
        loop. Stamped ONLY by the lifecycle observer for ``user_pinned``
        dispatches; an unflagged event wakes exactly as before.

        ``kind`` tags the row's ``_kind`` (spec 241: an own agent's card).
        """
        session_id = self._resolve_session_id(session_id)
        # Spec 180: a row for a session that is being (or was) moved lands
        # where the session is now, never in a stranded copy in A.
        moved_to = await self.move_redirect(project_id, session_id, during_stop=False)
        if isinstance(moved_to, str) and moved_to != project_id:
            return await self.inject_system_message(
                moved_to, content, session_id=session_id, meta=meta, kind=kind)
        suppress_wake = bool(meta and meta.get("suppress_wake"))
        # Spec 112 A6: rows of a pinned worker's memory reminder turn (its
        # dispatch marker, its terminal) are tagged like the manager's own
        # record rows; the terminal also releases the key.
        row_kind = kind or self._worker_memory_record_kind(project_id, session_id, meta, content)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            # Piece 3 Part C (wake-if-awaited): the handle being gone (e.g.
            # idle-evicted while a sub-agent straggled to completion) must
            # NOT silently drop the event — that silence was the live bug's
            # second half. Hydrate the on-disk session, append the event
            # FIRST (durable even if the wake fails), then start the loop so
            # an awaiting management session actually processes it.
            loaded = await self._hydrate_session(project_id, session_id)
            if self._handles.get(make_session_key(project_id, session_id)) is not None:
                # Hydrated by another request while the load ran off-loop:
                # deliver through the live handle instead of a second copy.
                return await self.inject_system_message(
                    project_id, content, session_id=session_id, meta=meta, kind=kind)
            if loaded is None:
                logger.warning(
                    "inject_system_message(%s/%s): no live handle and no "
                    "on-disk session — terminal event could not be "
                    "delivered: %s",
                    project_id, session_id, content[:200],
                )
                return "no_session"
            logger.info(
                "inject_system_message(%s): hydrating session uuid %s from "
                "disk for terminal sub-agent event",
                project_id, loaded.session_uuid,
            )
            row = {
                "role": "system",
                "content": content,
                "source": "daemon",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **({"_meta": meta} if meta else {}),
                **({"_kind": row_kind} if row_kind else {}),
            }
            await retry_session_lock(lambda: loaded.append(row))
            self._maybe_schedule_worker_memory_record(
                project_id, session_id, loaded, row)
            if suppress_wake:
                # Pinned dispatch (spec 074): the row is durably on disk; the
                # management LLM takes ZERO turns — no start_agent.
                return "suppressed"
            if _pinned_now(loaded):
                # Spec 195: the user is talking to a worker. The row stays
                # wake-eligible and waits; the switch back wakes Orbital
                # (wake_if_unread).
                return "held"
            try:
                config = await self._abuild_agent_config_from_project(
                    project_id, loaded.session_uuid)
                await self.start_agent(
                    project_id, config, initial_message=None,
                    session_id=loaded.session_uuid, session=loaded,
                )
                return "delivered"
            except Exception as exc:
                logger.warning(
                    "inject_system_message(%s/%s): wake failed; event is "
                    "persisted on disk", project_id, session_id,
                    exc_info=True,
                )
                self._note_wake_failed(project_id, session_id, exc)
                return "persisted"

        # If loop is idle, append directly (safe — no pending tool calls) and wake
        if handle.task is None or handle.task.done():
            row = {
                "role": "system",
                "content": content,
                "source": "daemon",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **({"_meta": meta} if meta else {}),
                **({"_kind": row_kind} if row_kind else {}),
            }
            await retry_session_lock(lambda: handle.session.append(row))
            self._maybe_schedule_worker_memory_record(
                project_id, session_id, handle.session, row)
            if suppress_wake:
                # Pinned dispatch (spec 074): append only, never start a
                # management turn.
                return "suppressed"
            if _pinned_now(handle.session):
                # Spec 195: held while pinned (see the hydrated branch).
                return "held"
            # Spec 155: a wake starts its own session's loop now, whatever
            # the project's other sessions are doing.
            try:
                await self._start_loop(project_id, session_id=session_id)
            except Exception as exc:
                # Same disposition as the hydrated path above: the row is
                # already durable, so the event is not lost — but whatever is
                # waiting on this turn has to be told, not left hanging.
                logger.warning(
                    "inject_system_message(%s/%s): wake failed on a live "
                    "handle; event is persisted",
                    project_id, session_id, exc_info=True,
                )
                self._note_wake_failed(project_id, session_id, exc)
                return "persisted"
            return "delivered"

        # Loop is running — defer for safe insertion after tool batch
        handle.session.defer_message(content, role="system", source="daemon",
                                     meta=meta, kind=row_kind)
        if (meta and meta.get("event") in _WAKE_EVENTS
                and not suppress_wake and not _pinned_now(handle.session)):
            # Decide the wake now (spec 091 §4): by the time _on_loop_done
            # runs, the loop's own finally has already drained this row.
            # Spec 195: not while pinned; an unpin before this turn ends sets
            # the flag itself (wake_if_unread).
            handle.wake_after_turn = True
        return "deferred"

    def _read_session_f1(self, filepath: str) -> str | None:
        """Read a session JSONL's original F1 ``session_id`` from its first
        record. The ``session_start`` meta carries it; non-meta records stamp
        it too — so the first record with a ``session_id`` field is the F1.
        Delegates to the shared head-only reader (spec 107)."""
        return read_session_f1(filepath)

    def _hydration_lock(self, sk: SessionKey) -> asyncio.Lock:
        """The per-session-key lock around daemon-internal hydration (spec
        129 §7.1). Lazily built so an AgentManager constructed without
        ``__init__`` (tests) still gets one."""
        locks = getattr(self, "_hydration_locks", None)
        if locks is None:
            locks = self._hydration_locks = {}
        lock = locks.get(sk)
        if lock is None:
            lock = locks[sk] = asyncio.Lock()
        return lock

    async def _hydrate_session(self, project_id: str, session_id: str):
        """Load a disk-only session off the loop, serialized per session
        key and retried through lock contention (spec 129 §5E).

        Returns ``None`` when a live handle appeared while waiting for the
        key's lock (the caller takes the live-handle path) or when no JSONL
        matches. The session file's advisory lock is non-blocking: two
        hydrates of one session in the same process used to collide
        (``FileLockError`` on the second, the row dropped). The asyncio lock
        removes the same-process collision; the retry covers a second
        process on the same workspace (a dev daemon).
        """
        sk = make_session_key(project_id, session_id)
        async with self._hydration_lock(sk):
            if self._handles.get(sk) is not None:
                return None
            return await retry_session_lock(lambda: asyncio.to_thread(
                self._load_session_from_disk, project_id, session_id))

    def _load_session_from_disk(self, project_id: str, identifier: str):
        """Resolve an F1 or F2 identifier to an on-disk session and load it.

        Returns a hydrated ``Session`` (history intact, original F1 preserved
        on ``session_id``, F2 on ``session_uuid``) or ``None`` if no JSONL
        matches. Single resolver used by hydrate-on-inject so a disk-only
        session is *continued* rather than forked into a fresh empty one (the
        gap the cold-resume experiment surfaced).
        """
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") if project else ""
        if not workspace:
            return None
        sessions_dir = ProjectPaths(workspace).sessions_dir
        if not os.path.isdir(sessions_dir):
            return None
        # Fast path: identifier is the F2 stem (the sidebar's address for a
        # disk-only session) → the file is ``{identifier}.jsonl``. Slow path:
        # identifier is a legacy F1 chat id → head-only scan, newest-mtime
        # match wins (F1 is not unique across rotated "default" logs). Same
        # resolver as the chat read path (spec 107).
        stem = resolve_session_uuid(sessions_dir, identifier)
        if stem is None:
            return None
        target = os.path.join(sessions_dir, f"{stem}.jsonl")
        session = _load_session_with_lock_retry(target)
        # Session.load sets session_id to the filename stem (F2); recover the
        # original F1 from the records so identity survives hydration.
        f1 = self._read_session_f1(target)
        if f1:
            session.session_id = f1
        return session

    # ── Spec 112 A6: pinned worker memory reminder ─────────────────────────

    def _worker_memory_record_kind(self, project_id: str, session_id: str | None,
                                   meta: dict | None, content) -> str | None:
        """``MEMORY_RECORD_KIND`` for the dispatch marker and the terminal
        row of a reminder turn in flight for this worker, else None."""
        if not self._worker_memory_records or not isinstance(meta, dict):
            return None
        handle = _terminal_handle(meta, content)
        if not handle:
            return None
        key = (project_id, session_id, handle)
        if key not in self._worker_memory_records:
            return None
        if meta.get("event") == "sub_agent_terminal":
            if meta.get("kind") == "continued":
                # Spec 129: a turn the worker started on its own is never
                # the reminder's reply; only the reminder dispatch's own
                # boundary closes it.
                return None
            self._worker_memory_records.discard(key)
            return MEMORY_RECORD_KIND
        if meta.get("dispatch_id"):
            return MEMORY_RECORD_KIND
        return None

    def _worker_record_transport_eligible(self, project_id: str, session_id: str | None,
                                          handle: str) -> bool:
        adapters = getattr(self._sub_agent_manager, "_adapters", None)
        if not isinstance(adapters, dict):
            return False
        adapter = adapters.get(make_session_key(project_id, session_id), {}).get(handle)
        return worker_transport_records(getattr(adapter, "_transport", None))

    def _worker_run_turns(self, project_id: str, session_id: str | None,
                          handle: str, session) -> list[dict] | None:
        """Every worker turn since the last record row (spec 129 §5D), as
        ``read_sub_agent_summary`` gives them — the turns a reminder has not
        yet covered. None when they cannot be read.

        The record row is the reminder's dispatch marker in the management
        session (``_kind == MEMORY_RECORD_KIND`` with a ``dispatch_id``); the
        transcript turn it closed is found by that id and every turn after
        it counts, including the worker's self-initiated turns (no dispatch
        id of their own). With no record row yet, the run starts at this
        session's first dispatch to the worker. Falls back to the last
        completed turn when neither anchor is found in the transcript.
        """
        transcripts = getattr(self._sub_agent_manager, "_transcripts", None)
        if not isinstance(transcripts, dict):
            return None
        transcript = transcripts.get((project_id, session_id, handle))
        path = getattr(transcript, "filepath", None) if transcript is not None else None
        if not path:
            return None
        from agent_os.daemon_v2.sub_agent_transcript import read_sub_agent_summary
        try:
            turns = read_sub_agent_summary(path, include_in_flight=True)
        except Exception:
            logger.warning("memory reminder: cannot read %s", path, exc_info=True)
            return None

        record_id: str | None = None
        session_ids: list[str] = []
        try:
            rows = session.get_messages() if session is not None else []
        except Exception:  # noqa: BLE001 — a mock session is "no anchor"
            rows = []
        for row in rows:
            meta = row.get("_meta") if isinstance(row, dict) else None
            if not isinstance(meta, dict) or not meta.get("dispatch_id"):
                continue
            if meta.get("handle") not in (None, handle):
                continue
            if row.get("_kind") == MEMORY_RECORD_KIND:
                record_id = meta["dispatch_id"]
            else:
                session_ids.append(meta["dispatch_id"])

        # Two sessions of one worker share a transcript file. The turn whose
        # terminal row just landed may still lack its boundary row (the
        # transport writes it a moment later), so a turn of THIS session
        # counts even while the reader calls it in flight; another session's
        # trailing turn never does.
        own = set(session_ids) | ({record_id} if record_id else set())
        completed = [t for t in (turns or [])
                     if not t.get("in_flight") or t.get("dispatch_id") in own]
        if not completed:
            return None

        # Spec 224: a record that ran on a fork leaves no row here; the turn
        # it covered (or one that wrote memory itself) is in the record
        # store. The later of the two anchors wins.
        anchors = {a for a in (record_id, self._recorded_through(project_id, session_id, handle))
                   if a}
        start: int | None = None
        if anchors:
            for idx in range(len(completed) - 1, -1, -1):
                if completed[idx].get("dispatch_id") in anchors:
                    start = idx + 1
                    break
        if start is None and session_ids:
            wanted = set(session_ids)
            for idx, turn in enumerate(completed):
                if turn.get("dispatch_id") in wanted:
                    start = idx
                    break
        if start is None:
            if session_ids:
                # This session dispatched to the worker but none of its turns
                # is in the file: whatever is there belongs to another
                # session, and its files must not be reported as this run's.
                return None
            start = len(completed) - 1
        return completed[start:]

    def _empty_worker_round(self, project_id: str, session_id: str | None, handle: str,
                            session, turns: list[dict] | None, row: dict) -> bool:
        """Spec 235: no words, no tool and no answer in the unrecorded turns
        (``/compact``): there is nothing to ask about. A bare command is no
        words. False when the turns cannot be read."""
        from agent_os.daemon_v2 import record_fork
        from agent_os.daemon_v2.recap import is_worker_command
        if turns is None:
            return False
        # The newest turn may not be in the transcript yet; ``row`` ends it.
        replies = [(row.get("_meta") or {}).get("reply"), *(t.get("response") for t in turns)]
        if (any((r or "").strip() not in ("", "(no response)", "(no output)") for r in replies)
                or any(t.get("tool_rows") for t in turns)):
            return False
        rows = session.get_messages()
        recorded = self._recorded_through(project_id, session_id, handle)
        markers = record_fork.dispatch_markers(rows, handle)
        start = max((pos + 1 for pos, m in markers if m.get("_kind") == MEMORY_RECORD_KIND
                     or m["_meta"]["dispatch_id"] == recorded), default=0)
        # A message that waited behind a record stands before its marker; the
        # marker of its own turn quotes it.
        texts = [*user_texts(rows[start:]),
                 *(record_fork._marker_preview(m) for pos, m in markers if pos >= start)]
        return not any(t.strip() and not (is_worker_command(t.strip()) and len(t.split()) == 1)
                       for t in texts)

    def _worker_quiescent(self, project_id: str, session_id: str | None,
                          handle: str) -> bool:
        """Spec 129 §5D: nothing live under the worker and nothing about to
        run on it — no registered background shell still alive, no user
        prompt queued behind the turn that just ended, no dispatch pending
        on its transport, none of its own background agents running.
        Decidable from daemon state at the terminal; no timers, no "went
        quiet" inference. Unknown shapes (mocks, transports
        without the flag) read as quiescent, i.e. today's behaviour."""
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        registry = getattr(self._process_manager, "background_work", None)
        if (isinstance(registry, BackgroundWorkRegistry)
                and registry.live_commands(project_id, session_id or "", handle)):
            return False
        queues = getattr(self._sub_agent_manager, "_prompt_queues", None)
        if isinstance(queues, dict) and queues.get((project_id, session_id, handle)):
            return False
        adapters = getattr(self._sub_agent_manager, "_adapters", None)
        if isinstance(adapters, dict):
            adapter = adapters.get(make_session_key(project_id, session_id), {}).get(handle)
            transport = getattr(adapter, "_transport", None) if adapter is not None else None
            if getattr(transport, "dispatch_pending", False) is True:
                return False
            # Claude Code's own background agents still running: the turn
            # the CLI runs when one ends is still part of this run.
            agents = getattr(transport, "background_agents", None)
            if isinstance(agents, list) and agents:
                return False
        # Spec 161 §5.4: a worker it dispatched is still running, so the
        # run is not over — its result comes back as this worker's next turn.
        if self.has_running_children(project_id, session_id, handle):
            return False
        return True

    def has_running_children(self, project_id: str, session_id: str | None,
                             handle: str) -> bool:
        """True while a worker ``handle`` dispatched (spec 161) has an open
        turn or live background work. Warm idle children do not count: their
        routing entry stays until the next dispatch to them."""
        sam = self._sub_agent_manager
        observer = getattr(sam, "_lifecycle_observer", None)
        children_of = getattr(observer, "children_of", None)
        if not callable(children_of):
            return False
        for child in children_of(project_id, session_id, handle):
            try:
                status = sam.status(project_id, child, session_id=session_id)
            except Exception:  # noqa: BLE001 — unknown reads as not running
                continue
            if status in ("running", "background-running"):
                return True
        return False

    def note_worker_asks_baseline(self, project_id: str, session_id: str,
                                  workspace: str) -> None:
        """Before a pinned send: what is in the file now is not this turn's
        (spec 146). A send behind a running turn keeps that turn's evidence."""
        author = self._worker_ask_authors.get((project_id, session_id))
        try:
            if author is None:
                self._worker_ask_authors[(project_id, session_id)] = asks_mod.AskAuthor(
                    ProjectPaths(workspace).orbital_dir)
            else:
                author.look()
        except Exception:  # noqa: BLE001 — display only; the send carries on
            logger.warning("ask baseline failed for %s/%s", project_id, session_id,
                           exc_info=True)

    def _note_worker_ask_call(self, project_id: str, session_id: str | None,
                              arguments) -> None:
        """A worker's tool call started or ended (its full arguments). Noted
        before the look: the event can arrive after the tool already ran."""
        author = self._worker_ask_authors.get((project_id, session_id or ""))
        if author is None:
            return
        try:
            if arguments:
                author.call(arguments)
            author.look()
        except Exception:  # noqa: BLE001 — display only; the turn carries on
            logger.warning("ask authorship check failed for %s/%s", project_id,
                           session_id, exc_info=True)

    def _note_worker_ask_changes(self, project_id: str, session_id: str | None,
                                 session, row: dict) -> None:
        meta = row.get("_meta") or {}
        author = self._worker_ask_authors.get((project_id, session_id or ""))
        if author is None or not isinstance(meta, dict) or meta.get("event") != "sub_agent_terminal":
            return
        mine, changed = author.take()
        for ask in mine:
            session.append(ask_card_row(ask))
        notify = getattr(session, "on_asks_changed", None)
        if changed and callable(notify):
            notify()

    def _maybe_schedule_worker_memory_record(self, project_id: str,
                                             session_id: str | None,
                                             session, row: dict) -> None:
        """After a pinned direct-chat worker's run goes quiet, send it the
        worker variant of the record row as its next turn (spec 112 A6).

        Only for the worker the session is pinned to (``pinned_target``): a
        worker the manager dispatched is not asked — the manager records on
        its wake run. Only on transports that report tool names and paths.
        Not for the reminder's own completion, not for error/stop terminals,
        and not when the run itself already wrote a memory file or was empty
        (``_empty_worker_round``), unless the project has no goals yet: spec
        167 asks it to draft them. Never
        raises: the completion row is already persisted.

        Spec 129 §5D: the trigger is the first ``completed`` OR ``continued``
        terminal at which the worker is quiescent (``_worker_quiescent``):
        a turn that ended to wait for a background shell is not the end of
        the run, and the reminder would otherwise be answered by the shell's
        self-wake turn. A terminal that arrives while a shell is live sends
        nothing; the next terminal re-evaluates. The files list spans every
        turn since the last record row.
        """
        try:
            self._note_worker_ask_changes(project_id, session_id, session, row)
            meta = row.get("_meta") or {}
            self._maybe_confirm_worker_goals(project_id, session_id, row)
            self._keep_worker_index_archive_lines(project_id, session_id, row)
            if (not isinstance(meta, dict)
                    or meta.get("event") != "sub_agent_terminal"
                    or meta.get("kind") not in ("completed", "continued")
                    or (meta.get("kind") == "continued" and meta.get("cause") == "error")
                    or row.get("_kind") in (MEMORY_RECORD_KIND, MEMORY_TIDY_KIND)):
                return
            handle = _terminal_handle(meta, row.get("content"))
            if not handle or getattr(session, "pinned_target", None) != handle:
                return
            if people.is_read_only(session_id):
                return  # a request being settled: nothing may be written yet
            project = (self._project_store.get_project(project_id)
                       if self._project_store else None)
            # Spec 169 A: Quick Tasks never records memory (the manager's
            # ``_memory_record_wanted`` already skips it), so no goals draft.
            if isinstance(project, dict) and project.get("is_scratch"):
                return
            if not self._worker_record_transport_eligible(project_id, session_id, handle):
                self.topic_upkeep(project_id, session_id, handle)
                return
            if not self._worker_quiescent(project_id, session_id, handle):
                return
            workspace = (project or {}).get("workspace", "") if isinstance(project, dict) else ""
            turns = self._worker_run_turns(project_id, session_id, handle, session)
            tool_rows = [r for t in turns or [] for r in t.get("tool_rows") or []]
            cwd = self.session_working_dir(project_id, session_id) or workspace
            in_worktree = bool(workspace) and cwd != workspace
            changed, wrote_memory = worker_turn_changed_files(
                tool_rows, workspace, cwd if in_worktree else None)
            # Spec 224: the turn this record covers up to, and where a fork
            # of the agent's session is cut, both as of this terminal. The
            # version history's window (B1) ends now; where it starts (the
            # first unrecorded turn) is settled when the record is built.
            through = self._last_turn_dispatch(session, handle)
            cut = getattr(self._worker_transport(project_id, session_id, handle),
                          "record_cut", None)
            until = time.time()
            # Spec 167: missing goals override "this turn already recorded".
            goals_missing = project_goals_missing(workspace)
            if wrote_memory and not goals_missing:
                # The turn recorded itself: the next record starts after it.
                self._set_recorded_through(project_id, session_id, handle, through)
                self._schedule_topic_absorb(project_id, session_id, handle)
                return
            if not goals_missing and self._empty_worker_round(
                    project_id, session_id, handle, session, turns, row):
                self.topic_upkeep(project_id, session_id, handle)
                return
            if goals_missing:
                self._stamp_goals_pending(project_id, True)
            # A worker in a worktree is told the project's memory by absolute
            # path: its own relative orbital/ would be the worktree's copy.
            # The text is built in the task, after the INDEX checks (spec 221),
            # which run off the loop.
            task = asyncio.ensure_future(self._send_worker_memory_record(
                project_id, session_id, handle, changed, goals_draft=goals_missing,
                workspace=workspace, files_root=cwd,
                memory_dir=os.path.join(workspace, "orbital") if in_worktree else None,
                session=session, through=through, cut=cut, until=until))
            self._keep_session_task(project_id, session_id, task)
        except Exception:  # noqa: BLE001 — a reminder must never break a completion
            logger.warning("memory reminder scheduling failed for %s/%s",
                           project_id, session_id, exc_info=True)

    async def _send_worker_memory_record(self, project_id: str, session_id: str | None,
                                         handle: str, changed: list[str], *,
                                         goals_draft: bool = False, workspace: str = "",
                                         files_root: str | None = None,
                                         memory_dir: str | None = None,
                                         session=None, through: str | None = None,
                                         cut: str | None = None,
                                         until: float | None = None) -> None:
        """Build the worker's record row and send it. Spec 221: the daemon's
        INDEX checks run first (off the loop, bounded; the row goes out
        without them on any trouble); the places it names are remembered as
        offered once it is sent, and INDEX as it is now is kept so the
        turn's terminal can put back an archive line the worker dropped.

        Spec 224: where the agent can fork its session (Claude Code, Codex)
        the record runs on a throwaway fork (``_record_on_fork``) and the
        session itself takes no message. Every other agent, and a session
        whose fork once failed, gets the row as its next turn, as before.
        Both carry the boundary line (which turns this record covers) and the
        changed files of every unrecorded turn, from the version history
        between the first unrecorded turn's start and ``until``."""
        from agent_os.daemon_v2 import record_fork
        if self._record_fork_wanted(project_id, session_id, handle, workspace):
            await self._record_on_fork(
                project_id, session_id, handle, changed,
                goals_draft=goals_draft, workspace=workspace, files_root=files_root,
                memory_dir=memory_dir, session=session, through=through, cut=cut,
                until=until)
            return
        from agent_os.agent import memory_editor
        span = self._record_span(project_id, session_id, handle, session, through)
        files, notes = await self._record_files_and_notes(
            project_id, session_id, handle, changed, session=session, span=span,
            fork=False, workspace=workspace, files_root=files_root, until=until)
        text = build_worker_memory_record_text(
            changed, goals_missing=goals_draft, memory_dir=memory_dir, index_notes=notes,
            record_files=files, boundary=record_fork.boundary_line(span), workspace=workspace,
            rules=await asyncio.to_thread(self._rules_not_sent, project_id, session_id, handle,
                                          workspace, reply=False))
        key = (project_id, session_id, handle)
        before = memory_editor.read_index(workspace) if workspace else None
        if before is not None:
            self._worker_index_before[key] = before
        sent = await self._send_worker_daemon_turn(
            project_id, session_id, handle, text,
            kind=MEMORY_RECORD_KIND, initiator="user_pinned", goals_draft=goals_draft)
        if not sent:
            self._worker_index_before.pop(key, None)
        elif notes is not None and notes.places:
            memory_editor.mark_offered(os.path.join(workspace, "orbital"), notes.places)

    def _rules_not_sent(self, project_id: str, session_id: str | None, handle: str,
                        workspace: str, *, reply: bool) -> str:
        """The "Recording" section to put in front of a record request: ""
        when this worker's thread was sent it, in this form, with its working
        rules (a chat of commands only was not; one that records in the chat
        after a failed fork holds the other form). Blocking."""
        if not topics.active(workspace):
            return ""
        from agent_os.agent import topic_record
        rules = topic_record.recording(workspace, reply=reply)
        sent = self._sub_agent_manager._sent_views().get((project_id, session_id, handle)) or {}
        return "" if rules in ((sent.get("parts") or {}).get("working") or "") else rules

    # ── Spec 224: the record on a throwaway fork ─────────────────────────

    def _record_store(self):
        from agent_os.daemon_v2 import record_fork
        return record_fork.store_for(self._project_store)

    def _worker_transport(self, project_id: str, session_id: str | None, handle: str):
        adapters = getattr(self._sub_agent_manager, "_adapters", None)
        if not isinstance(adapters, dict):
            return None
        adapter = adapters.get(make_session_key(project_id, session_id), {}).get(handle)
        return getattr(adapter, "_transport", None) if adapter is not None else None

    def _recorded_through(self, project_id: str, session_id: str | None,
                          handle: str) -> str | None:
        from agent_os.daemon_v2 import record_fork
        store = self._record_store()
        if store is None:
            return None
        value = store.session_state(
            record_fork.session_key(project_id, session_id, handle)).get("recorded_through")
        return value if isinstance(value, str) and value else None

    def _set_recorded_through(self, project_id: str, session_id: str | None,
                              handle: str, dispatch_id: str | None) -> None:
        from agent_os.daemon_v2 import record_fork
        store = self._record_store()
        if store is not None and dispatch_id:
            store.set_recorded(record_fork.session_key(project_id, session_id, handle),
                               dispatch_id)

    @staticmethod
    def _last_turn_dispatch(session, handle: str) -> str | None:
        from agent_os.daemon_v2 import record_fork
        try:
            rows = session.get_messages() if session is not None else []
        except Exception:  # noqa: BLE001 — a mock session has no turns
            return None
        return record_fork.last_turn_dispatch(rows, handle)

    def _record_span(self, project_id: str, session_id: str | None, handle: str,
                     session, through: str | None):
        """The unrecorded turns this record covers (``record_fork.RecordSpan``),
        or None when the session's rows cannot say."""
        from agent_os.daemon_v2 import record_fork
        try:
            rows = session.get_messages() if session is not None else []
        except Exception:  # noqa: BLE001
            return None
        return record_fork.record_span(
            rows, handle, self._recorded_through(project_id, session_id, handle), through)

    def _record_fork_wanted(self, project_id: str, session_id: str | None, handle: str,
                            workspace: str) -> bool:
        """The agent can fork its session and this session has not fallen
        back to the in-session record."""
        from agent_os.daemon_v2 import record_fork
        transport = self._worker_transport(project_id, session_id, handle)
        if not workspace or getattr(transport, "can_fork_record", False) is not True:
            return False
        store = self._record_store()
        return store is not None and not store.fork_off(
            record_fork.session_key(project_id, session_id, handle))

    def _record_window_start(self, project_id: str, session_id: str | None,
                             handle: str, session, span, *, fork: bool) -> float | None:
        """Spec 224: where a pinned worker's changed-files window starts —
        when the first unrecorded turn began (``span.first_started_at``, from
        the "last recorded" marker), so after a missed or failed record the
        line covers every unrecorded turn. Without a span: on the fork path
        no window (the tool list alone; never the session's first message),
        and on the in-session path the last record row sent to the worker
        (``worker_record_since``), unless a fork has recorded this session
        before (its records leave no row, so that rule would reach back past
        them)."""
        from agent_os.agent.record_files import iso_epoch
        if span is not None and span.first_started_at:
            start = iso_epoch(span.first_started_at)
            if start is not None:
                return start
        if fork or self._recorded_through(project_id, session_id, handle):
            return None
        try:
            rows = session.get_messages() if session is not None else []
        except Exception:  # noqa: BLE001 — a mock session is "no window"
            rows = []
        return worker_record_since(rows, handle)

    async def _record_files_and_notes(self, project_id: str, session_id: str | None,
                                      handle: str, changed: list[str], *, session, span,
                                      fork: bool, workspace: str, files_root: str | None,
                                      until: float | None):
        """Spec 224 B1 + 221: the changed files of the unrecorded turns (the
        version history unioned with the tool list) and the INDEX checks run
        on them. Both bounded and off the loop; on any trouble the tool list
        and no notes."""
        from agent_os.agent import memory_editor, record_files
        since = self._record_window_start(project_id, session_id, handle, session, span,
                                          fork=fork)
        files = await record_files.collect_async(workspace, session_id, since, until, changed)
        notes = None
        if workspace:
            notes = await memory_editor.index_notes_async(
                workspace, files.paths, files_root=files_root or workspace,
                created=files.created)
        return files, notes

    async def _record_on_fork(self, project_id: str, session_id: str | None, handle: str,
                              changed: list[str], *, goals_draft: bool,
                              workspace: str, files_root: str | None,
                              memory_dir: str | None, session,
                              through: str | None, cut: str | None,
                              until: float | None = None) -> None:
        """Spec 224 A1–A3: run the record on a fork, one record of the project
        at a time (the record lock the manager's record turn takes), and keep
        everything that hangs off a record turn: INDEX archive lines put
        back, places marked offered, the goals confirm card, asks the turn
        opened. A failed fork sends nothing to the session; the turn stays
        unrecorded for the next record, and this session records in-session
        from now on. Never raises.

        ``record_fork.RECORD_VIA`` picks how the record reaches the files:
        written in the agent's reply and applied here (one model call), or
        edited by the agent with its file tools. A reply that holds no record
        after one more ask goes to the tools, on a fork of its own."""
        from agent_os.agent import memory_editor
        from agent_os.daemon_v2 import record_fork
        store = self._record_store()
        skey = record_fork.session_key(project_id, session_id, handle)
        try:
            async with memory_editor.record_lock(workspace):
                # Inside the lock: a record that waited for this session's
                # previous fork sees the marker that fork moved, so its span
                # and its files window start after what that fork recorded.
                span = self._record_span(project_id, session_id, handle, session, through)
                files, notes = await self._record_files_and_notes(
                    project_id, session_id, handle, changed, session=session, span=span,
                    fork=True, workspace=workspace, files_root=files_root, until=until)
                asked = dict(goals_missing=goals_draft, memory_dir=memory_dir,
                             index_notes=notes, record_files=files,
                             boundary=record_fork.boundary_line(span))
                before = memory_editor.read_index(workspace)
                logger.info("memory record of %s/%s (%s) on a fork: %s", project_id,
                            session_id, handle,
                            f"{span.turns} turn(s) from {span.first_dispatch_id}"
                            if span is not None else "no turn named")
                if not cut:
                    outcome = record_fork.ForkOutcome(False, "no turn end to cut the fork at")
                else:
                    outcome = None
                    path, usage = "tools", {}
                    if record_fork.RECORD_VIA == record_fork.RECORD_BY_REPLY:
                        outcome, recorded = await self._record_in_reply(
                            project_id, session_id, handle, changed, asked,
                            workspace=workspace, store=store, cut=cut, session=session)
                        path = "reply"
                        record_fork.add_usage(usage, outcome.usage)
                        if outcome.ok and not recorded:
                            outcome, path = None, "reply, then tools"
                    if outcome is None:
                        outcome = await self._sub_agent_manager.run_record_fork(
                            project_id, session_id, handle,
                            build_worker_memory_record_text(
                                changed, **asked, workspace=workspace,
                                rules=await asyncio.to_thread(
                                    self._rules_not_sent, project_id, session_id, handle,
                                    workspace, reply=False)),
                            workspace=workspace, store=store, cut=cut,
                            on_write=lambda args: self._note_worker_ask_call(
                                project_id, session_id, args))
                        record_fork.add_usage(usage, getattr(outcome, "usage", None))
                        if topics.active(workspace):
                            from agent_os.agent import topic_record
                            await asyncio.to_thread(topic_record.absorb, workspace)
                    logger.info("memory record of %s/%s (%s) by %s: %s", project_id,
                                session_id, handle, path, record_fork.usage_text(usage))
                if not getattr(outcome, "ok", False):
                    logger.warning(
                        "memory record on a fork of %s's session failed in %s/%s (%s); "
                        "the turn stays unrecorded and this session records in-session "
                        "from now on", handle, project_id, session_id,
                        getattr(outcome, "detail", outcome))
                    if store is not None:
                        store.set_fork_off(skey, str(getattr(outcome, "detail", "")))
                    return
                if span is not None or through:
                    self._set_recorded_through(project_id, session_id, handle,
                                               span.through if span is not None else through)
                if before is not None:
                    memory_editor.keep_index_archive_lines(workspace, before)
                if notes is not None and notes.places:
                    memory_editor.mark_offered(os.path.join(workspace, "orbital"), notes.places)
        except Exception:  # noqa: BLE001 — a record never breaks a completion
            logger.warning("memory record on a fork failed for %s/%s", project_id,
                           session_id, exc_info=True)
            return
        await self._after_fork_record(project_id, session_id, workspace,
                                      goals_draft=goals_draft)
        self.topic_upkeep(project_id, session_id, handle)

    async def _record_in_reply(self, project_id: str, session_id: str | None, handle: str,
                               changed: list[str], asked: dict, *, workspace: str,
                               store, cut: str, session=None):
        """The record in one model call: a fork whose tools are refused
        answers in the ``<orbit-record>`` form, and Orbital writes it into the
        memory files. ``(the fork's outcome, whether the reply held a
        record)``. A write that fails raises: the turn stays unrecorded and
        the next record covers it (applying a record twice is harmless)."""
        from agent_os.agent import agent_notes, record_reply
        offered = await asyncio.to_thread(agent_notes.offer, workspace)
        dead = record_reply.dead_index_lines(asked.get("index_notes"))
        text = await asyncio.to_thread(record_reply.build_text, workspace, changed,
                                       notes=offered, session_id=session_id,
                                       rules=await asyncio.to_thread(
                                           self._rules_not_sent, project_id, session_id,
                                           handle, workspace, reply=True),
                                       **asked)
        outcome = await self._sub_agent_manager.run_record_fork(
            project_id, session_id, handle, text, workspace=workspace, store=store, cut=cut,
            refuse_tools=True, again=record_reply.ask_again(
                workspace, dead_lines=dead, notes=offered))
        if not outcome.ok:
            return outcome, False
        record = record_reply.parse(workspace, outcome.reply, dead_lines=dead, notes=offered)
        if offered:
            lines = record.notes if record is not None else {}
            await asyncio.to_thread(agent_notes.keep_lines, workspace, offered, lines, handle)
            logger.info("memory record of %s/%s (%s): %d of %d notes got a line", project_id,
                        session_id, handle, len(lines), len(offered))
        if record is None:
            logger.warning("memory record of %s/%s (%s): no record in the reply, asked twice; "
                           "using the file tools for this one", project_id, session_id, handle)
            return outcome, False
        author = asks_mod.bind_author(self._worker_ask_authors.get((project_id, session_id or "")))
        try:
            done = await asyncio.to_thread(
                record_reply.apply, workspace, record, session_id=session_id, agent=handle,
                user_texts=user_texts(session.get_messages()) if session is not None else ())
        finally:
            asks_mod.unbind_author(author)
        logger.info("memory record of %s/%s (%s): added %d, removed %d in %s", project_id,
                    session_id, handle, done.added, done.removed,
                    ", ".join(done.files) or "no file")
        for note in done.notes:
            logger.info("memory record of %s/%s (%s): skipped: %s", project_id, session_id,
                        handle, note)
        return outcome, True

    async def _after_fork_record(self, project_id: str, session_id: str | None,
                                 workspace: str, *, goals_draft: bool) -> None:
        """What the in-session record's terminal row does, for a fork: the
        goals confirm card once the goals exist, and a card for each ask the
        record opened. Never raises."""
        try:
            if ((goals_draft or self._goals_pending(project_id))
                    and not project_goals_missing(workspace)):
                await self._confirm_goals(project_id, session_id)
            if self._worker_ask_authors.get((project_id, session_id or "")) is None:
                return
            handle = self._handles.get(make_session_key(project_id, session_id))
            session = handle.session if handle is not None else await self._hydrate_session(
                project_id, session_id)
            if session is None:
                handle = self._handles.get(make_session_key(project_id, session_id))
                session = handle.session if handle is not None else None
            if session is not None:
                self._note_worker_ask_changes(
                    project_id, session_id, session,
                    {"_meta": {"event": "sub_agent_terminal"}})
        except Exception:  # noqa: BLE001
            logger.warning("after a forked memory record in %s/%s", project_id,
                           session_id, exc_info=True)

    def _sweep_record_forks(self) -> None:
        """Daemon start: delete every record fork a previous run left listed
        (it died mid-record). The turn it was recording stays unrecorded and
        the next record covers it. Never raises."""
        try:
            store = self._record_store()
            if store is not None:
                store.sweep()
        except Exception:  # noqa: BLE001
            logger.warning("record fork sweep failed", exc_info=True)

    def _keep_worker_index_archive_lines(self, project_id: str, session_id: str | None,
                                         row: dict) -> None:
        """Spec 221 §4.5: a reminder turn's terminal row landed; if the
        worker's edit dropped an archive line from INDEX, it comes back.
        Never raises."""
        try:
            meta = row.get("_meta") or {}
            if (row.get("_kind") == MEMORY_RECORD_KIND and isinstance(meta, dict)
                    and meta.get("event") == "sub_agent_terminal"):
                self._schedule_topic_absorb(project_id, session_id,
                                            _terminal_handle(meta, row.get("content")))
            if (not self._worker_index_before or row.get("_kind") != MEMORY_RECORD_KIND
                    or not isinstance(meta, dict) or meta.get("event") != "sub_agent_terminal"):
                return
            handle = _terminal_handle(meta, row.get("content"))
            before = self._worker_index_before.pop((project_id, session_id, handle), None)
            if before is None:
                return
            project = self._project_store.get_project(project_id) if self._project_store else None
            workspace = (project or {}).get("workspace", "") if isinstance(project, dict) else ""
            if workspace:
                from agent_os.agent import memory_editor
                memory_editor.keep_index_archive_lines(workspace, before)
        except Exception:  # noqa: BLE001 — bookkeeping after a completion
            logger.warning("index upkeep: archive-line check failed for %s/%s",
                           project_id, session_id, exc_info=True)

    _topic_keeper: "TopicKeeper | None" = None

    def topic_upkeep(self, project_id: str, session_id: str | None, handle: str = "") -> None:
        """A round is over: one look at whether the topic pages need work."""
        self.topic_keeper.after_round(project_id, session_id, handle)

    @property
    def topic_keeper(self) -> TopicKeeper:
        if self._topic_keeper is None:
            self._topic_keeper = TopicKeeper(self)
        return self._topic_keeper

    def _schedule_topic_absorb(self, project_id: str, session_id: str | None,
                               handle: str) -> None:
        """A worker wrote topic pages with its own tools: turn the label lines
        into hidden ones and rebuild the index, under the record lock. Then
        the round is over."""
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") if isinstance(project, dict) else ""
        if not topics.active(workspace):
            return

        async def run():
            from agent_os.agent import memory_editor, topic_record
            try:
                async with memory_editor.record_lock(workspace):
                    await asyncio.to_thread(topic_record.absorb, workspace)
            except Exception:  # noqa: BLE001 — bookkeeping after a completion
                logger.warning("topic pages of %s not brought in order", project_id, exc_info=True)
            self.topic_upkeep(project_id, session_id, handle or "")
        task = asyncio.ensure_future(run())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _maybe_confirm_worker_goals(self, project_id: str, session_id: str | None,
                                    row: dict) -> None:
        """Spec 167: a goals-drafting reminder's terminal row just landed. If
        the goals file exists now, the worker created it: post the confirm
        card (one owner, ``post_goals_confirm``). Fire-and-forget."""
        meta = row.get("_meta") or {}
        if (row.get("_kind") != MEMORY_RECORD_KIND or not isinstance(meta, dict)
                or meta.get("event") != "sub_agent_terminal"):
            return
        handle = _terminal_handle(meta, row.get("content"))
        key = (project_id, session_id, handle)
        if not handle:
            return
        if key in self._worker_goals_drafts:
            self._worker_goals_drafts.discard(key)
        elif not self._goals_pending(project_id):
            return
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") if isinstance(project, dict) else ""
        if not workspace or project_goals_missing(workspace):
            return
        task = asyncio.ensure_future(self._confirm_goals(project_id, session_id))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _confirm_goals(self, project_id: str, session_id: str | None) -> None:
        """Post the goals confirm card (spec 160's 这样理解对吗？) in this
        session. Never raises. The ask it opens is the daemon's, which
        writes its card row itself. The project's draft-owed stamp is cleared
        either way: the card is up (or already was)."""
        try:
            from agent_os.api.routes import agents_v2
            await agents_v2.post_goals_confirm(project_id, session_id)
            self._stamp_goals_pending(project_id, False)
        except Exception:  # noqa: BLE001
            logger.warning("goals confirm card failed for %s/%s", project_id, session_id,
                           exc_info=True)

    # Batch 1110 item 8: "a goals draft is owed" lives on the project, so no
    # restart or skipped record turn loses the card.
    GOALS_PENDING_FIELD = "goals_draft_pending"

    def _stamp_goals_pending(self, project_id: str, on: bool) -> None:
        store = self._project_store
        if store is None:
            return
        try:
            project = store.get_project(project_id)
            if not isinstance(project, dict):
                return
            if bool(project.get(self.GOALS_PENDING_FIELD)) == on:
                return
            store.update_project(project_id, {self.GOALS_PENDING_FIELD: on})
        except Exception:  # noqa: BLE001 — bookkeeping, never a failure
            logger.debug("goals pending stamp failed for %s", project_id, exc_info=True)

    def _goals_pending(self, project_id: str) -> bool:
        store = self._project_store
        if store is None:
            return False
        try:
            project = store.get_project(project_id)
        except Exception:  # noqa: BLE001
            return False
        return isinstance(project, dict) and project.get(self.GOALS_PENDING_FIELD) is True

    def _note_goals_state_at_run_start(self, project_id: str, loop) -> None:
        """At a manager run's start: a project with no goals is stamped as
        owing a draft; a project whose stamp is still set (the earlier run
        was cut off, or its card never posted) tells this run's end to post."""
        try:
            project = self._project_store.get_project(project_id) if self._project_store else None
            workspace = (project or {}).get("workspace", "") if isinstance(project, dict) else ""
            # Spec 169 A: Quick Tasks owes no goals draft.
            scratch = isinstance(project, dict) and bool(project.get("is_scratch"))
            if workspace and not scratch and project_goals_missing(workspace):
                self._stamp_goals_pending(project_id, True)
            if loop is not None:
                loop.goals_draft_pending = self._goals_pending(project_id)
        except Exception:  # noqa: BLE001
            logger.debug("goals state at run start failed for %s", project_id, exc_info=True)

    def _goals_confirm_hook(self, project_id: str, session_id: str | None):
        """The manager loop's ``on_goals_created`` for this session."""
        async def hook() -> None:
            await self._confirm_goals(project_id, session_id)
        return hook

    async def _send_worker_daemon_turn(self, project_id: str, session_id: str | None,
                                       handle: str, text: str, *, kind: str,
                                       initiator: str, goals_draft: bool = False) -> bool:
        """A turn the daemon starts on a worker: a hidden ``role: user,
        source: daemon`` row tagged ``kind``, then ``send``. Best-effort: a
        failure is one warning, never a retry (spec 129 §7.2).

        ``MEMORY_RECORD_KIND`` (spec 112 A6) also tags the turn's marker and
        terminal rows through ``_worker_memory_records``; any other kind
        (spec 161's ``WORKER_RESULT_KIND``) tags only this row, so the turn's
        reply stays an ordinary, visible, recapped row."""
        label = "memory reminder" if kind == MEMORY_RECORD_KIND else "worker result"
        tags_turn = kind == MEMORY_RECORD_KIND
        key = (project_id, session_id, handle)
        try:
            row = {
                "role": "user",
                "content": text,
                "source": "daemon",
                "target": handle,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "_kind": kind,
            }
            resolved = await self.persist_mention_message(project_id, session_id, row)
            key = (project_id, resolved, handle)
            if tags_turn:
                self._worker_memory_records.add(key)
                if goals_draft:
                    self._worker_goals_drafts.add(key)
            dispatch_id = f"{resolved}:{uuid4().hex[:8]}"
            # Spec 184: the daemon's turn, never the user taking the worker
            # over — it must not rebuild a worker Orbital started. The memory
            # record turn is also hidden: the worker stays busy inside the
            # daemon (a message sent meanwhile queues behind it) but reads
            # not-running to the user, and its reply is not broadcast.
            result = await self._sub_agent_manager.send(
                project_id, handle, text, session_id=resolved,
                dispatch_id=dispatch_id, initiator=initiator,
                daemon_turn=True,
                **({"hidden": True} if tags_turn else {}),
            )
            if isinstance(result, str) and result.startswith("Error"):
                self._worker_memory_records.discard(key)
                self._worker_goals_drafts.discard(key)
                logger.warning("%s to %s not sent: %s", label, handle, result)
                return False
            return True
        except FileLockError as exc:
            # Spec 129 §7.2: best-effort by contract — dropped, no re-queue;
            # the next quiet terminal asks again (a worker result is on disk
            # as the child's completion row; the next recap carries it). One
            # line naming the session and the file, not a 12-frame traceback.
            self._worker_memory_records.discard(key)
            self._worker_goals_drafts.discard(key)
            logger.warning(
                "%s to %s dropped: session %s/%s is lock-contended "
                "past the retry budget (%s)", label, handle, project_id, session_id, exc)
        except Exception:  # noqa: BLE001
            self._worker_memory_records.discard(key)
            self._worker_goals_drafts.discard(key)
            logger.warning("%s to %s failed", label, handle, exc_info=True)
        return False

    def _keep_session_task(self, project_id: str, session_id: str | None,
                           task: asyncio.Task) -> None:
        """Hold a background task that may still act on this session, so an
        edit in place can cancel it (spec 230)."""
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        tasks = self.__dict__.setdefault("_session_tasks", {})
        key = (project_id, session_id)
        tasks.setdefault(key, set()).add(task)

        def _done(t):
            held = tasks.get(key)
            if held is not None:
                held.discard(t)
                if not held:
                    tasks.pop(key, None)
        task.add_done_callback(_done)

    def _deliver_worker_result(self, project_id: str, session_id: str | None,
                               parent: str, *, child: str, kind: str,
                               content: str) -> None:
        """Spec 161 §5.3: a worker the top-of-session worker dispatched ended;
        hand it the result as its next turn. Wired to
        ``LifecycleObserver.worker_terminal_hook``; never raises.

        The turn carries the parent's OWN last initiator, so a pinned worker
        stays pinned and an automation's worker settles its item on this
        follow-up (§5.9). Ordering is the per-handle FIFO's: a turn still
        open on the parent queues this one behind it."""
        try:
            observer = getattr(self._sub_agent_manager, "_lifecycle_observer", None)
            initiator_of = getattr(observer, "initiator_of", None)
            initiator = (initiator_of(project_id, parent, session_id)
                         if callable(initiator_of) else "user_pinned")
            turn = self._send_worker_daemon_turn(
                project_id, session_id, parent, content,
                kind=WORKER_RESULT_KIND, initiator=initiator)
            try:
                task = asyncio.ensure_future(turn)
            except Exception:
                turn.close()
                raise
            self._keep_session_task(project_id, session_id, task)
        except Exception:  # noqa: BLE001 — a delivery must never break a terminal
            logger.warning("worker result for %s (from %s) not scheduled in %s/%s",
                           parent, child, project_id, session_id, exc_info=True)

    async def persist_mention_message(self, project_id: str, session_id: str | None,
                                      user_msg: dict, *,
                                      routed_by: str | None = None,
                                      worktree: dict | None = None) -> str:
        """Append an authored @mention user record to the project's canonical
        chat session and return that session's concrete id — WITHOUT waking the
        management loop.

        Resolves the session id ONCE through the inject None-policy
        (``_sid_inject`` → ``_ensure_chat_session``, the single mint funnel), so
        the record lands in the real chat session via passthrough (a live or
        on-disk session id), disk-hydrate, or a canonical ``{project}_{hex}``
        mint — never a fabricated ``subagent_<hex>`` log. This mirrors
        ``inject_message``'s resolve+hydrate sequence but STOPS before
        ``start_agent``/``queue_message``: it only appends. The management agent
        may read the shared JSONL on demand, but a mention never auto-wakes or
        re-dispatches it (seam 3 / D1 constraint).

        Returns the concrete session id the caller MUST thread to dispatch, the
        ack broadcast, and the lifecycle marker so persistence and dispatch
        converge on one session.

        The disk hydrate runs in a worker thread (spec 101) — this is the
        pinned direct-send path. The append, which takes the session file
        lock, stays on the loop.
        """
        # Spec 180: a row for a session that is being (or was) moved lands in
        # the project it is in now (the inject route redirects user sends
        # before this, and answers with the new project).
        moved_to = await self.move_redirect(project_id, session_id, during_stop=False)
        if isinstance(moved_to, str) and moved_to != project_id:
            return await self.persist_mention_message(
                moved_to, session_id, user_msg, routed_by=routed_by)
        resolved = self._sid_inject(project_id, session_id)
        key = make_session_key(project_id, resolved)
        handle = self._handles.get(key)
        if handle is not None:
            session = handle.session
        else:
            session = await self._hydrate_session(project_id, resolved)
            handle = self._handles.get(key)
            if handle is not None:
                # Hydrated by another request while we were off the loop.
                session = handle.session
            elif session is None:
                project = (self._project_store.get_project(project_id)
                           if self._project_store else None)
                workspace = (project or {}).get("workspace", "") if project else ""
                session = Session.new(resolved, workspace)
                if project:
                    self._stamp_session_models(session, self._models_for_session(
                        project, project_id, resolved))
                # A session whose FIRST message is a targeted send is pinned
                # to that worker (every targeted send is a pin since spec
                # 091). Stamped on the pending session_start meta, so it lands
                # with the first write — the client's follow-up pin PATCH is
                # no longer the only thing that records it.
                if user_msg.get("target"):
                    session.set_pinned_target(user_msg["target"])
                # Spec 180: the Workbench routed the send that creates this
                # session (stamped only here, at creation).
                if routed_by:
                    session.set_routed_by(routed_by)
                # Session worktree: the composer's working-folder choice,
                # fixed from the first message on (stamped only here).
                if worktree:
                    session.set_worktree(worktree)
        await retry_session_lock(lambda: session.append(user_msg))
        return resolved

    def peek_chat_session(self, project_id: str, session_id: str | None):
        """Resolve the inject session id and return ``(resolved_id, session)``
        WITHOUT appending anything or waking any loop.

        Read-only sibling of ``persist_mention_message`` — the spec-074 recap
        builder needs the session's history and sub-agent thread records
        BEFORE the current user message is persisted (so the recap covers
        strictly prior conversation). ``session`` is ``None`` when the
        resolved id has no live handle and no on-disk JSONL (a brand-new
        session — nothing to recap).
        """
        resolved = self._sid_inject(project_id, session_id)
        handle = self._handles.get(make_session_key(project_id, resolved))
        if handle is not None:
            return resolved, handle.session
        return resolved, self._load_session_from_disk(project_id, resolved)

    def _start_rejection(self, project_id: str,
                         session_id: str,
                         session: "Session | None" = None) -> ValueError | None:
        """Return the ``ValueError`` ``start_agent`` would raise for this
        session right now, or None if the start would be admitted.

        A READ-ONLY mirror of ``start_agent``'s entry guard (it must not reap
        the stale handle that ``start_agent`` deletes), so the write-ahead
        path refuses a start that cannot happen before it commits the user's
        row. Spec 155: the only rejection left is "already running for this
        session"; other sessions of the project never block a start.
        """
        sk = make_session_key(project_id, session_id)
        handle = self._handles.get(sk)
        if handle is not None and handle.task is not None and not handle.task.done():
            return ValueError("Agent already running for this project")
        if sk in self._start_reservations():
            return ValueError("Agent already running for this project")
        return None

    async def _start_with_persisted_message(
        self, project_id: str, config: AgentConfig, content: str,
        nonce: str | None, *, session_id: str,
        queue_state: str = "chat",
        session: "Session | None" = None,
        routed_by: str | None = None,
        worktree: dict | None = None,
        row_meta: dict | None = None,
    ) -> str:
        """Write-ahead the user's row, THEN run the start window (bug #59).

        This is the durability boundary for every auto-start inject. Before
        this existed the message travelled only as ``start_agent``'s
        ``initial_message`` argument and did not touch disk until
        ``AgentLoop.run()`` — the LAST thing ``start_agent`` schedules, after
        ~450 lines of setup. Anything that raised in that window, or a
        supersede before the task's first execution slice, destroyed the
        message with no JSONL row, no session, no error row and no traceback.
        One was lost for real on 2026-08-15.

        Now the row is on disk before the window opens, so the worst case is a
        user message with no reply — visible, legible, and re-runnable — plus a
        classified error the UI can render.

        The session is materialized here rather than on the loop's first
        iteration, which also closes the "minted but unmaterialized" window the
        chat route papers over by returning ``[]``. Empty-session litter goes up
        slightly; per the user's standing preference that is acceptable and is
        NOT to be answered with watch/poll/adopt inference.

        Returns ``"started"`` so the three inject branches keep their contract.
        Start failures are re-raised after being surfaced — the HTTP route's
        ``ProviderConfigError``/``ValueError`` → 400/404 mapping is unchanged.
        """
        # Pre-flight the rejection BEFORE writing anything (a start that
        # cannot happen must not leave a user row with no turn behind it).
        rejection = self._start_rejection(project_id, session_id, session)
        if rejection is not None:
            raise rejection
        self._preflight_provider(project_id, config)

        if session is None:
            session = self._new_session_object(
                config, session_id, queue_state=queue_state,
            )
            # Spec 180: only a send that creates the session carries the
            # "Orbital chose this project" mark.
            if routed_by:
                session.set_routed_by(routed_by)
            # Session worktree: only the send that creates the session
            # chooses its working folder.
            if worktree:
                session.set_worktree(worktree)
        # Wire observers BEFORE the write: the user row must fire the canonical
        # chat.user_message echo (nonce + timestamp + session_id) that the
        # frontend dedups its optimistic bubble against. start_agent re-wires
        # the identical closures a moment later.
        self._wire_session_observers(session, project_id, session_id)
        persist_user_row(session, content, nonce, row_meta)
        try:
            await self.start_agent(
                project_id, config,
                session_id=session_id,
                queue_state=queue_state,
                session=session,
            )
        except BaseException as exc:
            # Silence is half the defect. Whatever ended the start — a raising
            # setup step or a cancel/supersede at an await point — the user
            # gets a session system row plus a classified agent.status error.
            # BaseException so a CancelledError supersede is surfaced too; the
            # exception is always re-raised, never swallowed.
            self._record_start_failure(
                project_id, session_id, session, exc,
                provider=getattr(config, "provider", None),
            )
            raise
        return "started"

    def _preflight_provider(self, project_id: str, config: AgentConfig) -> None:
        """Batch 1110 item 3: a start the provider would refuse (no key) is
        refused BEFORE the user row is written, so a keyless project leaves
        no dead session behind. When no worker could take the message either
        (every agent turned off here), the error names both remedies as
        ``no_runner`` instead of blaming the key alone."""
        try:
            self.validate_provider_config(config)
        except ProviderConfigError as exc:
            if getattr(exc, "code", None) == "missing_api_key" and self._no_worker_available(project_id):
                signed_out = self._signed_out_agent(project_id)
                if signed_out is not None:
                    # 2026-11-23: the agent IS enabled, only signed out —
                    # name it so the UI offers its sign-in.
                    slug, name = signed_out
                    raise ProviderConfigError(
                        "agent_signed_out",
                        f"Orbital's agent has no API key, and {name} is signed out. "
                        f"Sign in to {name}, or add a key in Settings.",
                        fields={"agent": slug, "agent_name": name},
                    ) from exc
                unready = self._unready_agent(project_id)
                if unready is not None:
                    # 2026-11-25: enabled and signed in, but not ready (its
                    # vendor refused a turn, its handshake failed, …) — name
                    # it and why, never "no agent is enabled".
                    slug, name, info = unready
                    reason = info.get("reason") or "not_ready"
                    detail = info.get("detail") or ""
                    raise ProviderConfigError(
                        "agent_not_ready",
                        f"Orbital's agent has no API key, and {name} is not ready "
                        f"({reason}){': ' + detail if detail else ''}. "
                        f"Add a key in Settings.",
                        fields={"agent": slug, "agent_name": name, "reason": reason,
                                "detail": detail or None},
                    ) from exc
                raise ProviderConfigError(
                    "no_runner",
                    "Orbital's agent has no API key, and no agent is enabled for this "
                    "project. Add a key in Settings, or enable an agent in the "
                    "project's settings.",
                ) from exc
            raise

    def _signed_out_agent(self, project_id: str) -> tuple[str, str] | None:
        """``(slug, name)`` of the first agent (registry order) that is
        installed and enabled here but signed out (or its sign-in seen to
        have expired), and that Orbital can sign
        in (its manifest has a login command, so "sign in" is the remedy, not
        a missing key). None when there is none or the check fails."""
        engine = self._setup_engine
        if engine is None or self._registry is None:
            return None
        try:
            project = self._project_store.get_project(project_id) or {}
            disabled = set(project.get("disabled_sub_agents") or [])
            for status in engine.check_all(allow_stale=True) or []:
                slug = getattr(status, "slug", None)
                # An expired sign-in (a turn failed with an auth error) has
                # the same remedy: sign in again.
                signed_out = (getattr(status, "credentials_configured", True) is False
                              or getattr(status, "auth_expired", False) is True)
                if (not isinstance(slug, str) or slug in disabled or slug == "built-in"
                        or getattr(status, "installed", False) is not True
                        or not signed_out):
                    continue
                manifest = self._registry.get(slug)
                creds = getattr(getattr(manifest, "setup", None), "credentials", None) or []
                if any(getattr(c, "setup_command", None) for c in creds):
                    name = getattr(status, "name", None)
                    return slug, name if isinstance(name, str) and name else slug
        except Exception:  # noqa: BLE001 — naming the agent is best-effort
            logger.warning("signed-out check failed for %s", project_id, exc_info=True)
        return None

    def _unready_agent(self, project_id: str) -> tuple[str, str, dict] | None:
        """``(slug, name, not_ready)`` of the first agent (registry order)
        that is installed, enabled here and signed in, yet not ready — the
        honest name for a keyless send that has no worker. An expired
        sign-in is left to ``_signed_out_agent``'s caller as a sign-in.
        None when there is none or the check fails."""
        from agent_os.agents.setup_types import not_ready
        engine = self._setup_engine
        if engine is None:
            return None
        try:
            project = self._project_store.get_project(project_id) or {}
            disabled = set(project.get("disabled_sub_agents") or [])
            for status in engine.check_all(allow_stale=True) or []:
                slug = getattr(status, "slug", None)
                if (not isinstance(slug, str) or slug in disabled or slug == "built-in"
                        or getattr(status, "installed", False) is not True
                        or getattr(status, "credentials_configured", True) is not True):
                    continue
                info = not_ready(status)
                if info is None:
                    continue
                name = getattr(status, "name", None)
                return slug, name if isinstance(name, str) and name else slug, info
        except Exception:  # noqa: BLE001 — naming the agent is best-effort
            logger.warning("not-ready check failed for %s", project_id, exc_info=True)
        return None

    def _no_worker_available(self, project_id: str) -> bool:
        """True when a keyless send has nobody to go to: the project turned
        every ready worker off (or none is installed). False when unsure."""
        try:
            project = self._project_store.get_project(project_id)
            slugs = self.available_worker_slugs(project_id, project=project)
        except Exception:  # noqa: BLE001 — a probe failure is not a refusal reason
            return False
        return isinstance(slugs, list) and not slugs

    def _record_start_failure(self, project_id: str, session_id: str,
                              session: "Session", exc: BaseException,
                              provider: str | None = None) -> None:
        """Surface a failed/superseded agent start (bug #59).

        Writes a visible system row into the (already materialized) session so
        the dropped turn is legible in the transcript itself, then delegates to
        ``_record_loop_error`` for the classified ``agent.status`` broadcast +
        ``last_terminal_event`` — the same surface a terminal LLM failure gets
        from ``_on_loop_done``. Both steps are fault-isolated: reporting a
        failure must never replace it with a different one.
        """
        # asyncio.CancelledError stringifies to "", which would broadcast an
        # empty reason and record an empty last_terminal_event detail. Swap in
        # a described stand-in; the classifier maps it to the existing
        # ``provider_error`` code, so no new code enters the FE contract.
        if isinstance(exc, asyncio.CancelledError):
            surfaced: BaseException = RuntimeError(
                "agent start was cancelled or superseded before the turn began"
            )
        else:
            surfaced = exc
        detail = f"{type(surfaced).__name__}: {surfaced}"
        try:
            session.append({
                "role": "system",
                "content": (
                    f"[The agent could not be started for this message — "
                    f"{detail}. Your message was saved; send it again or "
                    f"retry once the problem is fixed.]"
                ),
                "source": "daemon",
                # The session's answer (session_index.REPLY_META_EVENTS): it
                # counts as unread, so the Workbench shows a card for it.
                "_meta": {"event": "start_failed"},
            })
        except Exception:
            logger.exception(
                "failed to append start-failure system row for %s/%s",
                project_id, session_id,
            )
        try:
            # The handle does not exist yet on a start failure, so the caller's
            # config is the only provider source telemetry can use here.
            self._record_loop_error(
                project_id, session_id, surfaced, provider=provider,
            )
        except Exception:
            logger.exception(
                "failed to broadcast start failure for %s/%s",
                project_id, session_id,
            )

    async def inject_message(self, project_id: str, content: str, *,
                             nonce: str | None = None,
                             session_id: str | None = None,
                             queue_state: str = "chat",
                             routed_by: str | None = None,
                             queue_meta: dict | None = None,
                             worktree: dict | None = None,
                             before_queued: bool = False,
                             row_meta: dict | None = None) -> "str | dict":
        """Inject a message. Four cases:
        1. Loop running -> queue (returns "queued_same_session")
        1b. Loop paused for approval -> auto-deny pending, deliver, resume
            (returns dict with status="delivered", approval_dismissed=True,
            dismissed_tool_call_id=<id>)
        2. Loop idle + session alive -> hot resume (returns "delivered")
        3. No session -> auto-start agent with message (returns "started")

        ``session_id`` is the optional Format-1 user-facing chat id; it
        selects which chat session within the project to target and defaults
        to the single-loop default session (``DEFAULT_SESSION_ID``).

        Lazy session minting (Phase 3c multi-loop): when ``session_id``
        names a chat session that does not yet have a handle but the
        project itself exists in the project_store, this method falls
        through Case 3 and ``start_agent`` mints a fresh handle under
        ``(project_id, session_id)``. The newly minted session shares
        the project's workspace and config; it does NOT inherit
        conversation history from any other session in the same project.

        ``queue_meta`` (the typed words and attachments) is kept beside a
        message that queues (Case 1), in memory, for the composer's queue
        block; it changes nothing that is sent or written.
        ``row_meta``: the user row's ``_meta`` (spec 230: ``retry``). A
        message that queues goes out as an ordinary one, without it.
        ``before_queued`` (send now past an approval card, Case 1b): this
        message goes ahead of the ones still waiting.
        """
        # Inject (start-work) None-policy: holder if the queue is draining,
        # else the project's persistent chat session (lazy-mint funnel).
        session_id = self._sid_inject(project_id, session_id)
        sk = make_session_key(project_id, session_id)
        # A user-initiated message clears any recorded terminal event for
        # this session — the user is taking action, so the error/stopped
        # indicator should no longer light up in the sidebar. Performed
        # before any case branch so it applies uniformly to Case 1 (queue),
        # Case 1b (approval-dismiss), Case 2 (hot-resume), Case 3 (start).
        self._clear_last_terminal_event(project_id, session_id)
        # Spec 134 Part B: a user message counts as attention for the
        # background-job check-in guard and resets its wake-loop guards.
        if queue_state == "chat" and getattr(self, "_job_registry", None) is not None:
            self._job_registry.note_user_message(project_id, session_id)
        handle = self._handles.get(sk)
        if handle is None:
            # Both the config build and the hydrate run off the event loop
            # (spec 101); the session lock and handle registration stay here.
            config = await self._abuild_agent_config_from_project(project_id, session_id)
            # Hydrate-on-inject: if a JSONL exists for this identifier (F1 or
            # F2/uuid), load it and CONTINUE the conversation rather than
            # forking a fresh empty session. This is the chat flow's only load
            # path — the cold-resume experiment proved Case 3 alone discarded
            # all history.
            #
            # Seam 3 / Phase 1: adopt the session's *uuid* as the routing
            # identity, NOT the file's meta F1. The frontend addresses a
            # disk-only session by its session_uuid (the JSONL filename stem),
            # so keying the handle / holder / stamped events under the uuid is
            # what makes viewed == holder (the render gate `viewingHolder`).
            # The meta F1 is still preserved on the loaded Session object
            # (loaded.session_id) for display/back-compat; it is simply no
            # longer the routing key. See REPORT-streaming-status-frontend.md.
            loaded = await self._hydrate_session(project_id, session_id)
            if (self._handles.get(sk) is not None
                    or await self._wait_for_start_in_flight(sk)):
                # Another request started this session while we were off the
                # loop (or is starting it: wait for its handle): take the
                # live-handle path (queue / hot resume) rather than racing it
                # with a second hydrated copy.
                return await self.inject_message(
                    project_id, content, nonce=nonce, session_id=session_id,
                    queue_state=queue_state,
                    **({"queue_meta": queue_meta} if queue_meta else {}),
                    **({"row_meta": row_meta} if row_meta else {}))
            if loaded is not None:
                logger.info(
                    "inject_message(%s): hydrating session uuid %s (meta F1 %s) from disk",
                    project_id, loaded.session_uuid, loaded.session_id,
                )
                return await self._start_with_persisted_message(
                    project_id, config, content, nonce,
                    session_id=loaded.session_uuid,
                    queue_state=queue_state, session=loaded, row_meta=row_meta,
                )
            # Case 3: no session on disk — auto-start a fresh agent.
            logger.info("inject_message(%s): no handle, auto-starting fresh agent", project_id)
            return await self._start_with_persisted_message(
                project_id, config, content, nonce,
                session_id=session_id, queue_state=queue_state,
                routed_by=routed_by, worktree=worktree, row_meta=row_meta,
            )

        # User interaction — defer idle eviction. (Cold-start paths above
        # create the handle fresh with last_activity=now; this covers the
        # queue / approval-dismiss / hot-resume paths on an existing handle.)
        handle.last_activity = time.time()

        # New user message resets approve-all bypass (new task context)
        if handle.interceptor is not None:
            handle.interceptor.deactivate_bypass_all()

        if handle.task is not None and not handle.task.done():
            # Case 1: loop running — queue for next iteration. Distinct status so
            # the FE shows the same-session "Waiting…" + ↑-recall affordance ONLY
            # for a genuine session._queue message (which gets a
            # chat.pending_dispatched broadcast when it drains), NOT for the
            # wait-state append below (which is surfaced via on_completed and is
            # not recallable). Spec 006 §12, diff-review Finding 1.
            logger.info("inject_message(%s): loop running, queuing message", project_id)
            if queue_meta:
                handle.session.queue_message(content, nonce=nonce, meta=queue_meta)
            else:
                handle.session.queue_message(content, nonce=nonce)
            if handle.loop.yield_memory_record():
                logger.info("inject_message(%s): memory record turn yielded", project_id)
            return "queued_same_session"

        # Case 1b: loop done but paused for approval — auto-deny the
        # pending approval, deliver the new user message, and restart the
        # loop. Queuing here previously caused silent message loss because
        # the loop had already exited and nothing would drain the queue.
        if handle.session._paused_for_approval:
            logger.info(
                "inject_message(%s): paused for approval, auto-denying and delivering",
                project_id,
            )

            # 1. Find the pending approval (typically only one).
            dismissed_tc_id: str | None = None
            dismissed_tool_name: str | None = None
            if handle.interceptor is not None:
                for tc_id, data in handle.interceptor._pending_approvals.items():
                    dismissed_tc_id = tc_id
                    dismissed_tool_name = data.get("tool_name", "unknown")
                    break

            if dismissed_tc_id and handle.interceptor is not None:
                # 2. Write denial tool_result so the session stays
                #    structurally valid (every tool_call has a result).
                if not handle.session.has_result_for(dismissed_tc_id):
                    handle.session.append_tool_result(
                        dismissed_tc_id,
                        "DISMISSED: User sent a new message, cancelling this approval request.",
                    )

                # 3. Record in approval history.
                pending = handle.interceptor.get_pending(dismissed_tc_id)
                if pending:
                    self._record_approval_decision(
                        project_id,
                        pending["tool_name"],
                        pending.get("tool_args", {}),
                        "denied",
                        deny_reason="User sent a new message while approval was pending",
                        session_id=session_id,
                    )

                # 4. Clean up interceptor state.
                handle.interceptor.remove_pending(dismissed_tc_id)
                # This dismissal beats any hands-off auto-deny timer
                # scheduled for this tool_call_id.
                self._cancel_network_approval_timer(dismissed_tc_id)

            # 5. Resume session (clears _paused flag; loop.run() clears
            #    _paused_for_approval on entry).
            handle.session.resume()

            # 6. Append a visible system message so the user sees what
            #    happened — the approval card transition alone is not
            #    enough context.
            handle.session.append({
                "role": "system",
                "content": (
                    f"[Pending approval for {dismissed_tool_name or 'tool'} "
                    f"was dismissed because you sent a new message. "
                    f"The agent will continue without it.]"
                ),
                "source": "daemon",
            })

            # 7. Drain any previously queued messages so they don't get
            #    lost between the dismissal and the new message.
            user_msg: dict = {"role": "user", "content": content, "source": "user"}
            if nonce:
                user_msg["nonce"] = nonce
            if before_queued:
                handle.session.append(user_msg)
            stale = handle.session.pop_queued_messages()
            stale_nonces: list[str] = []
            for s_item in stale:
                if isinstance(s_item, tuple):
                    s_content, s_nonce = s_item
                else:
                    s_content, s_nonce = s_item, None
                s_msg: dict = {"role": "user", "content": s_content, "source": "user"}
                if s_nonce:
                    s_msg["nonce"] = s_nonce
                    stale_nonces.append(s_nonce)
                handle.session.append(s_msg)
            # They are sent: their rows leave the composer.
            if before_queued:
                stale_nonces.insert(0, nonce)
            self._on_queue_drained(project_id, session_id)(stale_nonces)

            # 8. Append the new user message.
            if not before_queued:
                handle.session.append(user_msg)

            # 9. Broadcast approval resolved so the approval card can show
            #    "Denied" via the normal WS path.
            if dismissed_tc_id:
                self._broadcast(project_id, {
                    "type": "approval.resolved",
                    "project_id": project_id,
                    "tool_call_id": dismissed_tc_id,
                    "resolution": "denied",
                }, session_id=session_id)

            # 10. Restart the loop to process the new user message.
            await self._start_loop(project_id, session_id=session_id)
            return {
                "status": "delivered",
                "approval_dismissed": True,
                "dismissed_tool_call_id": dismissed_tc_id,
            }

        # Case 2: loop idle — append message and hot-resume
        if handle is not None and handle.session.is_stopped():
            del self._handles[sk]
            handle = None

        if handle is None:
            # Auto-start a fresh agent (stale stopped session was cleaned up).
            # Re-derive config from the project store via the shared helper —
            # this path is reached when the original handle existed but the
            # session was stopped, so we need a fresh AgentConfig.
            config = await self._abuild_agent_config_from_project(project_id, session_id)
            if (self._handles.get(sk) is not None
                    or await self._wait_for_start_in_flight(sk)):
                return await self.inject_message(
                    project_id, content, nonce=nonce, session_id=session_id,
                    queue_state=queue_state,
                    **({"queue_meta": queue_meta} if queue_meta else {}),
                    **({"row_meta": row_meta} if row_meta else {}))
            return await self._start_with_persisted_message(
                project_id, config, content, nonce,
                session_id=session_id, queue_state=queue_state, row_meta=row_meta,
            )

        # A running worker never holds a message addressed to the manager: the
        # composer's recipient answers now. Holding it until the worker ended
        # left the user talking to nobody when the worker hung, and stranded it
        # for good when the worker was pinned (its finish never wakes). A worker
        # that ends during this turn wakes one more (spec 091 §4); the idle-poll
        # sees the new task and exits; the loop's exit starts another if the
        # worker is still busy. Sends to a worker never come through here.
        if handle.task is not None and handle.task.done():
            try:
                exc = handle.task.exception()
            except asyncio.CancelledError:
                exc = None
            if exc:
                logger.warning(
                    "inject_message(%s): previous loop had error: %s (appending message anyway)",
                    project_id, exc,
                )

        logger.info("inject_message(%s): loop idle, delivering message and resuming", project_id)
        stale = handle.session.pop_queued_messages()
        for s_item in stale:
            if isinstance(s_item, tuple):
                s_content, s_nonce = s_item
            else:
                s_content, s_nonce = s_item, None
            s_msg: dict = {"role": "user", "content": s_content, "source": "user"}
            if s_nonce:
                s_msg["nonce"] = s_nonce
            handle.session.append(s_msg)
        user_msg: dict = {"role": "user", "content": content, "source": "user"}
        if nonce:
            user_msg["nonce"] = nonce
        if row_meta:
            user_msg["_meta"] = dict(row_meta)
        handle.session.append(user_msg)
        try:
            await self._start_loop(project_id, session_id=session_id)
        except BaseException as exc:
            # The row is on disk already: say in the session why no turn
            # followed it, as the fresh-start path does (a keyless Orbital
            # session refused for missing_api_key otherwise shows an
            # unanswered message after a reload). Always re-raised.
            self._record_start_failure(project_id, session_id, handle.session, exc)
            raise
        return "delivered"

    def is_running(self, project_id: str, *,
                   session_id: str | None = None,
                   trigger_name: str | None = None) -> bool:
        """Return True if an agent loop is actively running for this session.

        ``session_id`` selects the chat session; omitted, any running session
        of the project counts (the legacy default).

        ``trigger_name`` (spec 155, the trigger manager's busy gate): True iff
        a live session of the project was started by that automation. Sessions
        run in parallel, so another session running never holds a trigger;
        only its own previous run still going does (no stacked runs).
        """
        if trigger_name is not None and session_id is None:
            return any(
                handle.trigger_source and handle.trigger_name == trigger_name
                and self._session_live_status(pid, sid, handle) is not None
                for (pid, sid), handle in list(self._handles.items())
                if pid == project_id
            )
        session_id = self._sid_read(project_id, session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return False
        return handle.task is not None and not handle.task.done()

    # ── Spec 124 §3.7: the Memory session ───────────────────────────────

    MEMORY_SESSION_NAME = "Memory"

    def memory_session(self, project_id: str) -> "Session | None":
        """The project's one Memory session (origin ``memory``, named
        "Memory"): the live handle's session, else the one on disk, else a
        freshly minted one (materialised on its first row). None when the
        project has no workspace."""
        workspace = self._memory_workspace(project_id)
        if not workspace:
            return None
        live = self._live_memory_session(project_id)
        if live is not None:
            return live
        on_disk, identity = self._memory_session_on_disk(project_id)
        return on_disk or self._mint_memory_session(project_id, workspace, identity)

    async def _amemory_session(self, project_id: str) -> "Session | None":
        """``memory_session`` with its disk reads and config build off the
        event loop (spec 171 A2: the config build blocks for seconds on a
        cold agent check or a Keychain read). After the await the live
        handles are read again: a user message may have started the Memory
        session meanwhile, and its live copy wins over the disk one."""
        workspace = self._memory_workspace(project_id)
        if not workspace:
            return None
        live = self._live_memory_session(project_id)
        if live is not None:
            return live
        on_disk, identity = await asyncio.to_thread(
            self._memory_session_on_disk, project_id)
        live = self._live_memory_session(project_id)
        if live is not None:
            return live
        return on_disk or self._mint_memory_session(project_id, workspace, identity)

    def _memory_workspace(self, project_id: str) -> str:
        project = self._project_store.get_project(project_id) if self._project_store else None
        return (project or {}).get("workspace", "") if project else ""

    def _live_memory_session(self, project_id: str) -> "Session | None":
        for (pid, _sid), handle in list(self._handles.items()):
            if pid == project_id and _is_memory_session(handle.session):
                return handle.session
        return None

    def _memory_session_on_disk(self, project_id: str
                                ) -> "tuple[Session | None, tuple[str, str, str]]":
        """The Memory session on disk, else None plus the identity a fresh
        one is stamped with. Reads only (session files, project row,
        settings, Keychain), so it may run in a worker thread."""
        for entry in self.list_sessions(project_id, include_memory=True):
            if entry.get("origin") != "memory" or not entry.get("session_uuid"):
                continue
            # Spec 129 §5E: a bounded blocking retry — the Memory session's
            # file is rarely contended (the pass and the user chatting in
            # it), so a short pause beats dropping the pass.
            loaded = retry_session_lock_sync(
                lambda: self._load_session_from_disk(project_id, entry["session_uuid"]))
            if loaded is not None:
                return loaded, ("unknown", "unknown", "unknown")
        provider = model = sdk = "unknown"
        try:
            cfg = self._build_agent_config_from_project(project_id)
            provider, model, sdk = cfg.provider, cfg.model, cfg.sdk
        except Exception:  # noqa: BLE001 — identity meta is best effort
            pass
        return None, (provider, model, sdk)

    def _mint_memory_session(self, project_id: str, workspace: str,
                             identity: tuple[str, str, str]) -> "Session":
        provider, model, sdk = identity
        uuid = self._mint_session_uuid(project_id)
        session = Session.new(
            uuid, workspace, session_id=uuid, provider=provider, model=model,
            sdk=sdk, origin="memory",
        )
        session.set_name(self.MEMORY_SESSION_NAME)
        return session

    def _register_memory_session(self, project_id: str, session_uuid: str) -> None:
        """Remember a Memory session's key so ``_broadcast`` can hide it."""
        if not hasattr(self, "_memory_session_keys"):   # built without __init__ (tests)
            self._memory_session_keys = set()
        self._memory_session_keys.add(make_session_key(project_id, session_uuid))

    def _append_memory_tidy_row(self, session, *, trigger: str, result) -> None:
        """Leave the one row a tidy pass is allowed to leave (spec 124 §3.7
        follow-up): a ``_kind: memory_tidy`` system row in the session that
        triggered the pass, carrying what the editor already measured —
        the outcome, the ids that moved to an archive, the ids conservation
        put back, the files that changed. Nothing for a pass that never ran
        (``skipped``); never into a Memory session (that transcript is the
        pass itself). Never raises: the files are already written."""
        from agent_os.agent.workspace_files import FILE_NAMES
        try:
            if session is None or _is_memory_session(session):
                return
            outcome = str(getattr(result, "outcome", "") or "")
            if outcome == "skipped":
                return
            archived = list(getattr(result, "archived", None) or [])
            restored = list(getattr(result, "restored", None) or [])
            written = list(getattr(result, "written", None) or [])
            files = [f"orbital/{FILE_NAMES.get(k, k)}" for k in written]
            turn = getattr(result, "turn", None)
            if not getattr(result, "ok", False):
                error = str(getattr(result, "error", "") or outcome or "failed")
                content = f"Memory tidy failed: {error}"
            elif archived or restored or written:
                content = f"Memory tidied: {len(archived)} archived, {len(restored)} restored"
            else:
                content = "Memory tidied: nothing to change"
            session.append({
                "role": "system",
                "content": content,
                "source": "daemon",
                "_kind": MEMORY_TIDY_KIND,
                "_meta": {
                    "event": "memory_tidy",
                    "trigger": trigger,
                    "outcome": outcome,
                    "archived": len(archived),
                    "restored": len(restored),
                    "files": files,
                    "llm_calls": int(getattr(turn, "llm_calls", 0) or 0),
                    "ended": str(getattr(turn, "ended", "") or ""),
                    **({"error": str(result.error)} if getattr(result, "error", None) else {}),
                },
            })
        except Exception:  # noqa: BLE001 — a bookkeeping row never fails a pass
            logger.warning("memory pass: could not append the tidy row", exc_info=True)

    @staticmethod
    def _loop_providers(loop) -> list:
        return [getattr(loop, "_provider", None), getattr(loop, "_utility_provider", None),
                getattr(loop, "_auth_fallback_provider", None),
                *(getattr(loop, "_fallback_providers", None) or [])]

    async def _wait_for_first_call(self, sk, timeout_s: float) -> None:
        """Block until the loop under ``sk`` has completed one LLM call in
        its current run (its prefix is then cached provider-side), or it is
        no longer running, or ``timeout_s`` elapses."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            h = self._handles.get(sk)
            loop = getattr(h, "loop", None) if h is not None else None
            if loop is None or not getattr(loop, "is_running", False):
                return
            stats = getattr(loop, "last_run_stats", None) or {}
            if int(stats.get("llm_calls") or 0) >= 1:
                return
            await asyncio.sleep(0.5)

    @staticmethod
    def _apply_memory_session_traits(providers, cache_sid: str | None) -> None:
        """Stamp the Memory session's providers: ``caller=memory`` on their
        cache-audit lines and, when the pass was triggered by a live run,
        that run's session id on the gateway routing header (OpenCode Go
        keys its prefix cache by it)."""
        for prov in providers:
            if prov is None:
                continue
            try:
                prov.cache_audit_caller = "memory"
            except Exception:  # noqa: BLE001 — a stand-in provider
                pass
            bind = getattr(prov, "bind_session_id", None)
            if cache_sid and callable(bind):
                bind(lambda _sid=cache_sid: _sid)

    async def run_memory_turn(self, project_id: str, task_text: str, *,
                              trigger: str = "over_budget",
                              layer1_rows: list[tuple[str, str]] | None = None,
                              cache_session_id: str | None = None):
        """The pass's LLM step (spec 124 §3.7): append ``task_text`` to the
        project's Memory session as a daemon user row, run ONE bounded turn
        of its loop (started beside the slot, or hot-resumed), wait for it,
        and report the turn's numbers. Returns None when the Memory session
        is busy (the user is mid-turn there) or the project has none."""
        from agent_os.agent import memory_editor as _memory_editor

        session = await self._amemory_session(project_id)
        if session is None:
            return None
        sk = make_session_key(project_id, session.session_uuid)
        handle = self._handles.get(sk)
        if handle is not None and handle.task is not None and not handle.task.done():
            logger.info("memory session: busy with a turn; pass declined (project=%s)", project_id)
            return None
        config = await self._abuild_agent_config_from_project(project_id)
        if self._handles.get(sk) is not handle:
            return None     # started meanwhile (a user message); not ours
        self._wire_session_observers(session, project_id, session.session_uuid)
        session.append({
            "role": "user",
            "content": task_text,
            "source": "daemon",
            # The Memory session's window starts at this row (1130 item 3a).
            "_meta": {"event": MEMORY_TASK_EVENT, "trigger": trigger},
        })
        mode = "snapshot" if layer1_rows else "disk"
        if handle is not None:
            if layer1_rows:
                adopt = getattr(handle.context_manager, "adopt_layer1_snapshot", None)
                if callable(adopt):
                    adopt(layer1_rows)
            handle.loop._cache_session_id = cache_session_id
            self._apply_memory_session_traits(
                [handle.provider, *self._loop_providers(handle.loop)[1:]], cache_session_id)
            await self._start_loop(project_id, session_id=session.session_uuid)
        else:
            await self.start_agent(
                project_id, config, session=session, session_id=session.session_uuid,
                layer1_rows=layer1_rows, cache_session_id=cache_session_id,
            )
        handle = self._handles.get(sk)
        task = handle.task if handle is not None else None
        ended = "not_started"
        if task is not None:
            ended = ""
            try:
                await task
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise            # the pass itself was cancelled
                ended = "cancelled"  # the user stopped the Memory session
            except Exception:        # noqa: BLE001 — recorded by _on_loop_done
                ended = "error"
        stats = dict(getattr(getattr(handle, "loop", None), "last_run_stats", None) or {})
        provider = getattr(handle, "provider", None) if handle is not None else None
        return _memory_editor.TurnResult(
            mode=mode,
            llm_calls=int(stats.get("llm_calls") or 0),
            tool_calls=int(stats.get("tool_calls") or 0),
            input_tokens=int(stats.get("input_tokens") or 0),
            cached_tokens=int(stats.get("cached_tokens") or 0),
            output_tokens=int(stats.get("output_tokens") or 0),
            # What happened to the task itself wins: a cancelled or crashed
            # run leaves the exit path of its last whole iteration.
            ended=str(ended or stats.get("ended") or ""),
            provider=str(getattr(provider, "provider", "") or getattr(config, "provider", "") or ""),
            model=str(getattr(provider, "model", "") or getattr(config, "model", "") or ""),
        )

    def _session_live_status(self, project_id: str, session_id: str,
                             handle: "ProjectHandle | None" = None) -> str | None:
        """The live status of one session — ``running``, ``pending_approval``
        or ``waiting`` — or None when it is at rest (or the Memory session,
        which is never shown). The per-session form of what used to be the
        project's slot predicate."""
        if handle is None:
            handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None or _is_memory_session(handle.session):
            return None
        if handle.task is not None and not handle.task.done():
            if getattr(handle.session, "_paused_for_approval", False):
                return "pending_approval"
            return "running"
        if getattr(handle.session, "_paused_for_approval", False):
            return "pending_approval"
        poll_task = self._idle_poll_tasks.get(make_session_key(project_id, session_id))
        if poll_task is not None and not poll_task.done():
            return "waiting"
        return None

    def live_session_ids(self, project_id: str) -> list[str]:
        """Every session of the project that is running, paused on an
        approval, or waiting on its workers (spec 155: several at once)."""
        return [
            sid for (pid, sid), handle in list(self._handles.items())
            if pid == project_id
            and self._session_live_status(pid, sid, handle) is not None
        ]

    def session_is_live(self, project_id: str, session_id: str | None) -> bool:
        """True while ``session_id`` is running, paused on an approval, or
        waiting on its workers — the queue's own serial check (spec 155 §5.5)."""
        if not session_id:
            return False
        return self._session_live_status(project_id, session_id) is not None

    def current_holder_session_id(self, project_id: str) -> str | None:
        """A running session of the project, or None — the LEGACY default for
        callers that name no session (spec 155 §5.2).

        Before spec 155 a project had one active-loop slot and this was its
        holder. Sessions now run in parallel, so this returns the first live
        session found (running, paused on an approval, or waiting on its
        workers; the Memory session is skipped). Nothing enforces anything
        with it any more: callers that care about one session must name it.
        """
        for sid in self.live_session_ids(project_id):
            return sid
        return None

    def history_candidates(self, project_id: str) -> list[tuple[str, list[str]]]:
        """Spec 065 §5.4: the sessions that could have written a workspace
        file of ``project_id`` right now, each with its writer agents.

        A session is a candidate when it is live (``live_session_ids``: spec
        155 runs several at once) or has a worker turn / background job in
        flight (``running_session_ids``). Its writers are the handles
        ``list_active`` reports ``running`` / ``background-running``; with
        none, the writer is Orbital itself (the manager's shell or a job).
        Manager and worker in one session are one candidate. Call on the
        event loop (``running_session_ids`` evicts dead adapters).
        """
        sids: set[str] = set(self.live_session_ids(project_id))
        sam = self._sub_agent_manager
        if sam is not None:
            try:
                sids |= set(sam.running_session_ids(project_id))
            except Exception:
                logger.debug("history candidates: running_session_ids failed", exc_info=True)
        out: list[tuple[str, list[str]]] = []
        for sid in sorted(sids):
            # Session worktree: a session working in a worktree cannot have
            # written the project folder's work files (its memory writes are
            # not on the changed-files line), so it is never credited.
            if self.session_worktree(project_id, sid) is not None:
                continue
            agents: list[str] = []
            if sam is not None:
                try:
                    agents = [
                        e["handle"] for e in sam.list_active(project_id, session_id=sid)
                        if e.get("status") in ("running", "background-running")
                    ]
                except Exception:
                    logger.debug("history candidates: list_active failed", exc_info=True)
            out.append((sid, agents or ["orbital"]))
        return out

    async def deliver_job_message_to_worker(self, project_id: str, session_id: str,
                                            handle: str, content: str) -> str:
        """Spec 134 Part B (d): a Codex/Pi worker's background job ended or
        checked in — send it to that worker as a normal dispatch. A worker the
        user is chatting with directly (pinned) stays pinned: its reply must
        not wake the management agent either."""
        observer = getattr(self._sub_agent_manager, "_lifecycle_observer", None)
        pinned = False
        try:
            pinned = bool(observer is not None and observer._is_pinned_dispatch(
                project_id, handle, session_id))
        except Exception:
            pinned = False
        return await self._sub_agent_manager.send(
            project_id, handle, content, session_id=session_id,
            initiator="user_pinned" if pinned else "management_agent",
            daemon_turn=True)

    def list_pending(self, project_id: str) -> list[dict]:
        """Return queued messages for GET /pending recovery (§12 R3/R4).

        A queued message is a sent message whose turn hasn't started: this
        session's own turn is mid-flight, so the message sits in that
        session's ``_queue`` (drained by ``_on_loop_done``); read
        non-destructively via ``list_queued``. ``kind`` stays ``"same"`` for
        older clients (spec 155 removed the cross-session ``"cross"`` kind:
        no session waits for another any more).

        Full ``content`` is returned (not a truncated preview) so the FE can
        rebuild the optimistic bubble AND recall the raw text on reconnect
        without a second round-trip.
        """
        out: list[dict] = []
        for (pid, sid), handle in list(self._handles.items()):
            if pid != project_id or handle.session is None:
                continue
            list_queued = getattr(handle.session, "list_queued", None)
            if list_queued is None:
                continue
            queued_meta = getattr(handle.session, "queued_meta", None)
            for idx, item in enumerate(list_queued(), start=1):
                if isinstance(item, tuple):
                    content, nonce = item
                else:
                    content, nonce = item, None
                entry = {
                    "session_id": sid,
                    "nonce": nonce,
                    "content": content or "",
                    "position": idx,
                    "kind": "same",
                }
                # The composer's queue block: the typed words and the
                # attachments, so a reload shows the row and an edit restores
                # its chips. Added keys only; older clients ignore them.
                meta = queued_meta(nonce) if (nonce and callable(queued_meta)) else None
                if isinstance(meta, dict):
                    if meta.get("queued_at"):
                        entry["queued_at"] = meta["queued_at"]
                    if "text" in meta:
                        entry["text"] = meta["text"]
                    if meta.get("attachments"):
                        entry["attachments"] = meta["attachments"]
                    if meta.get("answers"):
                        entry["answers"] = [{"id": a["id"], "answer": a["answer"]}
                                            for a in meta["answers"]]
                out.append(entry)
        # Messages held back behind an outside agent's current task (kind
        # "worker"; older clients only read kind "same").
        lister = getattr(self._sub_agent_manager, "list_held_prompts", None)
        if callable(lister):
            try:
                held = lister(project_id)
            except Exception:
                logger.exception("list_held_prompts raised for %s", project_id)
                held = []
            if isinstance(held, list):
                out.extend(held)
        return out

    def cancel_pending_inject(self, project_id: str, session_id: str,
                              nonce: str | None = None) -> dict:
        """Cancel (recall) a queued message of a session's own queue.

        Removes the STILL-QUEUED entry from ``session._queue`` by nonce
        (``remove_queued_message``). Returns ``{"status": "cancelled",
        "removed": bool}`` where ``removed`` is ``True`` IFF a still-queued
        entry was dequeued. This makes the FE recall server-authoritative: it
        loads the text into the composer and clears the bubble ONLY when
        ``removed`` is ``True``, killing the recall-vs-dispatch double-send
        race (§12 R2). Broadcasts ``chat.pending_cancelled``.
        """
        removed_any = False
        reopened: list[dict] | None = None
        if nonce is not None:
            handle = self._handles.get(make_session_key(project_id, session_id))
            if handle is not None and handle.session is not None:
                remover = getattr(handle.session, "remove_queued_message", None)
                answers = self._queued_answers_of(handle.session, nonce)
                if remover is not None and remover(nonce) is not None:
                    removed_any = True
                    reopened = self._withdraw_answers(project_id, answers)
        self._broadcast(project_id, {
            "type": "chat.pending_cancelled",
            "project_id": project_id,
            "session_id": session_id,
            "nonce": nonce,
        }, session_id=session_id)
        return {"status": "cancelled", "removed": removed_any,
                **({"reopened": reopened} if reopened is not None else {})}

    @staticmethod
    def _queued_answers_of(session, nonce: str | None) -> list[dict]:
        """The asks a queued message of this session answers."""
        read = getattr(session, "queued_meta", None)
        meta = read(nonce) if nonce and callable(read) else None
        answers = meta.get("answers") if isinstance(meta, dict) else None
        return answers if isinstance(answers, list) else []

    def _withdraw_answers(self, project_id: str, answers: list[dict]) -> list[dict] | None:
        """A queued message was removed before it went out: reopen the asks it
        had closed (the routes own ASKS.md writes; None when it answered
        none). Never raises: the message is already gone."""
        reopen = getattr(self, "on_answers_withdrawn", None)
        if not answers or not callable(reopen):
            return None
        try:
            return reopen(project_id, answers)
        except Exception:
            logger.exception("could not reopen the asks of a removed message (%s)", project_id)
            return None

    async def cancel_pending(self, project_id: str, session_id: str, *,
                             nonce: str | None = None,
                             dispatch_id: str | None = None) -> dict:
        """Remove one queued message, whichever queue it waits in: this
        session's own (``nonce``) or an outside agent's (``dispatch_id``).
        ``removed`` is True only when it was still waiting, so the composer
        loads it back for editing only then (no double send)."""
        if dispatch_id is None:
            return self.cancel_pending_inject(project_id, session_id, nonce=nonce)
        remover = getattr(self._sub_agent_manager, "remove_queued_prompt", None)
        # Read before the removal: the answers go with the prompt.
        answers_of = getattr(self._sub_agent_manager, "queued_answers", None)
        answers = answers_of(project_id, session_id, dispatch_id) if callable(answers_of) else []
        removed = bool(callable(remover) and await remover(
            project_id, session_id, dispatch_id))
        reopened = (self._withdraw_answers(project_id, answers)
                    if removed and isinstance(answers, list) else None)
        self._broadcast(project_id, {
            "type": "chat.pending_cancelled",
            "project_id": project_id,
            "session_id": session_id,
            "nonce": nonce,
            "dispatch_id": dispatch_id,
        }, session_id=session_id)
        return {"status": "cancelled", "removed": removed,
                **({"reopened": reopened} if reopened is not None else {})}

    async def send_queued_now(self, project_id: str, session_id: str, *,
                              nonce: str | None = None,
                              dispatch_id: str | None = None) -> dict:
        """The queue block's "send now": send this message next; the others
        keep their order behind it.

        This chat's own agent (``nonce``): the message moves to the head of
        the session queue and the step in progress is cut short
        (``AgentLoop.interject``), so the same run takes the queue at once.
        Not the Stop button's path: that marks the turn cancelled, drops the
        partial reply and stops the workers this session dispatched. With an
        approval card up it goes past the card, as a typed message does. With
        no turn running (one that ended on an error keeps its queue), a turn
        starts and takes the queue. An outside agent
        (``dispatch_id``): that agent's current task is stopped and this
        prompt dispatched first. ``sent`` is False when the message is no
        longer waiting (it already went out or was removed), and when a
        worker refused to take it into its running turn: ``status`` is then
        ``refused`` and ``queued`` True (it is still waiting and goes out as
        the next turn); see ``SubAgentManager.send_queued_now_outcome``."""
        gone = {"status": "gone", "sent": False}
        if dispatch_id is not None:
            outcome_of = getattr(self._sub_agent_manager, "send_queued_now_outcome", None)
            if callable(outcome_of):
                outcome = await outcome_of(project_id, session_id, dispatch_id)
                return outcome if isinstance(outcome, dict) else gone
            sender = getattr(self._sub_agent_manager, "send_queued_now", None)
            if not callable(sender) or not await sender(project_id, session_id, dispatch_id):
                return gone
            return {"status": "sent", "sent": True}
        if not nonce:
            return gone
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None or handle.session is None:
            return gone
        session = handle.session
        sent = {"status": "sent", "sent": True}
        running = handle.task is not None and not handle.task.done()
        if (session._paused_for_approval and not running
                and not handle.loop.approved_call_running):
            content = session.remove_queued_message(nonce)
            if content is None:
                return gone
            await self.inject_message(project_id, content, nonce=nonce,
                                      session_id=session_id, before_queued=True)
            return sent
        if not session.move_queued_to_front(nonce):
            return gone
        if running or handle.loop.approved_call_running:
            handle.loop.interject()
            return sent
        self._clear_last_terminal_event(project_id, session_id)
        await self._start_loop(project_id, session_id=session_id)
        return sent

    def _clear_same_session_pending(self, project_id: str, session_id: str) -> None:
        """A turn ended terminally (error, task cancelled) WITHOUT draining
        its queue. The leftover messages stay in ``session._queue`` and run
        with the next turn, so the composer's queue block keeps their rows
        and nothing is broadcast. (Before the queue block this sent
        ``chat.pending_dispatched`` for each, telling the UI they had been
        sent while they were still waiting.) Kept as the one named place the
        terminal paths call, so the rule has a single home."""
        return None

    def _drop_same_session_pending(self, project_id: str, session_id: str) -> None:
        """The handle is being dropped (session stopped) with messages still
        queued: they go with it, so say so (``chat.pending_cancelled``) and
        their rows leave the composer."""
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return
        try:
            leftover = handle.session.list_queued()
        except Exception:
            return
        for _content, nonce in leftover:
            if nonce:
                # Never delivered: what it answered is still being asked.
                self._withdraw_answers(
                    project_id, self._queued_answers_of(handle.session, nonce))
                self._broadcast(project_id, {
                    "type": "chat.pending_cancelled",
                    "project_id": project_id,
                    "session_id": session_id,
                    "nonce": nonce,
                }, session_id=session_id)

    # ── last_terminal_event ────────────────────────────────────────────
    #
    # Per-session record of the most recent terminal event (error /
    # stopped / new_session). Frontend reads via `list_sessions` so an
    # errored session shows a warning glyph across WS-reconnect and
    # page-reload boundaries.
    #
    # Lifecycle: written by `_set_last_terminal_event` at every
    # terminal-event broadcast site; cleared by
    # `_clear_last_terminal_event` on the next non-terminal transition
    # (a successful inject).

    def _set_last_terminal_event(self, project_id: str, session_id: str,
                                 event_type: str,
                                 details: str | None = None,
                                 error_code: str | None = None) -> None:
        """Record a terminal event for a session. Idempotent (overwrites).

        ``error_code`` (only for type="error") is the stable classifier code
        the frontend translates (missing_api_key, invalid_api_key, …); omitted
        entirely when None so non-error payloads keep their legacy shape."""
        from datetime import datetime, timezone
        event = {
            "type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "details": details,
        }
        if error_code is not None:
            event["error_code"] = error_code
        self._last_terminal_events[make_session_key(project_id, session_id)] = event
        # A terminal event ends the run, also one paused on an approval.
        self._turn_starts_map().pop(make_session_key(project_id, session_id), None)

    def _provider_for_error(self, project_id: str, session_id: str,
                            explicit: str | None = None) -> str:
        """Best-effort provider key for ``llm_error`` attribution (spec 063 §4).

        Order: what the caller knows (start failures still hold the config) →
        the running handle's config snapshot → ``"unknown"``, the same
        fallback ``rollup.py`` uses for tokens when the provider is
        unresolved at failure time.
        """
        if explicit:
            return str(explicit)
        try:
            handle = self._handles.get(make_session_key(project_id, session_id))
            provider = (getattr(handle, "config_snapshot", None) or {}).get("provider")
            if provider:
                return str(provider)
        except Exception:
            pass
        return "unknown"

    def _record_loop_error(self, project_id: str, session_id: str,
                           exc: BaseException,
                           provider: str | None = None) -> None:
        """Surface a loop/start failure: log with traceback, record a
        classified terminal event, and broadcast agent.status error with the
        stable ``error_code`` so the frontend can show an actionable message
        (previously the reason string was broadcast but dropped by the UI).
        """
        code, message = classify_llm_error(exc)
        logger.error(
            "loop task raised for %s/%s: %s: %s",
            project_id, session_id, type(exc).__name__, exc,
            exc_info=exc,
        )
        # Persist the structured code (spec 046 §4): local-only debugging value,
        # so it spools even when the telemetry toggle is off (Q2). Code enum
        # only — never the message, which can carry paths/model names. The
        # provider enum rides along (spec 063 §4) so an error can be attributed
        # to a vendor; provider names already travel in tokens_by_provider.
        from agent_os import telemetry

        telemetry.emit(
            "llm_error",
            {
                "error_code": code,
                "provider": self._provider_for_error(project_id, session_id, provider),
            },
            always_spool=True,
        )
        self._set_last_terminal_event(
            project_id, session_id, "error", details=message, error_code=code,
        )
        self._broadcast(project_id, {
            "type": "agent.status",
            "project_id": project_id,
            "status": "error",
            "reason": message,
            "error_code": code,
            "source": "management",
        }, session_id=session_id)

    def _mark_turn_start(self, sk: SessionKey, *, fresh: bool = False) -> None:
        """Spec 222 §5.6: a run began in this session. A resume (after an
        approval) keeps the turn's first start; a ``fresh`` start (a new
        handle) never inherits one."""
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        if fresh:
            self._turn_starts_map()[sk] = now
        else:
            self._turn_starts_map().setdefault(sk, now)

    def _turn_starts_map(self) -> dict:
        # Test doubles built without __init__ get theirs on first use.
        return self.__dict__.setdefault("_turn_started_at", {})

    def turn_starts(self, project_id: str) -> dict[str, str]:
        """``{session_id: ISO start}`` of Orbital's runs in flight in this
        project (spec 222 §5.6)."""
        return {sid: at for (pid, sid), at in self._turn_starts_map().items()
                if pid == project_id}

    def _clear_last_terminal_event(self, project_id: str,
                                   session_id: str) -> None:
        """Remove the last_terminal_event for a session (no-op if absent)."""
        self._last_terminal_events.pop(
            make_session_key(project_id, session_id), None,
        )

    def get_last_terminal_event(self, project_id: str, *,
                                 session_id: str | None = None) -> dict | None:
        """Return the recorded terminal event, or None if none recorded."""
        session_id = self._sid_read(project_id, session_id)
        return self._last_terminal_events.get(
            make_session_key(project_id, session_id),
        )

    def _broadcast_new_session_terminal_event(self, project_id: str, *,
                                                session_id: str | None = None) -> None:
        """Test helper: record a `new_session` terminal event without
        invoking the full `new_session()` rotation path. Production code
        records this inside `new_session()` directly; this accessor exists
        so unit tests can target the recording behavior in isolation.
        """
        session_id = self._resolve_session_id(session_id)
        self._set_last_terminal_event(
            project_id, session_id, "new_session",
        )

    def get_run_status(self, project_id: str, *,
                       session_id: str | None = None) -> str:
        """Return the current runtime status for a session.

        Returns one of: 'running', 'pending_approval', 'waiting', 'idle',
        'error'. A session that was stopped reads as 'idle' — being stopped
        is not a distinct runtime state, just "not running right now". The
        historical fact that it was stopped lives in last_terminal_event.

        ``session_id`` selects the chat session. When omitted (``None``) the
        PROJECT aggregate is returned (spec 155 §5.2): ``running`` if any
        session is running, else ``waiting``, else ``pending_approval``, else
        ``idle``. An explicit ``session_id`` targets exactly that session.
        """
        if session_id is None:
            live = {
                self.get_run_status(project_id, session_id=sid)
                for sid in self.live_session_ids(project_id)
            }
            for status in ("running", "waiting", "pending_approval"):
                if status in live:
                    return status
            return "idle"
        session_id = self._resolve_session_id(session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return "idle"
        if handle.session.is_stopped():
            return "idle"
        # Check approval pause BEFORE task.done() — during approval the
        # task is still alive (blocked inside the interceptor's wait).
        if handle.session._paused_for_approval:
            return "pending_approval"
        if handle.task is not None and not handle.task.done():
            return "running"
        # Check for sub-agents
        poll_task = self._idle_poll_tasks.get(make_session_key(project_id, session_id))
        if poll_task is not None and not poll_task.done():
            return "waiting"
        return "idle"

    def update_autonomy(self, project_id: str, preset, *,
                        session_id: str | None = None) -> bool:
        """Push a new autonomy preset to a running agent's interceptor.

        Returns True if the running agent was updated, False if no agent
        is running (disk-only update is sufficient in that case).

        ``session_id`` selects one chat session. Omitted, EVERY live session
        of the project is updated: autonomy is a project setting, and a
        session left on the old preset kept running hands-off after the user
        switched the project to 需确认 (bench 2026-10-19).
        """
        if session_id is not None:
            keys = [make_session_key(project_id, self._sid_read(project_id, session_id))]
        else:
            keys = [key for key in list(self._handles) if key[0] == project_id]
        updated = False
        for key in keys:
            handle = self._handles.get(key)
            if handle is None:
                continue
            handle.interceptor.update_preset(preset)
            handle.session.append_system(
                f"[autonomy changed to {preset.value}]"
            )
            # Workers keep their own permission modes (2026-12-09): the
            # project's autonomy governs this management agent only.
            updated = True
        return updated

    def _apply_network_rules(self, project_id: str) -> None:
        """Rebuild and push this project's NetworkRules (defaults + TOFU
        grants). Safe with no provider (dev/null) and unknown projects.

        Called at handle creation (so the management agent's own proxy sees
        project grants, not just bare defaults) and from the projects PUT
        route whenever ``approved_domains`` changes, so a live proxy is
        rebuilt without waiting for the next agent start.
        """
        if self._platform_provider is None:
            return
        from agent_os.daemon_v2.network_rules_builder import build_network_rules
        project = self._project_store.get_project(project_id) or {}
        if not safe_mode_enabled(project):
            # Spec 117 §3.5: an open project has no proxy to configure; its
            # approved domains stay on disk untouched for when safe mode
            # comes back.
            return
        approved = (
            project.get("approved_domains")
            if isinstance(project, dict)
            else getattr(project, "approved_domains", None)
        )
        try:
            self._platform_provider.configure_network(
                project_id, build_network_rules(approved)
            )
        except RuntimeError:
            logger.warning(
                "network rules push failed for %s", project_id, exc_info=True,
            )

    def _refresh_prompt_safe_mode(self, project_id: str) -> None:
        """Spec 117 D3 — re-stamp ``safe_mode`` on every live session's base
        prompt context for this project (the context is built once at agent
        start; the switch can flip mid-session, e.g. ``disable_safe_mode``)."""
        safe_mode = self._project_safe_mode(project_id)
        for (pid, _sid), handle in list(self._handles.items()):
            if pid != project_id:
                continue
            cm = getattr(handle, "context_manager", None)
            base = getattr(cm, "_base_ctx", None)
            if not isinstance(base, PromptContext):
                continue
            if base.safe_mode != safe_mode:
                cm._base_ctx = dataclasses.replace(base, safe_mode=safe_mode)

    async def on_safe_mode_changed(self, project_id: str) -> None:
        """Spec 117 §3.5 — apply a safe-mode flip to the live network setup.

        Flipped to OPEN: tear the project's proxy and rules down. Flipped to
        SAFE: rebuild the rules from the kept ``approved_domains`` so the next
        sandboxed command sees them. Called by the projects PUT route and by
        the ``disable_safe_mode`` answer on the approval card. The shell and
        read tools need nothing: they read the switch per call. The live
        sessions' prompt context is refreshed so the FOCUS rule (D3) matches
        the new mode on the next LLM call.
        """
        self._refresh_prompt_safe_mode(project_id)
        if self._platform_provider is None:
            return
        if self._project_safe_mode(project_id):
            self._apply_network_rules(project_id)
            return
        clear = getattr(self._platform_provider, "clear_network", None)
        if not callable(clear):
            return
        try:
            result = clear(project_id)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.warning("network teardown failed for %s", project_id, exc_info=True)

    # ── Spec 117 D5/D6 — running a command outside the sandbox ──────────

    async def _run_unsandboxed_command(self, project_id: str, command: str,
                                       session_id: str | None = None) -> str:
        """Run ``command`` through the shell tool's open path (``_execute_unsandboxed``)
        in the session's working folder (the project's workspace unless the
        session works in a worktree) and return the tool's content."""
        from agent_os.agent.tools.shell import ShellTool
        project = self._project_store.get_project(project_id) or {}
        workspace = project.get("workspace") or ""
        cwd = self.session_working_dir(project_id, session_id) if session_id else workspace
        tool = ShellTool(workspace=workspace, os_type=detect_os(),
                         cwd=cwd if cwd != workspace else None)
        meta = tool._detect_network(command)
        result = await asyncio.to_thread(tool._execute_unsandboxed, command, meta)
        content = result.content
        return content if isinstance(content, str) else json.dumps(content)

    async def _apply_unsandboxed_decision(self, project_id: str, command: str,
                                          decision: str) -> None:
        """Persist what ``always`` / ``disable_safe_mode`` mean before the run."""
        from agent_os.agent.tools.shell import ShellTool
        if decision == "always":
            exe = ShellTool.executable_of(command)
            if exe:
                allowed = self._project_unsandboxed_executables(project_id)
                if exe not in allowed:
                    allowed.append(exe)
                    self._project_store.update_project(
                        project_id, {"unsandboxed_executables": allowed})
        elif decision == "disable_safe_mode":
            self._project_store.update_project(project_id, {"safe_mode": False})
            await self.on_safe_mode_changed(project_id)

    @staticmethod
    def _unsandboxed_run_row(command: str, output: str, decision: str,
                             pending_id: str | None = None, *,
                             parked: bool = False) -> tuple[str, dict]:
        """The terminal system row for a command run outside the sandbox.

        Worded so the model trusts it: a live run read the old "The user
        allowed once" line as "a system notice, not from you in your own
        words" and refused to repeat the output or continue. The row states
        that it records the user's OWN decision on the approval card in the
        Orbital UI, that the output is the user's, and to continue. The
        ``[Unsandboxed run]`` prefix and the meta are load-bearing — keep them.
        """
        choice = {
            "once": "\"Allow once\"",
            "always": "\"Always allow\" for this executable in this project",
            "disable_safe_mode": "to turn safe mode off for this project",
        }.get(decision, f"\"{decision}\"")
        # ``parked`` (D6): answered later from Project Settings, not the card.
        where = ("on the pending request in Project Settings → Safe mode in the "
                 "Orbital UI" if parked else "on the approval card in the Orbital UI")
        content = (
            f"[Unsandboxed run] This records the user's own decision: the user "
            f"chose {choice} {where}, so the "
            f"command you ran (which the sandbox had blocked) was run again "
            f"outside the sandbox, with the user's permission. The output below "
            f"is the user's to see — show or quote it to them as the task needs, "
            f"and continue the task using it.\n$ {command}\n{output}"
        )
        meta = {"event": "unsandboxed_run", "decision": decision, "command": command}
        if pending_id:
            meta["pending_id"] = pending_id
        return content, meta

    async def _resolve_unsandboxed_run(self, project_id: str, session_id: str | None,
                                       handle, pending: dict, decision: str) -> None:
        """Answer an ``unsandboxed_run`` card (D5): record the decision, run
        the stored command open, append the result as a terminal row to the
        paused session. The caller resumes the loop."""
        command = str(pending.get("command") or pending.get("tool_args", {}).get("command") or "")
        if decision not in UNSANDBOXED_RUN_DECISIONS:
            decision = "once"
        await self._apply_unsandboxed_decision(project_id, command, decision)
        try:
            output = await self._run_unsandboxed_command(project_id, command, session_id)
        except Exception as exc:  # the row must land even if the run blew up
            logger.warning("unsandboxed run failed for %s", project_id, exc_info=True)
            output = f"Error running the command: {exc}"
        content, meta = self._unsandboxed_run_row(
            command, output, decision, pending.get("tool_call_id"))
        handle.session.append({
            "role": "system",
            "content": content,
            "source": "daemon",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "_meta": meta,
        })

    async def resolve_parked_unsandboxed_run(self, project_id: str, run_id: str,
                                             decision: str) -> dict:
        """Spec 117 D6 — answer a hands-off ask from project settings.

        ``deny`` drops it; ``once`` / ``always`` / ``disable_safe_mode``
        record the decision, run the stored command through the open path
        and inject the result as a terminal event into the stored session
        (hydrating it from disk if idle). Returns the updated project row.
        Raises ``KeyError`` when no parked run has ``run_id``.
        """
        project = self._project_store.get_project(project_id)
        if project is None:
            raise KeyError(project_id)
        parked = list(project.get("pending_unsandboxed_runs") or [])
        entry = next((r for r in parked if r.get("id") == run_id), None)
        if entry is None:
            raise KeyError(run_id)
        remaining = [r for r in parked if r.get("id") != run_id]
        self._project_store.update_project(
            project_id, {"pending_unsandboxed_runs": remaining})
        if decision == "deny":
            return self._project_store.get_project(project_id) or {}
        command = str(entry.get("command") or "")
        await self._apply_unsandboxed_decision(project_id, command, decision)
        try:
            output = await self._run_unsandboxed_command(
                project_id, command, entry.get("session_id") or None)
        except Exception as exc:
            logger.warning("parked unsandboxed run failed for %s", project_id, exc_info=True)
            output = f"Error running the command: {exc}"
        content, meta = self._unsandboxed_run_row(
            command, output, decision, run_id, parked=True)
        target = entry.get("session_id")
        if target:
            status = await self.inject_system_message(
                project_id, content, session_id=target, meta=meta)
            logger.info("parked unsandboxed run %s delivered to %s/%s: %s",
                        run_id, project_id, target, status)
        else:
            logger.info("parked unsandboxed run %s had no session; output kept "
                        "in the route response only", run_id)
        result = dict(self._project_store.get_project(project_id) or {})
        result["run_output"] = output
        return result

    async def _park_unsandboxed_run(self, project_id: str, session_id: str | None,
                                    handle, tool_call_id: str, pending: dict) -> None:
        """D6: the hands-off timer fired — deny for the run, keep the ask."""
        command = str(pending.get("command") or "")
        project = self._project_store.get_project(project_id) or {}
        parked = list(project.get("pending_unsandboxed_runs") or [])
        if all(r.get("command") != command for r in parked):
            parked.append({
                "id": f"ur_{uuid4().hex[:12]}",
                "command": command,
                "reason": str(pending.get("reason") or ""),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "session_id": session_id,
            })
            self._project_store.update_project(
                project_id, {"pending_unsandboxed_runs": parked})
        handle.interceptor.remove_pending(tool_call_id)
        self._broadcast(project_id, {
            "type": "approval.resolved",
            "project_id": project_id,
            "tool_call_id": tool_call_id,
            "resolution": "denied",
            "auto_denied": True,
        }, session_id=session_id)
        # A system row, never a tool result: the pending id is synthetic and
        # the shell call already has its result.
        handle.session.append_system(
            f"Denied for this run: the user was unavailable to allow "
            f"`{command}` outside the sandbox within "
            f"{self._approval_timeout_label()}. The request remains pending in "
            f"Project Settings → Safe mode — it may be allowed for future runs. "
            f"Complete what you can and note the gap."
        )
        handle.session._paused_for_approval = False
        handle.session.resume()
        self._broadcast_blocked_count()
        await self._start_loop(project_id, session_id=session_id)

    @staticmethod
    def _approval_timeout_label() -> str:
        from agent_os.daemon_v2 import autonomy
        seconds = int(autonomy.NETWORK_APPROVAL_TIMEOUT_S)
        return f"{seconds // 60} minutes" if seconds >= 60 else f"{seconds} seconds"

    # ── Hands-off network-approval auto-deny timer ──────────────────────
    #
    # There is no in-process blocking wait for an approval decision: when
    # the loop intercepts a tool call it exits entirely (`_paused_for_approval
    # = True`, task done) and resolution happens later via a separate
    # approve()/deny() call. A hands-off run must still not hang forever on
    # an unanswered request_network_access ask, so a background timer is
    # scheduled the moment such a pause is observed (`_on_loop_done`) and
    # cancelled by every path that can resolve the same tool_call_id first
    # (approve, deny, inject-dismiss, cancel-dismiss, stop teardown).
    # `_network_approval_timers` is keyed by tool_call_id — the same
    # identity `interceptor._pending_approvals` uses.

    def _maybe_schedule_network_approval_timeout(
        self, project_id: str, session_id: str | None,
        tool_call_id: str, tool_name: str, preset,
        kind: str | None = None,
    ) -> None:
        """Start the auto-deny timer iff this is a hands-off network ask —
        or, spec 117 D6, a hands-off ``unsandboxed_run`` ask (same timeout,
        same "deny for the run, keep the request" rule).

        Idempotent: a tool_call_id that already has a live timer is left
        alone (guards against ``_on_loop_done`` somehow observing the same
        still-pending entry twice).
        """
        from agent_os.agent.prompt_builder import Autonomy

        if preset != Autonomy.HANDS_OFF:
            return
        if tool_name != "request_network_access" and kind != UNSANDBOXED_RUN_KIND:
            return
        if tool_call_id in self._network_approval_timers:
            return
        self._network_approval_timers[tool_call_id] = asyncio.ensure_future(
            self._network_approval_timeout(project_id, session_id, tool_call_id)
        )

    def _cancel_network_approval_timer(self, tool_call_id: str) -> None:
        """Cancel and forget a scheduled auto-deny timer, if one exists.

        Safe to call unconditionally from every approval-resolution path —
        a tool_call_id that never got a timer (wrong tool/preset, or the
        timer already fired) is simply a no-op.
        """
        task = self._network_approval_timers.pop(tool_call_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def _network_approval_timeout(self, project_id: str,
                                         session_id: str | None,
                                         tool_call_id: str) -> None:
        """Sleep for the configured timeout, then auto-deny if still pending.

        Reads the timeout through the ``autonomy`` module (not a from-import)
        so tests can monkeypatch ``autonomy.NETWORK_APPROVAL_TIMEOUT_S`` at
        call time. Cancellation (via ``_cancel_network_approval_timer``)
        raises ``CancelledError`` out of the ``sleep`` — the effects below
        never run, which is the whole point.
        """
        from agent_os.daemon_v2 import autonomy
        await asyncio.sleep(autonomy.NETWORK_APPROVAL_TIMEOUT_S)
        await self._fire_network_approval_timeout(
            project_id, session_id, tool_call_id,
        )

    async def _fire_network_approval_timeout(self, project_id: str,
                                              session_id: str | None,
                                              tool_call_id: str) -> None:
        """Apply the auto-deny effects for an expired network approval.

        Race-safe: re-checks the approval is still pending (another path
        may have resolved it between scheduling and firing) and no-ops if
        the handle is gone. Mirrors ``deny()``'s tail exactly (clear pause,
        resume, broadcast blocked count, restart the loop) so the turn is
        never stranded.
        """
        self._network_approval_timers.pop(tool_call_id, None)

        sk = make_session_key(project_id, session_id)
        handle = self._handles.get(sk)
        if handle is None or handle.interceptor is None:
            return
        pending = handle.interceptor.get_pending(tool_call_id)
        if pending is None:
            return  # already resolved via approve/deny/dismiss
        if pending.get("kind") == UNSANDBOXED_RUN_KIND:
            await self._park_unsandboxed_run(
                project_id, session_id, handle, tool_call_id, pending)
            return
        if handle.session.has_result_for(tool_call_id):
            handle.interceptor.remove_pending(tool_call_id)
            return

        tool_args = pending.get("tool_args", {})
        raw_domain = str(tool_args.get("domain", ""))

        # Normalize before persisting: a raw URL/port-suffixed string surviving
        # into pending_domain_requests would later be copied verbatim into
        # approved_domains on approval, where the proxy's exact-host/``*.``
        # matcher can never match it — a grant that visibly succeeds but does
        # nothing. Ungrantable garbage is skipped entirely rather than parked
        # unrepairable in Settings; the raw string still names itself below.
        from agent_os.daemon_v2.network_rules_builder import normalize_domain
        normalized_domain = normalize_domain(raw_domain)

        if normalized_domain is not None:
            project = self._project_store.get_project(project_id) or {}
            pending_reqs = list(
                (project.get("pending_domain_requests")
                 if isinstance(project, dict)
                 else getattr(project, "pending_domain_requests", None)) or []
            )
            if all(r.get("domain") != normalized_domain for r in pending_reqs):
                pending_reqs.append({
                    "domain": normalized_domain,
                    "reason": str(tool_args.get("reason", "")),
                    "requested_at": datetime.now(timezone.utc).isoformat(),
                })
                self._project_store.update_project(
                    project_id, {"pending_domain_requests": pending_reqs}
                )

        handle.interceptor.remove_pending(tool_call_id)

        self._broadcast(project_id, {
            "type": "approval.resolved",
            "project_id": project_id,
            "tool_call_id": tool_call_id,
            "resolution": "denied",
            "auto_denied": True,
        }, session_id=session_id)

        tool_result_text = (
            f"Denied for this run: the user was unavailable to approve "
            f"'{raw_domain}' within 3 minutes. The request remains pending in "
            f"Project Settings → Network — it may be granted for future "
            f"runs. Complete what you can and note the gap."
        )
        handle.session.append_tool_result(tool_call_id, tool_result_text)

        handle.session._paused_for_approval = False
        handle.session.resume()
        self._broadcast_blocked_count()
        await self._start_loop(project_id, session_id=session_id)

    def get_pending_approval(self, project_id: str, *,
                             session_id: str | None = None) -> dict | None:
        """Return the pending approval payload for a session, or None.

        Used by the REST recovery endpoint so mobile clients can fetch
        approval card data when they miss the WebSocket event.

        ``session_id`` selects the chat session; defaults to the
        single-loop default session.
        """
        session_id = self._sid_read(project_id, session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return None
        if not handle.session._paused_for_approval:
            return None
        # Return the first (and typically only) pending approval
        for tool_call_id, data in handle.interceptor._pending_approvals.items():
            return dict(data)
        return None

    async def approve(self, project_id: str, tool_call_id: str,
                      reply_text: str | None = None, *,
                      approve_all: bool = False,
                      session_id: str | None = None,
                      response_payload: str | None = None) -> None:
        """Approve a pending tool call and execute it.

        ``session_id`` selects the chat session; defaults to the
        single-loop default session. ``response_payload`` carries the
        card's answer for an ``unsandboxed_run`` pending (spec 117 D5):
        ``once`` (default) | ``always`` | ``disable_safe_mode``.
        """
        session_id = self._sid_read(project_id, session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            raise KeyError(f"No active session for project '{project_id}'")
        handle.last_activity = time.time()  # user interaction — defer eviction

        # Wait for previous loop task
        if handle.task is not None and not handle.task.done():
            try:
                await asyncio.wait_for(asyncio.shield(handle.task), timeout=5.0)
            except (asyncio.TimeoutError, Exception):
                pass

        pending = handle.interceptor.get_pending(tool_call_id)
        if pending is None:
            raise KeyError(f"No pending approval for tool_call_id '{tool_call_id}'")

        # This resolution beats any hands-off auto-deny timer scheduled for
        # this tool_call_id — cancel it so it can't double-fire later.
        self._cancel_network_approval_timer(tool_call_id)

        is_unsandboxed_run = pending.get("kind") == UNSANDBOXED_RUN_KIND

        # Guard: don't append a second result if one already exists. (An
        # unsandboxed_run pending has a synthetic id that never had a tool
        # call, so the guard does not apply to it.)
        if not is_unsandboxed_run and handle.session.has_result_for(tool_call_id):
            handle.interceptor.remove_pending(tool_call_id)
            handle.session.resume()
            await self._start_loop(project_id, session_id=session_id)
            return

        handle.interceptor.record_approval(pending["tool_name"], pending["tool_args"])
        self._record_approval_decision(
            project_id, pending["tool_name"], pending["tool_args"], "approved",
            session_id=session_id,
        )

        if approve_all:
            handle.interceptor.activate_bypass_all()

        # Set when the approved call's result raised an unsandboxed_run card.
        card_pending_id: str | None = None

        if is_unsandboxed_run:
            # Spec 117 D5 — the three answers; the result is a terminal row.
            decision = (response_payload or "once").strip().lower()
            await self._resolve_unsandboxed_run(
                project_id, session_id, handle, pending, decision)
        # For request_access tools, grant folder access via platform provider
        elif pending["tool_name"] == "request_access" and self._platform_provider is not None:
            tool_args = pending["tool_args"]
            path = tool_args.get("path", "")
            access_type = tool_args.get("access_type", "read")
            mode = "read_only" if access_type == "read" else "read_write"
            # Scope the grant to the requesting project's own workspace so the
            # newly-granted portal appears only in this project's profile
            # (Spec 12 §2b) — never in a sibling project's sandbox.
            workspace = handle.config_snapshot.get("workspace", "")
            # Off the event loop (feedback row 4): icacls over a big folder.
            result = await asyncio.to_thread(
                self._platform_provider.grant_folder_access,
                path, mode, scope=os.path.realpath(workspace),
            )
            if result.success:
                handle.session.append_tool_result(
                    tool_call_id,
                    json.dumps({"status": "granted", "path": path, "mode": mode}),
                )
            else:
                handle.session.append_tool_result(
                    tool_call_id,
                    json.dumps({"status": "error", "path": path, "error": result.error}),
                )
        elif pending["tool_name"] == "request_network_access":
            # Approving a domain request is a permanent, project-wide grant
            # (TOFU): persist to approved_domains, drop the matching pending
            # request, and rebuild the live proxy rules so a retry succeeds
            # without restarting the agent.
            from agent_os.daemon_v2.network_rules_builder import normalize_domain
            tool_args = pending["tool_args"]
            raw_domain = tool_args.get("domain", "")
            domain = normalize_domain(str(raw_domain))
            if domain is None:
                handle.session.append_tool_result(
                    tool_call_id,
                    f"Error: '{raw_domain}' is not a grantable "
                    f"domain (bare registrable domains only — no IPs, "
                    f"wildcards, or paths).",
                )
            else:
                project = self._project_store.get_project(project_id) or {}
                approved = list(
                    (project.get("approved_domains") if isinstance(project, dict)
                     else getattr(project, "approved_domains", None)) or []
                )
                if domain not in approved:
                    approved.append(domain)
                pending_reqs = [
                    r for r in (
                        (project.get("pending_domain_requests") if isinstance(project, dict)
                         else getattr(project, "pending_domain_requests", None)) or []
                    )
                    if r.get("domain") != domain
                ]
                self._project_store.update_project(project_id, {
                    "approved_domains": approved,
                    "pending_domain_requests": pending_reqs,
                })
                self._apply_network_rules(project_id)
                handle.session.append_tool_result(
                    tool_call_id,
                    f"Approved: {domain} is now on this project's allowlist. "
                    f"Retry the command.",
                )
        else:
            # Execute the approved tool call (async-aware)
            try:
                with handle.loop.running_approved_call(
                        pending["tool_name"], pending["tool_args"]):
                    if handle.registry.is_async(pending["tool_name"]):
                        result = await handle.registry.execute_async(
                            pending["tool_name"],
                            pending["tool_args"],
                        )
                    else:
                        result = await asyncio.to_thread(
                            handle.registry.execute,
                            pending["tool_name"],
                            pending["tool_args"],
                        )
                handle.session.append_tool_result(
                    tool_call_id, result.content, meta=result.meta
                )
                # Spec 117 D4 — the same post-execution check the loop's
                # tool-result path runs (one shared helper): an approved
                # safe-mode shell call the sandbox blocked raises the
                # unsandboxed_run card. The queue-run exclusion reads the
                # live loop's _queue_state, exactly as the loop does.
                card_pending_id = maybe_raise_unsandboxed_run(
                    handle.interceptor,
                    {"id": tool_call_id, "name": pending["tool_name"],
                     "arguments": pending["tool_args"]},
                    result,
                    handle.session.recent_activity,
                    queue_state=getattr(handle.loop, "_queue_state", "chat"),
                )
            except Exception as e:
                handle.session.append_tool_result(
                    tool_call_id, f"Error executing tool: {e}"
                )

        handle.interceptor.remove_pending(tool_call_id)

        # Append user guidance if reply_text was provided with the approval
        if reply_text:
            handle.session.append({
                "role": "user",
                "content": f"[User guidance on approved tool call]: {reply_text}",
                "source": "user",
            })

        if card_pending_id:
            # The approved call raised a fresh unsandboxed_run card: stay
            # paused on it and do NOT restart the loop — exactly what the
            # loop's own pause + _on_loop_done do. The loop resumes when the
            # user answers the card (the is_unsandboxed_run branch above).
            handle.session._paused_for_approval = True
            handle.session.pause()
            new_pending = handle.interceptor.get_pending(card_pending_id) or {}
            self._maybe_schedule_network_approval_timeout(
                project_id, session_id, card_pending_id,
                new_pending.get("tool_name", ""),
                getattr(handle.interceptor, "_preset", None),
                kind=new_pending.get("kind"),
            )
            self._broadcast(project_id, {
                "type": "agent.status",
                "project_id": project_id,
                "status": "pending_approval",
                "source": "management",
            }, session_id=session_id)
            self._broadcast_blocked_count()
            return

        # Approval is resolved — clear the pause flag so the blocked-count
        # broadcast sees zero pending for this session. loop.run() also clears
        # it on entry, but we clear early so the count is accurate immediately.
        handle.session._paused_for_approval = False
        handle.session.resume()
        self._broadcast_blocked_count()
        await self._start_loop(project_id, session_id=session_id)

    async def deny(self, project_id: str, tool_call_id: str, reason: str, *,
                   session_id: str | None = None,
                   feedback: str | None = None) -> None:
        """Deny a pending tool call.

        ``feedback``: what the user wants changed in a new request to a
        person before it is sent (spec 226); ignored for every other tool.

        ``session_id`` selects the chat session; defaults to the
        single-loop default session.

        Raises ``KeyError`` when this agent does not hold ``tool_call_id``.
        """
        session_id = self._sid_read(project_id, session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            raise KeyError(f"No active session for project '{project_id}'")
        handle.last_activity = time.time()  # user interaction — defer eviction

        # Wait for previous loop task
        if handle.task is not None and not handle.task.done():
            try:
                await asyncio.wait_for(asyncio.shield(handle.task), timeout=5.0)
            except (asyncio.TimeoutError, Exception):
                pass

        # Not this agent's card (a worker's in the same session, or already
        # answered): refuse it like approve() does, so the route goes on to
        # the worker that is waiting.
        pending = handle.interceptor.get_pending(tool_call_id)
        if pending is None:
            raise KeyError(f"No pending approval for tool_call_id '{tool_call_id}'")

        # This resolution beats any hands-off auto-deny timer scheduled for
        # this tool_call_id — cancel it so it can't double-fire later.
        self._cancel_network_approval_timer(tool_call_id)

        # Record denial in approval history
        self._record_approval_decision(
            project_id, pending["tool_name"], pending["tool_args"],
            "denied", deny_reason=reason,
            session_id=session_id,
        )

        if pending.get("kind") == UNSANDBOXED_RUN_KIND:
            # Spec 117: a synthetic pending — a system row, never an orphan
            # tool result the provider would reject.
            handle.session.append_system(
                f"DENIED by user: running `{pending.get('command', '')}` "
                f"outside the sandbox. Reason: {reason}"
            )
        # Guard: don't append a second result if one already exists
        elif not handle.session.has_result_for(tool_call_id):
            handle.session.append_tool_result(
                tool_call_id,
                person_tool.revise_text(feedback)
                if feedback and pending and pending.get("tool_name") == person_tool.NAME
                else f"DENIED by user. Reason: {reason}",
            )

        handle.interceptor.remove_pending(tool_call_id)
        # Denial resolves the approval — clear the pause flag early so the
        # blocked-count broadcast sees the correct count immediately.
        handle.session._paused_for_approval = False
        handle.session.resume()
        self._broadcast_blocked_count()
        await self._start_loop(project_id, session_id=session_id)

    async def new_session(self, project_id: str, *,
                          session_id: str | None = None) -> dict:
        """Pure-create: mint a fresh session id + uuid for this project.

        A session is a file on disk. ``new_session`` only brings a new session
        *into existence as an identity* — it writes no JSONL (creation is
        deferred to the first message), registers no handle, and takes NO
        action on any other session. It does not terminate a running loop,
        flush workspace state, stop sub-agents, or transfer the active-loop
        slot. The new session becomes real — handle, loop, JSONL — on the
        first inject under the returned ``session_id`` (``inject_message``
        Case 3 auto-starts it).

        The ``session_id`` kwarg is accepted for backward-compatible call
        sites but ignored: a new session always gets a fresh minted id.

        Returns ``{"status": "ok", "session_id", "session_uuid"}``. The
        ``session_id`` is the user-facing F1 chat id the frontend navigates
        to; ``session_uuid`` is the F2 JSONL stem the session will use once
        materialized.
        """
        # Seam 3 / decision D2: the canonical session identity is the uuid (the
        # JSONL filename stem). The F1 (`sess_…`) mint is retired — session_id
        # IS the uuid, no separate/vestigial F1. Uses the shared mint primitive
        # (also used by the lazy chat funnel) so there is one uuid source.
        new_session_uuid = self._mint_session_uuid(project_id)
        logger.info(
            "new_session(%s): minted uuid %s (uuid-only; F1 retired)",
            project_id, new_session_uuid,
        )
        # Telemetry's ``session_created`` + ``first_session`` ride the uuid
        # mint primitive (``_mint_session_uuid``), not this method — see the
        # note there (spec 063 §3 → spec 111 A3).
        #
        # ``pinned_target``: who the new session starts talking to (the
        # project's sticky pin, or the first worker on a keyless project).
        # Seeding only — nothing is written; the first inject (a targeted
        # send) materializes the session pinned to it. Off the loop: the
        # availability check may read the setup cache and the Keychain.
        try:
            pinned_target = await asyncio.to_thread(
                self.effective_pinned_target, project_id)
        except Exception:
            logger.warning("new_session(%s): pin seeding failed", project_id,
                           exc_info=True)
            pinned_target = None
        return {
            "status": "ok",
            "session_id": new_session_uuid,
            "session_uuid": new_session_uuid,
            "pinned_target": pinned_target,
        }

    async def cancel_message(self, project_id: str, *,
                             session_id: str | None = None) -> dict:
        """Interrupt current turn for session. Agent stays alive; session preserved.

        ``session_id`` selects the chat session; defaults to the
        single-loop default session.

        ``/cancel`` means "stop all work in this project": in every active
        state it also tears down sub-agents and the idle-poll via
        ``_stop_sub_agents`` (the handle and on-disk session always survive —
        everything stays resumable). Cases:
        - No handle → ``no_agent``.
        - Handle present, paused for approval (task done but
          ``_paused_for_approval`` True) → dismiss any pending approval,
          clear the flag, stop sub-agents, broadcast idle, return
          ``cancelled``. Mirrors inject Case 1b's approval-dismissal pattern.
        - Handle present, task done but sub-agents still working (idle-poll
          alive, the ``waiting`` state) → cancel the poll, stop sub-agents,
          write a cancellation marker, broadcast idle, return ``cancelled``.
        - Handle present, task running → call ``cancel_turn()``, stop
          sub-agents, broadcast idle, return ``cancelled``.
        - Handle present, task done, not paused, no sub-agents → ``idle``
          (legitimate no-op — there was nothing to cancel).
        """
        session_id = self._sid_read(project_id, session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return {"status": "no_agent"}
        if handle.task is None or handle.task.done():
            # Approval-pause path: the loop exited at the approval boundary
            # but the session's _paused_for_approval flag keeps it stuck
            # in pending_approval state. /cancel must clear it.
            if handle.session._paused_for_approval:
                # Dismiss any pending approvals (mirrors inject Case 1b at
                # _on_inject_paused). Single approval is the common case.
                if handle.interceptor is not None:
                    for tc_id, data in list(
                        handle.interceptor._pending_approvals.items()
                    ):
                        tool_name = data.get("tool_name", "unknown")
                        tool_args = data.get("tool_args", {})
                        if not handle.session.has_result_for(tc_id):
                            handle.session.append_tool_result(
                                tc_id,
                                "DISMISSED: User cancelled the session "
                                "while this approval was pending.",
                            )
                        self._record_approval_decision(
                            project_id,
                            tool_name,
                            tool_args,
                            "denied",
                            deny_reason=(
                                "User cancelled while approval was pending"
                            ),
                            session_id=session_id,
                        )
                        handle.interceptor.remove_pending(tc_id)
                        # This dismissal beats any hands-off auto-deny timer
                        # scheduled for this tool_call_id.
                        self._cancel_network_approval_timer(tc_id)
                # Clear the approval-pause flag and the legacy paused flag.
                handle.session._paused_for_approval = False
                handle.session.resume()
                # A management agent paused at approval could have spawned
                # sub-agents earlier in the turn that are still running.
                await self._stop_sub_agents(project_id, session_id=session_id)
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "idle",
                }, session_id=session_id)
                # Notify all clients that blocked count dropped.
                self._broadcast_blocked_count()
                return {"status": "cancelled"}

            # Waiting state: main loop exited but sub-agents are still working
            # (idle-poll alive). /cancel must stop them, not no-op.
            poll_task = self._idle_poll_tasks.get(make_session_key(project_id, session_id))
            has_poll = poll_task is not None and not poll_task.done()
            if has_poll:
                await self._stop_sub_agents(project_id, session_id=session_id)
                # Write the cancellation marker directly: the loop task is
                # already done, so loop._persist_cancellation_marker_inner
                # cannot run. Format matches loop.py's marker exactly so the
                # management agent reads a uniform cancellation on resume.
                handle.session.append({
                    "role": "system",
                    "content": "[cancelled by user]",
                    "source": "management",
                    "cancelled_by_user": True,
                })
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "idle",
                }, session_id=session_id)
                return {"status": "cancelled"}

            # Truly idle — nothing to cancel.
            return {"status": "idle"}

        # cancel_turn exceptions intentionally bubble: cancel_turn has its own
        # internal exception handling (see loop.py:782-787) for the cross-task
        # wait_for, so any exception escaping here indicates a real bug worth
        # surfacing as an HTTP 500.
        await handle.loop.cancel_turn()
        # Sub-agents spawned earlier in this turn keep running after the main
        # loop is interrupted — tear them down too. Idempotent: a no-op when
        # there are no sub-agents.
        await self._stop_sub_agents(project_id, session_id=session_id)
        # Broadcast after cancel_turn returns: the cancellation marker is
        # written synchronously inside cancel_turn before any await
        # (loop.py:779), so the JSONL is durable by the time we reach this
        # line. If cancel_turn is later refactored to defer the marker write,
        # this ordering assumption needs to be revisited.
        self._broadcast(project_id, {
            "type": "agent.status",
            "project_id": project_id,
            "status": "idle",
        }, session_id=session_id)
        return {"status": "cancelled"}

    async def _stop_sub_agents(self, project_id: str, *,
                               session_id: str | None = None) -> None:
        """Cancel idle-poll and stop all sub-agents for a project. Idempotent.

        Shared by ``stop_agent`` (full teardown) and ``cancel_message``
        (turn interrupt). ``_idle_poll_tasks`` is keyed by ``SessionKey`` so
        each session's poll task is tracked independently — the pop here
        targets only the calling session's poll.
        """
        session_id = self._resolve_session_id(session_id)
        # Cancel idle poll task if running
        poll_task = self._idle_poll_tasks.pop(make_session_key(project_id, session_id), None)
        if poll_task and not poll_task.done():
            poll_task.cancel()

        # Stop sub-agents with a budget that EXCEEDS the per-adapter kill
        # budget (Piece 3 Part E — the old 5.0s here vs ADAPTER_STOP_TIMEOUT
        # was the budget inversion that cancelled kills mid-flight into the
        # force-drop leak). Even on expiry nothing leaks: the teardown task
        # inside SubAgentManager.stop is shielded and runs to confirmed
        # death; this wait_for only stops WAITING.
        try:
            await asyncio.wait_for(
                self._sub_agent_manager.stop_all(project_id, session_id=session_id),
                timeout=self.SUB_AGENT_TEARDOWN_BUDGET,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "sub-agent stop_all wait budget exceeded for project %s "
                "(kills continue shielded in background)", project_id
            )

    async def stop_agent(self, project_id: str, *,
                         session_id: str | None = None,
                         keep_browser: bool = False) -> None:
        """Stop agent and clean up.

        ``session_id`` selects which chat session's loop to stop. Other
        sessions in the same project continue running. Defaults to the
        single-loop default session for back-compat.

        ``keep_browser`` leaves the project's browser pages open. The idle
        eviction sweep passes it (spec 078): the workspace panel's live view
        shows those pages, and the user expects the page they were looking
        at to survive the agent idling out. Pages are capped by the browser
        manager's LRU (10), so keeping them costs bounded RAM, not growth.
        An explicit stop still closes them.
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        handle = self._handles.get(sk)
        if handle is None:
            raise KeyError(f"No active session for project '{project_id}'")

        # Full teardown must not leave a hands-off auto-deny timer running
        # against a handle that's about to disappear.
        if handle.interceptor is not None:
            for tc_id in list(handle.interceptor._pending_approvals.keys()):
                self._cancel_network_approval_timer(tc_id)

        # The queue dispatcher is project-scoped: created at daemon startup,
        # torn down only at daemon shutdown or project deletion. It deliberately
        # SURVIVES agent stop — it is the entity responsible for (re)starting
        # agents, so it must outlive any individual agent. (Previously this
        # popped + shut down the dispatcher here, which made an agentless queue
        # impossible and produced the "queue stuck RUNNING / 409 on stop" bugs.)
        # Teardown lives in shutdown() (daemon) and shutdown_dispatcher() (delete).

        # Cancel idle-poll + stop sub-agents (shared with cancel_message).
        await self._stop_sub_agents(project_id, session_id=session_id)

        # Close THIS session's browser pages (spec 155 §5.4: pages are per
        # session, so another running session keeps its tab). Not on idle
        # eviction — the live view keeps showing them; see ``keep_browser``.
        if self._browser_manager is not None and not keep_browser:
            try:
                await self._browser_manager.close_session_pages(project_id, session_id)
            except Exception:
                pass

        # Stop the project's platform sandbox process (and its network proxy)
        # only when no other session of the project is still live: those are
        # per project, and a parallel session may be mid-command (spec 155).
        if self._platform_provider is not None and not any(
                sid != session_id for sid in self.live_session_ids(project_id)):
            await self._platform_provider.stop_process(project_id)

        # terminate() interrupts any in-flight LLM stream and sets the stop
        # flag; the shield-wait below is the final reaper for the loop's
        # finally block.
        if handle.task is not None and not handle.task.done():
            await handle.loop.terminate()
            try:
                await asyncio.wait_for(asyncio.shield(handle.task), timeout=10.0)
            except asyncio.CancelledError:
                # The loop task ending *cancelled* surfaces here too (awaiting
                # a cancelled task raises): that is the stop succeeding, not
                # this caller being cancelled — only re-raise the latter.
                # (Spec 180: moving a running task answered 500 from this.)
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
            except (asyncio.TimeoutError, Exception):
                pass
        else:
            # Loop already done — preserve the legacy stop flag for any
            # downstream code that observes it.
            handle.session.stop()

        self._set_last_terminal_event(project_id, session_id, "stopped")
        self._broadcast(project_id, {
            "type": "agent.status",
            "project_id": project_id,
            "status": "idle",
            "source": "management",
        }, session_id=session_id)

        self._handles.pop(sk, None)

        # Allow system sleep again if no agents remain.
        self._allow_sleep_if_idle()

    async def stop_all_sessions(self, project_id: str) -> list[str]:
        """Stop every live session of the project (running, paused on an
        approval, or waiting on its workers) — project deletion (spec 155
        B12: several sessions can run at once, so stopping "the holder" left
        the others writing into a workspace being removed). Returns the ids
        stopped."""
        stopped: list[str] = []
        for sid in self.live_session_ids(project_id):
            try:
                await self.stop_agent(project_id, session_id=sid)
                stopped.append(sid)
            except KeyError:
                continue
        return stopped

    def _resolve_session_uuid_on_disk(self, project_id: str,
                                      identifier: str) -> tuple[str, str] | None:
        """Resolve an F1 or F2 identifier to ``(session_uuid, jsonl_path)``.

        Mirrors ``_find_session_uuid_on_disk`` (agents_v2): a direct
        ``{identifier}.jsonl`` match wins (uuid addressing — how the sidebar
        addresses disk-only sessions); otherwise scan each JSONL for a record
        whose F1 ``session_id`` matches. Returns ``None`` if nothing matches.
        """
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") if project else ""
        if not workspace:
            return None
        sessions_dir = ProjectPaths(workspace).sessions_dir
        if not os.path.isdir(sessions_dir):
            return None
        # Direct F2 match, else a head-only F1 scan with newest-mtime
        # preference — the shared resolver (spec 107).
        stem = resolve_session_uuid(sessions_dir, identifier)
        if stem is None:
            return None
        fpath = os.path.join(sessions_dir, f"{stem}.jsonl")
        if stem != identifier:
            # Seam 3 / decision D4: the F1-scan fallback is kept for
            # back-compat (a persisted F1/"default" id that isn't a filename)
            # but INSTRUMENTED so we can confirm it goes cold before deleting
            # it in a later pass.
            logger.info(
                "f1_scan_fallback fired: project=%s identifier=%s "
                "resolved_uuid=%s (legacy F1 addressing — should "
                "trend to zero post canonicalization)",
                project_id, identifier, stem,
            )
        return stem, fpath

    async def delete_session(self, project_id: str, session_id: str, *,
                             remove_worktree: bool = False) -> dict:
        """Delete a single session: remove its JSONL from disk.

        ``remove_worktree``: the user ticked "Also delete this worktree" —
        its Orbital-made worktree goes even with unfinished work (see
        ``remove_session_worktree(force=True)``). Off: the never-lose-work
        rule as before.

        Steps (TASK-session-naming-and-deletion.md PART 2):
          1. Resolve ``session_id`` (F1 or F2/uuid) to its JSONL path.
             Raises ``FileNotFoundError`` if no session matches → 404.
          2. If the session is currently running (run-status != idle) raise
             ``RuntimeError`` → 409. Idle handles are fine to delete.
          3. If a live handle exists for this session, tear it down like
             eviction (``stop_agent`` — which also cancels the idle-poll task
             and stops sub-agents) so no in-memory state outlives the file.
          4. ``os.remove`` the JSONL (meta line lives inside it — Option A).
          5. Return ``{"status": "deleted", "session_id": <identifier>}``.

        Workspace files the agent created are NOT touched — they belong to the
        project, not the session.
        """
        resolved = self._resolve_session_uuid_on_disk(project_id, session_id)
        if resolved is None:
            raise FileNotFoundError(
                f"No session '{session_id}' for project '{project_id}'"
            )
        session_uuid, jsonl_path = resolved

        # A worker still working in this session (open turn or live background
        # work) → refuse (409). The run-status check below only sees the
        # manager, which a pinned or queue dispatch never starts, and the
        # teardown after it would kill the worker mid-turn (spec 095 §8).
        if self._sub_agent_manager is not None:
            for sid in {session_id, session_uuid}:
                try:
                    active = self._sub_agent_manager.list_active(
                        project_id, session_id=sid)
                except Exception:
                    continue
                if any(a.get("status") != "idle" for a in active):
                    raise RuntimeError(
                        "Cannot delete a session while a sub-agent is working "
                        "in it. Stop it first."
                    )

        # Locate any live handle for this session. Both the F1 chat id and the
        # F2 uuid can address it, so match on either the handle's session_id
        # key OR the loaded session's session_uuid.
        handle_key = None
        for (pid, sid), handle in self._handles.items():
            if pid != project_id:
                continue
            if sid == session_id or getattr(
                handle.session, "session_uuid", None
            ) == session_uuid:
                handle_key = (pid, sid)
                break

        if handle_key is not None:
            _pid, sid = handle_key
            # Running / pending_approval / waiting → refuse (409). Only idle
            # sessions may be deleted; the caller must cancel first.
            if self.get_run_status(project_id, session_id=sid) != "idle":
                raise RuntimeError(
                    "Cannot delete a running session. Cancel it first."
                )
            # Idle handle: tear it down (cancels idle-poll, stops sub-agents,
            # pops the handle) before unlinking the file — same as eviction.
            try:
                await self.stop_agent(project_id, session_id=sid)
            except KeyError:
                pass

        # Session worktree: read before the log (which holds it) goes.
        from agent_os.agent.session import read_session_start
        worktree = (await asyncio.to_thread(read_session_start, jsonl_path) or {}).get("worktree")

        # Remove the JSONL from disk. The session_start meta (and thus the
        # name) lives inside the file and is deleted with it (Option A).
        try:
            os.remove(jsonl_path)
        except FileNotFoundError:
            pass
        # The whole-log copies its edits left behind go with it (spec 230).
        for copy in glob.glob(os.path.join(
                glob.escape(os.path.join(os.path.dirname(jsonl_path), REWOUND_DIRNAME)),
                f"{glob.escape(session_uuid)}.*.jsonl")):
            try:
                os.remove(copy)
            except OSError:
                logger.warning("delete_session(%s): could not remove %s",
                               project_id, copy, exc_info=True)
        cache = self.__dict__.get("_worktree_meta_cache")
        if cache:
            for key in ((project_id, session_id), (project_id, session_uuid)):
                cache.pop(key, None)
        # Deleting never loses work: an Orbital-made worktree goes only when
        # clean and merged or pushed (and no other session works in it).
        worktree_verdict = None
        if isinstance(worktree, dict) and worktree.get("orbital") is True:
            try:
                worktree_verdict = await asyncio.to_thread(
                    self.remove_session_worktree, project_id, worktree,
                    except_session=session_uuid, force=remove_worktree)
            except Exception:
                logger.warning("session worktree cleanup failed for %s/%s",
                               project_id, session_uuid, exc_info=True)
                worktree_verdict = "error"

        # Drop any recorded terminal event so a stale warning glyph can't
        # outlive the deleted session in a future re-list.
        for (pid, sid) in list(self._last_terminal_events.keys()):
            if pid == project_id and (sid == session_id):
                self._last_terminal_events.pop((pid, sid), None)

        logger.info(
            "delete_session(%s): removed session %s (uuid %s)",
            project_id, session_id, session_uuid,
        )
        result = {"status": "deleted", "session_id": session_id}
        if worktree_verdict is not None:
            result["worktree"] = worktree_verdict
        return result

    def _session_busy_for_fork(self, project_id: str, ids: set[str]) -> bool:
        """Spec 156 §5.3 step 2, per session (spec 155): the manager is live
        (running, paused on an approval, or waiting on its workers), or a
        worker has a turn open (``running``; a ``background-running`` worker
        has ended its turn and does not block an edit)."""
        for sid in ids:
            if self._session_live_status(project_id, sid) is not None:
                return True
        sam = self._sub_agent_manager
        if sam is not None:
            for sid in ids:
                try:
                    active = sam.list_active(project_id, session_id=sid)
                except Exception:
                    continue
                if any(a.get("status") == "running" for a in active):
                    return True
        return False

    async def fork_session(self, project_id: str, session_id: str, *,
                           at: str | None = None, name: str | None = None) -> dict:
        """Spec 156 §5.3 / 230 §5.3: a new session holding ``session_id``'s
        conversation up to (not including) its user message stamped ``at``,
        or all of it when ``at`` is None.

        The parent's log is read under its file lock and never written. The
        fork is a new file written whole (temp file + ``os.replace``): a
        fresh session_start (``name``, the parent's ``pinned_target``,
        ``forked_from``), the kept rows re-stamped with the fork's identity,
        and — for Claude Code threads whose cut can be found — the
        ``sub_agent_fork`` rows (§5.4). No resume record is copied. Nothing
        is sent.

        Raises ``FileNotFoundError`` (unknown session → 404),
        ``ForkSessionRunning`` (→ 409), ``ForkMessageNotFound`` (→ 404),
        ``ForkHeld`` (a request before Start → 400), ``FileLockError`` (→ 503).
        """
        from agent_os.agent.session import ForkHeld, ForkSessionRunning

        resolved = self._resolve_session_uuid_on_disk(project_id, session_id)
        if resolved is None:
            raise FileNotFoundError(
                f"No session '{session_id}' for project '{project_id}'")
        parent_uuid, parent_path = resolved
        if people.is_read_only(session_id) or people.is_read_only(parent_uuid):
            raise ForkHeld("request_not_started")
        if self._session_busy_for_fork(project_id, {session_id, parent_uuid}):
            raise ForkSessionRunning("session_running")
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") or ""

        def _read_locked():
            with session_lock(parent_path):
                return self._read_and_cut(project_id, parent_path, workspace, at)

        _text, cut, fork_rows = await asyncio.to_thread(
            retry_session_lock_sync, _read_locked)
        new_uuid = self._mint_session_uuid(project_id)
        parent_sid = (cut.start_meta or {}).get("session_id") or parent_uuid

        def _write():
            from agent_os.agent.session import (
                fork_session_lines, write_new_session_file,
            )
            lines = fork_session_lines(
                cut, session_uuid=new_uuid, name=name,
                parent_session_id=parent_sid, at=at, fork_rows=fork_rows)
            write_new_session_file(os.path.dirname(parent_path), new_uuid, lines)
            if fork_rows:
                try:
                    self._sub_agent_manager.carry_sent_views(
                        workspace, project_id, parent_uuid, new_uuid, fork_rows)
                except Exception:
                    logger.warning("fork: what %s was sent could not be carried "
                                   "over — it is sent whole again", parent_uuid,
                                   exc_info=True)

        await asyncio.to_thread(_write)
        # The cut row's target: a page from before spec 230 still edits by
        # forking and sends the message there.
        target = (cut.edited or {}).get("target")
        target = target if isinstance(target, str) and target else None
        logger.info(
            "fork_session(%s): %s at %s -> %s (%d rows kept, native forks: %s)",
            project_id, parent_uuid, at, new_uuid, len(cut.kept),
            [r["handle"] for r in fork_rows] or "none")
        return {"session_id": new_uuid, "session_uuid": new_uuid,
                "target": target, "name": name}

    def _read_and_cut(self, project_id: str, path: str, workspace: str,
                      at: str | None):
        """``(text, cut, claude fork rows)`` of a session log, for a fork and
        an edit in place. The caller holds the file lock; off the loop.

        ``cut.start_meta`` gets the Delegate only ``told`` of the cut chat:
        a cut can remove the off line and keep the on line before it."""
        from agent_os.agent.session import cut_for_fork
        # The same lenient decode Session.load uses (spec 141), so the cut
        # sees exactly the rows a reload would.
        text = read_text_lenient_raising(path)
        cut = cut_for_fork(text, at)
        fork_rows: list[dict] = []
        supervisor = (cut.start_meta or {}).get("supervisor")
        told = [MANAGER_SEAT] if says_on(
            r.get("content") for r in cut.kept if r.get("role") == "user") else []
        sam = self._sub_agent_manager
        if workspace and cut.threads and sam is not None and hasattr(
                sam, "claude_fork_rows"):
            try:
                rows = sam.claude_fork_rows(workspace, cut.threads, cut.after)
                if supervisor:
                    told += [r["handle"] for r in rows
                             if sam.native_fork_says_on(workspace, r)]
                fork_rows = rows
            except Exception:
                logger.warning("fork: native fork points of %s (%s) could not be "
                               "read — workers start fresh with the recap",
                               project_id, path, exc_info=True)
        if supervisor:
            cut.start_meta["supervisor"] = {
                **read_supervisor_state(supervisor), "told": told}
        return text, cut, fork_rows

    # ------------------------------------------------------------------
    # Spec 230: edit a sent message in place
    # ------------------------------------------------------------------

    def begin_send(self, project_id: str, session_id: str | None) -> None:
        """A user's send into this session is in flight, until ``end_send``.
        A send to a worker writes its row and then spends seconds starting the
        process, which nothing else shows as running."""
        if session_id:
            sends = self.__dict__.setdefault("_sends_in_flight", {})
            key = (project_id, session_id)
            sends[key] = sends.get(key, 0) + 1

    def end_send(self, project_id: str, session_id: str | None) -> None:
        sends = self.__dict__.get("_sends_in_flight") or {}
        key = (project_id, session_id)
        if sends.get(key, 0) > 1:
            sends[key] -= 1
        else:
            sends.pop(key, None)

    def _busy_for_rewind(self, project_id: str, ids: set[str]) -> bool:
        """What the user can see running in the session: the manager, a worker
        turn, background work, a message an agent update holds (spec 232: no
        worker runs then, and the cut would drop it). A pinned worker's hidden
        memory turn is not."""
        if any(self._session_live_status(project_id, k) is not None
               or make_session_key(project_id, k) in self._start_reservations()
               for k in ids):
            return True
        sam = self._sub_agent_manager
        return sam is not None and (
            bool(ids & set(sam.running_session_ids(project_id, published=True)))
            or any(sam.has_waiting_message(project_id, k) is True for k in ids))

    async def _unload_for_rewind(self, project_id: str, ids: set[str]) -> bool:
        """Cancel what would still act on the session, stop its workers and
        drop its manager handle. False when a stop was not confirmed."""
        held = self.__dict__.get("_session_tasks") or {}
        tasks = [t for k in ids for t in held.get((project_id, k), ())]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        confirmed = True
        for k in ids:
            if self._sub_agent_manager is not None and await self._sub_agent_manager.stop_all(
                    project_id, session_id=k):
                confirmed = False
            handle = self._handles.get(make_session_key(project_id, k))
            if handle is not None:
                await self.stop_agent(project_id, session_id=k, keep_browser=True)
                if handle.task is not None and not handle.task.done():
                    confirmed = False
        # A stopped hidden turn writes no closing row, so its marks would
        # stick to the worker's next real reply.
        for marks in (self._worker_memory_records, self._worker_goals_drafts):
            marks.difference_update(
                [m for m in marks if m[0] == project_id and m[1] in ids])
        for m in [m for m in self._worker_index_before
                  if m[0] == project_id and m[1] in ids]:
            del self._worker_index_before[m]
        return confirmed

    async def rewind_session(self, project_id: str, session_id: str, *,
                             at: str) -> dict:
        """Spec 230 §5.1: cut ``session_id`` itself before its user message
        stamped ``at``, so the edited message can be sent in its place.

        The session is taken out of memory, the whole log is copied to
        ``sessions/.rewound/``, and the log is replaced by its kept rows.
        Every native worker thread it had is retired: Claude Code forks its
        own at the cut, any other worker starts fresh with the recap. The
        message itself is NOT sent; the client sends it.

        Raises as ``fork_session``, plus ``ForkMessageNotEditable`` (→ 400).
        A 409 changes nothing in the log.
        """
        from agent_os.agent.session import (
            ForkSessionRunning, check_editable, cut_for_fork,
            replace_session_file, rewound_session_lines,
        )
        from agent_os.daemon_v2 import record_fork
        from agent_os.daemon_v2.session_move import _copy_add_only, utc_stamp

        resolved = self._resolve_session_uuid_on_disk(project_id, session_id)
        if resolved is None:
            raise FileNotFoundError(
                f"No session '{session_id}' for project '{project_id}'")
        stem, path = resolved
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") or ""

        def _check() -> dict:
            # Before anything is stopped: a message that is gone (edited in
            # another window) or not editable must not cost a warm worker.
            cut = cut_for_fork(read_text_lenient_raising(path), at)
            check_editable(cut.edited)
            return cut.start_meta or {}

        start = await asyncio.to_thread(_check)
        ids = {session_id, stem}
        if isinstance(start.get("session_id"), str) and start["session_id"]:
            ids.add(start["session_id"])

        # From here to the first await in one step: a send is counted
        # (refused), waits at the gate (delivered into the cut chat), or is
        # done (its turn is visible to the busy check).
        gates = self._move_gates()
        if any((project_id, k) in gates for k in ids):
            raise ForkSessionRunning("session_running")
        gate = {"event": asyncio.Event(), "gated": False, "dest": project_id}
        for k in ids:
            gates[(project_id, k)] = gate
        try:
            sends = self.__dict__.get("_sends_in_flight") or {}
            if (any((project_id, k) in sends for k in ids)
                    or self._busy_for_rewind(project_id, ids)):
                raise ForkSessionRunning("session_running")
            if not await self._unload_for_rewind(project_id, ids):
                logger.warning("rewind_session(%s): %s has a worker that did not "
                               "confirm its stop; nothing changed", project_id, stem)
                raise ForkSessionRunning("session_running")
            gate["gated"] = True  # no await between the stop and this line

            def _rewrite():
                with session_lock(path):
                    text, cut, fork_rows = self._read_and_cut(
                        project_id, path, workspace, at)
                    lines = rewound_session_lines(text, cut, fork_rows)
                    backup = os.path.join(os.path.dirname(path), REWOUND_DIRNAME,
                                          f"{stem}.{utc_stamp()}.jsonl")
                    if not _copy_add_only(path, backup):
                        raise FileExistsError(backup)
                    if self._sub_agent_manager is not None:
                        self._sub_agent_manager.cut_sent_views(
                            workspace, project_id, ids, cut.threads, fork_rows)
                    replace_session_file(path, lines)
                    return cut, fork_rows

            cut, fork_rows = await asyncio.to_thread(retry_session_lock_sync, _rewrite)
            # A "recorded through" marker on a removed turn has no anchor any
            # more: the next record would cover the whole chat again.
            for handle in {(r.get("_meta") or {}).get("handle") for r in cut.after
                           if isinstance(r.get("_meta"), dict)} - {None}:
                removed = {r["_meta"]["dispatch_id"]
                           for _pos, r in record_fork.dispatch_markers(cut.after, handle)}
                for k in ids:
                    if self._recorded_through(project_id, k, handle) in removed:
                        self._set_recorded_through(
                            project_id, k, handle,
                            record_fork.last_turn_dispatch(cut.kept, handle))
            from agent_os import telemetry
            telemetry.emit("message_edited")
            self._broadcast(project_id, {
                "type": "chat.rewound", "project_id": project_id,
                "session_id": session_id, "at": at,
            }, session_id=session_id)
        finally:
            for k in ids:
                gates.pop((project_id, k), None)
            gate["event"].set()
        target = cut.edited.get("target")
        logger.info(
            "rewind_session(%s): %s cut at %s (%d rows kept, native forks: %s)",
            project_id, stem, at, len(cut.kept),
            [r["handle"] for r in fork_rows] or "none")
        return {"session_id": session_id, "session_uuid": stem,
                "target": target if isinstance(target, str) and target else None}

    # ------------------------------------------------------------------
    # Spec 180: move a session to another project
    # ------------------------------------------------------------------

    def _move_gates(self) -> dict:
        """``(project_id, session id) -> gate`` for moves in flight. Lazily
        built so an AgentManager constructed without ``__init__`` (tests)
        still has one."""
        gates = getattr(self, "_moving", None)
        if gates is None:
            gates = self._moving = {}
        return gates

    async def move_redirect(self, project_id: str, session_id: str | None, *,
                            during_stop: bool = True) -> str | None:
        """The project a write addressed to ``(project_id, session_id)`` must
        go to instead, or None to write where it was addressed.

        While a move of that session is in flight the write waits for it and
        then goes wherever the session ended up (``during_stop=False``, the
        stop path's own rows, only waits once the copy has started). After a
        move, A has no log for the id but ``.moved/{stem}.to-{B}.*.jsonl``
        names B: the write goes to B."""
        if not session_id:
            return None
        gate = self._move_gates().get((project_id, session_id))
        if gate is not None and (during_stop or gate["gated"]):
            await gate["event"].wait()
            dest = gate.get("dest")
            return dest if dest and dest != project_id else None
        from agent_os.daemon_v2.session_move import moved_destination, safe_session_id
        if not safe_session_id(session_id) or self._project_store is None:
            return None
        project = self._project_store.get_project(project_id) or {}
        workspace = project.get("workspace") if isinstance(project, dict) else None
        if not isinstance(workspace, str) or not workspace:
            return None
        sessions_dir = ProjectPaths(workspace).sessions_dir
        live = os.path.join(sessions_dir, f"{session_id}.jsonl")
        try:
            if os.path.getsize(live) > 0:
                return None
        except OSError:
            pass
        dest = moved_destination(sessions_dir, session_id)
        if dest and dest != project_id and self._project_store.get_project(dest):
            return dest
        return None

    async def move_session(self, project_id: str, session_id: str, *,
                           to_project_id: str) -> dict:
        """Spec 180 §5.4: move ``session_id`` from ``project_id`` (A) to
        ``to_project_id`` (B). The session keeps its id. A running task is
        stopped and moved at once; the work restarts in B.

        Raises ``FileNotFoundError`` (→ 404) and ``MoveError`` with ``code``
        ``same_project`` / ``destination_missing`` / ``not_movable`` (400),
        ``moving`` / ``destination_exists`` (409); ``FileLockError`` (→ 503).
        """
        from agent_os.agent.session import read_session_start
        from agent_os.daemon_v2.session_move import MoveError, transfer_session_files

        a_id, b_id = project_id, to_project_id
        if a_id == b_id:
            raise MoveError("same_project")
        store = self._project_store
        a_project = store.get_project(a_id) if store else None
        b_project = store.get_project(b_id) if store else None
        if a_project is None:
            raise FileNotFoundError(f"No project '{a_id}'")
        b_workspace = (b_project or {}).get("workspace") or ""
        if b_project is None or not b_workspace or not os.path.isdir(b_workspace):
            raise MoveError("destination_missing")
        a_workspace = a_project.get("workspace") or ""
        resolved = self._resolve_session_uuid_on_disk(a_id, session_id)
        if resolved is None:
            raise FileNotFoundError(f"No session '{session_id}' for project '{a_id}'")
        stem, a_path = resolved
        start = await asyncio.to_thread(read_session_start, a_path) or {}
        if start.get("origin") == "memory":
            raise MoveError("not_movable")
        # Session worktree: a worktree belongs to one repository. Kept only
        # when B is the same place in it; refused (409 ``worktree``) when the
        # session would leave its work in a folder nothing points at. The
        # worktree itself is never removed by a move.
        from agent_os.daemon_v2 import worktrees
        wt_verdict = await asyncio.to_thread(
            worktrees.move_verdict, start.get("worktree"), b_workspace)
        if wt_verdict == "refuse":
            raise MoveError("worktree", 409)
        ids = {session_id, stem}
        if isinstance(start.get("session_id"), str) and start["session_id"]:
            ids.add(start["session_id"])
        gates = self._move_gates()
        if any((a_id, k) in gates for k in ids):
            raise MoveError("moving", 409)
        # Step 0: close the door on A (stopping; the stop's own rows still
        # land in A, user sends wait).
        gate = {"event": asyncio.Event(), "gated": False, "dest": a_id, "to": b_id}
        for k in ids:
            gates[(a_id, k)] = gate
        try:
            was_live, pinned_target, queued = await self._stop_for_move(
                a_id, ids, start)
            gate["gated"] = True  # no await between the stop and this line
            from_info = {"project_id": a_id, "name": a_project.get("name") or a_id,
                         "workspace": a_workspace,
                         "is_scratch": bool(a_project.get("is_scratch"))}
            to_info = {"project_id": b_id, "name": b_project.get("name") or b_id,
                       "workspace": b_workspace,
                       "is_scratch": bool(b_project.get("is_scratch"))}
            await asyncio.to_thread(
                transfer_session_files, a_workspace=a_workspace,
                b_workspace=b_workspace, a_path=a_path, stem=stem, ids=ids,
                from_info=from_info, to_info=to_info,
                keep_worktree=wt_verdict == "keep")
            gate["dest"] = b_id
        finally:
            for k in ids:
                gates.pop((a_id, k), None)
            gate["event"].set()
        for (pid, sid) in list(self._last_terminal_events.keys()):
            if pid == a_id and sid in ids:
                self._last_terminal_events.pop((pid, sid), None)
        logger.info("move_session: %s %s -> %s (live=%s, queued=%d)",
                    stem, a_id, b_id, was_live, len(queued))
        woke = await self._wake_after_move(
            b_id, stem, was_live=was_live, pinned_target=pinned_target,
            queued=queued, workspace=b_workspace)
        return {"project_id": b_id, "session_id": stem, "woke": woke}

    async def _stop_for_move(self, project_id: str, ids: set[str],
                             start: dict) -> tuple[str | None, str | None, list]:
        """Step 2-3: note what was live, then stop it with the existing stops.
        Returns ``(was_live, pinned_target, queued)``: ``was_live`` is
        ``"manager"``, ``"worker"`` or None."""
        sam = self._sub_agent_manager
        handle = None
        for k in ids:
            handle = self._handles.get(make_session_key(project_id, k))
            if handle is not None:
                break
        pinned_target = (getattr(handle.session, "pinned_target", None)
                         if handle is not None else start.get("pinned_target")) or None
        manager_live = any(self._session_live_status(project_id, k) is not None
                           for k in ids)
        busy_workers: list[tuple[str, str]] = []
        if sam is not None:
            for k in ids:
                try:
                    for a in sam.list_active(project_id, session_id=k):
                        if a.get("status") not in (None, "idle"):
                            busy_workers.append((k, a["handle"]))
                except Exception:
                    logger.warning("move: could not list workers of %s/%s",
                                   project_id, k, exc_info=True)
        queued: list = []
        if handle is not None:
            try:
                queued = list(handle.session.pop_queued_messages())
            except Exception:
                queued = []
        for k, h in busy_workers:
            try:
                await sam.stop_for_user(project_id, h, session_id=k)
            except Exception:
                logger.warning("move: stopping %s in %s/%s failed", h, project_id, k,
                               exc_info=True)
        for k in ids:
            try:
                await self.cancel_message(project_id, session_id=k)
            except Exception:
                logger.warning("move: cancel of %s/%s failed", project_id, k,
                               exc_info=True)
            registry = getattr(self, "_job_registry", None)
            if registry is not None:
                try:
                    registry.cancel_scope(project_id, k)
                except Exception:
                    logger.warning("move: job cancel for %s/%s failed",
                                   project_id, k, exc_info=True)
            if self._handles.get(make_session_key(project_id, k)) is not None:
                try:
                    await self.stop_agent(project_id, session_id=k)
                except KeyError:
                    pass
            elif sam is not None:
                # No manager handle (a pinned chat): idle workers still hold
                # threads in A's folder. Tear them down silently.
                try:
                    await asyncio.wait_for(sam.stop_all(project_id, session_id=k),
                                           timeout=self.SUB_AGENT_TEARDOWN_BUDGET)
                except asyncio.TimeoutError:
                    pass
                except Exception:
                    logger.warning("move: worker teardown of %s/%s failed",
                                   project_id, k, exc_info=True)
        was_live = "manager" if manager_live else ("worker" if busy_workers else None)
        return was_live, pinned_target, queued

    async def _wake_after_move(self, project_id: str, stem: str, *,
                               was_live: str | None, pinned_target: str | None,
                               queued: list, workspace: str) -> bool:
        """Step 8: restart in B what the move stopped. Never raises — the
        move is done and durable; a failed wake leaves an idle card in B."""
        try:
            if queued:
                for item in queued:
                    content, nonce = (item if isinstance(item, tuple) else (item, None))
                    await self.inject_message(project_id, content, nonce=nonce,
                                              session_id=stem)
                return True
            if was_live == "worker" and pinned_target and self._sub_agent_manager:
                await self._sub_agent_manager.send(
                    project_id, pinned_target,
                    f"Continue the task in {workspace}.",
                    session_id=stem, initiator="user_pinned")
                return True
            if was_live is not None:
                loaded = await self._hydrate_session(project_id, stem)
                if loaded is None:
                    return False
                config = await self._abuild_agent_config_from_project(
                    project_id, loaded.session_uuid)
                await self.start_agent(project_id, config, initial_message=None,
                                       session_id=loaded.session_uuid, session=loaded)
                return True
        except Exception:
            logger.warning("move: wake in %s/%s failed; the session is moved and "
                           "idle", project_id, stem, exc_info=True)
        return False

    def rename_session(self, project_id: str, session_id: str, name: str) -> dict:
        """Rename a session: update its display name in memory + on disk.

        Thin wrapper over ``patch_session`` — kept because callers and tests
        name this operation directly.
        """
        result = self.patch_session(project_id, session_id, name=name)
        return {"status": "renamed", "session_id": session_id, "name": name}

    def set_session_pinned(self, project_id: str, session_id: str,
                           pinned: bool) -> dict:
        """Pin/unpin a session to the top of the sidebar (spec 067)."""
        self.patch_session(project_id, session_id, pinned=pinned)
        return {
            "status": "pinned" if pinned else "unpinned",
            "session_id": session_id,
            "pinned": bool(pinned),
        }

    # Distinguishes "field not sent" from an explicit None for
    # ``patch_session``'s pinned_target (spec 074: explicit null CLEARS the
    # pin, absence leaves it untouched).
    _UNSET = object()

    def patch_session(self, project_id: str, session_id: str, *,
                      name: str | None = None,
                      pinned: bool | None = None,
                      pinned_target=_UNSET,
                      clear_routed_by: bool = False,
                      manager_card=_UNSET,
                      supervisor: dict | None = None,
                      sub_agent_account: tuple[str, str] | None = None) -> dict:
        """Update a session's display state in memory + on disk.

        Resolves the session (F1 or F2/uuid). If a live handle exists, mutate
        the in-memory session (which rewrites the meta line). Otherwise load the
        on-disk session, mutate it (rewrites the meta line), and let it fall out
        of scope — the file is the source of truth and is now updated.

        ``name``, ``pinned`` and ``pinned_target`` are independent: passing one
        leaves the others untouched, because each writes only its own key onto
        the shared session_start meta record (``Session._apply_meta_fields``).
        ``pinned_target`` (spec 074) is tri-state: omitted → untouched,
        ``None`` → clear the pin, a slug → pin. The result carries
        ``previous_pinned_target`` whenever the field was set, so the PATCH
        route can decide whether a retarget/unpin consolidation must fire.

        Raises ``FileNotFoundError`` if no session matches → 404.
        """
        resolved = self._resolve_session_uuid_on_disk(project_id, session_id)
        if resolved is None:
            raise FileNotFoundError(
                f"No session '{session_id}' for project '{project_id}'"
            )
        session_uuid, jsonl_path = resolved

        result: dict = {"status": "patched", "session_id": session_id}

        def _apply(session) -> None:
            if name is not None:
                session.set_name(name)
            if pinned is not None:
                session.set_pinned(pinned)
            if pinned_target is not self._UNSET:
                result["previous_pinned_target"] = getattr(
                    session, "pinned_target", None)
                if sub_agent_account is not None and pinned_target:
                    # Spec 212 §7.10: pin + that agent's account, one write.
                    session.set_pinned_target_and_account(
                        pinned_target, sub_agent_account[0], sub_agent_account[1])
                else:
                    session.set_pinned_target(pinned_target)
            if clear_routed_by:
                # Spec 180: the user opened the card; the mark goes.
                session.set_routed_by(None)
            if manager_card is not self._UNSET:
                session.set_manager_card(manager_card)
            if supervisor is not None:
                session.set_supervisor(supervisor)

        # Live handle path: mutate in memory (also rewrites the meta line).
        for (pid, sid), handle in self._handles.items():
            if pid != project_id:
                continue
            if sid == session_id or getattr(
                handle.session, "session_uuid", None
            ) == session_uuid:
                _apply(handle.session)
                return result

        # Disk-only path: load, mutate (rewrites the meta line), done.
        loaded = Session.load(jsonl_path)
        _apply(loaded)
        return result

    # ------------------------------------------------------------------
    # Sub-agent resume persistence (TASK-resume-persistence, piece 2)
    # ------------------------------------------------------------------

    def record_sub_agent_thread(self, project_id: str, handle: str, *,
                                claude_session_id: str,
                                model: str | None = None,
                                session_id: str | None = None,
                                proc_pid: int | None = None,
                                proc_create_time: float | None = None,
                                rollout_path: str | None = None) -> None:
        """Persist a sub-agent's resume identity onto the management session.

        Fired (via LifecycleObserver.on_thread_update) on each completed
        sub-agent turn. Composite key ``(SessionKey, handle)``: the session
        JSONL is SessionKey-scoped and the meta row carries the handle. A
        completion racing an eviction (session no longer hydrated) is logged
        and dropped — the previous record, if any, remains valid.
        """
        # While a chat is pinned the management loop takes no turns and its
        # handle is routinely evicted, so a live-handle-only lookup dropped
        # every pinned turn's record (seen live: "no hydrated session" on
        # each claude-code completion) and the next resume started fresh.
        # Fall back to the on-disk session — the record is a meta row append.
        session = self.resolve_session_for_read(project_id, session_id)
        if session is None:
            logger.warning(
                "record_sub_agent_thread: no session on disk for %s/%s — "
                "thread id %s for handle %s not recorded",
                project_id, session_id, claude_session_id, handle,
            )
            return
        session.set_sub_agent_thread(
            handle, session_id=claude_session_id, model=model,
            proc_pid=proc_pid, proc_create_time=proc_create_time,
            rollout_path=rollout_path,
        )

    @staticmethod
    def _live_identity(session) -> tuple[str | None, str]:
        """``(session_uuid, origin)`` of a live session, as the list shows it."""
        return (getattr(session, "session_uuid", None),
                getattr(session, "origin", "chat"))

    def live_session_uuid(self, project_id: str, session_id: str) -> str | None:
        """The ``session_uuid`` ``list_sessions`` gives this live session, read
        off its handle alone. None when it is not live, or is the Memory
        session (which the list leaves out).

        A session that is not live needs no list either: a disk entry's
        ``session_id`` IS its file stem (an imported one's too, once opened),
        which ``session_index.resolve_session_uuid`` answers with one stat.
        """
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is None:
            return None
        session_uuid, origin = self._live_identity(handle.session)
        return None if origin == "memory" else session_uuid

    def list_sessions(self, project_id: str, *, include_memory: bool = False) -> list[dict]:
        """Return a list of active/idle sessions for a project.

        The project's Memory session (origin ``memory``, spec 124 §3.7) is
        left out unless ``include_memory`` is set: it is the daemon's own
        tidy pass, not a conversation, so the sidebar never shows it. Only
        ``memory_session()`` asks for it.

        Each entry has ``session_id``, ``status`` (running | pending_approval |
        waiting | idle), and ``session_uuid`` (the per-loop
        Session.session_id, useful for jsonl path correlation).

        Multi-loop callers use this to render a session list. Single-loop
        callers that have never set an explicit session_id will see at most
        one entry under ``session_id == DEFAULT_SESSION_ID``.
        """
        # Local import, as the disk path does: the index module is pulled in
        # only where it is used.
        from agent_os.daemon_v2.session_index import (
            ask_card_id, is_reply_row, is_user_row,
        )
        from agent_os.daemon_v2.session_live import TurnEndTracker
        # Session import (2026-10-21): the first list per project per daemon
        # lifetime also imports the folder's Codex automations.
        self._lazy_sync_imports(project_id)
        sessions = []
        # A copy: callers run this off the event loop, which starts and evicts
        # sessions meanwhile.
        for (pid, sid), handle in list(self._handles.items()):
            if pid != project_id:
                continue
            # Inline get_run_status to avoid double dict lookup. A stopped
            # session reads as idle (not a distinct runtime state).
            if handle.session.is_stopped():
                status = "idle"
            elif handle.session._paused_for_approval:
                status = "pending_approval"
            elif handle.task is not None and not handle.task.done():
                status = "running"
            else:
                poll_task = self._idle_poll_tasks.get(make_session_key(pid, sid))
                if poll_task is not None and not poll_task.done():
                    status = "waiting"
                else:
                    status = "idle"
            # last_activity_at: timestamp of the most recent message in-memory.
            # Falls back to None if the session has no messages yet.
            msgs = getattr(handle.session, "_messages", None) or []
            last_activity_at = msgs[-1].get("timestamp") if msgs else None
            # Spec 108: the same two fields derive_disk_entry emits, from the
            # in-memory rows; walk from the tail and stop once both are known.
            # Spec 154 §5.3: bookkeeping ``user`` rows (the record turn's ask)
            # are not the user's message.
            # Spec 228: ``first_reply_at`` is the first reply after the user's
            # last message (None when the user spoke last).
            last_user_at = last_reply_at = first_reply_at = None
            for rec in reversed(msgs):
                if not isinstance(rec, dict):
                    continue
                if last_user_at is None and is_user_row(rec):
                    last_user_at = rec.get("timestamp")
                elif is_reply_row(rec):
                    if last_reply_at is None:
                        last_reply_at = rec.get("timestamp")
                    if last_user_at is None:
                        first_reply_at = rec.get("timestamp") or first_reply_at
                if last_user_at is not None and last_reply_at is not None:
                    break
            # Spec 154 §5.3: the asks this session opened, oldest first.
            # Spec 222 §5.4: the last ended turn, the same fold the session
            # index keeps for a session on disk.
            ask_ids: list[str] = []
            turn_end = TurnEndTracker()
            for rec in msgs:
                if isinstance(rec, dict):
                    turn_end.feed(rec)
                    ask_id = ask_card_id(rec)
                    if ask_id is not None and ask_id not in ask_ids:
                        ask_ids.append(ask_id)

            session_uuid, origin = self._live_identity(handle.session)
            sessions.append({
                "session_id": sid,
                "status": status,
                # F2 JSONL filename stem (session_uuid), NOT the F1 user-facing
                # session_id. Consumers (e.g. the /chat session_id filter) build
                # ``{session_uuid}.jsonl`` from this value, so it MUST be F2.
                "session_uuid": session_uuid,
                # Seam 3 / Phase 4: chat | queue (session switcher visual
                # distinction; D1's persistent-chat resolver).
                "origin": origin,
                # Automation kind (spec 066 4b): "schedule" / "file_watch"
                # for trigger-fired sessions, else None.
                "trigger_type": getattr(handle.session, "trigger_type", None),
                # Display label (auto-derived from first user message or set via
                # rename). None for headless sessions; frontend falls back to
                # the first message / session id.
                "name": getattr(handle.session, "name", None),
                # Pinned-to-top flag (spec 067). Same session_start meta record
                # as `name`; absent on pre-067 logs, which read as False.
                "pinned": bool(getattr(handle.session, "pinned", False)),
                # Pinned sub-agent target (spec 074) — slug or None. Same meta
                # record; absent on pre-074 logs, which read as unpinned.
                "pinned_target": getattr(handle.session, "pinned_target", None),
                # Spec 180: "Orbital chose this project" (model | fallback).
                "routed_by": getattr(handle.session, "routed_by", None),
                "last_terminal_event": self._last_terminal_events.get(
                    (pid, sid),
                ),
                "last_activity_at": last_activity_at,
                "last_user_at": last_user_at,
                "last_reply_at": last_reply_at,
                "first_reply_at": first_reply_at,
                # Cross-project read scope (Spec 12 §2c) — the scope chip's
                # canonical source is the dedicated GET endpoint, but the list
                # entry carries it too so the sidebar can render it inline.
                "scope": self.get_session_scope(pid, sid),
                **({"ask_ids": ask_ids} if ask_ids else {}),
                **({"_turn_end": turn_end.last} if turn_end.last is not None else {}),
                # Session worktree (2026-12-03): the branch mark. Absent for a
                # session in the project folder, as on a disk entry.
                **self._worktree_entry(getattr(handle.session, "worktree", None)),
                # Supervisor mode's toggle; absent when off.
                **({"supervisor": True} if read_supervisor_state(
                    getattr(handle.session, "supervisor", None))["on"] else {}),
            })
        # Merge in disk-only sessions not currently hydrated in memory, so the
        # sidebar shows every persisted session log. In-memory entries above
        # carry live status; disk-only entries are idle and get hydrated from
        # JSONL only when the user acts on them.
        seen_uuids = {s["session_uuid"] for s in sessions if s.get("session_uuid")}
        disk_entries = self._disk_session_entries(project_id, seen_uuids)
        sessions.extend(disk_entries)
        seen_uuids |= {
            s["session_uuid"] for s in disk_entries if s.get("session_uuid")
        }
        # Session import (contract §6): the folder's Claude Code / Codex
        # sessions not yet opened in Orbital, as virtual idle entries. An
        # opened one is an ordinary disk entry above; dedupe on its stem and
        # on ``imported_from.native_id``.
        seen_native = {
            s["imported_from"].get("native_id") for s in sessions
            if isinstance(s.get("imported_from"), dict)
        }
        sessions.extend(
            self._imported_session_entries(project_id, seen_uuids, seen_native))
        # Stable ordering by session id (the "default"-first rule retired with
        # DEFAULT_SESSION_ID; ids are now uuids). None-safe.
        sessions.sort(key=lambda s: (s.get("session_id") or ""))
        if not include_memory:
            sessions = [s for s in sessions if s.get("origin") != "memory"]
        return sessions

    # ── Session import (keyless onboarding, 2026-10-21, contract §6) ─────

    def _import_workspace(self, project_id: str) -> str | None:
        """The project's workspace when its native sessions may be imported:
        an existing folder that is not the scratch (Quick Tasks) project."""
        project = self._project_store.get_project(project_id) if self._project_store else None
        if not isinstance(project, dict) or project.get("is_scratch"):
            return None
        workspace = project.get("workspace") or ""
        if not isinstance(workspace, str) or not os.path.isdir(workspace):
            return None
        return workspace

    def _imported_members(self, project_id: str) -> list:
        """Spec 138: the native sessions a group project was made from
        (``imported_sessions``: ``[{"agent", "native_id"}]``), listed and
        opened although they ran in another folder."""
        project = self._project_store.get_project(project_id) if self._project_store else None
        members = project.get("imported_sessions") if isinstance(project, dict) else None
        return members if isinstance(members, list) else []

    def _imported_session_entries(self, project_id: str, seen_uuids: set,
                                  seen_native_ids: set) -> list[dict]:
        """Virtual list entries for the folder's native sessions (metadata
        only — nothing is read past the sqlite row / bounded title read and
        nothing is written). Never raises."""
        try:
            workspace = self._import_workspace(project_id)
            if workspace is None:
                return []
            from agent_os.onboarding.session_import import list_native_sessions
            natives = list_native_sessions(
                workspace, members=self._imported_members(project_id))
        except Exception:
            logger.warning("session import: listing failed for %s", project_id,
                           exc_info=True)
            return []
        # Where each one is, for a search that reads them right after listing
        # (``read_imported_session``): finding one alone lists the folder again.
        self.__dict__.setdefault("_listed_natives", {})[project_id] = {
            native.session_id: native for native in natives}
        entries: list[dict] = []
        for native in natives:
            sid = native.session_id
            if sid in seen_uuids or native.native_id in seen_native_ids:
                continue
            entries.append({
                "session_id": sid,
                "status": "idle",
                "session_uuid": sid,
                "origin": "imported",
                "trigger_type": None,
                "name": native.title,
                "pinned": False,
                "pinned_target": native.agent,
                "imported": {
                    "agent": native.agent,
                    "native_id": native.native_id,
                    "materialized": False,
                    "size_bytes": native.size_bytes,
                },
                "last_terminal_event": None,
                "last_activity_at": native.last_activity,
                "last_user_at": None,
                "last_reply_at": None,
                "first_reply_at": None,
                "scope": self.get_session_scope(project_id, sid),
            })
        return entries

    def read_imported_session(self, project_id: str, session_id: str) -> list[dict] | None:
        """The conversation rows ``materialize_imported_session`` would write,
        writing nothing; None when no native session is behind the id. Reads
        the agent's own file — call off the event loop."""
        from agent_os.onboarding import session_import as si
        native = self.__dict__.get("_listed_natives", {}).get(project_id, {}).get(session_id)
        if native is None:
            workspace = self._import_workspace(project_id)
            native = workspace and si.find_native_session(
                workspace, session_id, members=self._imported_members(project_id))
        if not native:
            return None
        return si.convert_transcript(native.agent, native.path, handle=native.agent,
                                     native_id=native.native_id,
                                     rollout_path=native.rollout_path).rows

    def materialize_imported_session(self, project_id: str, session_id: str) -> str:
        """Write an imported session's converted transcript on first open.

        Returns ``"materialized"`` (written now), ``"exists"`` (already on
        disk — a no-op), ``"unknown"`` (no native session behind the id) or
        ``"not_imported"`` (not an ``imp_`` id). Serialized per session, so a
        chat read and an inject racing on the first open write it once.
        Blocking disk I/O — call off the event loop.
        """
        from agent_os.onboarding import session_import as si
        if not si.is_imported_session_id(session_id):
            return "not_imported"
        workspace = self._import_workspace(project_id)
        if workspace is None:
            return "unknown"
        target = os.path.join(ProjectPaths(workspace).sessions_dir, f"{session_id}.jsonl")
        if os.path.exists(target):
            return "exists"
        mutex, locks, _synced = self._import_state()
        with mutex:
            lock = locks.setdefault((project_id, session_id), threading.Lock())
        with lock:
            if os.path.exists(target):
                return "exists"
            native = si.find_native_session(
                workspace, session_id, members=self._imported_members(project_id))
            if native is None:
                return "unknown"
            project = self._project_store.get_project(project_id) or {}
            si.materialize_session(
                workspace, native, project_id=project_id,
                models=self._models_for_session(project, project_id))
            logger.info("session import: materialized %s (%s %s) for %s",
                        session_id, native.agent, native.native_id, project_id)
            return "materialized"

    def _import_state(self) -> tuple:
        """``(mutex, per-session materialize locks, projects synced)`` —
        created on first use (``dict.setdefault`` is atomic, so two threads
        racing here share one)."""
        return self.__dict__.setdefault(
            "_import_state_obj", (threading.Lock(), {}, set()))

    def _import_coordinator(self):
        coordinator = getattr(self, "_import_coordinator_obj", None)
        if coordinator is None:
            from agent_os.onboarding.import_coordinator import ImportCoordinator
            coordinator = ImportCoordinator(
                self._project_store, self,
                trigger_manager=lambda: getattr(self, "_trigger_manager", None),
            )
            self._import_coordinator_obj = coordinator
        return coordinator

    def sync_imports(self, project_id: str) -> dict:
        """Contract §6 ``sync_imports``: the count of virtual imported
        sessions and the Codex automations imported/skipped. Never raises."""
        return self._import_coordinator().sync_imports(project_id)

    def _lazy_sync_imports(self, project_id: str) -> None:
        """Import the project's Codex automations the first time its session
        list is drawn in this daemon's lifetime. Never raises."""
        mutex, _locks, synced = self._import_state()
        with mutex:
            if project_id in synced:
                return
            synced.add(project_id)
        try:
            self._import_coordinator().import_automations(project_id)
        except Exception:
            logger.warning("session import: lazy automation sync failed for %s",
                           project_id, exc_info=True)

    def _session_log_files(
        self, workspace: str, project_id: str = "",
    ) -> tuple[str, list[tuple[str, str, str]]] | None:
        """The project's sidebar-eligible session logs: ``(sessions_dir,
        [(fname, uuid, realpath), …])``, or None when the directory sits
        outside the workspace boundary.

        Applies every trust rule of the disk scan — the orbital/ and
        sessions/ dirs must be real children of the workspace, a listed name
        must resolve inside sessions/, and fanout worker threads are excluded
        by filename — so the scan and the index build see the same files.
        """
        paths = ProjectPaths(workspace)
        workspace_root = os.path.realpath(workspace)
        orbital_root = os.path.realpath(paths.orbital_dir)
        sessions_dir = os.path.realpath(paths.sessions_dir)
        try:
            orbital_is_trusted = (
                orbital_root != workspace_root
                and os.path.commonpath((workspace_root, orbital_root)) == workspace_root
            )
            sessions_are_trusted = (
                sessions_dir != orbital_root
                and os.path.commonpath((orbital_root, sessions_dir)) == orbital_root
            )
        except ValueError:
            orbital_is_trusted = False
            sessions_are_trusted = False
        if not orbital_is_trusted or not sessions_are_trusted:
            logger.warning(
                "Ignoring session directory outside workspace boundary for project %s",
                project_id,
            )
            return None
        from agent_os.daemon_v2.native_worker import is_worker_session_stem
        try:
            fnames = os.listdir(sessions_dir)
        except OSError:
            return sessions_dir, []
        files: list[tuple[str, str, str]] = []
        for fname in fnames:
            if not fname.endswith(".jsonl"):
                continue
            uuid = fname[:-6]
            if is_worker_session_stem(uuid):
                # Fanout worker thread whose session_kind meta was lost to a
                # pre-fix rewrite — never a sidebar entry (spec 009 §3a).
                continue
            candidate = os.path.realpath(os.path.join(sessions_dir, fname))
            try:
                candidate_is_trusted = (
                    candidate != sessions_dir
                    and os.path.commonpath((sessions_dir, candidate)) == sessions_dir
                )
            except ValueError:
                candidate_is_trusted = False
            if not candidate_is_trusted:
                continue
            resolved_fname = os.path.basename(candidate)
            if not resolved_fname.endswith(".jsonl"):
                continue
            if is_worker_session_stem(resolved_fname[:-6]):
                # A friendly-looking symlink must not hide a legacy worker
                # filename that predates durable session_kind metadata.
                continue
            files.append((fname, uuid, candidate))
        return sessions_dir, files

    # ── Persistent session index (spec 066 phase 2) ──────────────────────

    def start_session_index_builds(self) -> None:
        """Build every project's session index on a background thread.

        Called once at daemon startup. Returns immediately: the list keeps
        using the scan until each project's index is ready, so startup never
        waits on it. Also arms the lazy build for projects created later.
        """
        self._session_index_autostart = True
        projects = []
        if self._project_store is not None:
            try:
                projects = list(self._project_store.list_projects())
            except Exception:
                logger.exception("session index: failed to list projects")
        workspaces = [p.get("workspace") for p in projects if p.get("workspace")]

        def _run() -> None:
            for workspace in workspaces:
                try:
                    self.build_session_index(workspace)
                except Exception:
                    logger.exception("session index build failed for %s", workspace)

        threading.Thread(target=_run, name="session-index-build", daemon=True).start()

    def build_session_index(self, workspace: str, project_id: str = ""):
        """Open (or rebuild) one workspace's session index and bring every row
        up to date with the logs; mark it ready. Synchronous — the startup
        path runs it on a background thread. Returns the index, or None when
        the workspace is not indexable."""
        from agent_os.daemon_v2.session_index import SessionIndex, derive_disk_entry

        listing = self._session_log_files(workspace, project_id)
        if listing is None:
            return None
        sessions_dir, files = listing
        if not os.path.isdir(sessions_dir):
            return None
        with self._session_index_lock:
            index = self._session_indexes.get(sessions_dir)
            if index is None:
                index = SessionIndex(sessions_dir)
                self._session_indexes[sessions_dir] = index
            if index.ready or index.building:
                return index
            index.building = True
        try:
            index.load_rows()
            pending = []
            for fname, uuid, candidate in files:
                try:
                    st = os.stat(candidate)
                except OSError:
                    continue
                if index.get(fname, st)[0]:
                    continue
                try:
                    entry = derive_disk_entry(candidate, uuid)
                except OSError:
                    continue
                except Exception:
                    # One unreadable log must not cost every other project
                    # session its row; this one is left to the list path.
                    logger.warning("session index: skipping %s", candidate, exc_info=True)
                    continue
                pending.append((fname, st, entry))
                if len(pending) >= 100:
                    index.put_many(pending)
                    pending = []
            index.put_many(pending)
            index.prune({fname for fname, _uuid, _cand in files})
            index.ready = True
            logger.info("Session index ready for %s (%d logs)", sessions_dir, len(files))
        finally:
            index.building = False
        return index

    def session_index_ready(self, workspace: str) -> bool:
        index = self._session_indexes.get(
            os.path.realpath(ProjectPaths(workspace).sessions_dir))
        return bool(index is not None and index.ready)

    def _ready_session_index(self, sessions_dir: str, workspace: str, project_id: str):
        """The dir's index when ready, else None (and, once startup armed it,
        kick a background build for a dir that has none yet)."""
        index = self._session_indexes.get(sessions_dir)
        if index is not None:
            # Building, ready, or a build that failed — one attempt per dir;
            # a failed one leaves the scan serving the list, as before.
            return index if index.ready else None
        if self._session_index_autostart and os.path.isdir(sessions_dir):
            threading.Thread(
                target=self.build_session_index, args=(workspace, project_id),
                name="session-index-build", daemon=True,
            ).start()
        return None

    def _disk_session_entries(self, project_id: str, seen_uuids: set) -> list[dict]:
        """Enumerate the project's on-disk session JSONLs not currently hydrated
        in memory. Each becomes an idle sidebar entry. Skips empty/meta-only
        logs and the lock sentinels.

        Rows come from the persistent session index once it is ready (spec 066
        phase 2): an unchanged log is not opened at all, a changed one is
        re-derived and written through. Before that, the scan below with its
        in-memory mtime cache (bug #48) serves the list exactly as before.
        """
        project = self._project_store.get_project(project_id) if self._project_store else None
        workspace = (project or {}).get("workspace", "") if project else ""
        if not workspace:
            return []
        from agent_os.daemon_v2.session_index import derive_disk_entry
        listing = self._session_log_files(workspace, project_id)
        if listing is None:
            return []
        sessions_dir, files = listing
        index = self._ready_session_index(sessions_dir, workspace, project_id)
        entries: list[dict] = []
        for fname, uuid, candidate in files:
            if uuid in seen_uuids:
                continue  # already represented by a live in-memory handle
            try:
                st = os.stat(candidate)
            except OSError:
                continue  # deleted between listdir and stat
            if index is not None:
                hit, derived = index.get(fname, st)
                if not hit:
                    try:
                        derived = derive_disk_entry(candidate, uuid)
                    except OSError:
                        continue
                    index.put(fname, st, derived)
            else:
                # Unchanged file → reuse the parsed result instead of
                # re-reading the whole log (bug #48). Keyed on the LISTDIR
                # name, not the realpath: a symlink and its target share
                # content but carry different session ids.
                cache_key = (sessions_dir, fname)
                cached = self._disk_entry_cache.get(cache_key)
                if cached is not None and cached[0] == st.st_mtime:
                    derived = cached[1]
                else:
                    try:
                        derived = derive_disk_entry(candidate, uuid)
                    except OSError:
                        continue
                    self._disk_entry_cache[cache_key] = (st.st_mtime, derived)
            if derived is None:
                continue  # meta-only log or a worker thread
            # Fresh dict per call: the cached one must never be handed to a
            # caller that could mutate it. ``scope`` is deliberately not
            # cached — it comes from live in-memory state that changes
            # without touching the file.
            entries.append({
                **derived,
                "scope": self.get_session_scope(project_id, uuid),
            })
        if index is not None:
            index.prune({fname for fname, _uuid, _cand in files})
        return entries

    def list_blocked_sessions(self) -> list[dict]:
        """Return all sessions currently in ``pending_approval`` state, across
        all projects.

        Each entry is ``{"project_id": str, "session_id": str}``.
        Used by ``GET /api/v2/blocked`` and the WS ``blocked-count-changed`` event.
        """
        blocked = []
        for (pid, sid), handle in self._handles.items():
            if handle.session._paused_for_approval:
                blocked.append({"project_id": pid, "session_id": sid})
        return blocked

    def list_blocked_budget_projects(self) -> list[dict]:
        """Return all projects whose queue is currently paused for budget.

        Each entry is ``{"project_id": str}`` (codes only — no spend numbers;
        the frontend reads those from GET /cost). A project qualifies when its
        persisted queue state is PAUSED with ``pause_reason == "budget"``.

        Surfaced by ``GET /api/v2/blocked`` and the ``blocked-count-changed`` WS
        event so the sidebar Blocked surface can reason-code budget pauses
        distinctly from approval-pending entries (Budget Piece 3 — P3-G).

        Reads the persisted queue.json (via the project's QueueStore), so it
        works whether or not an agent/dispatcher is currently live. Best-effort
        per project: a missing workspace / unreadable queue is skipped, never
        raised — this feeds a display badge, not an enforcement path.
        """
        from agent_os.queue.models import QueueRunState

        out: list[dict] = []
        if self._project_store is None:
            return out
        for project in self._project_store.list_projects():
            pid = project.get("project_id")
            workspace = project.get("workspace") or ""
            if not pid or not workspace:
                continue
            try:
                store = self.get_queue_store(pid, workspace=workspace)
                state = store.load()
            except Exception:
                # Best-effort display surface — never let one bad project break
                # the whole badge.
                continue
            if state.state == QueueRunState.PAUSED and state.pause_reason == "budget":
                out.append({"project_id": pid})
        return out

    def _broadcast_blocked_count(self) -> None:
        """Emit a global ``blocked-count-changed`` WS event with the current
        aggregate blocked-session list.

        Called after every transition into or out of ``pending_approval`` so
        all connected clients stay in sync without polling. Also carries the
        budget-paused project list (P3-G) so the Blocked surface stays live for
        budget pauses without a separate fetch.
        """
        blocked = self.list_blocked_sessions()
        self._ws.broadcast_global({
            "type": "blocked-count-changed",
            "blocked_count": len(blocked),
            "blocked_sessions": blocked,
            "budget_paused_projects": self.list_blocked_budget_projects(),
        })

    def resolve_session_for_read(self, project_id: str,
                                 session_id: str | None):
        """The session for ``(project, session_id)`` whether or not its
        management loop is hydrated: the live handle's session when there is
        one, else the on-disk JSONL loaded fresh. Sub-agent code (recap
        block, resume records) reads through this so a pinned chat — whose
        manager loop is idle and often evicted — still sees its history.
        """
        session = self.get_session(project_id, session_id=session_id)
        if session is not None:
            return session
        if session_id is None:
            return None
        return self._load_session_from_disk(project_id, session_id)

    def get_session(self, project_id: str, *,
                    session_id: str | None = None):
        """Return session for a project, or None.

        ``session_id`` selects which chat session to look up; defaults to
        the single-loop default session.
        """
        session_id = self._resolve_session_id(session_id)
        handle = self._handles.get(make_session_key(project_id, session_id))
        return handle.session if handle else None

    # ── Queue helpers (Phase 1) ─────────────────────────────────────────
    # F7 note: the queue is per-project, not per-session. Sessions of a
    # project run in parallel (spec 155), so "the project's handle" is only a
    # fallback for callers that name no session; the dispatcher names its
    # attempt session on every call.

    def _find_project_handle(self, project_id: str):
        """Return the (single) ProjectHandle for ``project_id`` regardless of
        which session_id it is currently keyed under, or None.

        Used by per-project queue helpers that don't know (or care) what
        session is currently active in the slot.
        """
        for (pid, _sid), handle in self._handles.items():
            if pid == project_id:
                return handle
        return None

    def get_active_session(self, project_id: str):
        """Return the project's active session regardless of session_id, or None.

        Distinct from ``get_session(project_id)`` which defaults to a strict
        default-session lookup (and returns None when isolation tests use
        non-default session ids). With parallel sessions (spec 155) this is
        the first handle of the project — a legacy fallback only.
        """
        handle = self._find_project_handle(project_id)
        return handle.session if handle is not None else None

    def get_queue_store(self, project_id: str, workspace: str | None = None) -> QueueStore:
        """Return the QueueStore for a project, creating it on first access.

        Workspace is looked up from the active handle when omitted; pass it
        explicitly only from reclaim/startup paths where no handle exists yet.
        """
        store = self._queue_stores.get(project_id)
        if store is not None:
            return store
        if workspace is None:
            handle = self._find_project_handle(project_id)
            if handle is None:
                project = self._project_store.get_project(project_id)
                if project is None:
                    raise KeyError(f"No project '{project_id}'")
                workspace = project.get("workspace") or ""
            else:
                workspace = handle.config_snapshot.get("workspace", "")
        if not workspace:
            raise ValueError(f"No workspace known for project '{project_id}'")
        paths = ProjectPaths(workspace)
        store = QueueStore(paths.queue_file)
        self._queue_stores[project_id] = store
        return store

    def get_dispatcher(self, project_id: str) -> "QueueDispatcher | None":
        return self._dispatchers.get(project_id)

    def _note_wake_failed(self, project_id: str, session_id: str,
                          exc: BaseException) -> None:
        """Tell the queue dispatcher that a wake for ``session_id`` could not
        start, with the real reason.

        Without this a queue item whose verdict turn cannot run (no API key,
        a rejected key, an unreachable provider) sat RUNNING until the
        30-minute backstop and was then blocked as a timeout — the one thing
        that was NOT wrong with it. Never raises: reporting must not break the
        injection path it rides on.
        """
        try:
            from agent_os.daemon_v2.provider_errors import classify_llm_error

            code, message = classify_llm_error(exc)
            dispatcher = self._dispatchers.get(project_id)
            if dispatcher is None:
                return
            dispatcher.on_wake_failed(session_id, reason=message, code=code)
        except Exception:
            logger.exception(
                "_note_wake_failed(%s/%s) raised", project_id, session_id,
            )

    def on_queue_worker_terminal(
        self, project_id: str, session_id: str | None, handle: str, *,
        kind: str, summary: str = "", transcript_path: str = "",
    ) -> bool:
        """Route a queue dispatch's terminal event to that project's dispatcher.

        Wired to ``LifecycleObserver.queue_terminal_hook``. True means the
        dispatcher closed its item from this event, so the terminal row lands
        without waking the management agent for a verdict it already has.
        """
        dispatcher = self._dispatchers.get(project_id)
        if dispatcher is None or session_id is None:
            return False
        return dispatcher.on_worker_terminal(
            session_id, handle,
            kind=kind, summary=summary, transcript_path=transcript_path,
        )

    def build_budget_config(self, project_id: str) -> dict:
        """Resolve the LIVE budget config for ``project_id`` (Budget Piece 2).

        The single shared reader for both budget guard call sites:
          * the agent loop's pre-flight guard (``get_budget_config`` closure), and
          * the dispatcher's lazy budget auto-resume (P2-D),
        so a limit raise / period roll / anchor move / pricing fix is seen
        identically by both — no duplicated read, no drift.

        Returns the current project's budget fields plus the daemon-level
        ``fx_rates`` from settings. Reads fresh on every call (never a
        session-start snapshot — the B5 fix).
        """
        project = self._project_store.get_project(project_id) or {}
        fx_rates: dict = {}
        if self._settings_store is not None:
            try:
                fx_rates = dict(self._settings_store.get().fx_rates or {})
            except Exception:  # noqa: BLE001 — a bad read must not crash callers
                fx_rates = {}
        return {
            "budget_limit_usd": project.get("budget_limit_usd"),
            "budget_action": project.get("budget_action"),
            "budget_period": project.get("budget_period", "daily"),
            "budget_currency": project.get("budget_currency"),
            "budget_anchor_ts": project.get("budget_anchor_ts"),
            "fx_rates": fx_rates,
        }

    def get_loop_task(self, project_id: str, *,
                      session_id: str | None = None) -> "asyncio.Task | None":
        """Used by the QueueDispatcher to await the inner loop task. When
        ``session_id`` is given, target that specific session's handle —
        required now the dispatcher runs each queue item in its own session,
        so ``_find_project_handle`` (first handle by order) is no longer
        unambiguous. Without it, fall back to the single project handle."""
        handle = (
            self._handles.get(make_session_key(project_id, session_id))
            if session_id is not None
            else self._find_project_handle(project_id)
        )
        return handle.task if handle else None

    def get_loop(self, project_id: str, *, session_id: str | None = None):
        """Return the AgentLoop object so the dispatcher can read exit_reason.
        When ``session_id`` is given, target that specific session's handle."""
        handle = (
            self._handles.get(make_session_key(project_id, session_id))
            if session_id is not None
            else self._find_project_handle(project_id)
        )
        return handle.loop if handle else None

    def get_sub_agent_manager(self):
        return self._sub_agent_manager

    async def start_all_dispatchers(self) -> None:
        """Create one queue dispatcher per project at daemon startup.

        The dispatcher is the project's session-lifecycle manager: it exists
        for the life of the project, independent of whether an agent is
        currently running. Creating them all at boot is what reconciles an
        agentless queue to IDLE and lets queue work resume without a prior
        manual agent start. Idempotent via _ensure_dispatcher.
        """
        if self._project_store is None:
            return
        try:
            projects = self._project_store.list_projects()
        except Exception:
            logger.exception("start_all_dispatchers: failed to list projects")
            return
        for project in projects:
            project_id = project.get("project_id")
            workspace = project.get("workspace") or ""
            if not project_id or not workspace:
                continue
            if project.get("deferred_seed"):
                # Spec 138: an imported project writes nothing (the queue
                # file included) until first use starts its dispatcher.
                continue
            try:
                await self._ensure_dispatcher(project_id, workspace)
            except Exception:
                logger.exception(
                    "start_all_dispatchers: failed to start dispatcher for %s",
                    project_id,
                )

    # ------------------------------------------------------------------
    # Idle eviction
    # ------------------------------------------------------------------
    # After N seconds with no user interaction, an idle session's runtime
    # resources (handle, sub-agents, sandbox) are torn down via stop_agent;
    # its browser pages stay for the live view until the browser's own idle
    # close (spec 175). A session with workers but no handle (a pinned chat)
    # gets the same timeout and gates and has its workers stopped
    # (``_evict_idle_handleless``). The next message cold-starts from the JSONL on disk —
    # measured at ~140ms (TASK/REPORT-restart-costs.md), invisible behind the
    # LLM round-trip. Hardcoded policy, not a user preference.
    # Ten minutes, not three (owner, 2026-11-15): a stopped Claude Code worker
    # answers its next message about 3 s later than a warm one (5.7 s vs 2.7 s
    # median, measured for spec 175), and a pause of a few minutes between
    # messages is the normal rhythm of a chat. Ten minutes still ends the
    # complaint (workers alive for days) and lets most follow-ups stay warm.
    # One constant for managed and pinned sessions.
    EVICTION_IDLE_TIMEOUT = 600   # seconds (10 minutes)
    EVICTION_SWEEP_INTERVAL = 60  # seconds between sweeps

    async def _evict_idle_once(self) -> list:
        """Run a single eviction pass. Returns the SessionKeys evicted.

        Only sessions that are BOTH idle longer than ``EVICTION_IDLE_TIMEOUT``
        AND in run-status ``idle`` are evicted. Running, pending_approval, and
        waiting sessions are never evicted regardless of idle time — their
        in-memory state (loop, approval, sub-agent poll) would be lost.

        A failure tearing down one session is logged and does not abort the
        sweep. Factored out of ``_eviction_sweep`` so the decision logic is
        unit-testable without the infinite loop.
        """
        now = time.time()
        to_evict = []
        for sk, handle in list(self._handles.items()):
            if now - handle.last_activity < self.EVICTION_IDLE_TIMEOUT:
                continue
            pid, sid = sk
            if self.get_run_status(pid, session_id=sid) != "idle":
                continue
            # Piece 3 Part B: eviction tears down sub-agents too, so only a
            # session whose sub-agents are ALL true-idle is evictable. A
            # working or background-running sub-agent blocks eviction, and
            # the inactivity timer resets on registered background-work
            # activity — never kill real work on a clock.
            if self._sub_agents_block_eviction(pid, sid):
                continue
            to_evict.append(sk)
        for sk in to_evict:
            pid, sid = sk
            logger.info("evicting idle project %s session %s", pid, sid)
            try:
                await self.stop_agent(pid, session_id=sid, keep_browser=True)
            except Exception:
                logger.warning(
                    "eviction failed for %s/%s", pid, sid, exc_info=True
                )
        to_evict.extend(await self._evict_idle_handleless())
        return to_evict

    async def _evict_idle_handleless(self) -> list:
        """Spec 175: the same eviction for sessions whose workers no manager
        handle owns (a pinned chat never creates one). Same timeout, same
        gates, and the workers' own stop; the browser pages are left alone."""
        sam = self._sub_agent_manager
        try:
            candidates = sam.idle_handleless_sessions(
                self._handles, self.EVICTION_IDLE_TIMEOUT)
        except Exception:
            return []
        if not isinstance(candidates, list):
            return []  # a partial manager (tests)
        evicted = []
        for pid, sid in candidates:
            if self._sub_agents_block_eviction(pid, sid):
                continue
            logger.info("evicting idle workers of project %s session %s "
                        "(no manager handle)", pid, sid)
            try:
                await sam.stop_all(pid, session_id=sid)
                evicted.append((pid, sid))
            except Exception:
                logger.warning(
                    "eviction failed for %s/%s", pid, sid, exc_info=True
                )
        return evicted

    def _sub_agents_block_eviction(self, project_id: str, session_id: str) -> bool:
        """True when a session's sub-agents make it non-evictable (Piece 3).

        Blocks eviction when:
        - any sub-agent is working or background-running (status != idle);
        - a degraded-path transport (no background-status support) has live
          descendants — conservative: we cannot classify them, so we do not
          kill them (may over-keep agents with warm infra; costs only RAM);
        - registered background work was active more recently than
          ``EVICTION_IDLE_TIMEOUT`` (the timer resets on background
          activity, not just turn events).

        Tolerant of partial managers (tests, degraded wiring): any failure to
        read sub-agent state preserves the legacy eviction decision.
        """
        if self._sub_agent_manager is None:
            return False
        try:
            active = self._sub_agent_manager.list_active(
                project_id, session_id=session_id,
            )
            if any(a.get("status") != "idle" for a in active):
                return True
            # `is True` keeps partially-mocked managers (tests) on the
            # legacy decision — a Mock return is not a positive signal.
            if self._sub_agent_manager.has_live_descendants_degraded(
                    project_id, session_id=session_id) is True:
                return True
            secs = self._sub_agent_manager.seconds_since_background_activity(
                project_id, session_id=session_id,
            )
            if isinstance(secs, (int, float)) and secs < self.EVICTION_IDLE_TIMEOUT:
                return True
        except Exception:
            return False
        return False

    async def _eviction_sweep(self) -> None:
        """Forever: sleep, then run one eviction pass. Cancelled on shutdown."""
        while True:
            await asyncio.sleep(self.EVICTION_SWEEP_INTERVAL)
            try:
                await self._evict_idle_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("eviction sweep iteration error", exc_info=True)
            # Spec 232: an agent whose update waits, pinned chats included.
            try:
                if self._agent_updates is not None:
                    await self._agent_updates.sweep(self.EVICTION_IDLE_TIMEOUT)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("agent update sweep error", exc_info=True)
            # Spec 175: the agent browser closes after its own idle period.
            try:
                if self._browser_manager is not None:
                    await self._browser_manager.close_if_idle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("browser idle check error", exc_info=True)

    def start_eviction(self) -> None:
        """Launch the idle-eviction sweep task. Idempotent. Called at daemon
        startup; the task is cancelled in ``shutdown``."""
        if self._eviction_task is not None and not self._eviction_task.done():
            return
        # Spec 224: forks a previous run left behind go first (startup).
        self._sweep_record_forks()
        self._eviction_task = asyncio.create_task(self._eviction_sweep())

    async def shutdown_dispatcher(self, project_id: str) -> None:
        """Tear down a single project's dispatcher (project-deletion path)."""
        dispatcher = self._dispatchers.pop(project_id, None)
        if dispatcher is not None:
            try:
                await dispatcher.shutdown()
            except Exception:
                logger.warning(
                    "dispatcher shutdown failed for %s", project_id, exc_info=True,
                )

    def is_onboarding_complete(self, project_id: str) -> bool:
        """True if the project has captured state (PROJECT_STATE.md exists).

        Mirrors the queue-start onboarding gate: the dispatcher must not
        auto-start an agent for a project that has never completed a chat
        session, because there is no captured context to operate against.
        """
        project = self._project_store.get_project(project_id) if self._project_store else None
        if not project:
            return False
        workspace = project.get("workspace", "")
        if not workspace:
            return False
        return os.path.exists(ProjectPaths(workspace).project_state)

    async def _ensure_dispatcher(self, project_id: str, workspace: str) -> None:
        """Create + start the dispatcher for this project if not already running."""
        existing = self._dispatchers.get(project_id)
        if existing is not None:
            return
        store = self.get_queue_store(project_id, workspace=workspace)
        max_runtime = 1800
        try:
            if hasattr(self._project_store, "get_max_runtime_seconds"):
                max_runtime = self._project_store.get_max_runtime_seconds(project_id)
        except Exception:
            pass
        dispatcher = QueueDispatcher(
            project_id=project_id,
            store=store,
            agent_manager=self,
            ws_manager=self._ws,
            max_runtime_seconds=max_runtime,
            workspace=workspace,
        )
        # D6: reclaim before starting the dispatch task. Doing it pre-start
        # ensures the first tick of _run sees a coherent queue.
        try:
            reclaim_summary = dispatcher.reclaim_on_startup()
            if reclaim_summary.get("reclaimed_items") or reclaim_summary.get("blocked_items"):
                logger.info(
                    "dispatcher(%s): startup reclaim: %s",
                    project_id, reclaim_summary,
                )
        except Exception:
            logger.exception(
                "dispatcher(%s): reclaim_on_startup raised; continuing",
                project_id,
            )
        self._dispatchers[project_id] = dispatcher
        await dispatcher.start()

    async def _start_loop(self, project_id: str, *,
                          session_id: str | None = None) -> None:
        """Start a new loop.run() on existing session (hot resume)."""
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        handle = self._handles.get(sk)
        if handle is None:
            return
        handle.last_activity = time.time()  # resume = activity; defer eviction
        self._note_goals_state_at_run_start(project_id, handle.loop)

        # Live-resolve the LLM provider/model/key from the CURRENT project
        # config at turn start (TASK-session-provider-live-resolve): a provider
        # switched in project settings takes effect on the next turn of every
        # existing session — never a creation-time snapshot. A material change
        # (provider/model/base_url/sdk/utility/fallbacks) rebuilds the clients;
        # otherwise only the API key is refreshed in place (no client churn on
        # the unchanged path). Resolution failure (e.g. project deleted
        # mid-flight) keeps the existing providers and falls back to the
        # legacy key-only refresh.
        loop = handle.loop
        task_before = handle.task
        fresh_cfg = None
        try:
            fresh_cfg = await self._abuild_agent_config_from_project(project_id, session_id)
        except Exception:
            logger.warning(
                "_start_loop(%s): live provider resolution failed; "
                "keeping existing providers", project_id, exc_info=True,
            )
        # The build ran off the loop (spec 101). If another resume started a
        # run meanwhile, or the handle was replaced, that run owns the turn —
        # it reads the same session, so whatever the caller appended is seen.
        if self._handles.get(sk) is not handle or handle.task is not task_before:
            return
        if fresh_cfg is not None and self._provider_config_changed(handle, fresh_cfg):
            provider, fallback_providers, utility_provider, model_info = (
                self._build_llm_providers(fresh_cfg)
            )
            handle.provider = provider
            loop._provider = provider
            loop._utility_provider = utility_provider
            loop._fallback_providers = fallback_providers
            loop._auth_fallback_provider = self._build_auth_fallback_provider(fresh_cfg)
            # 2026-12-02: the prompt follows the switch too. The context
            # manager was built with the old model's name and window, so the
            # first turn on the new model still said ``Model: <old>`` in its
            # Runtime line and compacted against the old window.
            rebind = getattr(getattr(loop, "_context_manager", None), "rebind_model", None)
            if callable(rebind):
                window = getattr(model_info, "context_window", None)
                rebind(
                    fresh_cfg.model,
                    model_context_limit=window if isinstance(window, int) else None,
                )
            # Fresh clients start unbound — point them at the live session.
            if hasattr(loop, "bind_session_headers"):
                loop.bind_session_headers()
            handle.config_snapshot.update({
                "model": fresh_cfg.model,
                "provider": fresh_cfg.provider,
                "sdk": fresh_cfg.sdk,
                "card_id": fresh_cfg.card_id,
                "card_name": fresh_cfg.card_name,
                "fallback_models": [fb.model for fb in fresh_cfg.llm_fallback_models],
            })
            logger.info(
                "_start_loop(%s): live-resolved LLM provider -> %s/%s",
                project_id, fresh_cfg.provider, fresh_cfg.model,
            )
            if _is_memory_session(handle.session):
                self._apply_memory_session_traits(
                    self._loop_providers(loop), getattr(loop, "_cache_session_id", None))
        else:
            if fresh_cfg is not None:
                fresh_key = fresh_cfg.api_key
            else:
                # Legacy derivation (project unresolvable): credential store →
                # global settings.
                cred_key = self._credential_store.get_api_key() if self._credential_store else None
                global_settings = self._settings_store.get() if self._settings_store else None
                fresh_key = (
                    cred_key
                    or (global_settings.llm.api_key if global_settings else None)
                    or ""
                )
            handle.provider.update_api_key(fresh_key)
            # Also update utility and fallback providers on the loop
            if hasattr(loop, '_utility_provider') and loop._utility_provider is not None:
                if loop._utility_provider is not handle.provider:
                    loop._utility_provider.update_api_key(fresh_key)
            if hasattr(loop, '_fallback_providers'):
                for fb in loop._fallback_providers:
                    fb.update_api_key(fresh_key)

        if fresh_cfg is not None:
            self._touch_card(fresh_cfg)

        task = asyncio.create_task(handle.loop.run())
        task.add_done_callback(
            self._on_loop_done(project_id, session_id=session_id)
        )
        handle.task = task
        self._mark_turn_start(make_session_key(project_id, session_id))

        self._broadcast(project_id, {
            "type": "agent.status",
            "project_id": project_id,
            "status": "running",
            "source": "management",
        }, session_id=session_id)

    def _on_message(self, project_id: str, session_id: str):
        """Returns callback for session.on_append.

        ``session_id`` is captured in the closure and forwarded to the
        translator so the WebSocket ``agent.activity`` / ``agent.status_summary``
        events carry it. Without it the frontend cannot attribute the event
        to a specific session and falls back to the holder heuristic, which
        races with holder resolution.
        """
        def callback(msg):
            # Spec 112 A6: the end-of-run memory record turn is silent live.
            # Its rows are persisted (tagged ``_kind: memory_record``) and the
            # chat's idle catch-up refetch renders the ones that edited a
            # file as a collapsed activity line; nothing streams or
            # broadcasts while it runs, so the reply the user already has
            # stays the reply.
            if msg.get("_kind") in ("memory_record", MEMORY_TIDY_KIND, ASK_CARD_KIND,
                                    WORKER_RESULT_KIND, OWN_AGENT_KIND):
                return
            self._activity_translator.on_message(msg, project_id, session_id=session_id)
        return callback

    def _on_queue_drained(self, project_id: str, session_id: str):
        """Returns callback for session.on_queue_drained.

        The loop's mid-run queue drain invokes it with the list of non-empty
        nonces it just appended to the session. Broadcasts one
        ``chat.pending_dispatched`` per nonce so the FE clears its same-session
        "Waiting…" line — the same payload shape as the ``_on_loop_done`` drain
        (agent_manager) and the cross-session ``_fire`` dispatch. The loop
        already fault-isolates this callback, so a raise here can't break the
        drain; guard None/empty nonces defensively regardless.
        """
        def callback(nonces):
            for nonce in nonces:
                if not nonce:
                    continue
                self._broadcast(project_id, {
                    "type": "chat.pending_dispatched",
                    "project_id": project_id,
                    "session_id": session_id,
                    "nonce": nonce,
                }, session_id=session_id)
        return callback

    def _on_stream(self, project_id: str, session_id: str):
        """Returns callback for session.on_stream."""
        def callback(chunk):
            self._activity_translator.on_stream_chunk(
                chunk, project_id, "management", session_id=session_id,
            )
        return callback

    # Piece 3 Part B: _MAX_IDLE_POLLS (the 300s busy-watchdog kill) is
    # REMOVED. No fixed clock may kill a working or background-running
    # sub-agent — the live-bug incident was this watchdog force-stopping a
    # correctly-busy agent mid-work. See _check_sub_agents_done.

    # Piece 3 Part E: how long teardown callers WAIT for sub-agent kills.
    # Must exceed SubAgentManager.TEARDOWN_WAIT_BUDGET-relevant inner budgets
    # (ADAPTER_STOP_TIMEOUT 15s + escalation grace) — the outer<inner
    # inversion was the force-drop leak. Expiry stops waiting, never the
    # (shielded) kill.
    SUB_AGENT_TEARDOWN_BUDGET = 25.0

    def _consume_wake_after_turn(self, sk: SessionKey) -> bool:
        """Read and clear the handle's defer-time wake flag (spec 091 §4)."""
        handle = self._handles.get(sk)
        if handle is None:
            return False
        # ``is True``: a stray non-bool attribute (e.g. on a mock) never wakes.
        flagged = getattr(handle, "wake_after_turn", False) is True
        handle.wake_after_turn = False
        return flagged

    @staticmethod
    def _terminal_unread(session) -> bool:
        """True when a wake-eligible sub-agent terminal row sits after the
        session's last assistant message — no LLM call has read it yet."""
        for msg in reversed(session.get_messages()):
            if msg.get("role") == "assistant":
                return False
            meta = msg.get("_meta") or {}
            if (meta.get("event") in _WAKE_EVENTS
                    and not meta.get("suppress_wake")):
                return True
        return False

    async def wake_if_unread(self, project_id: str, session_id: str) -> str:
        """Spec 195: the user switched the session back to Orbital. Rows held
        while it was pinned (``_pinned_now`` in ``inject_system_message`` and
        ``_on_loop_done``) are durable and still wake-eligible; start ONE turn
        when one is unread, so every held result is read in one round.

        - loop running (it was mid-turn through the pin): set the turn's wake
          flag; ``_on_loop_done`` honours it only while a row is still unread;
        - live and idle: ``_start_loop`` when ``_terminal_unread``;
        - evicted: hydrate and start, the same way the inject path does.
        Returns ``"pinned" | "running" | "nothing" | "delivered" |
        "no_session" | "persisted"``. Never raises.
        """
        try:
            live_sid, handle = await self._live_handle_for(project_id, session_id)
            if handle is not None:
                if _pinned_now(handle.session):
                    return "pinned"
                if handle.task is not None and not handle.task.done():
                    handle.wake_after_turn = True
                    return "running"
                if not self._terminal_unread(handle.session):
                    return "nothing"
                logger.info("wake_if_unread(%s/%s): unpinned with a held row; "
                            "waking Orbital", project_id, live_sid)
                await self._start_loop(project_id, session_id=live_sid)
                return "delivered"
            loaded = await self._hydrate_session(project_id, session_id)
            if (await self._live_handle_for(project_id, session_id))[1] is not None:
                return await self.wake_if_unread(project_id, session_id)
            if loaded is None:
                return "no_session"
            if _pinned_now(loaded):
                return "pinned"
            if not self._terminal_unread(loaded):
                return "nothing"
            logger.info("wake_if_unread(%s/%s): unpinned with a held row; "
                        "hydrating and waking Orbital", project_id, session_id)
            config = await self._abuild_agent_config_from_project(
                project_id, loaded.session_uuid)
            await self.start_agent(
                project_id, config, initial_message=None,
                session_id=loaded.session_uuid, session=loaded,
            )
            return "delivered"
        except Exception as exc:
            logger.warning("wake_if_unread(%s/%s) failed; the held rows stay "
                           "in the session", project_id, session_id, exc_info=True)
            self._note_wake_failed(project_id, session_id, exc)
            return "persisted"

    async def _live_handle_for(self, project_id: str, session_id: str):
        """``(handle key's session id, handle)`` for a session addressed by
        F1 or F2 (the PATCH route's id), or ``(None, None)``. Matches the way
        ``patch_session`` finds the live handle."""
        handle = self._handles.get(make_session_key(project_id, session_id))
        if handle is not None:
            return session_id, handle
        resolved = await asyncio.to_thread(
            self._resolve_session_uuid_on_disk, project_id, session_id)
        if resolved is None:
            return None, None
        session_uuid = resolved[0]
        for (pid, sid), live in list(self._handles.items()):
            if pid == project_id and (
                    sid == session_uuid
                    or getattr(live.session, "session_uuid", None) == session_uuid):
                return sid, live
        return None, None

    def _on_loop_done(self, project_id: str, *,
                      session_id: str | None = None):
        """Returns done-callback for the loop asyncio.Task.

        ``session_id`` selects which handle in ``_handles`` this callback
        targets. When omitted, the default session is assumed (single-loop
        back-compat path used by hot-resume).
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)

        def callback(task: asyncio.Task):
            # Consume this turn's wake decision before any early return below,
            # so it can never carry into a later turn (spec 091 §4).
            wake_after_turn = self._consume_wake_after_turn(sk)
            # Spec 222 §5.6: the run is over unless it paused on an approval
            # (the same turn resumes after the answer).
            paused = self._handles.get(sk)
            if not (paused is not None and getattr(
                    paused.session, "_paused_for_approval", False) is True):
                self._turn_starts_map().pop(sk, None)
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                self._set_last_terminal_event(
                    project_id, session_id, "stopped",
                )
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "idle",
                    "source": "management",
                }, session_id=session_id)
                # Turn ended terminally without draining its same-session queue
                # → clear any leftover "Waiting…" lines (Finding 1).
                self._clear_same_session_pending(project_id, session_id)
                return
            if exc:
                self._record_loop_error(project_id, session_id, exc)
                # Errored turn left its same-session queue undrained → clear any
                # leftover "Waiting…" lines (Finding 1).
                self._clear_same_session_pending(project_id, session_id)
                return

            handle = self._handles.get(sk)
            if not handle:
                return
            if handle.session.is_stopped():
                # Leftover queued messages go with the handle: say so BEFORE
                # dropping it (the helper reads session._queue via the handle).
                self._drop_same_session_pending(project_id, session_id)
                self._handles.pop(sk, None)
                self._set_last_terminal_event(
                    project_id, session_id, "stopped",
                )
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "idle",
                }, session_id=session_id)
                return

            # Surface a terminal LLM failure the loop handled INTERNALLY
            # (ABORT 401/403/400 or retries-exhausted): the loop appends a
            # session system row and ends normally, so task.exception() is
            # None and the `exc` branch above never fires. Without this the
            # UI showed nothing for e.g. a wrong API key. isinstance guards
            # against mocks/stale attributes.
            loop_err = getattr(getattr(handle, "loop", None),
                               "last_llm_error", None)
            if isinstance(loop_err, BaseException):
                self._record_loop_error(project_id, session_id, loop_err)

            # Drain any deferred messages (lifecycle notifications). A
            # negative-terminal sub-agent event (error/failed/stopped)
            # dropped in here mid-turn must wake the management loop the
            # same way a queued user message does below — otherwise a fast
            # mid-turn sub-agent failure just sits appended in session
            # history until the user happens to send something else
            # (backlog #23 D1; diagnosed live via a codex 400 the user never
            # saw addressed). Backlog #28 widens that scope from the negative
            # terminals to EVERY tagged terminal — `completed`, `interrupted`
            # and the fanout join summary share the identical gap — so the
            # tag alone now means "a sub-agent reached a terminal state
            # mid-turn, wake". Matching on the event rather than a kind list
            # is what keeps a future producer from silently re-opening the
            # gap by tagging itself with a kind nobody added here.
            # suppress_wake (spec 074): a pinned dispatch's terminal event is
            # the one exception — it still APPENDS (row above) but must not
            # hot-resume the management loop. Opt-in flag stamped only by the
            # lifecycle observer for user_pinned dispatches; every unflagged
            # terminal keeps waking exactly as before.
            wake_on_deferred_terminal = False
            for msg in handle.session.pop_deferred_messages():
                handle.session.append(msg)
                meta = msg.get("_meta") or {}
                if (meta.get("event") in _WAKE_EVENTS
                        and not meta.get("suppress_wake")):
                    wake_on_deferred_terminal = True
            # Spec 091 §4: the scan above only sees a row deferred after the
            # loop's own finally already drained the buffer — the rare case.
            # The common one was recorded at defer time. Honour it only while
            # the terminal is still unread: one drained after a tool batch is
            # read by that turn's next LLM call, and waking again for it would
            # re-run a turn that has already answered it.
            if (wake_after_turn and not wake_on_deferred_terminal
                    and self._terminal_unread(handle.session)):
                wake_on_deferred_terminal = True
            if _pinned_now(handle.session):
                # Spec 195: pinned during this turn. What it drained stays
                # unread and wake-eligible; the switch back wakes it.
                wake_on_deferred_terminal = False

            # Check if paused for approval FIRST — don't drain the queue
            # or broadcast idle while a tool call is awaiting user decision.
            # Queued messages will be drained after the approval is resolved.
            if handle.session._paused_for_approval:
                # Hands-off runs must not hang on a human forever: a fresh
                # request_network_access pause gets a background auto-deny
                # timer here (check-in/supervised keep the unbounded wait —
                # a late approval must still be honored for those presets).
                if handle.interceptor is not None:
                    for tc_id, data in list(
                        handle.interceptor._pending_approvals.items()
                    ):
                        self._maybe_schedule_network_approval_timeout(
                            project_id, session_id, tc_id,
                            data.get("tool_name", ""),
                            getattr(handle.interceptor, "_preset", None),
                            kind=data.get("kind"),
                        )
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "pending_approval",
                    "source": "management",
                }, session_id=session_id)
                # Notify all clients that the global blocked count changed
                # (this session just entered pending_approval).
                self._broadcast_blocked_count()
                return

            # Drain messages queued while the loop was running (e.g. during
            # the session-end LLM call).  If any exist, append them to the
            # session and hot-resume the loop so they get processed. A
            # deferred negative-terminal event with no queued user message
            # alongside it takes the same resume branch (D1 above) — the
            # `for` loop below is simply a no-op when `queued` is empty.
            queued = handle.session.pop_queued_messages()
            if queued or wake_on_deferred_terminal:
                for q_item in queued:
                    if isinstance(q_item, tuple):
                        q_content, q_nonce = q_item
                    else:
                        q_content, q_nonce = q_item, None
                    q_msg = {
                        "role": "user",
                        "content": q_content,
                        "source": "user",
                    }
                    if q_nonce:
                        q_msg["nonce"] = q_nonce
                    handle.session.append(q_msg)
                    # A same-session queued message is now being dispatched —
                    # tell the FE to clear its waiting line (mirrors the
                    # cross-session chat.pending_dispatched, spec 006 §11d.3).
                    # Skip None-nonce drains (no FE bubble to clear).
                    if q_nonce:
                        self._broadcast(project_id, {
                            "type": "chat.pending_dispatched",
                            "project_id": project_id,
                            "session_id": session_id,
                            "nonce": q_nonce,
                        }, session_id=session_id)
                asyncio.ensure_future(
                    self._start_loop(project_id, session_id=session_id)
                )
                return

            # Check if sub-agents are still actively running (turn open).
            # Piece 3 Part B: only status=="running" counts as busy for the
            # awaiting poll — "background-running" means the TURN is done
            # (on_completed already fired); the management session must not
            # sit in "waiting" for background work.
            active = self._sub_agent_manager.list_active(
                project_id, session_id=session_id,
            )
            busy = [a for a in active if a.get("status") == "running"]
            if busy:
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "waiting",
                    "source": "management",
                }, session_id=session_id)
                # A poll from before this turn may not have seen the turn at
                # all when it was short; this one replaces it.
                previous_poll = self._idle_poll_tasks.get(
                    make_session_key(project_id, session_id))
                if previous_poll is not None:
                    previous_poll.cancel()
                poll_task = asyncio.ensure_future(
                    self._check_sub_agents_done(project_id, session_id=session_id)
                )
                self._idle_poll_tasks[make_session_key(project_id, session_id)] = poll_task
            else:
                # Piece 3 Part B: NO turn-boundary reap. Alive-but-idle
                # agents wait for the next dispatch (live adapters are
                # reused cleanly — REPORT-piece3-prerequisites.md Phase A)
                # and background-running agents keep their work. The ONLY
                # non-teardown reaper is the inactivity eviction
                # (_evict_idle_once), gated on true-idle status.
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "idle",
                    "source": "management",
                }, session_id=session_id)
                if not _is_memory_session(handle.session):
                    self.topic_upkeep(project_id, session_id)

            # Allow system sleep again if no agents remain.
            self._allow_sleep_if_idle()
        return callback

    async def _reap_idle_sub_agents(self, project_id: str, *,
                                    session_id: str | None = None) -> None:
        """Stop ONLY sub-agents whose status is 'idle' (Piece 3 Part B).

        Used when the owning session is gone mid-poll: idle adapters are
        reaped losslessly (resume restores their context); agents that are
        working or background-running are NEVER reactively killed — they
        finish (or go idle) and the inactivity eviction collects them later.
        """
        try:
            active = self._sub_agent_manager.list_active(
                project_id, session_id=session_id,
            )
        except Exception:
            return
        for a in active:
            if a.get("status") != "idle":
                logger.info(
                    "leaving non-idle sub-agent %s alive for %s/%s "
                    "(status=%s — no reactive kill; Piece 3)",
                    a.get("handle"), project_id, session_id, a.get("status"),
                )
                continue
            try:
                await asyncio.wait_for(
                    self._sub_agent_manager.stop(
                        project_id, a["handle"], session_id=session_id,
                    ),
                    timeout=self._sub_agent_manager.ADAPTER_STOP_TIMEOUT * 2,
                )
            except (asyncio.TimeoutError, Exception):
                logger.warning(
                    "idle reap of %s failed for %s/%s",
                    a.get("handle"), project_id, session_id, exc_info=True,
                )

    async def _check_sub_agents_done(self, project_id: str, *,
                                     session_id: str | None = None) -> None:
        """Poll until no sub-agent has an OPEN TURN, then broadcast idle.

        Piece 3 Part B: this poll is STATUS-ONLY. The 300s busy-watchdog
        force-stop that used to live at the end of this loop is removed — it
        was killing correctly-busy agents mid-work (the signal was right, the
        policy was wrong; a healthy 262s nested run survived it by 37s). No
        fixed clock may kill a working or background-running agent. The poll
        runs until the turn closes, a new loop starts, or the session goes
        away; a long-busy sub-agent just keeps the session in "waiting" —
        honestly.

        ``session_id`` selects the session whose handle gates the poll;
        defaults to the single-loop default session.
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        polls = 0
        while True:
            await asyncio.sleep(2.0)
            polls += 1

            handle = self._handles.get(sk)
            if handle is None or handle.session.is_stopped():
                # Session gone mid-wait. Reap ONLY idle adapters — never
                # working/background-running ones (no reactive kills).
                await self._reap_idle_sub_agents(
                    project_id, session_id=session_id,
                )
                return

            # A new loop started — stop polling, loop callback will handle status
            if handle.task is not None and not handle.task.done():
                return

            active = self._sub_agent_manager.list_active(
                project_id, session_id=session_id,
            )
            busy = [a for a in active if a.get("status") == "running"]
            if not busy:
                # Turn(s) finished — NO reap (Part B). Idle/background
                # agents stay alive for reuse; eviction is the only
                # non-teardown reaper.
                self._broadcast(project_id, {
                    "type": "agent.status",
                    "project_id": project_id,
                    "status": "idle",
                    "source": "management",
                }, session_id=session_id)
                return

            if polls % 150 == 0:  # one line every ~5 minutes, not a kill
                logger.info(
                    "sub-agents %s still busy after ~%ds for %s/%s — waiting "
                    "(no reactive kill; Piece 3)",
                    [a.get("handle") for a in busy], polls * 2, project_id,
                    session_id,
                )
