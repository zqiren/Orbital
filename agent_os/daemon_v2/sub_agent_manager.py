# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sub-agent lifecycle management.

Owns all sub-agent adapters. Provides interface for AgentMessageTool.
"""

import asyncio
import functools
import hashlib
import json
import logging
import os
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

from agent_os import people, telemetry
from agent_os.people import tool as person_tool
from agent_os.telemetry.diagnostics import (
    classify_stderr,
    clean_version,
    error_class_of,
    install_kind_of,
)
from agent_os.agent import topic_move, topics
from agent_os.agent.adapters.cli_adapter import CLIAdapter
from agent_os.agent.prompt_builder import Autonomy
from agent_os.agent.project_paths import ProjectPaths
from agent_os.agent.supervisor import says_on, strip_supervisor
from agent_os.agents.setup_engine import StaleOkView
from agent_os.agents.setup_types import AgentSetupStatus, handshake_failed
from agent_os.daemon_v2.job_launcher import ensure_launcher, worker_instructions
from agent_os.daemon_v2.dispatch_tools import (
    TOKEN_ENV as DISPATCH_TOKEN_ENV,
    TOP_INITIATORS,
    WORKER_INITIATOR_PREFIX,
    DispatchContext,
    no_dispatch_note,
    seat_note,
    session_search_note,
)
from agent_os.daemon_v2.fanout import (
    MAX_RUNTIME_S as _FANOUT_MAX_RUNTIME_S,
    STALL_AFTER_S as _FANOUT_STALL_AFTER_S,
)
from agent_os.daemon_v2.sub_agent_visibility import resolve_visible_sub_agent_slugs
from agent_os.daemon_v2.update_gate import UpdateGate, process_alive
from agent_os.daemon_v2.models import (
    SessionKey,
    detect_os,
    make_session_key,
)

logger = logging.getLogger(__name__)


MAX_CONCURRENT_SUBAGENTS = 5  # Max active sub-agents per project
# Spec 140 R3: a fanout starts worker 1 alone and starts the others once its
# first LLM call has returned a first token (its prompt prefix is then in the
# provider's cache, so the others hit it), or after this many seconds anyway.
FANOUT_STAGGER_TIMEOUT_S = 20.0


@dataclass
class HeldUserRow:
    """The chat row of a user's direct send, held back until it is sent.

    The composer's queue block (2026-11-24): a message waiting behind an
    outside agent's current task is not in the chat yet. Its row is written
    when the prompt is dispatched (or, if the queue is dropped, just before
    the "not sent" marker that explains it), stamped with that moment, so
    the chat shows what was really sent and in the order it went out.
    ``persist_fn`` is the route's ``persist_mention_message`` call; one
    write at most, whoever asks first.
    """

    row: dict
    persist_fn: object  # async (row) -> object
    text: str = ""
    attachments: list | None = None
    # The asks this message answers ({id, answer, closed}): taking it back
    # while it waits reopens the ones it closed.
    answers: list = field(default_factory=list)
    queued_at: str = ""
    persisted: bool = False

    def __post_init__(self):
        if not self.queued_at:
            self.queued_at = str(self.row.get("timestamp") or "")

    async def persist(self) -> None:
        if self.persisted:
            return
        self.persisted = True
        self.row["timestamp"] = datetime.now(timezone.utc).isoformat()
        try:
            await self.persist_fn(self.row)
        except Exception:
            logger.exception("could not write a held user row (nonce=%s)",
                             self.row.get("nonce"))


@dataclass
class _QueuedPrompt:
    """One provider turn waiting behind the active turn for a handle."""

    message: str
    dispatch_id: str
    transcript_path: str
    initiator: str = "management_agent"
    # Spec 184: a turn the daemon started (memory reminder, worker result,
    # job message) — never a user taking the worker over.
    daemon_turn: bool = False
    # The user's chat row, written when this prompt goes out (HeldUserRow).
    held_row: "HeldUserRow | None" = None
    # A daemon turn the user never sees (the pinned worker's memory record
    # turn): while it runs the worker is busy inside the daemon (queue, lock,
    # steer) but reads not-running on every user-facing surface, and its
    # live output is not broadcast (``_published_status``).
    hidden: bool = False
    # ``send(fresh=True)`` held during an update (spec 232): the thread is
    # reset when it goes out.
    fresh: bool = False


#: The loopback entries every seat-holder needs in NO_PROXY (spec 184 §5.2).
_LOOPBACK_NO_PROXY = ("127.0.0.1", "localhost")


def _loopback_no_proxy(env: dict | None, inherited, *,
                       windows: bool = os.name == "nt") -> dict:
    """``NO_PROXY`` / ``no_proxy`` for a seat-holder's spawn env, each built
    from the value the worker would actually get (its own ``env`` entry, else
    the daemon's ``inherited`` one, else empty) with the loopback entries it
    lacks appended. ``config.env`` overrides the inherited environment in
    every transport, so building from the daemon's value alone would
    overwrite a user's own entry. Returns only those keys: on Windows one,
    ``NO_PROXY`` (names are case-insensitive there, so two spellings would
    be a duplicate entry in the child's environment block)."""
    out = {}
    for name in (("NO_PROXY",) if windows else ("NO_PROXY", "no_proxy")):
        if env and name in env and env[name] is not None:
            value = str(env[name])
        else:
            value = str(inherited.get(name) or "") if inherited else ""
        entries = [e.strip() for e in value.split(",")]
        missing = [h for h in _LOOPBACK_NO_PROXY if h not in entries]
        kept = value.strip().rstrip(",")
        out[name] = ",".join(([kept] if kept else []) + missing) if missing else value
    return out


def _terminal_reported(adapter) -> bool:
    """True once an Orbital worker's one terminal was reported by the cut-off
    or the user stop (batch 1214 round 2); its send's own ending is then
    silent. Strict ``is True``: a MagicMock adapter is never flagged."""
    return getattr(adapter, "_terminal_reported", False) is True


def _human_duration(seconds: float) -> str:
    if seconds >= 120:
        return f"{round(seconds / 60)} minutes"
    if seconds >= 60:
        return "1 minute"
    return f"{seconds:g} seconds"


#: How much of a cut-off worker's partial text its dispatcher reads.
_PARTIAL_CAP = 2000


def orbital_cut_off_text(reason: str, limit_s: float, partial: str) -> str:
    """What the seat-holder (and the card) read when an Orbital worker hit a
    limit. No trailing period: ``_did_not_finish`` continues the sentence."""
    if reason == "stalled":
        why = (f"Orbital stopped it after {_human_duration(limit_s)} with no "
               "progress (it looked stuck)")
    else:
        why = (f"Orbital stopped it at the time limit for one worker "
               f"({_human_duration(limit_s)})")
    partial = (partial or "").strip()
    if not partial:
        return f"{why}. It produced no output before it was stopped"
    if len(partial) > _PARTIAL_CAP:
        partial = partial[:_PARTIAL_CAP].rstrip() + " …"
    return f"{why}. What it wrote before it was stopped:\n{partial}\n(end of partial output)"


class SubAgentManager:
    """Owns all sub-agent adapters. Provides interface for AgentMessageTool."""

    # Piece 3 Part E — teardown budgets, ordered OUTER > INNER (the old
    # inversion — caller 5.0s < adapter 6.0s — is what cancelled kills
    # mid-flight into the force-drop leak):
    #
    # ADAPTER_STOP_TIMEOUT bounds adapter.stop() itself and must exceed the
    # transport's real kill budget. The SDK path is the worst case: bg-task
    # cancel wait (5s) + disconnect + kill_process_tree (SIGTERM grace +
    # SIGKILL grace + parent reap ≈ 4s) — 6.0 was BELOW it, so any adapter
    # with descendants timed out by construction (reproduced 3× in the
    # piece-3 probes). On exceeding it we now ESCALATE to a direct
    # snapshotted tree kill and confirm — never force-drop.
    ADAPTER_STOP_TIMEOUT = 15.0
    # Straggler escalation grace per phase (wait → terminate → wait → kill →
    # wait) in _reap_stragglers.
    STOP_CONFIRM_GRACE = 3.0
    # How long stop() WAITS for the (shielded) teardown task. On expiry the
    # caller returns; the kill keeps running to confirmation in the
    # background — waiting is bounded, killing is not abandoned.
    TEARDOWN_WAIT_BUDGET = 30.0
    # Batch 1214 round 2: the limits of one Orbital worker a seat-holder
    # starts, the fanout group's own (``fanout.MAX_RUNTIME_S`` /
    # ``STALL_AFTER_S``), enforced by the same ``fanout.watch_limits`` clock.
    # Class-level so a test (or a smoke launcher) can shorten them; there is
    # no user setting.
    ORBITAL_WORKER_MAX_RUNTIME_S: float = _FANOUT_MAX_RUNTIME_S
    ORBITAL_WORKER_STALL_S: float = _FANOUT_STALL_AFTER_S

    def __init__(self, process_manager, adapter_configs: dict | None = None,
                 platform_provider=None, registry=None, setup_engine=None,
                 project_store=None, lifecycle_observer=None,
                 ws_manager=None):
        self._process_manager = process_manager
        self._adapter_configs = adapter_configs or {}  # handle -> AdapterConfig (legacy)
        self._platform_provider = platform_provider
        self._registry = registry
        self._setup_engine = setup_engine
        self._project_store = project_store
        self._lifecycle_observer = lifecycle_observer
        # Batch 1110 item 13: strong refs to the early thread-record tasks.
        self._thread_sink_tasks: set = set()
        # WebSocketManager used to surface CLAUDE.md interference banners.
        # Optional: when None we fall back to process_manager._ws if set.
        self._ws_manager = ws_manager
        # Resume persistence (TASK-resume-persistence): resolver wired at
        # bootstrap to AgentManager.get_session so dispatch can read the
        # per-(SessionKey, handle) thread records without SubAgentManager
        # holding an AgentManager reference. None => resume disabled
        # (every spawn is fresh/first_spawn).
        self._session_resolver = None
        # Spec 149: per-conversation model/effort overrides, read through
        # from the session meta once per (project, session) and kept here so
        # a minted-but-unwritten session can hold a pick until its first send.
        self._session_params: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
        # Keys of ``_session_params`` that are the session's whole answer
        # (``Session.sub_agent_params_own``); any other cached key is a
        # session from before models were per session (2026-12-26).
        self._session_params_own: set[tuple[str, str]] = set()
        self._session_params_unsaved: set[tuple[str, str]] = set()
        # ``_adapters`` is keyed by ``SessionKey == (project_id, session_id)``
        # so each chat session within a project owns an independent slate of
        # active sub-agents. Single-loop callers route through
        # ``DEFAULT_SESSION_ID`` via ``_resolve_session_id``.
        self._adapters: dict[SessionKey, dict[str, object]] = {}
        # Spec 175: when each session last dispatched to a worker or had a
        # worker turn end (monotonic). The idle sweep's clock for sessions
        # no manager handle owns (a pinned chat); see ``idle_handleless_sessions``.
        self._last_worker_activity: dict[SessionKey, float] = {}
        # Spec 171 A3: one start at a time per (session, worker); see
        # ``_start_from_registry_once``.
        self._inflight_starts: dict[tuple[SessionKey, str], asyncio.Future] = {}
        # Piece 3 Part E (keying fix): transcripts are SESSION-scoped —
        # (project_id, session_id, handle) -> SubAgentTranscript. Two chat
        # sessions running the same handle must not clobber each other's
        # transcript reference.
        self._transcripts: dict[tuple[str, str, str], object] = {}
        # Per-session lifecycle lock — concurrent sub-agent dispatch from
        # two sessions in the same project must not serialize behind a
        # single project-level lock.
        self._lifecycle_locks: dict[SessionKey, asyncio.Lock] = {}
        self._stopping: set[SessionKey] = set()  # sessions currently in stop_all
        # CLAUDE.md interference state for this orbital session.
        # Maps (project_id, content_hash) -> "warned" | "dismissed".
        # Cleared on daemon restart (in-memory only).
        self._claudemd_warning_state: dict[tuple[str, str], str] = {}
        # Why the last ``start()`` for (project_id, handle) returned an
        # "Error: …" string (spec 113 A2/A6, spec 116 D5): a reason enum plus
        # structured diagnostics. Read by ``send()`` for the telemetry row
        # and by the inject route for the chat row's ``_meta``; reset at the
        # start of every attempt.
        self._start_failures: dict[tuple[str, str], dict] = {}
        # Per-(project_id, agent_slug) locks guarding ORBITAL-SIDE writes to a
        # sub-agent's MEMORY.md. Track F4 / dispatch 2026-05-20 §5.
        #
        # PARTIAL COVERAGE: this protects Orbital's own touches (lazy creation
        # via ensure_memory_md, UI overwrite via the PUT endpoint, future
        # Orbital-side reads). It does NOT prevent claude.exe from racing
        # directly against the file — that path is entirely external to the
        # daemon (per TASK/INVESTIGATION-sub-agent-memory-write-path.md Track D
        # 2026-05-20). Intercepting claude.exe's I/O is architectural rework,
        # explicitly out of F4's scope (§5.3).
        self._memory_write_locks: dict[tuple[str, str], asyncio.Lock] = {}
        # Fanout wiring (spec 009, Task 2/6): both None until app startup sets
        # them post-construction (mirrors ``_lifecycle_observer``'s own
        # pattern above). ``_fanout_registry`` is the join/gather core
        # (agent_os/daemon_v2/fanout.py); ``_worker_deps_factory`` is
        # ``(project_id, session_id) -> WorkerDeps``, built by Task 6 from
        # Task 3's ``make_tool_registry``. Either being None means
        # ``dispatch_fanout`` cannot run yet — it fails closed with an
        # "unavailable" error rather than raising.
        self._fanout_registry = None
        # Spec 140 R3: strong refs to the "start the rest of the fanout"
        # tasks (asyncio keeps only weak refs to bare create_task results).
        self._fanout_stagger_tasks: set[asyncio.Task] = set()
        self._worker_deps_factory = None
        # Batch 1214: ``project_id -> [card name, ...] | None`` — the saved
        # models an Orbital worker the seat-holder starts can run on, None
        # when no model resolves for the project (keyless). Wired at app
        # startup to ``AgentManager.orbital_worker_models``; None (tests, an
        # unwired manager) offers no Orbital worker.
        self._orbital_worker_models = None
        # Strong refs to the reap tasks of finished Orbital workers.
        self._orbital_reap_tasks: set[asyncio.Task] = set()
        # Round 2: ``(project_id, session_id, handle) -> (clock, watcher)`` for
        # every running Orbital worker. ``clock`` is the ``FanoutTask`` record
        # ``fanout.watch_limits`` reads (status + last activity); ``watcher``
        # is the task that cuts the worker off when a limit trips.
        self._orbital_watch: dict[tuple[str, str, str], tuple] = {}
        # Session worktree (2026-12-03): ``(project_id, session_id) -> folder``
        # (``AgentManager.session_working_dir``), set at app startup. None
        # (tests, an unwired manager) = workers launch in the project folder.
        self._working_dir_resolver = None
        # ``(project_id, session_id) -> worktree meta | None``
        # (``AgentManager.session_worktree``): the worker brief's "started
        # from" branch. None = the brief names no branch.
        self._worktree_resolver = None
        # ``() -> (global preferences path, user memory path)``
        # (``AgentManager.user_file_paths``), set at app startup: the worker
        # prompt names the same user files the manager reads. None (tests, an
        # unwired manager) = the prompt names neither.
        self._user_files_resolver = None
        # Prompt execution is serialized independently for every owning
        # management session and sub-agent handle.  The existing
        # ProcessManager dispatch-id deque labels transcript boundaries; it
        # does not prevent a second provider prompt from cancelling or racing
        # the first.  This queue owns that execution invariant.
        self._prompt_queues: dict[tuple[str, str, str], deque[_QueuedPrompt]] = {}
        self._prompt_active: set[tuple[str, str, str]] = set()
        # Strong refs for queued-prompt drains that must first rebuild a dead
        # transport (spec 098); see _rebuild_and_drain.
        self._rebuild_tasks: set[asyncio.Task] = set()
        # Strong refs to the tasks that send what an update held (spec 232).
        self._release_tasks: set[asyncio.Task] = set()
        # "Approve all" is Orbital's existing temporary (10 minute) bypass,
        # never a request for a provider-persistent allow grant.
        self._permission_bypass_until: dict[tuple[str, str, str], float] = {}
        # Spec 161: bearer token -> the top-of-session worker it was minted
        # for. In memory only; a token dies with its adapter (stop, rebuild,
        # eviction). ``_dispatch_url`` is set by ``attach_dispatch_server``
        # when the daemon's /mcp endpoint exists; None means no worker gets
        # the dispatch tool.
        self._dispatch_tokens: dict[str, DispatchContext] = {}
        # Per agent, whether its last spawn at the top of a session got the
        # dispatch tool (absent = never spawned there since the daemon started).
        self._seat_can_dispatch: dict[str, bool] = {}
        self._dispatch_url: str | None = None
        # Whether that endpoint also serves the seat-holder list_sessions /
        # read_session (set by ``attach_dispatch_server``).
        self._serves_session_tools = False
        # Connectors shared with workers: the ConnectorManager (set by
        # ``attach_dispatch_server``; None = no worker gets connectors) and
        # the writes waiting on the user, request id -> {key, future, ...}.
        self._connector_manager = None
        self._connector_approvals: dict[str, dict] = {}
        # Spec 184 §5.1: the one in-flight takeover rebuild per (project,
        # session, handle). A send for that key waits for it; nothing else
        # starts a second one. Keys in ``_quiet_respawn`` push no status
        # between the old process and its successor (no chip blink).
        self._takeover_flights: dict[tuple[str, str, str], asyncio.Task] = {}
        self._quiet_respawn: set[tuple[str, str, str]] = set()
        # The last ``sub_agent.status`` broadcast per (project, session,
        # handle): ``_publish_status`` sends only when this changes.
        self._last_status: dict[tuple[str, str, str], tuple] = {}
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        registry = getattr(self._process_manager, "background_work", None)
        if isinstance(registry, BackgroundWorkRegistry):
            registry.set_listener(self._on_background_work_change)

        # ProcessManager observes the genuine streaming turn boundary.  Keep
        # this duck-typed so focused tests and older embedders can supply a
        # lightweight process-manager double.
        if hasattr(self._process_manager, "set_turn_closed_callback"):
            self._process_manager.set_turn_closed_callback(
                self._on_prompt_turn_closed)
        else:
            self._process_manager.on_turn_closed = self._on_prompt_turn_closed
        if hasattr(self._process_manager, "set_permission_request_callback"):
            self._process_manager.set_permission_request_callback(
                self._on_permission_request)
        else:
            self._process_manager.on_permission_request = self._on_permission_request

    @staticmethod
    def _resolve_session_id(session_id: str | None) -> str:
        """Resolve a sub-agent's parent session id (seam 3 / D1).

        A sub-agent ALWAYS has a parent session, so ``None`` here is a real
        programming bug — it is a hard raise, never a fallback. This is the
        deliberate None-policy difference from the project-level resolver
        (which maps None → holder / persistent chat); the common non-None
        passthrough is the shared ``resolve_session_id`` rule.
        """
        from agent_os.daemon_v2.models import resolve_session_id

        def _required():
            raise ValueError(
                "sub-agent session_id is required (a sub-agent always has a "
                "parent session); got None"
            )
        return resolve_session_id(session_id, on_none=_required)

    def _get_lock(self, project_id: str,
                  session_id: str | None = None) -> asyncio.Lock:
        """Get or create the per-session lifecycle lock."""
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        lock = self._lifecycle_locks.get(sk)
        if lock is None:
            lock = asyncio.Lock()
            self._lifecycle_locks[sk] = lock
        return lock

    def _get_memory_write_lock(
        self, project_id: str, agent_slug: str,
    ) -> asyncio.Lock:
        """Get or lazily create the per-(project, agent) MEMORY.md write lock.

        Synchronous dict op; the returned lock is acquired via ``async with``
        at the call site. See ``self._memory_write_locks`` docstring above
        for the partial-coverage caveat: this lock only serializes
        Orbital-mediated writes, not claude.exe's own direct file writes.
        """
        key = (project_id, agent_slug)
        lock = self._memory_write_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._memory_write_locks[key] = lock
        return lock

    async def ensure_memory_md_locked(
        self, workspace: str, project_id: str, agent_slug: str,
    ) -> str:
        """Lock-guarded wrapper around ``ensure_memory_md``.

        Used by ``_start_from_registry`` at lazy-create time. Returns the
        MEMORY.md path. PARTIAL COVERAGE caveat applies — see
        ``self._memory_write_locks``.
        """
        from agent_os.agent.sub_agent_prompt import ensure_memory_md
        lock = self._get_memory_write_lock(project_id, agent_slug)
        async with lock:
            return ensure_memory_md(workspace, agent_slug)

    async def write_memory_md(
        self, workspace: str, project_id: str, agent_slug: str, content: str,
    ) -> str:
        """Lock-guarded full-overwrite write of MEMORY.md.

        Used by the UI overwrite endpoint at
        ``agent_os/api/routes/agents_v2.py:update_sub_agent_memory``.
        Creates the parent directory if missing, writes the full content,
        returns the path. PARTIAL COVERAGE caveat applies — see
        ``self._memory_write_locks``.
        """
        from agent_os.agent.sub_agent_prompt import _memory_md_path
        path = _memory_md_path(workspace, agent_slug)
        parent = os.path.dirname(path)
        lock = self._get_memory_write_lock(project_id, agent_slug)
        async with lock:
            os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
        return path

    async def start(self, project_id: str, handle: str, depth: int = 0,
                    *, session_id: str | None = None,
                    announce: bool = True, fresh: bool = False,
                    pinned: bool = False,
                    initiator: str = "management_agent") -> str:
        """Create adapter from config, call adapter.start(), register with process_manager.

        ``session_id`` selects which chat session this sub-agent attaches to.
        Defaults to ``DEFAULT_SESSION_ID`` for single-loop back-compat.

        ``announce=False`` suppresses the on_started session injection (WS
        broadcast still fires) — used when the spawn is internal to a
        spawn-on-demand ``send`` so one action yields one session message
        (TASK-collapse-dispatch-to-send H2).

        ``fresh=True`` (BACKLOG 005 §4d) forces a reset for this spawn: no
        resume (a brand-new provider session) and a brand-new transcript file,
        bypassing the §4b ``.latest`` reuse. The prior thread/transcript stay
        archived on disk.

        ``pinned=True`` (spec 074) marks this a pinned spawn: the rendered
        sub-agent prompt carries the pinned-mode enrichment (direct-chat
        statement + narrow Layer-1 write contract + retraction titles)
        instead of the standard Layer-1 ban. Registry path only; the legacy
        adapter path renders no prompt.

        ``initiator`` (spec 161) is the dispatch's own: a ``user_pinned`` or
        ``queue_item`` spawn is the top of its session and gets the dispatch
        tool (registry path only).
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        if sk in self._stopping:
            return "Error: project is shutting down, cannot start new agents"

        # Breadth check: limit concurrent sub-agents per session
        current_count = len(self._adapters.get(sk, {}))
        if current_count >= MAX_CONCURRENT_SUBAGENTS:
            return (
                f"Error: concurrent sub-agent limit reached "
                f"(max {MAX_CONCURRENT_SUBAGENTS} per project). "
                f"Stop an existing sub-agent before starting a new one."
            )

        # New path: use registry + setup_engine if available
        if self._registry is not None and self._setup_engine is not None:
            return await self._start_from_registry_once(
                project_id, handle, session_id=session_id, announce=announce,
                fresh=fresh, pinned=pinned, initiator=initiator,
            )

        # Legacy path: use adapter_configs
        config = self._adapter_configs.get(handle)
        if config is None:
            return f"Error: no adapter config for handle '{handle}'"

        # Configure network isolation for this project. Native workers
        # (handle == "worker:<fanout_id>-<i>") never reach this path today —
        # dispatch_fanout constructs NativeWorkerAdapter directly and never
        # calls start() — but guard anyway (belt-and-braces): a worker handle
        # must never trigger the per-start allowlist rewrite this CLI path
        # does.
        if self._platform_provider is not None and not handle.startswith("worker:"):
            try:
                from agent_os.daemon_v2.network_rules_builder import build_network_rules
                project = self._project_store.get_project(project_id) if self._project_store else {}
                approved = project.get("approved_domains") if isinstance(project, dict) else getattr(project, "approved_domains", None)
                rules = build_network_rules(approved)
                self._platform_provider.configure_network(project_id, rules)
            except RuntimeError as e:
                return f"Error: network configuration failed: {e}"

        adapter = CLIAdapter(
            handle=handle,
            display_name=handle,
            platform_provider=self._platform_provider,
            project_id=project_id,
        )
        lock = self._get_lock(project_id, session_id=session_id)
        async with lock:
            try:
                await adapter.start(config)
            except Exception as e:
                try:
                    await adapter.stop()
                except Exception:
                    pass
                return f"Error: adapter start failed: {e}"
            if sk not in self._adapters:
                self._adapters[sk] = {}
            self._adapters[sk][handle] = adapter
        self._wire_status(adapter, project_id, session_id, handle)

        # Create transcript if workspace is available
        transcript = None
        if self._project_store is not None:
            project = self._project_store.get_project(project_id) if self._project_store else {}
            workspace = project.get("workspace", "") if project else ""
            if workspace:
                from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript
                # §4b: reuse the handle's .latest transcript across respawns
                # (continuous UI); §4d fresh=True mints a new one.
                transcript = SubAgentTranscript.open_for_handle(
                    workspace, handle, fresh=fresh)
                self._transcripts[(project_id, session_id, handle)] = transcript

        await self._process_manager.start(project_id, handle, adapter, transcript=transcript, session_id=session_id)

        if self._lifecycle_observer:
            tp = transcript.filepath if transcript else "unknown"
            await self._lifecycle_observer.on_started(project_id, handle, initiator="management_agent", transcript_path=tp, session_id=session_id, inject=announce)

        return f"Started {handle}"

    @staticmethod
    def _argv_value(args, flag: str) -> str | None:
        """Value following ``flag`` in an argv list (config-store flag
        templates render e.g. ["--model", "sonnet"]), or None."""
        args = args or []
        for i, a in enumerate(args):
            if a == flag and i + 1 < len(args):
                return args[i + 1]
        return None

    # ------------------------------------------------------------------
    # Spec 149: per-conversation model / thinking overrides
    # ------------------------------------------------------------------

    def _load_session_params(self, project_id: str, session_id: str
                             ) -> dict[str, dict[str, str]]:
        """Every slug's overrides for the conversation (cached; the first read
        per session goes through the session resolver, which may load the
        JSONL from disk — call off the loop)."""
        key = (project_id, session_id)
        cached = self._session_params.get(key)
        if cached is not None:
            return cached
        loaded: dict[str, dict[str, str]] = {}
        resolver = self._session_resolver
        try:
            session = resolver(project_id, session_id) if resolver else None
        except Exception:
            logger.warning("session params read failed for %s/%s",
                           project_id, session_id, exc_info=True)
            session = None
        raw = getattr(session, "sub_agent_params", None)
        if isinstance(raw, dict):
            loaded = {s: dict(p) for s, p in raw.items() if isinstance(p, dict)}
        # The conversation's permission modes live in their own field.
        modes = getattr(session, "sub_agent_modes", None)
        if isinstance(modes, dict):
            for s, m in modes.items():
                if isinstance(m, str) and m:
                    loaded.setdefault(s, {})["mode"] = m
        if session is not None:
            # Only cache what a real session said: a session not written yet
            # is read again once its first send creates it.
            self._session_params[key] = loaded
            if getattr(session, "sub_agent_params_own", False) is True:
                self._session_params_own.add(key)
        return loaded

    def _project_params(self, project_id: str, *,
                        old_session: bool = False) -> dict[str, dict[str, str]]:
        """Item 158: the project's last pin-menu pick per worker
        (``project["sub_agent_params"]``, additive; absent = none): what a new
        session starts on. ``old_session``: for a session from before models
        were per session, the picks the project had then."""
        from agent_os.daemon_v2.sub_agent_config_store import clean_worker_params
        store = self._project_store
        try:
            project = store.get_project(project_id) if store is not None else None
        except Exception:
            project = None
        if not isinstance(project, dict):
            return {}
        base = project.get("session_model_base")
        if old_session and isinstance(base, dict):
            return clean_worker_params(base.get("sub_agent_params"))
        return clean_worker_params(project.get("sub_agent_params"))

    def session_params(self, project_id: str, session_id: str,
                       slug: str | None = None):
        """``slug``'s effective overrides for the conversation (``{}`` =
        follow Settings), or every slug's when ``slug`` is None.

        A session has its own models from its creation (2026-12-26), so a pick
        made in another session never reaches it. One with no file yet shows
        what it will start on, the project's latest pick (item 158)."""
        every = self._load_session_params(project_id, session_id)
        key = (project_id, session_id)
        project = {} if key in self._session_params_own else self._project_params(
            project_id, old_session=key in self._session_params)
        if slug is None:
            merged = {s: dict(p) for s, p in project.items()}
            merged.update({s: dict(p) for s, p in every.items()})
            return merged
        if slug in every:
            return dict(every.get(slug) or {})
        return dict(project.get(slug) or {})

    def set_session_params(self, project_id: str, session_id: str, slug: str,
                           params: dict[str, str]) -> bool:
        """Replace ``slug``'s overrides for the conversation (validated by the
        caller; ``{}`` clears). Returns whether they reached the session file:
        False for a minted session with no file yet — the pick then lives
        here and is written by the first dispatch that finds the file. A live
        worker picks the change up on its next message (``send`` sees the
        spawn as stale and rebuilds it with resume)."""
        key = (project_id, session_id)
        # Everything the session runs on now becomes its own with the pick,
        # so clearing one later means Settings, not the project.
        current = self.session_params(project_id, session_id)
        if params:
            current[slug] = dict(params)
        else:
            current.pop(slug, None)
        first = key not in self._session_params_own
        self._session_params[key] = current
        self._session_params_own.add(key)
        persisted = self._persist_session_params(
            project_id, session_id, None if first else slug)
        if persisted:
            self._session_params_unsaved.discard(key)
        else:
            self._session_params_unsaved.add(key)
        return persisted

    def _persist_session_params(self, project_id: str, session_id: str,
                                slug: str | None = None) -> bool:
        resolver = self._session_resolver
        try:
            session = resolver(project_id, session_id) if resolver else None
        except Exception:
            session = None
        setter = getattr(session, "set_sub_agent_params", None)
        if not callable(setter):
            return False
        every = self._session_params.get((project_id, session_id)) or {}
        slugs = [slug] if slug is not None else sorted(
            set(every) | set(getattr(session, "sub_agent_params", None) or {})
            | set(getattr(session, "sub_agent_modes", None) or {}))
        set_mode = getattr(session, "set_sub_agent_mode", None)
        for s in slugs:
            params = dict(every.get(s) or {})
            mode = params.pop("mode", None)
            setter(s, params)
            if callable(set_mode):
                set_mode(s, mode)
        own = getattr(session, "own_sub_agent_params", None)
        if callable(own) and getattr(session, "sub_agent_params_own", False) is not True:
            own(session.sub_agent_params)
        return True

    def _flush_unsaved_session_params(self, project_id: str, session_id: str) -> None:
        """A pick made before the session had a file: write it now."""
        key = (project_id, session_id)
        if key not in self._session_params_unsaved:
            return
        try:
            if self._persist_session_params(project_id, session_id):
                self._session_params_unsaved.discard(key)
        except Exception:
            logger.warning("could not persist session params for %s/%s",
                           project_id, session_id, exc_info=True)

    # ------------------------------------------------------------------
    # Spec 212: which account a session runs each agent on
    # ------------------------------------------------------------------

    def _accounts_cache(self) -> tuple[dict, set]:
        cache = self.__dict__.get("_session_accounts")
        if cache is None:
            cache = self.__dict__["_session_accounts"] = {}
            self.__dict__["_session_accounts_unsaved"] = set()
        return cache, self.__dict__["_session_accounts_unsaved"]

    def _session_for(self, project_id: str, session_id: str | None):
        resolver = self._session_resolver
        if resolver is None or session_id is None:
            return None
        try:
            return resolver(project_id, session_id)
        except Exception:
            logger.warning("session read failed for %s/%s", project_id,
                           session_id, exc_info=True)
            return None

    def session_accounts(self, project_id: str, session_id: str) -> dict[str, str]:
        """The session's ``sub_agent_accounts`` (``{slug: account_id}``),
        cached like the session params; a pick made before the session had a
        file is held here until the first send writes it. Blocking (the
        first read may load the JSONL)."""
        cache, _unsaved = self._accounts_cache()
        key = (project_id, session_id)
        if key in cache:
            return dict(cache[key])
        session = self._session_for(project_id, session_id)
        raw = getattr(session, "sub_agent_accounts", None)
        loaded = ({str(s): str(a) for s, a in raw.items() if isinstance(a, str) and a}
                  if isinstance(raw, dict) else {})
        if session is not None:
            cache[key] = loaded
        return dict(loaded)

    def note_session_account(self, project_id: str, session_id: str, slug: str,
                             account: str, *, persisted: bool = True) -> None:
        """The session PATCH wrote ``sub_agent_accounts[slug]`` (or, for a
        session with no file yet, could not: then it is held here and the
        first send writes it)."""
        cache, unsaved = self._accounts_cache()
        key = (project_id, session_id)
        current = dict(cache.get(key) or {})
        if key not in cache and persisted:
            current = self.session_accounts(project_id, session_id)
        current[slug] = account
        cache[key] = current
        if persisted:
            unsaved.discard(key)
        else:
            unsaved.add(key)

    def set_session_account(self, project_id: str, session_id: str, slug: str,
                            account: str) -> bool:
        """Record ``account`` as the session's for ``slug`` (rule 5: a spawn
        writes what it used). Returns whether it reached the session file."""
        current = self.session_accounts(project_id, session_id)
        if current.get(slug) == account:
            return True
        session = self._session_for(project_id, session_id)
        setter = getattr(session, "set_sub_agent_account", None)
        persisted = False
        if callable(setter):
            try:
                setter(slug, account)
                persisted = True
            except Exception:
                logger.warning("could not record %s's account for %s/%s", slug,
                               project_id, session_id, exc_info=True)
        self.note_session_account(project_id, session_id, slug, account,
                                  persisted=persisted)
        return persisted

    def _flush_unsaved_session_accounts(self, project_id: str, session_id: str) -> None:
        cache, unsaved = self._accounts_cache()
        key = (project_id, session_id)
        if key not in unsaved:
            return
        session = self._session_for(project_id, session_id)
        setter = getattr(session, "set_sub_agent_account", None)
        if not callable(setter):
            return
        try:
            for slug, account in sorted((cache.get(key) or {}).items()):
                if (getattr(session, "sub_agent_accounts", None) or {}).get(slug) != account:
                    setter(slug, account)
            unsaved.discard(key)
        except Exception:
            logger.warning("could not persist session accounts for %s/%s",
                           project_id, session_id, exc_info=True)

    def _account_eligible(self, slug: str, account: str) -> bool:
        """Pick-eligible (rule 4): signed in and not skipped by Orbital's own
        picks (limited with a known future reset)."""
        engine = self._setup_engine
        signed_in = getattr(engine, "account_signed_in", None)
        if not callable(signed_in) or not signed_in(slug, account):
            return False
        from agent_os.daemon_v2.agent_accounts import quota_key
        from agent_os.daemon_v2.quota_store import avoids_account
        return not avoids_account(quota_key(slug, account))

    def effective_account(self, project_id: str, session_id: str | None,
                          slug: str) -> str:
        """Spec 212 §7.2: THE answer to which account ``slug`` runs on in
        this session — what its switcher row shows, what a click sends, what
        the limit row compares against, and what every spawn path uses.
        Rules 1-4 in ``agent_accounts.decide_account``; ``session_id`` None
        (a probe, the router's one-off question) is Orbital's own pick.
        Blocking (may read the session JSONL): call off the loop."""
        from agent_os.daemon_v2.agent_accounts import HOME, decide_account
        engine = self._setup_engine
        listed_of = getattr(engine, "listed_accounts", None)
        listed = listed_of(slug) if callable(listed_of) else [HOME]
        if not isinstance(listed, list) or len(listed) <= 1:
            return HOME
        recorded = None
        has_thread = False
        if session_id is not None:
            recorded = self.session_accounts(project_id, session_id).get(slug)
            session = self._session_for(project_id, session_id)
            getter = getattr(session, "get_sub_agent_thread", None)
            record = getter(slug) if callable(getter) else None
            has_thread = bool(isinstance(record, dict) and record.get("session_id"))
        return decide_account(
            listed=listed, default=engine.default_account(slug),
            recorded=recorded, has_thread=has_thread,
            eligible=lambda a: self._account_eligible(slug, a))

    def _account_and_folder(self, project_id: str, session_id: str | None,
                            slug: str) -> tuple[str, str | None]:
        """``(account_id, folder)``: the stored folder of an added account,
        None for ``home`` (the spawn env is then exactly today's)."""
        from agent_os.daemon_v2.agent_accounts import HOME
        account = self.effective_account(project_id, session_id, slug)
        if account == HOME:
            return HOME, None
        store = getattr(self._setup_engine, "accounts_store", None)
        folder = store.folder(slug, account) if store is not None else None
        return (account, folder) if folder else (HOME, None)

    def _account_workers(self, slug: str, account: str) -> int:
        """Live Orbital workers of ``slug`` running on ``account``."""
        n = 0
        for slate in self._adapters.values():
            adapter = slate.get(slug)
            if adapter is None:
                continue
            recorded = getattr(adapter, "_account", None)
            if isinstance(recorded, tuple) and recorded and recorded[0] == account:
                is_alive = getattr(adapter, "is_alive", None)
                if callable(is_alive) and is_alive() is False:
                    continue
                n += 1
        return n

    def _provision_for_spawn(self, slug: str, account: str) -> None:
        """Provisioning moment (2) of 7.4: a worker start for an added
        account recreates any missing link and, only when no other Orbital
        worker of that account is running, refreshes the settings copies."""
        engine = self._setup_engine
        store = getattr(engine, "accounts_store", None)
        spec = engine.account_spec(slug) if engine is not None else None
        row = store.row(slug, account) if store is not None else None
        if spec is None or row is None:
            return
        from agent_os.daemon_v2.agent_accounts import provision
        normal_home = engine.normal_home(slug)
        refresh = self._account_workers(slug, account) == 0
        try:
            copies = provision(spec, normal_home, row["folder"], row.get("copies"),
                               refresh=refresh)
        except Exception:
            logger.warning("accounts: provisioning %s@%s failed", slug, account,
                           exc_info=True)
            return
        if refresh and copies != (row.get("copies") or {}):
            store.update(slug, account, copies=copies)

    def _orbital_pick_env(self, slug: str) -> dict:
        """``{home_env: folder}`` when Orbital's own pick (no session) is an
        added account, else ``{}`` (the env stays exactly today's)."""
        account, folder = self._account_and_folder("", None, slug)
        if not folder:
            return {}
        spec = self._setup_engine.account_spec(slug)
        return {spec.home_env: folder}

    def quota_key_for(self, project_id: str, session_id: str | None, handle: str) -> str:
        """The quota key of the account ``handle`` runs on in this session
        (the bare slug for the normal login)."""
        if session_id is not None:
            adapter = self._adapters.get(make_session_key(project_id, session_id), {}).get(handle)
            key = getattr(adapter, "_quota_key", None)
            if isinstance(key, str) and key:
                return key
        return handle

    def _layer_session_params(self, manifest, handle: str, config_dict: dict,
                              params: dict[str, str]) -> dict:
        """``config_dict`` with the conversation's overrides in place of the
        Settings values: argv rebuilt from the manifest's own args plus the
        store's flags (so a param's flag appears once), ACP options likewise.
        """
        store = getattr(self._setup_engine, "sub_agent_config_store", None)
        if not params or store is None:
            return config_dict
        from agent_os.daemon_v2.sub_agent_config_store import resolve_params
        layered = dict(config_dict)
        layered["args"] = (list(getattr(manifest.runtime, "args", None) or [])
                           + list(store.build_extra_args(handle, overrides=params)))
        options = dict(config_dict.get("acp_config_options") or {})
        build_options = getattr(store, "build_acp_config_options", None)
        if callable(build_options):
            options.update(build_options(handle, overrides=params) or {})
        if params.get("model") and getattr(manifest.runtime, "config_mirror", None):
            # dsh: the model is an ACP session option, not argv.
            from agent_os.agents.composition import acp_model_value, effective_model
            pair = effective_model(manifest, resolve_params(handle, store, params))
            if pair is not None:
                options["model"] = acp_model_value(pair)
        layered["acp_config_options"] = options
        logger.info("spawn %s with conversation overrides %s", handle, params)
        return layered

    def _render_spawn_composition(self, manifest, handle: str, workspace: str) -> str:
        """Render this spawn's composition file and return its absolute path.

        One file per spawn, uniquely named, under the workspace's sub-agent
        dir. Same-slug dispatch is unrestricted across projects and sessions,
        so a shared config file would be a race by construction.

        It carries the model and the session store; the template's own
        persona stays (what Orbital tells a worker is in its message).
        """
        from agent_os.agents.composition import gc_stale, render_spawn_file

        if not workspace:
            raise ValueError(
                f"'{handle}' needs a project workspace to render its "
                f"configuration into"
            )
        data_dir = getattr(self._setup_engine, "data_dir", None)
        if not data_dir:
            raise ValueError(
                "setup engine has no data dir; cannot locate the installed "
                f"composition template for '{handle}'"
            )
        out_dir = ProjectPaths(workspace).sub_agent_dir(handle)
        # Opportunistic: renders whose adapter never reached the stop path
        # (daemon crash, unkillable slot) would otherwise accumulate here.
        gc_stale(out_dir)
        return render_spawn_file(
            manifest,
            data_dir=data_dir,
            config_store=getattr(self._setup_engine, "sub_agent_config_store", None),
            persona=None,
            out_dir=out_dir,
            persistence_root=os.path.join(out_dir, f"{manifest.slug}-sessions"),
        )

    def _with_composition(self, manifest, handle: str, workspace: str,
                          args: list[str] | None) -> tuple[list[str], str | None]:
        """``args`` plus the flag naming this spawn's rendered settings file,
        and the file's path; ``args`` and None for a manifest that declares no
        ``runtime.config_template`` (it is configured through argv)."""
        args = list(args or [])
        if not manifest.runtime.config_template:
            return args, None
        rendered = self._render_spawn_composition(manifest, handle, workspace)
        return [*args, getattr(manifest.runtime, "config_flag", None) or "--config",
                rendered], rendered

    @staticmethod
    def _attach_commands_sink(transport, slug: str, workspace: str) -> None:
        if hasattr(transport, "set_commands_sink"):
            from agent_os.daemon_v2 import worker_commands
            transport.set_commands_sink(
                lambda cmds, _s=slug, _w=workspace: worker_commands.publish(_s, _w, cmds))
        # The MCP servers the worker reports as its own (agent_connectors).
        if hasattr(transport, "set_mcp_servers_sink"):
            from agent_os.daemon_v2 import agent_connectors
            transport.set_mcp_servers_sink(agent_connectors.make_sink(slug))

    def _attach_thread_sink(self, transport, project_id: str, session_id: str | None,
                            handle: str) -> None:
        """Batch 1110 item 13: the native thread id is recorded the moment the
        worker has one, through the same ``on_thread_update`` the completed
        turn uses, so a restart during the first turn resumes instead of
        starting fresh. Fire-and-forget on the running loop."""
        if not hasattr(transport, "set_thread_sink"):
            return
        observer = self._lifecycle_observer

        def sink(native_id, rollout_path=None, _p=project_id, _s=session_id, _h=handle):
            if observer is None or not native_id:
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            task = loop.create_task(observer.on_thread_update(
                _p, _h, claude_session_id=native_id, session_id=_s,
                rollout_path=rollout_path))
            self._thread_sink_tasks.add(task)
            task.add_done_callback(self._thread_sink_tasks.discard)

        transport.set_thread_sink(sink)

    # ------------------------------------------------------------------
    # Per-agent permission modes (2026-12-09)
    # ------------------------------------------------------------------

    def _agent_mode_default(self, slug: str) -> str | None:
        """The user's default mode for ``slug`` (the pill's last pick for
        that agent, across projects), or None."""
        store = getattr(self._setup_engine, "sub_agent_config_store", None)
        getter = getattr(store, "get_mode", None)
        if not callable(getter):
            return None
        try:
            mode = getter(slug)
        except Exception:  # noqa: BLE001
            return None
        return mode if isinstance(mode, str) and mode else None

    def _attach_mode_sink(self, transport, project_id: str, session_id: str | None,
                          handle: str) -> None:
        """The agent changed its own mode (Claude Code leaving plan mode, an
        ACP config update): the conversation keeps it, so a rebuild (resume)
        starts where the agent is, and the running worker is not seen as
        stale for it. The agent's default across projects is the user's
        pick only and stays."""
        if not hasattr(transport, "set_mode_sink") or session_id is None:
            return

        def sink(mode, _p=project_id, _s=session_id, _h=handle):  # noqa: ANN001
            adapter = self._adapters.get(make_session_key(_p, _s), {}).get(_h)
            if adapter is None or getattr(adapter, "_transport", None) is not transport:
                return  # still starting: not the running worker's own change
            if isinstance(getattr(adapter, "_session_params", None), dict):
                adapter._session_params["mode"] = mode
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            task = loop.create_task(asyncio.to_thread(
                self._keep_conversation_mode, _p, _s, _h, mode))
            self._thread_sink_tasks.add(task)
            task.add_done_callback(self._thread_sink_tasks.discard)

        transport.set_mode_sink(sink)

    def _keep_conversation_mode(self, project_id: str, session_id: str,
                                slug: str, mode: str | None) -> None:
        current = dict(self.session_params(project_id, session_id, slug))
        if current.get("mode") == mode:
            return
        if mode:
            current["mode"] = mode
        else:
            current.pop("mode", None)
        try:
            self.set_session_params(project_id, session_id, slug, current)
        except Exception:
            logger.warning("could not keep %s's mode for %s/%s", slug,
                           project_id, session_id, exc_info=True)

    async def apply_conversation_mode(self, project_id: str, session_id: str,
                                      slug: str, mode: str | None) -> bool:
        """The pill's pick reaches a live worker of this conversation now
        when its transport can switch live (Claude Code, ACP). True when
        applied; otherwise the next message rebuilds the worker with resume
        (Codex), as a model change does."""
        adapter = self._adapters.get(make_session_key(project_id, session_id), {}).get(slug)
        transport = getattr(adapter, "_transport", None)
        if adapter is None or transport is None or not mode or not adapter.is_alive():
            return False
        switch = getattr(transport, "set_permission_mode", None)
        if not callable(switch):
            return False
        try:
            applied = await switch(mode)
        except Exception:
            logger.warning("live mode switch failed for %s", slug, exc_info=True)
            return False
        if applied is True and isinstance(getattr(adapter, "_session_params", None), dict):
            adapter._session_params["mode"] = mode
        logger.info("%s/%s: %s mode -> %s (live=%s)", project_id, session_id, slug,
                    mode, applied is True)
        return applied is True

    def live_permission_mode(self, project_id: str, session_id: str | None,
                             slug: str) -> str | None:
        """The mode a live worker of this conversation reports, or None."""
        adapter = self._adapters.get(
            make_session_key(project_id, self._resolve_session_id(session_id)), {}).get(slug)
        mode = getattr(getattr(adapter, "_transport", None), "permission_mode", None)
        return mode if isinstance(mode, str) and mode else None

    async def probe_worker_commands(self, slug: str, workspace: str) -> list[dict] | None:
        """Spec 166 cold probe for the `/` picker: ask the worker's CLI for
        its commands without opening a session. Only Claude Code
        (``initialize``) and Codex (``skills/list``) can answer that way; an
        ACP agent's ``session/new`` would create a session in the user's
        tool, so it (and every other transport) returns None unspawned."""
        manifest = self._registry.get(slug) if self._registry else None
        kind = getattr(getattr(manifest, "runtime", None), "transport", None)
        if kind not in ("sdk", "codex-appserver") or self._setup_engine is None:
            return None
        if self.is_updating(slug):
            from agent_os.daemon_v2.worker_commands import ProbeDeferred
            raise ProbeDeferred(slug)
        with self._gate.use(slug):
            return await self._probe_worker_commands(slug, kind, workspace)

    async def _probe_worker_commands(self, slug: str, kind: str,
                                     workspace: str) -> list[dict] | None:
        try:
            # Off the loop: resolving the binary can probe it by subprocess,
            # and the env reads keys from the Keychain (spec 171 A3).
            config = await asyncio.to_thread(
                self._setup_engine.get_adapter_config,
                slug=slug, project_workspace=workspace)
        except Exception as exc:  # noqa: BLE001 — not configured: nothing to probe
            logger.info("worker commands: no config for %s (%s)", slug, exc)
            return None
        command = config.get("command")
        if not command:
            return None
        env = {**os.environ, **(config.get("env") or {})}
        env.pop("CLAUDECODE", None)
        env.update(await asyncio.to_thread(self._orbital_pick_env, slug))
        if kind == "sdk":
            from agent_os.agent.transports import claude_models
            from agent_os.agent.transports.sdk_transport import native_claude_cli
            return await claude_models.fetch_claude_commands(
                native_claude_cli(command) or command, workspace, env=env)
        from agent_os.agent.transports import codex_models
        return await codex_models.fetch_codex_skills(command, workspace, env=env)

    # Transports that return the answer to ONE question (spec 236). A
    # terminal (PTY, pipe) marks no end of an answer.
    _ASK_ONCE_TRANSPORTS = ("sdk", "codex-appserver", "acp-sdk", "pi-rpc")
    # The Workbench asks with every message sent, so it keeps to the two that
    # leave nothing in the user's tool (2026-11-23): Claude Code with
    # --no-session-persistence and Codex with an ephemeral thread. An ACP
    # agent may keep a session per question.
    _WORKBENCH_ASK_TRANSPORTS = ("sdk", "codex-appserver")

    def _transport_kind(self, slug: str) -> str | None:
        manifest = self._registry.get(slug) if self._registry else None
        return getattr(getattr(manifest, "runtime", None), "transport", None)

    def can_ask_once(self, slug: str, *, memory: bool = False) -> bool:
        """Whether ``slug`` can answer a one-off question (``ask_once``):
        its transport returns answers and its login did not just fail on a
        dispatch (``auth_expired``). ``memory``: the question is about a
        project's memory, which every such agent is asked; without it only
        the Workbench's two. Readiness (installed, signed in) is the
        caller's test; nothing is spawned."""
        kinds = self._ASK_ONCE_TRANSPORTS if memory else self._WORKBENCH_ASK_TRANSPORTS
        if (self._transport_kind(slug) not in kinds or self._setup_engine is None
                or self.is_updating(slug)):
            return False
        try:
            for status in self._setup_engine.check_all_cached() or []:
                if getattr(status, "slug", None) == slug:
                    return getattr(status, "auth_expired", False) is not True
        except Exception:  # noqa: BLE001 — a cache miss is not a refusal
            logger.debug("can_ask_once(%s): no cached status", slug, exc_info=True)
        return True

    async def ask_once(self, slug: str, prompt: str, *, cwd: str,
                       model: str | None = None,
                       ledger_workspace: str | None = None) -> str:
        """Ask ``slug`` one question in ``cwd`` (a neutral folder, never a
        project) and return its reply text. Rides the worker's own transport
        in its ``ephemeral`` mode: same binary, env, settings and default
        permission mode as a dispatch, but nobody is there to click, so
        nothing waits for a person, what the agent can switch off (session,
        tools, servers) is off, and the process is stopped before returning.
        ``model`` wins over the model in Orbital's settings;
        ``ledger_workspace`` is the project whose cost view counts the
        tokens (none: not counted). Raises ``ValueError`` for an agent that
        returns no answers (nothing is spawned) and ``RuntimeError`` when the
        turn fails or the agent is being updated. The caller bounds the
        time."""
        if (self._transport_kind(slug) not in self._ASK_ONCE_TRANSPORTS
                or self._setup_engine is None):
            raise ValueError(f"{slug} cannot answer a one-off question")
        if self.is_updating(slug):
            raise RuntimeError(f"{slug} is being updated")
        with self._gate.use(slug):
            return await self._ask_once(slug, prompt, cwd=cwd, model=model,
                                        ledger_workspace=ledger_workspace)

    async def _ask_once(self, slug: str, prompt: str, *, cwd: str,
                        model: str | None, ledger_workspace: str | None) -> str:
        manifest = self._registry.get(slug)
        # Off the loop: resolving the binary can probe it by subprocess, and
        # the env reads keys from the Keychain (spec 171 A3).
        config = await asyncio.to_thread(
            self._setup_engine.get_adapter_config, slug=slug, project_workspace=cwd)
        command = config.get("command")
        if not command:
            raise RuntimeError(f"{slug} has no command to run")
        if model:
            config = self._layer_session_params(manifest, slug, config, {"model": model})
        # As for a chat: only what the spawn adds. Each transport merges it
        # over the daemon's own env (Pi redacts these values as secrets).
        env = dict(config.get("env") or {})
        env.pop("CLAUDECODE", None)
        # Spec 212 §7.11: the router's one-off question uses the default
        # account (Orbital's own pick, rule 4).
        env.update(await asyncio.to_thread(self._orbital_pick_env, slug))
        transport = self._resolve_transport(
            manifest, config, permission_mode=self._agent_mode_default(slug),
            ephemeral=True)
        if ledger_workspace:
            transport.ledger_workspace = ledger_workspace
        if model and manifest.runtime.transport == "codex-appserver":
            # Orbital's pick, not the user's: a Codex that does not know the
            # model gets the transport's second try on its own default.
            transport._model_auto = True
        args, _rendered = self._with_composition(
            manifest, slug, cwd, config.get("args"))
        try:
            await transport.start(command, args, cwd, env)
            reply = await transport.send(prompt)
        finally:
            try:
                await transport.stop()
            except Exception:  # noqa: BLE001 — the answer (or error) stands
                logger.warning("ask_once(%s): stop failed", slug, exc_info=True)
        if isinstance(reply, str) and reply.startswith("Error:"):
            raise RuntimeError(reply[:300])
        return reply or ""

    @staticmethod
    def _records_on_fork(manifest) -> bool:
        """Spec 224: the agent's transport runs its end-of-turn record on a
        fork of its session (``can_fork_record``): Claude Code over the SDK
        and the Codex app-server. Mirrors ``_resolve_transport``'s choice."""
        hint = getattr(manifest.runtime, "transport", "auto")
        if hint == "codex-appserver":
            return True
        if hint == "sdk" or (hint == "auto" and manifest.runtime.mode == "pipe"):
            try:
                from agent_os.agent.transports.sdk_transport import HAS_SDK, _HookMatcher
            except ImportError:
                return False
            return bool(HAS_SDK and _HookMatcher is not None)
        return False

    def _resolve_transport(self, manifest, config_dict, permission_mode: str | None = None,
                           resume_record: dict | None = None,
                           dispatch_mcp: dict | None = None,
                           project_workspace: str | None = None,
                           ephemeral: bool = False):
        """Resolve the appropriate transport for a manifest.

        ``ephemeral``: for a one-off question (``ask_once``). Nothing waits
        for a person, and there is no pipe fallback.

        ``project_workspace`` is the project folder when the worker launches
        in a session worktree (``config_dict["workspace"]`` is then the
        worktree): Orbital's own files stay in the project folder. None: the
        two are the same folder.

        ``dispatch_mcp`` (spec 161, ``{"url", "token"}``) reaches the
        transports that can mount the daemon's HTTP MCP server: the SDK (as
        an ``mcp_servers`` entry), the codex app-server (as ``-c`` argv), ACP
        (on session open) and Pi (through Orbital's ``-e`` extension).

        ``permission_mode`` (2026-12-09) is the user's pick of the agent's
        own mode (this conversation's, else the agent's default), or None;
        the transport resolves the rest of rule 4 with the manifest's
        ``permission_modes`` (agents/permission_modes.py).
        """
        from agent_os.agents.permission_modes import spec_of
        mode_spec = spec_of(manifest)
        own_root = project_workspace or (config_dict or {}).get("workspace")
        orbital_dir = ProjectPaths(own_root).orbital_dir if own_root else None
        transport_hint = getattr(manifest.runtime, 'transport', 'auto')
        mode = manifest.runtime.mode

        # Determine effective transport type
        if transport_hint == "auto":
            if mode == "pipe":
                # For pipe mode, try SDK first if available, fallback to pipe
                try:
                    from agent_os.agent.transports.sdk_transport import SDKTransport, HAS_SDK
                    if HAS_SDK:
                        transport_type = "sdk"
                    else:
                        transport_type = "pipe"
                except ImportError:
                    transport_type = "pipe"
            else:
                transport_type = "pty"
        else:
            transport_type = transport_hint

        if transport_type == "sdk":
            try:
                from agent_os.agent.transports.sdk_transport import SDKTransport, HAS_SDK
                if HAS_SDK:
                    return SDKTransport(
                        permission_mode=permission_mode, mode_spec=mode_spec,
                        orbital_dir=orbital_dir,
                        resume_session_id=(resume_record or {}).get("session_id"),
                        # Spec 156 §5.4: a fork record resumes the parent's
                        # native session as a native fork cut at fork_at.
                        fork_session=bool((resume_record or {}).get("fork")),
                        resume_session_at=(resume_record or {}).get("fork_at"),
                        # Model is CONFIG (AMENDS piece 2): resolved live from
                        # the current config-store override — never from the
                        # record. No override -> None -> the CLI serves the
                        # session's last-used model (wire-verified).
                        model=self._argv_value(
                            (config_dict or {}).get("args"), "--model"),
                        # Spec 149: the thinking level travels the same way.
                        effort=self._argv_value(
                            (config_dict or {}).get("args"), "--effort"),
                        dispatch_mcp=dispatch_mcp,
                        ephemeral=ephemeral,
                    )
            except ImportError:
                pass
            if ephemeral:
                # ``claude -p`` would run the question with tools and keep a
                # session.
                raise RuntimeError("the Claude Agent SDK is not available")
            # Fallback to pipe if SDK not available
            from agent_os.agent.transports.pipe_transport import PipeTransport
            return PipeTransport(config=self._get_pipe_config(manifest.slug))
        elif transport_type == "pipe":
            from agent_os.agent.transports.pipe_transport import PipeTransport
            return PipeTransport(config=self._get_pipe_config(manifest.slug))
        elif transport_type == "pty":
            from agent_os.agent.transports.pty_transport import PTYTransport
            approval_patterns = config_dict.get("approval_patterns", [])
            return PTYTransport(approval_patterns=approval_patterns)
        elif transport_type == "acp-sdk":
            from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
            # Permission policy and model are current config args consumed by
            # the transport at start(); only the provider session id belongs
            # to resume identity. Session config options the user set (dsh's
            # reasoning_effort) are applied after session/new or resume, and
            # only when the agent advertises them.
            # Spec 193: a vendor's soft refusal (manifest data) becomes an
            # honest error naming the agent. ``list`` guards test doubles
            # whose runtime is a Mock.
            refusal_patterns = getattr(manifest.runtime, "refusal_patterns", None)
            agent_name = getattr(manifest, "name", None)
            return ACPSDKTransport(
                permission_mode=permission_mode, mode_spec=mode_spec,
                orbital_dir=orbital_dir,
                resume_record=resume_record,
                config_options=(config_dict or {}).get("acp_config_options") or None,
                dispatch_mcp=dispatch_mcp,
                refusal_patterns=(refusal_patterns
                                  if isinstance(refusal_patterns, list) else None),
                agent_name=agent_name if isinstance(agent_name, str) else None,
                ephemeral=ephemeral,
            )
        elif transport_type == "codex-appserver":
            from agent_os.agent.transports.codex_transport import CodexTransport
            # Resume identity: threadId from the pre-checked record; the
            # record's model is display metadata only — the transport
            # resolves the model from current config argv at start()
            # (model-is-config, AMENDS piece 2). Rollout pre-check happened
            # in _determine_resume.
            extra = {}
            if project_workspace:
                extra["extra_writable_roots"] = [ProjectPaths(project_workspace).orbital_dir]
            return CodexTransport(
                permission_mode=permission_mode, mode_spec=mode_spec,
                resume_record=resume_record,
                dispatch_url=(dispatch_mcp or {}).get("url"),
                serves_dispatch=(dispatch_mcp or {}).get("dispatch", True),
                long_tool_calls=bool((dispatch_mcp or {}).get("connectors")),
                ephemeral=ephemeral,
                **extra,
            )
        elif transport_type == "pi-rpc":
            from agent_os.agent.transports.pi_rpc_transport import PiRPCTransport
            # The provider session store sits beside the sub-agent's other
            # per-project files, the dsh layout; resume identity is confirmed
            # by pi's get_state after start (transport.resume_outcome).
            workspace = project_workspace or (config_dict or {}).get("workspace") or ""
            session_dir = os.path.join(
                ProjectPaths(workspace).sub_agent_dir(manifest.slug),
                f"{manifest.slug}-sessions") if workspace else None
            return PiRPCTransport(
                resume_record=resume_record,
                session_dir=session_dir,
                dispatch_mcp=dispatch_mcp,
                ephemeral=ephemeral,
            )
        else:
            # Fallback: no transport, use legacy CLIAdapter path
            return None

    def _launch_dir(self, project_id: str, session_id: str | None, workspace: str) -> str:
        """Where a worker of this session runs: the session's worktree when
        it works in one, else the project folder. Blocking (one log line)."""
        resolver = self._working_dir_resolver
        if resolver is None or not workspace:
            return workspace
        try:
            return resolver(project_id, session_id) or workspace
        except Exception:
            logger.warning("working folder lookup failed for %s/%s", project_id,
                           session_id, exc_info=True)
            return workspace

    def _launch_base_branch(self, project_id: str, session_id: str | None) -> str | None:
        """The branch a session's worktree was started from, for the worker
        brief; None when unknown. Blocking (one log line, then cached)."""
        resolver = self._worktree_resolver
        if resolver is None or not session_id:
            return None
        try:
            meta = resolver(project_id, session_id)
        except Exception:
            logger.warning("worktree lookup failed for %s/%s", project_id,
                           session_id, exc_info=True)
            return None
        base = meta.get("base_branch") if isinstance(meta, dict) else None
        return base if isinstance(base, str) and base else None

    def _user_file_paths(self) -> tuple[str, str]:
        """The user's own files for the worker's block, ("", "") when unknown.
        Blocking (reads the settings file); a failure names neither file."""
        resolver = getattr(self, "_user_files_resolver", None)
        if resolver is None:
            return "", ""
        try:
            prefs, memory = resolver()
        except Exception:
            logger.warning("user file lookup failed", exc_info=True)
            return "", ""
        return prefs or "", memory or ""

    def _resume_home(self, handle: str, account: str | None) -> str | None:
        """The vendor folder the resume pre-check looks through (spec 212):
        the account's folder, or the normal home (a locate card's
        CLAUDE_CONFIG_DIR / CODEX_HOME included). None for agents without
        an accounts section (today's lookup)."""
        from agent_os.agents.manifest import ManifestAccounts
        engine = self._setup_engine
        spec_of = getattr(engine, "account_spec", None)
        if not callable(spec_of) or not isinstance(spec_of(handle), ManifestAccounts):
            return None
        try:
            home = engine.account_home(handle, account or "home")
        except Exception:
            logger.warning("resume home lookup failed for %s", handle, exc_info=True)
            return None
        return home if isinstance(home, str) and home else None

    def _determine_resume(self, workspace: str, project_id: str, handle: str,
                          session_id: str | None, account: str | None = None):
        """Resume decision for a (SessionKey, handle) dispatch.

        Returns ``(record_or_None, status, reason)`` where status/reason
        follow the TASK-resume-persistence taxonomy:
        ``("resumed", None)`` | ``("fresh", "first_spawn")`` |
        ``("fresh", "resume_failed")``.

        Pre-checks the on-disk resume source instead of trusting the resume
        call to fail loudly (claude-code prunes its store at ~30 days, and
        it is machine-local). A fresh start must never look like a resume.

        Self-contained reads (session JSONL, resume-source files, psutil), so
        the spawn path runs it in a worker thread (spec 101).
        """
        resolver = self._session_resolver
        session = resolver(project_id, session_id) if resolver else None
        getter = getattr(session, "get_sub_agent_thread", None)
        record = getter(handle) if getter else None
        if not record or not record.get("session_id"):
            # Spec 156 §5.4: a session forked from an edited message has no
            # thread of its own yet; its fork row names the parent's Claude
            # Code session and the cut. The record carries no proc_pid, so
            # Part F below never touches the parent's live process.
            forks = getattr(session, "sub_agent_forks", None)
            fork = forks.get(handle) if isinstance(forks, dict) else None
            if not isinstance(fork, dict) or not fork.get("from_session_id"):
                return None, "fresh", "first_spawn"
            record = {"session_id": fork["from_session_id"], "fork": True,
                      "fork_at": fork.get("at_uuid") or None}
            try:
                from agent_os.agent.transports.sdk_transport import SDKTransport
                home = self._resume_home(handle, account)
                if SDKTransport.resume_source_exists(
                        workspace, record["session_id"],
                        **({"projects_root": os.path.join(home, "projects")} if home else {})):
                    return record, "resumed", None
            except Exception:
                logger.exception("fork source check failed for %s/%s",
                                 project_id, handle)
            return None, "fresh", "resume_failed"
        # Piece 3 Part F (minimal resume backstop): if a LIVE process is
        # still attached to this claude session id (the rare force-drop/
        # OS-refused-kill leftover that survives Part E), do NOT
        # double-attach — kill-then-resume, confirmed. Resuming a live
        # session silently shares its store file and loses one branch's
        # history on the next resume (REPORT-piece3-prerequisites.md Q2).
        if not self._ensure_no_live_attachment(project_id, handle, record):
            logger.error(
                "resume backstop: live process attached to claude session "
                "%s for %s/%s could NOT be confirmed dead — starting fresh "
                "instead of double-attaching",
                record.get("session_id"), project_id, handle,
            )
            return None, "fresh", "resume_failed"
        try:
            manifest = self._registry.get(handle) if self._registry else None
            transport_hint = getattr(
                getattr(manifest, "runtime", None), "transport", None)
            if transport_hint in ("acp-sdk", "pi-rpc"):
                # ACP and Pi session identity is provider-owned. There is no
                # provider-neutral local file whose presence proves the
                # session still exists, so pass the persisted candidate to
                # session/load (ACP) or `pi --session` + get_state (Pi) and
                # let transport.resume_outcome report the authoritative
                # result after start(). In particular, never interpret such
                # an id as a Claude ~/.claude session id.
                return record, "resumed", None
            home = self._resume_home(handle, account)
            if transport_hint == "codex-appserver":
                from agent_os.agent.transports.codex_transport import CodexTransport
                source_ok = CodexTransport.resume_source_exists(
                    record, **({"home": home} if home else {}))
            else:
                from agent_os.agent.transports.sdk_transport import SDKTransport
                source_ok = SDKTransport.resume_source_exists(
                    workspace, record["session_id"],
                    **({"projects_root": os.path.join(home, "projects")} if home else {}))
            if source_ok:
                if record.get("background_loss"):
                    # Part E loud-loss: the prior teardown destroyed live
                    # background work — the resume clause must say so.
                    return record, "resumed_after_loss", None
                return record, "resumed", None
        except Exception:
            logger.exception(
                "resume_source_exists check failed for %s/%s — treating as "
                "resume_failed", project_id, handle,
            )
        return None, "fresh", "resume_failed"

    def claude_fork_rows(self, workspace: str, threads: dict[str, dict],
                         after: list[dict]) -> list[dict]:
        """Spec 156 §5.4: the ``sub_agent_fork`` meta rows a fork carries.

        One per handle whose transport is the Claude Code SDK and whose
        parent thread record still resolves to a native log: the first
        dispatch marker for that handle after the edited row names the first
        discarded prompt (``prompt_uuid_for(dispatch_id)``), and its
        ``parentUuid`` is the cut. No marker after the edit keeps the whole
        native thread (``at_uuid`` null). A prompt not found in the log (sent
        before stamping, or a pruned log) or one that opened the native
        session gives no row: that worker starts fresh with the recap
        (§5.5). Read-only; never a ``proc_pid``. Runs off the loop.
        """
        from agent_os.agent.transports.sdk_transport import (
            SDKTransport, prompt_uuid_for,
        )

        rows: list[dict] = []
        for handle, record in (threads or {}).items():
            native_id = (record or {}).get("session_id")
            if not native_id:
                continue
            manifest = self._registry.get(handle) if self._registry else None
            if getattr(getattr(manifest, "runtime", None), "transport", None) != "sdk":
                continue
            native_path = SDKTransport.resume_source_path(workspace, native_id)
            if native_path is None:
                continue
            marker = next((
                r for r in after
                if r.get("role") == "system" and isinstance(r.get("_meta"), dict)
                and r["_meta"].get("handle") == handle
                and r["_meta"].get("dispatch_id")
            ), None)
            at_uuid = None
            if marker is not None:
                found, at_uuid = SDKTransport.fork_point(
                    native_path, prompt_uuid_for(marker["_meta"]["dispatch_id"]))
                if not found or at_uuid is None:
                    logger.info(
                        "fork: no native cut for %s (prompt %s %s) — the "
                        "fork starts it fresh with the recap", handle,
                        marker["_meta"]["dispatch_id"],
                        "not in its log" if not found else "opened its session")
                    continue
            rows.append({"role": "meta", "event": "sub_agent_fork",
                         "handle": handle, "from_session_id": native_id,
                         "at_uuid": at_uuid})
        return rows

    def carry_sent_views(self, workspace: str, project_id: str, source_session: str,
                         new_session: str, fork_rows: list[dict]) -> None:
        """Spec 229: a fork whose worker goes on from a native fork that holds
        Orbital's block starts with the source's record of what was sent, so
        its next message carries changes only.

        Read from the native log, because a cut alone does not say it: a
        SessionStart hook's entry precedes the first prompt, and a command
        goes out without the block. The record says what was sent last, so it
        is not copied when a dropped prompt carried a block or changes: the
        whole block goes out, as without a record. Blocking."""
        views = self._sent_views()
        for row in fork_rows:
            handle = row["handle"]
            sent = views.get((project_id, source_session, handle))
            if sent is not None and self._native_fork_holds_block(workspace, row):
                views.put((project_id, new_session, handle), sent["parts"])

    @staticmethod
    def _native_fork_holds_block(workspace: str, row: dict) -> bool:
        """Whether the native fork ``row`` names keeps Orbital's block, and
        drops no prompt that carried one or changes to it."""
        from agent_os.agent.topic_views import BLOCK_START
        from agent_os.agent.transports.sdk_transport import SDKTransport

        native_path = SDKTransport.resume_source_path(workspace, row["from_session_id"])
        if native_path is None:
            return False
        kept, dropped = (
            any(t.startswith(BLOCK_START) or f"\n{BLOCK_START}" in t for t in texts)
            for texts in SDKTransport.prompts_around(native_path, row["at_uuid"]))
        return kept and not dropped

    @staticmethod
    def native_fork_says_on(workspace: str, row: dict) -> bool:
        """Whether Delegate only's last line in the native fork ``row`` names
        is the on line. Read from the native log: the chat's rows for a
        worker do not hold the line. Blocking."""
        from agent_os.agent.transports.sdk_transport import SDKTransport

        kept, _dropped = SDKTransport.prompts_around(
            SDKTransport.resume_source_path(workspace, row["from_session_id"]), row["at_uuid"])
        return says_on(kept)

    def cut_sent_views(self, workspace: str, project_id: str, session_ids: set[str],
                       handles, fork_rows: list[dict]) -> None:
        """An edit in place (spec 230) retired the native threads of
        ``handles`` in this session: forget what each was sent, as a fork's
        new session starts without it. The record of the block stays by
        ``carry_sent_views``' rule. Blocking."""
        rows = {row["handle"]: row for row in fork_rows}
        for handle in handles:
            try:
                holds = handle in rows and self._native_fork_holds_block(workspace, rows[handle])
            except Exception:  # noqa: BLE001 — sent whole again
                logger.warning("edit: what %s was sent in %s could not be checked — it is "
                               "sent whole again", handle, project_id, exc_info=True)
                holds = False
            for session_id in session_ids:
                key = (project_id, session_id, handle)
                if not holds:
                    self._sent_views().drop(key)
                self.__dict__.get("_start_memory_sent", set()).discard(key)
                self.__dict__.get("_skills_note_sent", {}).pop(key, None)

    def _forget_carried_view(self, project_id: str, session_id: str | None, handle: str) -> None:
        """The worker of a forked session started fresh: it holds nothing of
        what ``carry_sent_views`` copied. Blocking (reads the session)."""
        try:
            resolver = self._session_resolver
            session = resolver(project_id, session_id) if resolver else None
            forks = getattr(session, "sub_agent_forks", None)
            if isinstance(forks, dict) and handle in forks:
                self._sent_views().drop((project_id, session_id, handle))
        except Exception:  # noqa: BLE001 — the spawn goes on
            logger.warning("carried view not dropped for %s/%s", project_id, handle, exc_info=True)

    @staticmethod
    def _provider_confirmed_resume_outcome(
        resume_record: dict | None, resume_status: str,
        resume_reason: str | None, transport,
    ) -> tuple[str, str | None]:
        """Apply a provider-confirmed load outcome after transport start."""
        if resume_record is None:
            return resume_status, resume_reason
        outcome = getattr(transport, "resume_outcome", None)
        if not (isinstance(outcome, tuple) and len(outcome) == 2
                and outcome[0] in ("resumed", "fresh")):
            return resume_status, resume_reason
        status, reason = outcome
        if status == "resumed" and resume_record.get("background_loss"):
            return "resumed_after_loss", None
        return status, reason

    def _ensure_no_live_attachment(self, project_id: str, handle: str,
                                   record: dict) -> bool:
        """Part F backstop body: True when it is safe to resume the record's
        claude session (no live attachment, or the leftover was killed and
        CONFIRMED dead). False = could not confirm — caller must not resume.

        Identity check is pid + create_time (PID reuse reads as dead, not
        alive). Minimal by design: no orphan-sweeping subsystem, just
        don't-double-attach.
        """
        pid = record.get("proc_pid")
        ctime = record.get("proc_create_time")
        if not isinstance(pid, int):
            return True  # no anchor recorded — nothing to check
        import psutil as _psutil
        try:
            proc = _psutil.Process(pid)
            if ctime is not None and abs(proc.create_time() - ctime) > 1.0:
                return True  # PID reused by an unrelated process
        except _psutil.NoSuchProcess:
            return True
        except _psutil.Error:
            return True  # unreadable — treat as gone (can't be attached)
        logger.warning(
            "resume backstop: pid %s is still attached to claude session %s "
            "for %s/%s — killing it (confirmed) before resuming",
            pid, record.get("session_id"), project_id, handle,
        )
        try:
            victims = [proc] + proc.children(recursive=True)
        except _psutil.Error:
            victims = [proc]
        # Short grace: this runs synchronously inside the dispatch path and
        # only on the rare leaked-attachment hit; worst case ~3s.
        return self._reap_stragglers(victims, 1.0)

    @staticmethod
    def _format_resume_clause(status: str, reason: str | None) -> str:
        """Human/LLM-facing resume-status clause for the spawn result.

        Honesty rule (R4): a fresh start must never read as a resume, and a
        failed resume says so explicitly so the orchestrator re-briefs.
        """
        if status == "resumed":
            return ("resumed prior session — context from previous work "
                    "is available")
        if status == "resumed_after_loss":
            return ("resumed prior session — context is available, but "
                    "background processes from the prior run were "
                    "TERMINATED before completing; re-verify any work they "
                    "were doing")
        if reason == "resume_failed":
            return ("fresh session — prior session could not be resumed; "
                    "re-brief any context it needs")
        if reason == "explicit_reset":
            # §4d: the caller passed fresh=True deliberately to drop prior
            # context — say so, so the orchestrator knows the reset took.
            return ("fresh session — reset requested (prior conversation "
                    "intentionally dropped)")
        return "fresh session — first spawn"

    def _get_pipe_config(self, slug: str):
        """Build a PipeTransportConfig for the given agent slug."""
        from agent_os.agent.transports.pipe_transport import PipeTransportConfig, CLAUDE_CODE_PIPE_CONFIG
        if slug == "claude-code":
            return CLAUDE_CODE_PIPE_CONFIG
        return PipeTransportConfig()

    # ------------------------------------------------------------------
    # Workspace CLAUDE.md interference: passive detection + WS banner.
    # See spec §4 / DECISIONS-from-followup.md D4: detect+warn only,
    # no prompt-side defense, no --bare opt-in for v1.
    # ------------------------------------------------------------------

    def _ws(self):
        """Return the WebSocketManager instance, falling back to the one
        owned by the process_manager when none was injected directly.
        """
        if self._ws_manager is not None:
            return self._ws_manager
        return getattr(self._process_manager, "_ws", None)

    def _maybe_emit_claudemd_warning(self, project_id: str, workspace: str,
                                     *, session_id: str | None = None) -> None:
        """Inspect workspace CLAUDE.md and emit a one-time WS banner.

        - Logs INFO when CLAUDE.md is present (with content hash).
        - Emits ``workspace_claudemd_warning`` when conflicting tokens
          match. Re-emits if file content changes (different hash) or
          if the daemon was restarted (state map empty).
        - Suppressed for the (project_id, content_hash) pair when the
          banner has already been emitted or dismissed in this session.
        """
        from agent_os.agent.sub_agent_prompt import (
            detect_claudemd_conflict,
            hash_claudemd,
        )

        # Log INFO event whenever CLAUDE.md is present, regardless of conflict.
        present_hash = hash_claudemd(workspace)
        if present_hash is not None:
            logger.info(
                "workspace CLAUDE.md present for project=%s hash=%s",
                project_id, present_hash[:12],
            )

        info = detect_claudemd_conflict(workspace)
        if info is None:
            return

        key = (project_id, info["content_hash"])
        state = self._claudemd_warning_state.get(key)
        if state in ("warned", "dismissed"):
            return

        logger.warning(
            "workspace CLAUDE.md may conflict with Orbital inheritance "
            "(project=%s, matched_token=%r, hash=%s)",
            project_id, info["matched_token"], info["content_hash"][:12],
        )

        # Mark warned BEFORE broadcasting so a misfired re-call cannot
        # double-emit even if broadcast happens to dispatch reentrantly.
        self._claudemd_warning_state[key] = "warned"

        ws = self._ws()
        if ws is not None:
            try:
                ws.broadcast(project_id, {
                    "type": "workspace_claudemd_warning",
                    "project_id": project_id,
                    "session_id": session_id,
                    "claudemd_path": info["claudemd_path"],
                    "content_hash": info["content_hash"],
                    "matched_token": info["matched_token"],
                })
            except Exception:
                logger.exception(
                    "failed to broadcast workspace_claudemd_warning "
                    "for project=%s",
                    project_id,
                )

    def dismiss_claudemd_warning(self, project_id: str, content_hash: str) -> None:
        """Mark a CLAUDE.md banner as dismissed for the current session.

        Suppresses re-emission for the same (project_id, content_hash)
        until the daemon restarts or the file content changes.
        """
        self._claudemd_warning_state[(project_id, content_hash)] = "dismissed"

    # ------------------------------------------------------------------
    # Start-failure diagnostics (spec 113) + pre-dispatch gates (113 A6, 116 D5)
    # ------------------------------------------------------------------

    def last_start_failure_meta(self, project_id: str, handle: str) -> dict | None:
        """Why the most recent ``start()`` for this handle refused, or None.

        ``{reason, min_version, version, cli_version, install_kind,
        error_class, stderr_category, duration_ms}`` — ``reason`` is one of
        ``SUBAGENT_FAILURE_REASONS`` (``update_needed`` / ``not_authenticated``
        for the gates, ``spawn`` for everything else), ``min_version`` only
        for ``update_needed``. The inject route copies ``reason`` and
        ``min_version`` onto the failure chat row's ``_meta`` so the UI can
        render a translated sentence; ``send()`` turns the rest into the
        ``subagent_failed`` telemetry fields. Cleared by the next attempt.
        """
        meta = self._start_failures.get((project_id, handle))
        return dict(meta) if meta is not None else None

    def _note_start_failure(self, project_id: str, handle: str, reason: str, *,
                            status=None, binary: str | None = None,
                            exc: BaseException | None = None,
                            text: str | None = None,
                            started: float | None = None) -> None:
        version = getattr(status, "version", None) if status is not None else None
        binary = binary or (getattr(status, "binary_path", None) if status is not None else None)
        self._start_failures[(project_id, handle)] = {
            "reason": reason,
            "min_version": (getattr(status, "min_version", None)
                            if reason == "update_needed" and status is not None else None),
            "version": clean_version(version),
            "cli_version": clean_version(version),
            "install_kind": install_kind_of(binary),
            "error_class": error_class_of(exc),
            "stderr_category": classify_stderr(text or (str(exc) if exc else reason)),
            "duration_ms": (int((time.monotonic() - started) * 1000)
                            if started is not None else None),
        }

    def seat_can_dispatch(self, handle: str) -> bool | None:
        """Whether ``handle`` can hand work to other agents from the top of a
        session, as its last spawn there showed; None when not known yet."""
        return self._seat_can_dispatch.get(handle)

    def dispatch_context(self, token: str | None) -> DispatchContext | None:
        """The top-of-session worker a dispatch token was minted for (spec
        161), or None for an unknown / revoked token."""
        if not token:
            return None
        return self._dispatch_tokens.get(token)

    async def run_record_fork(self, project_id: str, session_id: str | None,
                              handle: str, text: str, *, workspace: str,
                              store=None, cut: str | None = None, **reply_form):
        """Spec 224: run the end-of-turn record ``text`` on a throwaway fork
        of this worker's session (cut at its last finished turn), never on
        the session itself. The worker's process and status are untouched:
        a message the user sends meanwhile runs at once. Returns a
        ``record_fork.ForkOutcome``; never raises. ``reply_form``:
        ``run_fork``'s ``refuse_tools`` / ``again``.

        Orbital's MCP server is mounted with a token of the fork's own: the
        same tools as the worker's (cache), every call refused."""
        import dataclasses
        from agent_os.daemon_v2 import record_fork
        adapter = self._adapters.get(make_session_key(project_id, session_id), {}).get(handle)
        transport = getattr(adapter, "_transport", None) if adapter is not None else None
        if transport is None or getattr(transport, "can_fork_record", False) is not True:
            return record_fork.ForkOutcome(False, "the worker is not running")
        spec = getattr(transport, "start_spec", None)
        cwd = spec[2] if spec else None
        allow = record_fork.memory_write_guard(workspace, handle, cwd)
        token: str | None = None
        env = None
        dispatch_mcp = None
        ctx = self._dispatch_tokens.get(getattr(adapter, "_dispatch_token", None) or "")
        if ctx is not None:
            token = secrets.token_urlsafe(32)
            self._dispatch_tokens[token] = dataclasses.replace(ctx, record_fork=True)
            parent_mcp = getattr(transport, "dispatch_mcp", None)
            if isinstance(parent_mcp, dict):
                dispatch_mcp = {**parent_mcp, "token": token}
            start_env = spec[3] if spec else None
            if isinstance(start_env, dict) and DISPATCH_TOKEN_ENV in start_env:
                env = {**start_env, DISPATCH_TOKEN_ENV: token}
        try:
            with self._gate.use(handle):
                return await record_fork.run_fork(
                    transport, text, store=store, allow_write=allow, env=env,
                    dispatch_mcp=dispatch_mcp, cut=cut, **reply_form)
        finally:
            if token is not None:
                self._dispatch_tokens.pop(token, None)

    def _revoke_dispatch_token(self, adapter) -> None:
        token = getattr(adapter, "_dispatch_token", None) if adapter is not None else None
        if isinstance(token, str):
            ctx = self._dispatch_tokens.pop(token, None)
            if ctx is not None and ctx.connectors:
                # The process that asked is gone: what it waited on is denied.
                self._deny_connector_approvals(
                    (ctx.project_id, ctx.session_id, ctx.handle))

    # ------------------------------------------------------------------
    # Connectors shared with workers
    # ------------------------------------------------------------------

    def _effective_connector_ids(self, project, handle: str) -> tuple[str, ...]:
        """The connectors ``handle`` gets in ``project``: connected, enabled
        for the project, allowed for this agent. () without a connector
        manager or with none enabled (no credential-store read then). May
        read the keychain: call it off the loop."""
        cm = getattr(self, "_connector_manager", None)
        enabled = project.get("enabled_connectors") if isinstance(project, dict) else None
        if cm is None or not enabled:
            return ()
        try:
            return tuple(cm.shared_ids(enabled, handle))
        except Exception:  # noqa: BLE001 — connectors never cost the worker
            logger.warning("connector access check failed for %s", handle, exc_info=True)
            return ()

    def live_connector_ids(self, project_id: str, handle: str) -> tuple[str, ...]:
        """What ``handle`` may use in ``project_id`` right now (the MCP
        endpoint re-checks every list and call against it)."""
        project = (self._project_store.get_project(project_id)
                   if self._project_store else None) or {}
        return self._effective_connector_ids(project, handle)

    def project_autonomy(self, project_id: str) -> Autonomy:
        """The project's autonomy setting, read the way the manager reads it
        (missing or unknown is hands-off). A worker's connector write follows
        it at call time: hands-off runs, check-in and supervised ask."""
        project = (self._project_store.get_project(project_id)
                   if self._project_store else None) or {}
        try:
            return Autonomy(project.get("autonomy", "hands_off"))
        except ValueError:
            return Autonomy.HANDS_OFF

    def _connector_waits(self) -> dict:
        waits = getattr(self, "_connector_approvals", None)
        if waits is None:   # built without __init__ (test doubles)
            waits = self._connector_approvals = {}
        return waits

    async def request_connector_approval(self, ctx: DispatchContext, tool_name: str,
                                         tool_input: dict, *, always_ask: bool = False) -> bool:
        """Ask the user before a worker's connector write runs, on the card
        a worker's own permission prompt raises (``approval.request`` with
        the worker as ``source``), answered through
        ``resolve_sub_agent_approval``. Blocks until answered. Orbital's
        ten-minute "approve all" for this worker counts as an answer, except
        under ``always_ask`` (a new request to a person, spec 226). When the
        user wants that request changed first, their words are left in the
        caller's own ``tool_input["feedback"]`` and the answer is False."""
        key = (ctx.project_id, ctx.session_id, ctx.handle)
        if not always_ask and self._permission_bypass_until.get(key, 0.0) > time.monotonic():
            return True
        from uuid import uuid4
        request_id = f"connector-{uuid4().hex[:16]}"
        future = asyncio.get_running_loop().create_future()
        waits = self._connector_waits()
        waits[request_id] = {"key": key, "future": future, "tool_name": tool_name,
                             "tool_input": dict(tool_input or {})}
        self._publish_status(*key)
        ws = self._ws()
        if ws is not None:
            ws.broadcast(ctx.project_id, {
                "type": "approval.request",
                "project_id": ctx.project_id,
                "session_id": ctx.session_id,
                "what": f"Sub-agent {ctx.handle} requests approval",
                "tool_name": tool_name,
                "tool_call_id": request_id,
                "tool_args": dict(tool_input or {}),
                "source": ctx.handle,
                "recent_activity": [],
            })
        try:
            approved = bool(await future)
            if not approved and waits[request_id].get("feedback"):
                tool_input["feedback"] = waits[request_id]["feedback"]
            return approved
        except asyncio.CancelledError:
            # The worker gave up on the call (its MCP request closed): take
            # the card down, never leave an answer that runs nothing.
            self._broadcast_connector_resolved(ctx.project_id, ctx.session_id,
                                               request_id)
            raise
        finally:
            waits.pop(request_id, None)
            self._publish_status(*key)

    def _broadcast_connector_resolved(self, project_id, session_id, request_id) -> None:
        ws = self._ws()
        if ws is not None:
            ws.broadcast(project_id, {
                "type": "approval.resolved", "project_id": project_id,
                "session_id": session_id, "tool_call_id": request_id,
                "resolution": "denied",
            })

    def is_worker_person_card(self, tool_call_id: str) -> bool:
        """Whether this id is a worker's new request to a person, waiting here."""
        from agent_os.people.tool import NAME
        entry = self._connector_waits().get(tool_call_id)
        return entry is not None and entry["tool_name"] == NAME

    def _deny_connector_approvals(self, key: tuple) -> None:
        for request_id, entry in list(self._connector_waits().items()):
            if entry["key"] == key and not entry["future"].done():
                entry["future"].set_result(False)
                self._broadcast_connector_resolved(key[0], key[1], request_id)

    def _pending_connector_approval(self, project_id: str,
                                    session_id: str) -> dict | None:
        for request_id, entry in self._connector_waits().items():
            pid, sid, handle = entry["key"]
            if pid != project_id or sid != session_id:
                continue
            if entry["future"].done():
                continue
            return {
                "tool_call_id": request_id,
                "tool_name": entry["tool_name"],
                "tool_args": dict(entry["tool_input"]),
                "what": f"Sub-agent {handle} requests approval: {entry['tool_name']}",
                "source": handle,
            }
        return None

    # ------------------------------------------------------------------
    # Updating an agent's CLI (spec 232 §5.4)
    # ------------------------------------------------------------------

    @property
    def _gate(self) -> UpdateGate:
        # setdefault: tolerates instances built without __init__ (tests).
        return self.__dict__.setdefault("_update_gate", UpdateGate())

    def is_updating(self, handle: str) -> bool:
        return handle in self._gate.updating

    def begin_update(self, handle: str) -> bool:
        """Mark ``handle`` as being updated if Orbital has no process of it
        and none on the way; False (nothing marked) otherwise. No ``await``
        inside, so a send has either been counted or sees the mark."""
        gate = self._gate
        self._settle_undead(handle)
        if (gate.uses[handle] or gate.stopping(handle) or gate.stuck(handle)
                or any(handle in slate for slate in self._adapters.values())
                or any(key[2] == handle for key in self._flights())):
            return False
        gate.updating.add(handle)
        return True

    def end_update(self, handle: str) -> None:
        """The install is over, well or badly: send what it held. Each
        conversation stays held until its first message is dispatched, so a
        new message cannot pass the older ones."""
        gate = self._gate
        for key in [k for k, queue in self._prompt_queues.items()
                    if k[2] == handle and queue]:
            gate.releasing.add(key)
            task = asyncio.create_task(self._release_held(key),
                                       name=f"release-{key[0]}-{handle}")
            self._release_tasks.add(task)
            task.add_done_callback(self._release_tasks.discard)
        gate.updating.discard(handle)

    def stuck_after_stop(self, handle: str) -> bool:
        """A stop of this agent ended without confirming its process dead,
        and that process still runs."""
        return bool(self._gate.stuck(handle))

    def _settle_undead(self, handle: str) -> None:
        """Forget the unconfirmed processes of ``handle`` that have died, and
        release the broken slot kept for them."""
        gate = self._gate
        stuck = gate.stuck(handle)
        for key in [k for k in gate.undead
                    if k[2] == handle and k not in gate.teardowns and k not in stuck]:
            del gate.undead[key]
            adapter = self._adapters.get(make_session_key(key[0], key[1]), {}).get(handle)
            if adapter is not None and getattr(adapter, "_broken", False) is True:
                self._release_slot(*key)

    def _hold_for_update(self, key: tuple[str, str, str], prompt: _QueuedPrompt) -> str:
        queue = self._prompt_queues.setdefault(key, deque())
        queue.append(prompt)
        return (f"Message queued for {key[2]} (position {len(queue)}): it is being "
                f"updated and gets the message when the update ends. "
                f"Transcript: {prompt.transcript_path}")

    async def _release_held(self, key: tuple[str, str, str]) -> None:
        """Send the first message an update held in this conversation; the
        rest follow one by one at each turn end (``_on_prompt_turn_closed``).

        It leaves the queue under the lifecycle lock, like a delete and the
        normal advance, so each has a definite order. If it cannot start, it
        and everything behind it get the "not sent" marker."""
        project_id, session_id, handle = key
        gate = self._gate
        lock = self._get_lock(project_id, session_id=session_id)
        try:
            async with lock:
                queue = self._prompt_queues.get(key)
                if not queue:
                    self._prompt_queues.pop(key, None)
                    return
                prompt = queue.popleft()
            try:
                with gate.use(handle):
                    result = await self._send_admitted(
                        project_id, handle, prompt.message,
                        session_id=session_id, dispatch_id=prompt.dispatch_id,
                        initiator=prompt.initiator, daemon_turn=prompt.daemon_turn,
                        held_row=prompt.held_row, hidden=prompt.hidden,
                        fresh=prompt.fresh)
            except Exception:
                logger.exception("sending %s/%s its held message raised",
                                 project_id, handle)
                result = "Error: send raised"
            if not result.startswith("Error"):
                return
            logger.warning("held message for %s/%s could not go out: %s",
                           project_id, handle, result)
            async with lock:
                dropped = self._prompt_queues.pop(key, None)
                # From here a new message is sent (and refused) on its own.
                gate.releasing.discard(key)
            dropped = [prompt, *(dropped or ())]
            await self._mark_queued_prompts_dropped(
                dropped, project_id, handle, session_id=session_id,
                why="the sub-agent was no longer available before dispatch",
            )
        finally:
            gate.releasing.discard(key)

    async def stop_unused_workers(self, handle: str, unused_s: float) -> None:
        """Stop the workers of ``handle`` nothing has used for ``unused_s``
        seconds, so its waiting update can start. The user asked for that
        update; no other agent of those conversations is touched."""
        for (project_id, session_id), slate in list(self._adapters.items()):
            adapter = slate.get(handle)
            if adapter is None or not self._unused_for(
                    adapter, project_id, session_id, handle, unused_s):
                continue
            logger.info("stopping %s of project %s session %s, unused, for its update",
                        handle, project_id, session_id)
            await self.stop(project_id, handle, session_id=session_id)

    def _unused_for(self, adapter, project_id: str, session_id: str, handle: str,
                    unused_s: float) -> bool:
        if self._gate.uses[handle]:
            return False
        if adapter.is_alive() is False:
            return True
        key = (project_id, session_id, handle)
        if (key in self._prompt_active or self._prompt_queues.get(key)
                or self._adapter_status(adapter, *key) != "idle"
                or self._awaiting_approval(adapter, *key)
                or self.background_commands(*key)):
            return False
        jobs = getattr(self, "_job_registry", None)
        if jobs is not None and any(j["state"] == "running" for j in
                                    jobs.list_jobs(project_id, session_id)):
            return False
        now = time.monotonic()
        clock = self.__dict__.setdefault("_last_worker_activity", {})
        if now - clock.setdefault(make_session_key(project_id, session_id), now) < unused_s:
            return False
        background = self.seconds_since_background_activity(
            project_id, session_id=session_id)
        return background is None or background >= unused_s

    async def _gate_status(self, handle: str):
        """The setup status the pre-dispatch gates decide on: the last status
        sweep's entry when there is one (what the UI shows), else one direct
        ``check_agent`` off the event loop. None when the engine cannot say,
        which lets the spawn proceed as before.

        Spec 200 §5.5: a cached status the gate would refuse for "not
        installed", "not signed in" or "missing key" may be old (nothing
        re-checks on a timer), so that one agent is re-checked once, off the
        loop, and the fresh answer decides. A ready cached status is trusted
        with no probe."""
        engine = self._setup_engine
        cached = getattr(engine, "cached_status", None)
        status = cached(handle) if callable(cached) else None
        if status is not None:
            from agent_os.agents.setup_types import accounts_of, any_account_signed_in
            signed_out = (not any_account_signed_in(status)
                          if accounts_of(status) is not None
                          else getattr(status, "credentials_configured", True) is False)
            if getattr(status, "installed", True) is False or signed_out:
                status = await self._recheck_for_dispatch(handle, status)
            return status
        check = getattr(engine, "check_agent", None)
        if not callable(check):
            return None
        try:
            return await asyncio.to_thread(check, handle)
        except Exception:
            logger.warning("pre-dispatch status check failed for %s", handle,
                           exc_info=True)
            return None

    async def _recheck_for_dispatch(self, handle: str, cached, *,
                                    cause: str = "dispatch"):
        """One fresh probe of ``handle`` (patched into the cached sweep), or
        ``cached`` when the engine cannot re-check or the probe fails."""
        refresh = getattr(self._setup_engine, "refresh_agent", None)
        if not callable(refresh):
            return cached
        try:
            fresh = await asyncio.to_thread(refresh, handle, cause=cause)
        except Exception:
            logger.warning("pre-dispatch re-check failed for %s", handle,
                           exc_info=True)
            return cached
        return fresh if isinstance(fresh, AgentSetupStatus) else cached

    async def _recheck_after_failed_spawn(self, handle: str) -> None:
        """1202: the spawn found no binary while the cached sweep still says
        installed (nothing re-checks on a timer, spec 200). That one agent is
        re-checked, off the loop, so the pin menu and Settings stop saying
        installed. A cache that already agrees is left alone, so repeated
        sends to a missing agent probe nothing."""
        cached = getattr(self._setup_engine, "cached_status", None)
        status = cached(handle) if callable(cached) else None
        if getattr(status, "installed", None) is True:
            await self._recheck_for_dispatch(handle, status, cause="spawn_failed")

    def _notice_agent_file_changes(self) -> None:
        """1202: a send the user started straight to a worker is a turn start
        too. Ask for the no-process file lookup a management turn start asks
        for (spec 200 §5.4); it runs on a thread of its own and returns at
        once."""
        notice = getattr(self._setup_engine, "notice_file_changes", None)
        if not callable(notice):
            return
        try:
            notice()
        except Exception:  # noqa: BLE001 — the lookup is best-effort
            logger.warning("agent file lookup failed to start", exc_info=True)

    def _listed_accounts(self, slug: str) -> list[str]:
        listed_of = getattr(self._setup_engine, "listed_accounts", None)
        listed = listed_of(slug) if callable(listed_of) else None
        return listed if isinstance(listed, list) else ["home"]

    async def _pre_dispatch_gate(self, project_id: str, handle: str, manifest, *,
                                 started: float, account: str = "home") -> str | None:
        """Refuse a dispatch the CLI cannot serve, with a sentence the user
        can act on, BEFORE the process is spawned.

        Spec 116 D5 first: a CLI older than the manifest floor ("Claude Code
        v2.1.100 is older than 2.1.114; … click Update" — the SDK's batch-
        script paragraph said nothing a user could act on). Then spec 113 A6:
        installed but not signed in / missing its key, which used to run the
        CLI into a runtime error with no signal beforehand. Identity checks
        (``is True`` / ``is False``) so a mocked engine never trips a gate.
        """
        status = await self._gate_status(handle)
        if status is None:
            return None
        if getattr(status, "update_needed", False) is True:
            version = clean_version(getattr(status, "version", None)) or "?"
            floor = getattr(status, "min_version", None) or "a newer version"
            self._note_start_failure(project_id, handle, "update_needed",
                                     status=status, started=started)
            return (f"Error: {manifest.name} v{version} is older than {floor}; "
                    f"open Settings → Sub-agents and click Update")
        if handshake_failed(status):
            # Found, but it does not speak the protocol Orbital drives it
            # with (a changed launch contract, a broken wrapper). Its own
            # words beat "adapter start failed" deep inside the transport.
            detail = (getattr(status, "handshake", None) or {}).get("detail")
            self._note_start_failure(project_id, handle, "spawn",
                                     status=status, started=started,
                                     text=f"handshake failed: {detail}")
            return (f"Error: {manifest.name} was found but did not answer "
                    f"Orbital's handshake ({detail or 'no answer'}); open "
                    f"Settings → Sub-agents to choose another location")
        account_signed_out = False
        if account != "home":
            # Spec 212: an added account answers for itself. Only a probe
            # that said signed out refuses; an unknown verdict goes through.
            facts = {f.get("id"): f for f in (getattr(status, "accounts", None) or [])
                     if isinstance(f, dict)}
            account_signed_out = (facts.get(account) or {}).get("signed_in") is False
        if account_signed_out or (account == "home" and getattr(
                status, "credentials_configured", True) is False):
            missing = list(getattr(status, "missing_credentials", None) or [])
            if account_signed_out:
                missing = [c.key for c in manifest.setup.credentials
                           if c.type == "oauth_cli" and c.required] or missing
            by_key = {c.key: c for c in manifest.setup.credentials}
            signed_out = any(by_key.get(k) is not None and by_key[k].type == "oauth_cli"
                             for k in missing)
            keys = [k for k in missing
                    if by_key.get(k) is None or by_key[k].type != "oauth_cli"]
            parts = []
            if signed_out:
                parts.append("not signed in")
            if keys:
                parts.append("missing " + ", ".join(keys))
            what = " / ".join(parts) or "not signed in"
            probe = getattr(self._setup_engine, "last_auth_probe", None)
            probe = probe(handle) if callable(probe) else None
            self._note_start_failure(project_id, handle, "not_authenticated",
                                     status=status, started=started,
                                     text=f"'{handle}' is installed but {what}")
            if isinstance(probe, dict):
                self._start_failures[(project_id, handle)].update({
                    k: probe[k] for k in ("exit_code", "error_class", "stderr_category")
                    if probe.get(k) is not None})
            return (f"Error: '{handle}' is installed but {what} — "
                    f"open Settings → Sub-agents")
        return None

    async def _start_from_registry_once(self, project_id: str, handle: str, *,
                                        session_id: str, **kwargs) -> str:
        """``_start_from_registry``, single-flight per (session, worker).

        The start awaits before it registers the adapter (the config build,
        session params, resume record, the pre-dispatch gate), so two sends
        to one worker in one session used to spawn it twice, the second
        registration orphaning the first process. A start that arrives while
        one is in flight now waits for it and returns its answer; if that
        start raised or was cancelled, the waiter starts afresh.
        """
        flights = getattr(self, "_inflight_starts", None)
        if flights is None:   # built without __init__ (test doubles)
            flights = self._inflight_starts = {}
        key = (make_session_key(project_id, session_id), handle)
        while (inflight := flights.get(key)) is not None:
            answer = await asyncio.shield(inflight)
            if answer is not None:
                return answer
        flight = asyncio.get_running_loop().create_future()
        flights[key] = flight
        answer = None
        try:
            answer = await self._start_from_registry(
                project_id, handle, session_id=session_id, **kwargs)
            return answer
        finally:
            if flights.get(key) is flight:
                del flights[key]
            flight.set_result(answer)

    async def _start_from_registry(self, project_id: str, handle: str, depth: int = 0,
                                   *, session_id: str | None = None,
                                   announce: bool = True,
                                   fresh: bool = False,
                                   pinned: bool = False,
                                   initiator: str = "management_agent",
                                   _fork_failed: bool = False) -> str:
        """Start a sub-agent using the manifest registry and setup engine.

        ``fresh=True`` (BACKLOG 005 §4d) forces a reset: skip resume and mint a
        new transcript (bypass §4b reuse). See ``start``.

        ``pinned=True`` (spec 074): the worker's working rules are the
        pinned-mode ones (see ``start``).
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        started = time.monotonic()
        self._start_failures.pop((project_id, handle), None)
        if sk in self._stopping:
            return "Error: project is shutting down, cannot start new agents"

        # Breadth check: limit concurrent sub-agents per session
        current_count = len(self._adapters.get(sk, {}))
        if current_count >= MAX_CONCURRENT_SUBAGENTS:
            return (
                f"Error: concurrent sub-agent limit reached "
                f"(max {MAX_CONCURRENT_SUBAGENTS} per project). "
                f"Stop an existing sub-agent before starting a new one."
            )

        from agent_os.agent.adapters.base import AdapterConfig

        manifest = self._registry.get(handle)
        if manifest is None:
            return f"Error: unknown agent '{handle}'"

        if manifest.runtime.adapter == "built_in":
            return f"Error: '{handle}' is a built-in agent, not a sub-agent"

        project = self._project_store.get_project(project_id) if self._project_store else {}
        workspace = project.get("workspace", "") if project else ""
        # Session worktree: every worker launches in the session's working
        # folder (one route for all transports: the adapter config's
        # ``workspace`` is each transport's cwd). Project state (MEMORY.md,
        # transcripts, jobs, the prompt's memory paths) stays in ``workspace``.
        launch_dir = await asyncio.to_thread(self._launch_dir, project_id, session_id, workspace)
        launch_base_branch = (
            await asyncio.to_thread(self._launch_base_branch, project_id, session_id)
            if launch_dir != workspace else None)

        try:
            # Off the loop: resolving the binary can probe it by subprocess,
            # and the env reads keys from the Keychain (spec 171 A3). A second
            # start of this worker in this session meanwhile waits in
            # ``start`` (single-flight), so it cannot spawn a second process.
            config_dict = await asyncio.to_thread(
                self._setup_engine.get_adapter_config,
                slug=handle,
                project_workspace=launch_dir,
            )
        except ValueError as e:
            self._note_start_failure(project_id, handle, "spawn", exc=e, started=started)
            await self._recheck_after_failed_spawn(handle)
            return f"Error: {e}"
        # Taken before anything below appends to argv (the rendered
        # composition's per-spawn path would make every spawn look changed).
        spawn_fp = self._fingerprint_of(handle, config_dict)
        # Spec 149: this conversation's model / thinking over Settings'.
        # Recorded beside the fingerprint (which stays Settings-only) so a
        # change in either rebuilds the worker on its next message.
        session_params = await asyncio.to_thread(
            self.session_params, project_id, session_id, handle)
        if session_params:
            config_dict = self._layer_session_params(
                manifest, handle, config_dict, session_params)

        # Spec 212: the account this session runs the agent on. ``home`` (the
        # only answer for an agent without added accounts) leaves the env
        # exactly as built; an added account's stored folder goes in under
        # the vendor's own variable, last, over any locate-card value.
        account, account_folder = await asyncio.to_thread(
            self._account_and_folder, project_id, session_id, handle)
        if account_folder:
            spec = self._setup_engine.account_spec(handle)
            config_dict = dict(config_dict)
            config_dict["env"] = {**(config_dict.get("env") or {}),
                                  spec.home_env: account_folder}

        # Spec 116 D5 then spec 113 A6: refuse what the CLI cannot serve
        # before any process is spawned or network rule written.
        refusal = await self._pre_dispatch_gate(project_id, handle, manifest,
                                                started=started, account=account)
        if refusal is not None:
            return refusal
        if account_folder:
            await asyncio.to_thread(self._provision_for_spawn, handle, account)

        env = config_dict.get("env") or {}
        env.pop("CLAUDECODE", None)  # Prevent nested Claude Code detection
        # Spec 134 Part B (d): Codex / Pi start background jobs with the
        # workspace launcher; the env attributes them to this session.
        jobs_enabled = self._prepare_worker_jobs(
            manifest, project_id, session_id, handle, workspace, env)
        # Before the switch below: a new project's first chat counts too.
        if workspace and not (project or {}).get("is_scratch"):
            await asyncio.to_thread(topic_move.first_use, workspace)
        await self._own_memory_off(manifest, workspace, env)
        transport_kind = getattr(manifest.runtime, "transport", None)
        jobs_hint = (worker_instructions(detect_os(), codex=transport_kind == "codex-appserver")
                     if jobs_enabled else None)

        config = AdapterConfig(
            command=config_dict["command"],
            workspace=config_dict["workspace"],
            approval_patterns=config_dict.get("approval_patterns", []),
            env=env,
            args=config_dict.get("args"),
        )

        # Configure network isolation. Same worker guard as the legacy start()
        # path above — belt-and-braces, currently unreachable for workers.
        if self._platform_provider is not None and not handle.startswith("worker:"):
            try:
                from agent_os.daemon_v2.network_rules_builder import build_network_rules
                approved = project.get("approved_domains") if isinstance(project, dict) else getattr(project, "approved_domains", None)
                rules = build_network_rules(approved, extra=config_dict.get("network_domains", []))
                self._platform_provider.configure_network(project_id, rules)
            except RuntimeError as e:
                return f"Error: network configuration failed: {e}"

        # Each worker runs on its own permission mode, in the agent's own
        # terms (2026-12-09): the user's pick for this conversation, else the
        # user's default for the agent; the transport resolves the rest (the
        # agent's own saved default, else its never-ask mode). Orbital's
        # project autonomy governs only the management agent.
        permission_mode = (session_params.get("mode")
                           or self._agent_mode_default(handle))

        # --- Sub-agent inheritance: working rules + lazily create MEMORY.md ---
        # Rendered at each dispatch and sent in the message (``_worker_memory``).
        # MEMORY.md is created LAZILY at a spawn, never at project init.
        working_rules = None
        peer_slugs: tuple[str, ...] = ()
        if workspace:
            try:
                from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt

                # Determine peer slugs (other enabled sub-agents in the project),
                # honouring the project's disabled_sub_agents denylist so a
                # disabled sub-agent is never listed as a peer either, and
                # only workers that can run now (``ready_only``, 2026-11-09):
                # the dispatch tool must not name one that is signed out.
                # Stale-ok and threaded (spec 101): an expired probe cache
                # refreshes in the background, and an empty one probes in a
                # worker thread, never on the loop.
                enabled_sub_agents = await asyncio.to_thread(
                    resolve_visible_sub_agent_slugs,
                    enabled_sub_agents=(project.get("enabled_sub_agents") if project else None),
                    disabled_sub_agents=(project.get("disabled_sub_agents") if project else None),
                    setup_engine=(StaleOkView(self._setup_engine)
                                  if self._setup_engine is not None else None),
                    ready_only=True,
                )
                if not enabled_sub_agents:
                    enabled_sub_agents = [handle]
                peer_slugs = tuple(enabled_sub_agents)

                # Lazily create THIS sub-agent's MEMORY.md (not peers — see
                # regression test 5: peer memory files are not created at
                # dispatch of another sub-agent).
                if not await asyncio.to_thread(topics.active, workspace):
                    # A project with topic pages has one memory for every
                    # agent and none of an agent's own.
                    # F4 / dispatch 2026-05-20 §5: lock-guarded variant. Two
                    # concurrent dispatches of the same sub-agent within one
                    # project will serialize through ``_memory_write_locks``.
                    # PARTIAL COVERAGE: does not block claude.exe's own writes.
                    await self.ensure_memory_md_locked(
                        workspace, project_id, handle,
                    )

                working_rules = functools.partial(
                    render_sub_agent_prompt,
                    workspace=workspace,
                    namespace=None,
                    agent_slug=handle,
                    enabled_sub_agents=enabled_sub_agents,
                    pinned=pinned,
                    background_jobs=(jobs_hint if transport_kind == "pi-rpc" else None),
                    working_dir=launch_dir if launch_dir != workspace else None,
                    base_branch=launch_base_branch,
                    background_record=self._records_on_fork(manifest),
                )
            except Exception:
                logger.exception(
                    "Failed to prepare sub-agent working rules for "
                    "project=%s handle=%s",
                    project_id, handle,
                )

            # Detect workspace CLAUDE.md interference (passive surface only).
            # This is a separate side-channel concern from prompt rendering.
            try:
                self._maybe_emit_claudemd_warning(project_id, workspace, session_id=session_id)
            except Exception:
                logger.exception(
                    "claudemd detection failed for project=%s handle=%s",
                    project_id, handle,
                )

        # Resume decision (TASK-resume-persistence): load the persisted
        # (SessionKey, handle) record and pre-check its on-disk source
        # BEFORE building the transport, so a live record resumes and a
        # dead one starts fresh — and says so.
        #
        # §4d reset: fresh=True force-skips resume entirely. No persisted record
        # is consulted; the provider gets NO resume id, so a brand-new upstream
        # session starts. The old record stays on disk until the new turn's
        # on_thread_update overwrites it.
        if fresh:
            resume_record, resume_status, resume_reason = (
                None, "fresh", "explicit_reset")
        elif _fork_failed:
            # Spec 156 §5.4: the native fork did not start (an older CLI or
            # SDK, or the CLI refusing the cut) — this one retry starts the
            # worker fresh and says so; the recap re-briefs it (§5.5).
            resume_record, resume_status, resume_reason = (
                None, "fresh", "resume_failed")
        else:
            resume_record, resume_status, resume_reason = await asyncio.to_thread(
                self._determine_resume, launch_dir, project_id, handle, session_id,
                account,
            )

        # Resolve transport from manifest. An unrecognised transport hint
        # falls through to None and downgrades to the legacy adapter path;
        # the catch is the general guard for a ValueError out of transport
        # construction (e.g. a malformed pipe config), so a bad manifest
        # surfaces as a dispatch error string instead of an unhandled raise.
        # Spec 161 §5.2: the top of the session (the user's pin, an
        # automation assigned to this worker) gets the dispatch tool; a
        # worker the manager or another worker dispatched gets nothing.
        # Connectors shared with workers: the top of the session AND a worker
        # the manager or a worker dispatched get the connectors that are
        # connected, enabled here and allowed for this agent, on the same
        # mount. Below the seat the token carries connectors only
        # (``can_dispatch=False``); with none, nothing changes from above.
        top = initiator in TOP_INITIATORS
        connector_ids: tuple[str, ...] = ()
        if self._dispatch_url:
            connector_ids = await asyncio.to_thread(
                self._effective_connector_ids, project, handle)
        # Batch 1214: the seat-holder can also start Orbital workers when a
        # model resolves for the project (a key read: off the loop).
        orbital_models = (await asyncio.to_thread(self._orbital_models_for, project_id)
                          if self._dispatch_url and top else None)
        dispatch_token: str | None = None
        if self._dispatch_url and (top or connector_ids):
            dispatch_token = secrets.token_urlsafe(32)
            self._dispatch_tokens[dispatch_token] = DispatchContext(
                project_id, session_id, handle, agents=peer_slugs,
                can_dispatch=top, connectors=connector_ids,
                orbital_models=orbital_models)
        dispatch_mcp = None
        if dispatch_token:
            dispatch_mcp = {"url": self._dispatch_url, "token": dispatch_token}
            if connector_ids or (top and people.connected()):
                # A call may wait on the user's approval: the long timeout.
                dispatch_mcp["connectors"] = True
            if not top:
                dispatch_mcp["dispatch"] = False
        try:
            transport = self._resolve_transport(
                manifest, config_dict, permission_mode=permission_mode,
                resume_record=resume_record,
                dispatch_mcp=dispatch_mcp,
                **({"project_workspace": workspace}
                   if workspace and launch_dir != workspace else {}),
            )
        except ValueError as e:
            self._dispatch_tokens.pop(dispatch_token, None)
            return f"Error: unsupported transport in manifest: {e}"
        if working_rules is not None:
            # Known only now: the transport the worker really runs on.
            from agent_os.daemon_v2.agent_manager import worker_transport_records
            working_rules = functools.partial(
                working_rules,
                record_request=(worker_transport_records(transport)
                                and not (project or {}).get("is_scratch")))
        if transport is not None and workspace and launch_dir != workspace:
            transport.ledger_workspace = workspace
        # Spec 226: in a request's session, before the user presses Start, the
        # agent's own process is started unable to change anything. An agent
        # that cannot be started that way is not started.
        read_only = people.is_read_only(session_id)
        if read_only:
            hold = getattr(transport, "set_read_only", None)
            if not callable(hold):
                self._dispatch_tokens.pop(dispatch_token, None)
                return (f"Error: '{handle}' cannot be kept from changing the project before Start. "
                        f"Switch this chat to Orbital, Codex or Claude Code.")
            hold()
        if dispatch_token is not None:
            if getattr(transport, "dispatch_mcp", None) is not None:
                pass  # claude-code, ACP, pi: the transport carries the token
            elif getattr(transport, "_dispatch_url", None):
                # codex reads it from the app-server's env by name.
                config.env = {**(config.env or {}), DISPATCH_TOKEN_ENV: dispatch_token}
            else:
                # Transports without an HTTP MCP route (pipe, PTY).
                self._dispatch_tokens.pop(dispatch_token, None)
                dispatch_token = None
        if dispatch_token is not None:
            # Spec 184 §5.2: the endpoint is loopback; a user's HTTP(S)_PROXY
            # must not carry the worker's MCP request away to the proxy.
            config.env = {**(config.env or {}),
                          **_loopback_no_proxy(config.env, os.environ)}

        # Spec 166: whatever the worker reports as its own commands goes to
        # the `/` picker's store under (slug, workspace).
        if transport is not None:
            self._attach_commands_sink(transport, manifest.slug, workspace)
            self._attach_thread_sink(transport, project_id, session_id, handle)
            self._attach_mode_sink(transport, project_id, session_id, handle)

        # Files the user attached by local path are readable by this worker:
        # the transport answers its CLI's own permission ask for exactly
        # those files. Read live per ask, so a file attached later counts.
        if transport is not None and hasattr(transport, "set_read_grants"):
            from agent_os.daemon_v2 import attachment_grants
            transport.set_read_grants(
                lambda _pid=project_id: attachment_grants.granted(_pid))

        # Honesty downgrade: a record existed and its source was live, but
        # the resolved transport cannot resume (e.g. pipe fallback when the
        # SDK is unavailable). Never claim "resumed" for a thread the
        # transport did not actually pick up.
        if resume_record is not None and getattr(
                transport, "_resume_session_id", None) != resume_record.get("session_id"):
            resume_status, resume_reason = "fresh", "resume_failed"
            logger.warning(
                "resume record present for %s/%s but transport %s cannot "
                "resume — starting fresh", project_id, handle,
                type(transport).__name__,
            )

        # Composition rendering: a manifest declaring runtime.config_template
        # configures itself through a file, not argv. Rendered last so no
        # earlier bail-out leaks a file.
        try:
            config.args, rendered_config = self._with_composition(
                manifest, handle, workspace, config.args)
        except Exception as e:
            logger.exception(
                "composition rendering failed for project=%s handle=%s",
                project_id, handle,
            )
            self._dispatch_tokens.pop(dispatch_token, None)
            return f"Error: composition rendering failed: {e}"

        adapter = CLIAdapter(
            handle=handle,
            display_name=manifest.name,
            platform_provider=self._platform_provider,
            project_id=project_id,
            mode=manifest.runtime.mode,
            prompt_flag=manifest.runtime.prompt_flag,
            resume_flag=manifest.runtime.resume_flag,
            session_id_pattern=manifest.runtime.session_id_pattern,
            transport=transport,
        )
        # Travels with the adapter so the stop path can delete it; a rendered
        # composition outlives nothing but its own spawn.
        adapter._rendered_config_path = rendered_config
        # What this process was launched with — send() rebuilds it once the
        # user's settings have moved on (see _spawn_config_stale).
        adapter._spawn_fingerprint = spawn_fp
        adapter._session_params = dict(session_params)
        adapter._read_only = read_only
        # Spec 212: the account (and its folder; None for the normal login)
        # this process was started on, recorded here and never inferred
        # later. ``_spawn_config_stale`` rebuilds the worker on its next
        # message when the session's account has moved.
        from agent_os.daemon_v2.agent_accounts import quota_key as _quota_key
        adapter._account = (account, account_folder)
        adapter._quota_key = _quota_key(handle, account)
        if transport is not None and hasattr(transport, "quota_key"):
            transport.quota_key = adapter._quota_key
        # Codex's launcher paragraph (spec 134 Part B) rides on the first
        # dispatch of this process (Pi's is in its working rules), and so does
        # every seat-holder's dispatch line (spec 161/168, below).
        adapter._orbital_first_turn_note = (
            jobs_hint if transport_kind == "codex-appserver" else None)
        adapter._orbital_working_rules = working_rules
        adapter._dispatch_token = dispatch_token
        # Spec 184 §5.1: how this process was started, whatever the mount
        # did. A worker Orbital started is rebuilt once when the user takes
        # it over; a top spawn (even with a failed mount) never is.
        adapter._spawned_top = initiator in TOP_INITIATORS
        # The connector set this spawn was built for, whatever the mount did
        # (like ``_spawned_top``): ``_spawn_config_stale`` rebuilds the worker
        # at its next message when the set has changed. None for a transport
        # that can never mount (pipe, PTY) or no endpoint: never rebuilt for it.
        adapter._connector_ids = (
            connector_ids if self._dispatch_url and transport is not None and (
                hasattr(transport, "dispatch_mcp") or hasattr(transport, "_dispatch_url"))
            else None)

        lock = self._get_lock(project_id, session_id=session_id)
        fork_start_error: Exception | None = None
        async with lock:
            try:
                await adapter.start(config)
            except Exception as e:
                try:
                    await adapter.stop()
                except Exception:
                    pass
                from agent_os.agents.composition import unlink_rendered
                unlink_rendered(rendered_config)
                self._revoke_dispatch_token(adapter)
                if (resume_record or {}).get("fork"):
                    fork_start_error = e
                else:
                    signed_out = await self._note_start_auth_failure(handle, account, e)
                    self._note_start_failure(
                        project_id, handle,
                        "not_authenticated" if signed_out else "spawn", exc=e,
                        binary=config_dict.get("command"), started=started)
                    if signed_out:
                        # The pre-dispatch gate's sentence, plus the agent's
                        # own words (they often name the command to run).
                        return (f"Error: '{handle}' is installed but not signed in — "
                                f"open Settings → Sub-agents ({e})")
                    return f"Error: adapter start failed: {e}"
            else:
                if sk not in self._adapters:
                    self._adapters[sk] = {}
                self._adapters[sk][handle] = adapter
                self._wire_status(adapter, project_id, session_id, handle)
        if fork_start_error is None and len(await asyncio.to_thread(
                self._listed_accounts, handle)) > 1:
            # Rule 5: the spawn writes the account it used.
            await asyncio.to_thread(self.set_session_account, project_id,
                                    session_id, handle, account)
        if fork_start_error is not None:
            # Spec 156 §5.4 fallback: the native fork could not start. Log
            # the CLI's words and start once more without it (outside the
            # lifecycle lock, which the retry takes itself).
            logger.warning(
                "fork of claude session %s at %s for %s/%s failed to start "
                "(%s) — retrying fresh with the recap",
                resume_record.get("session_id"), resume_record.get("fork_at"),
                project_id, handle, fork_start_error)
            return await self._start_from_registry(
                project_id, handle, depth, session_id=session_id,
                announce=announce, fresh=False, pinned=pinned,
                initiator=initiator, _fork_failed=True)

        # Only now is it known whether the agent took the dispatch endpoint
        # (an ACP agent must advertise HTTP MCP; Pi's extension must report
        # "mounted"); a token nobody mounted is
        # revoked and the worker is not told about a tool it lacks.
        if dispatch_token is not None and getattr(transport, "dispatch_mounted", True) is False:
            self._revoke_dispatch_token(adapter)
            adapter._dispatch_token = dispatch_token = None
        # Every seat-holder that still holds a live token learns about the
        # tool the same way, whatever its transport (spec 168).
        dctx = self._dispatch_tokens.get(dispatch_token) if dispatch_token else None
        note = None
        if dctx is not None and dctx.can_dispatch:
            note = seat_note(dctx)
        elif (dctx is None and initiator in TOP_INITIATORS
              and (any(p != handle for p in peer_slugs) or orbital_models is not None)):
            # Spec 184 §5.3: a seat-holder without the tool is told so, once.
            note = no_dispatch_note()
        if initiator in TOP_INITIATORS:
            # What the last seat spawn of this agent showed, for the pages that
            # offer "ask every agent" before a session exists.
            self._seat_can_dispatch[handle] = bool(dctx is not None and dctx.can_dispatch)
        if dctx is not None and dctx.connectors:
            from agent_os.daemon_v2.connector_sharing import connectors_note
            cm = self._connector_manager
            names = [(cm.get_manifest(c).name if cm is not None and cm.get_manifest(c)
                      else c) for c in dctx.connectors]
            note = "\n\n".join(n for n in (note, connectors_note(names)) if n)
        if dctx is not None and dctx.can_dispatch and people.connected():
            note = "\n\n".join(n for n in (note, person_tool.WORKER_NOTE) if n)
        if note:
            adapter._orbital_first_turn_note = "\n\n".join(
                n for n in (adapter._orbital_first_turn_note, note) if n)

        # ACP session/load is the authority on whether continuity actually
        # happened.  The pre-start resume decision only says an attempt is
        # plausible; after start, prefer the provider-confirmed outcome.
        # Preserve the richer first-spawn / explicit-reset reason when no
        # resume was attempted at all.
        resume_status, resume_reason = self._provider_confirmed_resume_outcome(
            resume_record, resume_status, resume_reason, transport)
        if resume_status == "fresh":
            await asyncio.to_thread(
                self._forget_carried_view, project_id, session_id, handle)

        # Create transcript for this sub-agent. §4b: reuse the handle's
        # .latest transcript across respawns so the UI stays continuous; §4d
        # fresh=True mints a new file (prior one archived on disk).
        transcript = None
        if workspace:
            from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript
            transcript = SubAgentTranscript.open_for_handle(
                workspace, handle, fresh=fresh)
            self._transcripts[(project_id, session_id, handle)] = transcript

        # Pipe handles responses via send() return value — no streaming consumer needed
        # PTY and legacy paths need process_manager to consume read_stream()
        # ACPSDKTransport is deliberately NOT in this tuple: its
        # permission-request events are drained by the streaming consumer
        # (process_manager.py:429-430), so skipping it would hang approvals.
        from agent_os.agent.transports.pipe_transport import PipeTransport
        if not isinstance(transport, (PipeTransport,)):
            await self._process_manager.start(project_id, handle, adapter, transcript=transcript, session_id=session_id)

        if self._lifecycle_observer:
            tp = transcript.filepath if transcript else "unknown"
            await self._lifecycle_observer.on_started(project_id, handle, initiator="management_agent", transcript_path=tp, session_id=session_id, inject=announce)

        # Resume-status reporting: the spawn result is what the management
        # agent reads, so the outcome travels on it (resumed | fresh +
        # reason). Stashed on the adapter too for list/status surfacing
        # (consumed by the collaboration model, SPEC-multiagent).
        adapter._resume_status = (resume_status, resume_reason)
        return (
            f"Started {manifest.name} "
            f"({self._format_resume_clause(resume_status, resume_reason)})"
        )

    # Spec 134 Part B (d): workers whose shell is their own start background
    # jobs with the workspace launcher (claude-code keeps run_in_background).
    _JOB_LAUNCHER_TRANSPORTS = ("codex-appserver", "pi-rpc")

    async def _own_memory_off(self, manifest, workspace: str, env: dict) -> None:
        """Claude Code goes without its own notes about this project when none
        of them is missing from the project's memory (``topic_import``): from
        the start in a new project, after the merge in one where it kept some.
        Its variable turns off reading and writing; its files stay as they
        are. No other agent's switch is known to work."""
        if getattr(manifest, "slug", None) != "claude-code" or not workspace:
            return
        from agent_os.agent import topic_import
        if await asyncio.to_thread(topic_import.own_memory_replaced, workspace, "claude"):
            env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"

    def _prepare_worker_jobs(self, manifest, project_id: str, session_id: str,
                             handle: str, workspace: str, env: dict) -> bool:
        """Attribute the worker's launcher jobs (env), write the launcher and
        watch the workspace's ``orbital/jobs/``. True when the worker can use
        it."""
        if getattr(getattr(manifest, "runtime", None), "transport", None) \
                not in self._JOB_LAUNCHER_TRANSPORTS or not workspace:
            return False
        env.update({
            "ORBITAL_PROJECT_ID": project_id,
            "ORBITAL_SESSION_ID": session_id,
            "ORBITAL_AGENT": handle,
        })
        if ensure_launcher(workspace) is None:
            return False
        registry = getattr(self, "_job_registry", None)
        if registry is not None:
            registry.watch(workspace, project_id)
        self.__dict__.setdefault("_launcher_workers", set()).add(
            (project_id, session_id, handle))
        return True

    def sole_launcher_worker(self, project_id: str) -> tuple[str, str] | None:
        """``(session_id, handle)`` of the project's one launcher worker
        (Codex / Pi) with an open turn, or None when there are none or
        several. The job registry's owner for a launcher job that arrived
        without ORBITAL_* (a Codex shell_environment_policy can keep them
        out of the command). Call on the event loop (``list_active``)."""
        launchers = getattr(self, "_launcher_workers", set())
        found = []
        for (pid, sid) in list(self._adapters):
            if pid != project_id:
                continue
            for entry in self.list_active(project_id, session_id=sid):
                if (entry["status"] == "running"
                        and (project_id, sid, entry["handle"]) in launchers):
                    found.append((sid, entry["handle"]))
        return found[0] if len(found) == 1 else None

    def _fingerprint_of(self, handle: str, config_dict: dict) -> str | None:
        """The spawn fingerprint of ``config_dict``, or None when the setup
        engine can't produce one (test doubles, older engines)."""
        fingerprint = getattr(self._setup_engine, "fingerprint_config", None)
        if fingerprint is None:
            return None
        try:
            value = fingerprint(handle, config_dict)
        except Exception:
            logger.warning("spawn fingerprint failed for %s", handle, exc_info=True)
            return None
        return value if isinstance(value, str) else None

    async def _spawn_config_stale(self, project_id: str, handle: str,
                                  adapter, session_id: str | None = None) -> bool:
        """True when ``adapter`` was spawned with settings that have since
        changed — a credential saved, the model or location switched, or
        (spec 149) this conversation's model / thinking picked in the menu.

        Unknown is never stale: no recorded fingerprint (a path that records
        none) or no current one (the binary vanished, the config can't be
        built) keeps the live process, which is the best thing there is.
        """
        # Connectors shared with workers: the set it was built for changed
        # (access, the project toggle, connect / disconnect). A worker cannot
        # take new tools mid-session, so it is rebuilt here, resuming.
        recorded_connectors = getattr(adapter, "_connector_ids", None)
        if isinstance(recorded_connectors, tuple) and self._dispatch_url:
            current_connectors = await asyncio.to_thread(
                self.live_connector_ids, project_id, handle)
            if current_connectors != recorded_connectors:
                logger.info("%s/%s: its connectors changed (%s -> %s)", project_id,
                            handle, list(recorded_connectors), list(current_connectors))
                return True
        # Spec 226: Start was pressed (or the session became a request's).
        recorded_hold = getattr(adapter, "_read_only", None)
        if isinstance(recorded_hold, bool) and people.is_read_only(session_id) != recorded_hold:
            logger.info("%s/%s: read-only %s -> %s", project_id, handle, recorded_hold,
                        not recorded_hold)
            return True
        # Spec 212: the session's account moved (a pick, or the recorded
        # added account was signed out): rebuilt with resume on the new one.
        recorded_account = getattr(adapter, "_account", None)
        if session_id is not None and isinstance(recorded_account, tuple):
            current_account = await asyncio.to_thread(
                self._account_and_folder, project_id, session_id, handle)
            if current_account != recorded_account:
                logger.info("%s/%s: its account changed (%s -> %s)", project_id,
                            handle, recorded_account[0], current_account[0])
                return True
        recorded_params = getattr(adapter, "_session_params", None)
        if session_id is not None and isinstance(recorded_params, dict):
            current_params = await asyncio.to_thread(
                self.session_params, project_id, session_id, handle)
            if current_params != recorded_params:
                return True
        recorded = getattr(adapter, "_spawn_fingerprint", None)
        current_of = getattr(self._setup_engine, "spawn_fingerprint", None)
        if not isinstance(recorded, str) or current_of is None:
            return False
        project = (self._project_store.get_project(project_id)
                   if self._project_store else None) or {}
        workspace = project.get("workspace", "") if isinstance(project, dict) else ""
        try:
            # Off the loop: building the config reads the keychain.
            current = await asyncio.to_thread(current_of, handle, workspace)
        except Exception:
            logger.warning("current spawn fingerprint failed for %s/%s",
                           project_id, handle, exc_info=True)
            return False
        return isinstance(current, str) and current != recorded

    # ------------------------------------------------------------------
    # Spec 184 §5.1: the user takes over a worker Orbital started
    # ------------------------------------------------------------------

    def _takeover_due(self, adapter, initiator: str, daemon_turn: bool) -> bool:
        """The one takeover test, evaluated at three moments (the pin, a
        send, a turn close): a message from the user or an automation
        (``TOP_INITIATORS`` and not a daemon turn) reaches a live worker that
        was NOT spawned at the top of its session, while the dispatch
        endpoint exists. Such a worker has no dispatch tool: its tool list
        was fixed when its process started, so it is rebuilt once, resuming
        its thread.

        ``daemon_turn`` is what tells the daemon's own turns apart: the
        memory reminder and worker-result delivery
        (``AgentManager._send_worker_daemon_turn``) and the job message
        (``AgentManager.deliver_job_message_to_worker``) carry
        ``user_pinned`` too. A new daemon sender that omits the flag would
        cost one rebuild with resume, nothing worse.

        Reads how the adapter was spawned, never whether it holds a token: a
        transport that cannot mount, or a failed mount, has no token and
        would otherwise be rebuilt on every message. An adapter with no
        record (legacy path, test doubles) is never rebuilt."""
        return (initiator in TOP_INITIATORS and not daemon_turn
                and bool(self._dispatch_url) and adapter is not None
                and getattr(adapter, "_spawned_top", None) is False)

    def _flights(self) -> dict:
        flights = getattr(self, "_takeover_flights", None)
        if flights is None:   # built without __init__ (test doubles)
            flights = self._takeover_flights = {}
        return flights

    def take_seat(self, project_id: str, handle: str, *,
                  session_id: str | None = None):
        """The chat was just pinned to ``handle``: if a worker Orbital started
        sits idle in it, rebuild it now, in the background, so it is ready
        (with the dispatch tool) before the user finishes typing. Returns
        the rebuild task, or None when there is nothing to do.

        Nothing here when the worker is mid-turn, has queued work, is dead
        or broken, or has live background work: ``send`` and the turn close
        run the same test later (the catch-all for those, queue items,
        automations and any pin path not hooked). A message that arrives
        meanwhile waits for this rebuild in ``send``. Writes nothing to the
        transcript and sends no model request; the chip does not blink
        (``_quiet_respawn``) and the successor reads idle."""
        session_id = self._resolve_session_id(session_id)
        key = (project_id, session_id, handle)
        if key in self._flights():
            return None
        adapter = self._adapters.get(
            make_session_key(project_id, session_id), {}).get(handle)
        if (adapter is None or getattr(adapter, "_broken", False) is True
                or key in self._prompt_active or self._prompt_queues.get(key)
                or not self._takeover_due(adapter, "user_pinned", False)):
            return None
        is_alive = getattr(adapter, "is_alive", None)
        if callable(is_alive) and is_alive() is False:
            return None
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        registry = getattr(self._process_manager, "background_work", None)
        if isinstance(registry, BackgroundWorkRegistry) and registry.live_commands(
                project_id, session_id, handle):
            # The teardown would report the lost work in the chat; the
            # user's first message decides instead.
            return None
        return self._start_takeover(project_id, session_id, handle,
                                    initiator="user_pinned")

    def _start_takeover(self, project_id: str, session_id: str, handle: str, *,
                        initiator: str) -> asyncio.Task:
        """The in-flight takeover rebuild for this key, started if none is."""
        key = (project_id, session_id, handle)
        flights = self._flights()
        task = flights.get(key)
        if task is None:
            task = asyncio.create_task(
                self._takeover_rebuild(project_id, session_id, handle,
                                       initiator=initiator),
                name=f"takeover-{project_id}-{handle}")
            flights[key] = task

            def _done(t, _key=key):
                if flights.get(_key) is t:
                    del flights[_key]
                self._gate.freed()
            task.add_done_callback(_done)
        return task

    async def _await_takeover(self, task: asyncio.Task) -> None:
        """Wait for a takeover rebuild without being able to cancel it."""
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                return
            raise
        except Exception:
            pass   # logged by the rebuild itself; the send re-checks the slot

    async def _takeover_rebuild(self, project_id: str, session_id: str,
                                handle: str, *, initiator: str) -> str:
        """Stop the worker and start it again as the top of its session,
        resuming its thread: the same rebuild a changed key gets, with the
        initiator that mints the dispatch token."""
        key = (project_id, session_id, handle)
        started = time.monotonic()
        logger.info(
            "takeover: %s/%s (session %s) was started by Orbital and now "
            "takes the user's messages — rebuilding it with resume so it gets "
            "the dispatch tool", project_id, handle, session_id)
        quiet = self.__dict__.setdefault("_quiet_respawn", set())
        quiet.add(key)
        try:
            try:
                await self.stop(project_id, handle, session_id=session_id)
                if handle in self._adapters.get(
                        make_session_key(project_id, session_id), {}):
                    result = "Error: the old process could not be stopped"
                else:
                    result = await self.start(
                        project_id, handle, session_id=session_id,
                        announce=False, pinned=(initiator == "user_pinned"),
                        initiator=initiator)
            except Exception as e:
                logger.exception("takeover rebuild of %s/%s raised",
                                 project_id, handle)
                result = f"Error: takeover rebuild raised: {e}"
            logger.info("takeover: %s/%s rebuilt in %.2fs: %s", project_id,
                        handle, time.monotonic() - started, result)
            return result
        finally:
            # A fresh adapter reads "running" until its first turn ends (no
            # spawn used to go undispatched); this one has no turn open.
            successor = self._adapters.get(
                make_session_key(project_id, session_id), {}).get(handle)
            if successor is not None and key not in self._prompt_active:
                try:
                    successor._idle = True
                except Exception:
                    pass
            quiet.discard(key)
            # A successor with the same status sends nothing; an empty slot
            # (the start failed) takes the chip back.
            self._publish_status(project_id, session_id, handle)

    async def send(self, project_id: str, handle: str, message: str,
                   *, session_id: str | None = None, depth: int = 0,
                   fresh: bool = False, dispatch_id: str | None = None,
                   initiator: str = "management_agent",
                   daemon_turn: bool = False,
                   held_row: "HeldUserRow | None" = None,
                   hidden: bool = False) -> str:
        """Dispatch message to adapter, spawning the sub-agent if needed.

        Returns immediately with a transcript path acknowledgement.
        The response will appear asynchronously in the transcript and
        via WebSocket broadcast.

        Spawn-on-demand (TASK-collapse-dispatch-to-send): a send to a
        not-running handle spawns it via ``start()`` (announce=False — the
        dispatch ack is the one announcement, carrying the piece-2
        resume/honesty clause) and then dispatches, all in one call. ``send``
        is the management agent's ONLY dispatch verb; the ``start`` tool
        action was removed so a spawned-but-untasked strand state cannot
        occur. ``depth`` is the spawning agent's nesting depth + 1, forwarded
        to the spawn (the MAX_DEPTH policy gate lives in AgentMessageTool).

        ``session_id`` selects which session's adapter slate to dispatch
        through; defaults to ``DEFAULT_SESSION_ID``.

        ``fresh=True`` (BACKLOG 005 §4d) resets this handle's thread before
        dispatching: any live adapter is torn down so the spawn below starts a
        brand-new provider session (no resume) with a new transcript, rather
        than continuing the in-memory client. Without the teardown, a handle
        that is already running would silently keep its old context and the
        reset would be a no-op.

        ``dispatch_id`` (TASK-dispatch-id-pairing) identifies this ONE
        dispatch across the marker written into the management session and
        the transcript boundary row that closes the turn it starts — the
        chat renderer joins the two by this id instead of by position
        (positional pairing broke once a transcript outlived the chat
        session that started it). Minted here when the caller doesn't
        already have one in scope; the inject route mints its own up front
        and passes it in.

        ``initiator`` (backlog #23 D3) is threaded through ``_QueuedPrompt``
        to the ONE ``on_message_routed`` notification this dispatch ever
        gets (fired here, immediately, or later by
        ``_on_prompt_turn_closed`` when a queued prompt drains) — it is how
        that single marker learns who sent it: the user straight to the
        sub-agent (``"user_pinned"``, the composer pin; ``"queue_item"``, a
        queue item or automation assigned to it) versus the management agent
        dispatching it itself. The inject route passes
        ``initiator="user_pinned"`` for every ``target`` send (spec 091) and
        fires no notification of its own.

        A send the user started (``TOP_INITIATORS``: the pin, a queue item or
        automation) to a worker unchecked for this project
        (``disabled_sub_agents``) is refused with an ``Error: …`` string
        before anything spawns (2026-11-09). The manager's own dispatches are
        already limited to the visible list.

        ``daemon_turn`` (spec 184) marks a turn the daemon started with a
        user-side initiator (memory reminder, worker result, job message):
        it never counts as the user taking a worker over
        (``_takeover_due``).

        ``held_row`` (the composer queue block) is the user's chat row for
        this send; it is written when the prompt goes out, so a message
        waiting behind another task is not in the chat until it is sent.

        ``hidden`` marks a daemon turn the user never sees (the pinned
        worker's memory record turn). Inside the daemon it is a turn like
        any other: it holds the prompt slot, later sends queue behind it.
        Outside, the worker reads not-running while it runs and its live
        output is not broadcast (``_published_status``).
        """
        session_id = self._resolve_session_id(session_id)
        if initiator in TOP_INITIATORS and self._project_store is not None:
            project = self._project_store.get_project(project_id) or {}
            if handle in (project.get("disabled_sub_agents") or []):
                # No stale start-failure reason may ride on this refusal's row.
                self._start_failures.pop((project_id, handle), None)
                logger.info("send: %s is turned off in project %s; refused",
                            handle, project_id)
                return (f"Error: '{handle}' is turned off for this project — "
                        f"open Project Settings → Sub-agents to turn it on")
        if dispatch_id is None:
            from uuid import uuid4
            dispatch_id = f"{session_id}:{uuid4().hex[:8]}"
        prompt_key = (project_id, session_id, handle)
        # Spec 232: from here to the count below nothing suspends, so an
        # update either sees this send or is seen by it.
        if self._gate.holds(prompt_key):
            transcript = self._transcripts.get(prompt_key)
            return self._hold_for_update(prompt_key, _QueuedPrompt(
                message=message, dispatch_id=dispatch_id,
                transcript_path=transcript.filepath if transcript else "unknown",
                initiator=initiator, daemon_turn=daemon_turn, held_row=held_row,
                hidden=hidden, fresh=fresh))
        with self._gate.use(handle):
            return await self._send_admitted(
                project_id, handle, message, session_id=session_id, depth=depth,
                fresh=fresh, dispatch_id=dispatch_id, initiator=initiator,
                daemon_turn=daemon_turn, held_row=held_row, hidden=hidden)

    async def _send_admitted(self, project_id: str, handle: str, message: str,
                             *, session_id: str, dispatch_id: str, initiator: str,
                             depth: int = 0, fresh: bool = False,
                             daemon_turn: bool = False,
                             held_row: "HeldUserRow | None" = None,
                             hidden: bool = False) -> str:
        """``send`` once no update holds this worker."""
        sk = make_session_key(project_id, session_id)
        prompt_key = (project_id, session_id, handle)
        # This worker is being stopped (the idle sweep, the user's Stop): it
        # still has its slot, but dispatching into it would answer "not
        # running". Wait for the stop, then start it again below.
        teardowns = self._gate.teardowns.get(prompt_key)
        if teardowns:
            await asyncio.wait(set(teardowns))
        # Spec 184: a takeover rebuild of this worker is in flight (started
        # at pin time, or by a concurrent send): wait for it, then send into
        # whatever it left in the slot. Never a second rebuild.
        flight = self._flights().get(prompt_key)
        if flight is not None:
            # Waiters go through one FIFO lock, so two messages sent during
            # the rebuild keep their order (the rest of send awaits threads).
            waits = self.__dict__.setdefault("_takeover_waits", {})
            order = waits.setdefault(prompt_key, asyncio.Lock())
            try:
                async with order:
                    await self._await_takeover(flight)
                    return await self.send(
                        project_id, handle, message, session_id=session_id,
                        depth=depth, fresh=fresh, dispatch_id=dispatch_id,
                        initiator=initiator, daemon_turn=daemon_turn,
                        **({"hidden": True} if hidden else {}))
            finally:
                if not order.locked() and waits.get(prompt_key) is order:
                    del waits[prompt_key]
        # Spec 149: a model pick made before this session had a file — the
        # send that created it can now persist it.
        if (project_id, session_id) in self._session_params_unsaved:
            await asyncio.to_thread(
                self._flush_unsaved_session_params, project_id, session_id)
        if (project_id, session_id) in self._accounts_cache()[1]:
            await asyncio.to_thread(
                self._flush_unsaved_session_accounts, project_id, session_id)

        # §4d reset: drop any live adapter for this handle so the spawn-on-
        # demand block below actually re-spawns fresh (the default branch only
        # spawns when the handle is absent). Done OUTSIDE the dispatch lock —
        # stop() takes the same per-session lock internally.
        if fresh and handle in self._adapters.get(sk, {}):
            await self.stop(project_id, handle, session_id=session_id)


        # A handle whose transport died under it (spec 098: the SDK reader
        # hit a fatal stdout error) is still in the slate, and dispatching
        # into it is silence. Tear it down so spawn-on-demand below rebuilds
        # it, resuming the persisted thread. A broken slot keeps its refusal.
        existing = self._adapters.get(sk, {}).get(handle)
        if existing is not None and getattr(existing, "_broken", False) is not True:
            is_alive = getattr(existing, "is_alive", None)
            if callable(is_alive) and is_alive() is False:
                logger.info(
                    "send: %s/%s transport is dead — rebuilding it with "
                    "resume before dispatch", project_id, handle)
                await self.stop(project_id, handle, session_id=session_id)
                existing = None

        # An idle worker spawned with settings that have since changed (a key
        # saved, the model switched) would keep using the old ones for the
        # rest of its life. Rebuild it the same way, resuming the thread. A
        # worker mid-turn is left alone: the prompt queues below, and the
        # turn-close drain rebuilds it first (_on_prompt_turn_closed).
        if (existing is not None
                and getattr(existing, "_broken", False) is not True
                and prompt_key not in self._prompt_active
                and await self._spawn_config_stale(project_id, handle, existing,
                                                    session_id=session_id)):
            logger.info(
                "send: %s/%s was spawned with settings that have since "
                "changed — rebuilding it with resume before dispatch",
                project_id, handle)
            await self.stop(project_id, handle, session_id=session_id)
            existing = None

        # Spec 184 §5.1: the user's (or an automation's) first message to an
        # idle worker Orbital started rebuilds it as the top of the session,
        # resuming its thread, so it has the dispatch tool. Mid-turn the
        # prompt queues and the turn close runs the same test on the head.
        if (existing is not None
                and getattr(existing, "_broken", False) is not True
                and prompt_key not in self._prompt_active
                and self._takeover_due(existing, initiator, daemon_turn)):
            await self._await_takeover(self._start_takeover(
                project_id, session_id, handle, initiator=initiator))

        # Spawn-on-demand pre-step, OUTSIDE the dispatch lock: start() takes
        # the same per-session lifecycle lock internally (non-reentrant), so
        # spawning under it would deadlock. A concurrent second send waits for
        # the first send's start (``_start_from_registry_once``) and then
        # dispatches into the same worker, so the worker is spawned once.
        spawn_clause = ""
        if initiator in TOP_INITIATORS:
            self._notice_agent_file_changes()
        if handle not in self._adapters.get(sk, {}):
            start_result = await self.start(
                project_id, handle, depth=depth,
                session_id=session_id, announce=False, fresh=fresh,
                # Spec 074: a user_pinned dispatch spawns in pinned mode (the
                # prompt carries the direct-chat + Layer-1 write contract).
                pinned=(initiator == "user_pinned"),
                # Spec 161: the top of the session gets the dispatch tool.
                initiator=initiator,
            )
            if start_result.startswith("Error"):
                # A spawn that never started is the dispatch's failure; no
                # observer terminal will ever fire for it. Spec 113: the
                # reason (``spawn`` unless a gate refused) and structured
                # diagnostics ride along — enums and numbers only.
                meta = self.last_start_failure_meta(project_id, handle) or {}
                telemetry.emit("subagent_failed", {
                    "agent": handle,
                    "reason": meta.get("reason", "spawn"),
                    "exit_code": meta.get("exit_code"),
                    "cli_version": meta.get("cli_version"),
                    "install_kind": meta.get("install_kind", "unknown"),
                    "duration_ms": meta.get("duration_ms"),
                    "error_class": meta.get("error_class"),
                    "stderr_category": meta.get("stderr_category",
                                                classify_stderr(start_result)),
                })
                return start_result
            spawned = self._adapters.get(sk, {}).get(handle)
            status, reason = getattr(
                spawned, "_resume_status", (None, None)) if spawned else (None, None)
            if status:
                spawn_clause = f" ({self._format_resume_clause(status, reason)})"

        # Invariant 7 (reap-vs-dispatch): take the per-session lifecycle lock
        # around queue admission / dispatch so turn-start is mutually exclusive
        # with a reap.  Exactly one provider prompt is active for this key; later
        # ordinary sends enter the FIFO instead of cancelling the active turn.
        lock = self._get_lock(project_id, session_id=session_id)
        async with lock:
            adapters = self._adapters.get(sk, {})
            adapter = adapters.get(handle)
            if adapter is None:
                return f"Error: agent '{handle}' not running for project '{project_id}'"
            if getattr(adapter, "_broken", False) is True:
                return (
                    f"Error: agent '{handle}' transport is broken; stop it "
                    "before dispatching again so it can restart cleanly"
                )

            transcript = self._transcripts.get((project_id, session_id, handle))
            transcript_path = transcript.filepath if transcript else "unknown"
            queued = _QueuedPrompt(
                message=message,
                dispatch_id=dispatch_id,
                transcript_path=transcript_path,
                initiator=initiator,
                daemon_turn=daemon_turn,
                held_row=held_row,
                hidden=hidden,
            )
            if prompt_key in self._prompt_active:
                # Queue first, for every worker (owner, 2026-12-01): the
                # message waits as a row above the composer and goes out when
                # the turn ends. The row's "send now" is what steers it into
                # the running turn (``send_queued_now``).
                self._prompt_queues.setdefault(prompt_key, deque()).append(queued)
                position = len(self._prompt_queues[prompt_key])
                return (
                    f"Message queued for {handle}{spawn_clause} "
                    f"(position {position}). Transcript: {transcript_path}"
                )

            self._prompt_active.add(prompt_key)
            try:
                await self._dispatch_prompt_locked(adapter, queued, project_id,
                                                   session_id, handle)
            except Exception:
                self._prompt_active.discard(prompt_key)
                raise

        return f"Message sent to {handle}{spawn_clause}. Transcript: {transcript_path}"

    @staticmethod
    def _steer_transport(adapter):
        """The adapter's transport when it can take a message mid-turn."""
        transport = getattr(adapter, "_transport", None)
        if (getattr(transport, "supports_steer", False) is True
                and callable(getattr(transport, "steer", None))):
            return transport
        return None

    def worker_steers(self, project_id: str, session_id: str | None,
                      handle: str) -> bool:
        """Whether this worker's protocol takes a message into its running
        turn (Claude Code, Codex, Pi)."""
        session_id = self._resolve_session_id(session_id)
        adapter = self._adapters.get(make_session_key(project_id, session_id), {}).get(handle)
        return self._steer_transport(adapter) is not None

    def _note_turn_owner(self, prompt: _QueuedPrompt) -> None:
        """Remember whether this dispatch is the user's own turn: their
        message to the worker, not a daemon turn (memory record, worker
        result, job message), not Orbital's or another worker's task, and
        not a worker command. Only such a turn takes a steered message."""
        owners = self.__dict__.setdefault("_user_turn_ids", deque(maxlen=256))
        if (prompt.initiator == "user_pinned" and not prompt.daemon_turn
                and not self._sends_alone(prompt)):
            owners.append(prompt.dispatch_id)

    def _note_hidden_turn(self, prompt: _QueuedPrompt, project_id: str,
                          session_id: str, handle: str) -> None:
        """Remember whether the turn this dispatch starts is a hidden one
        (``_QueuedPrompt.hidden``), and tell the process manager its
        dispatch id so the turn's live output is not broadcast."""
        hidden_turns = self.__dict__.setdefault("_hidden_turns", set())
        key = (project_id, session_id, handle)
        if not getattr(prompt, "hidden", False):
            hidden_turns.discard(key)
            return
        hidden_turns.add(key)
        marker = getattr(self._process_manager, "mark_hidden_dispatch", None)
        if callable(marker):
            try:
                marker(prompt.dispatch_id)
            except Exception:  # noqa: BLE001 — display only
                logger.debug("mark_hidden_dispatch failed", exc_info=True)

    def _hidden_turn_running(self, project_id: str, session_id: str,
                             handle: str) -> bool:
        """The worker's open turn is a hidden daemon turn (the memory
        record turn): the prompt slot is held by a hidden dispatch."""
        key = (project_id, session_id, handle)
        return (key in self._prompt_active
                and key in self.__dict__.get("_hidden_turns", ()))

    def _running_user_turn(self, project_id: str, session_id: str,
                           handle: str) -> str | None:
        """The dispatch id of the turn running on this worker when it is the
        user's own turn (``_note_turn_owner``), else None."""
        if (project_id, session_id, handle) not in self._prompt_active:
            return None
        current = getattr(self._process_manager, "current_dispatch", None)
        if not callable(current):
            return None
        try:
            dispatch_id = current(project_id, handle, session_id=session_id)
        except Exception:
            return None
        owners = self.__dict__.get("_user_turn_ids") or ()
        return dispatch_id if dispatch_id and dispatch_id in owners else None

    def steers_now(self, project_id: str, session_id: str | None,
                   handle: str) -> bool:
        """Whether a queued row's "send now" steers right now: the worker
        takes messages mid-turn and the running turn is the user's own. Any
        other turn (Orbital's task, the memory record turn) keeps the stop-
        and-send action every other worker has."""
        session_id = self._resolve_session_id(session_id)
        return (self.worker_steers(project_id, session_id, handle)
                and self._running_user_turn(project_id, session_id, handle) is not None)

    #: Why the last ``_steer_into_turn`` returned False (see there).
    _last_steer_refusal: "str | None" = None

    @staticmethod
    def _steerable_prompt(prompt: _QueuedPrompt) -> bool:
        """Whether this queued prompt is one that may go into a running turn
        at all: the user's own held message, not a daemon turn, and not a
        worker command (which must start a prompt of its own)."""
        from agent_os.daemon_v2.recap import is_worker_command
        held = getattr(prompt, "held_row", None)
        return (isinstance(held, HeldUserRow) and not held.persisted
                and not prompt.daemon_turn
                and not is_worker_command(prompt.message))

    async def _steer_into_turn(self, adapter, prompt: _QueuedPrompt,
                               project_id: str, session_id: str,
                               handle: str, into: str) -> bool:
        """Under the session lock: write the user's queued message into the
        running turn ``into`` (the user's own, ``_running_user_turn``). True
        when the worker has it; its chat row is written now, the moment it
        went in, stamped ``_meta.steered_into`` so /chat draws what the
        worker did after it below it.

        Only the user's own message (the composer's held row) steers, and a
        worker command (``/compact``) must start a prompt of its own
        (``_steerable_prompt``).

        False leaves why in ``_last_steer_refusal`` for ``send_queued_now``:
        ``turn_ended`` (nothing is running any more: it goes out next),
        ``timeout`` (no answer: not known to have failed), or ``failed`` (the
        worker cannot take it while its turn runs: an RPC error, a CLI
        without steering, a steer that raised, a row that never steers)."""
        self._last_steer_refusal = "failed"
        if not self._steerable_prompt(prompt):
            return False
        held = prompt.held_row
        transport = self._steer_transport(adapter)
        if transport is None:
            return False
        try:
            accepted = await transport.steer(prompt.message)
        except Exception:
            logger.exception("steer into %s/%s raised", project_id, handle)
            return False
        if accepted is not True:
            # The transport's own word when it gives one (``steer_refusal``);
            # one that says nothing refused because its turn was over.
            said = getattr(transport, "steer_refusal", None)
            self._last_steer_refusal = (
                said if said in ("failed", "timeout") else "turn_ended")
            logger.info("steer: %s/%s did not take it mid-turn (%s)",
                        project_id, handle, self._last_steer_refusal)
            return False
        self._last_steer_refusal = None
        logger.info("steer: user message went into %s/%s's running turn %s "
                    "(no new dispatch)", project_id, handle, into)
        self._note_worker_activity(project_id, session_id)
        meta = held.row.get("_meta")
        held.row["_meta"] = {**(meta if isinstance(meta, dict) else {}),
                             "steered_into": into}
        await held.persist()
        return True

    def _broadcast_steered(self, project_id: str, session_id: str,
                           handle: str, dispatch_id: str) -> None:
        """The queued message went out (into the running turn): the same
        event a dispatched queue row gets, so every open chat draws its
        bubble and drops its row. No initiator: it opens no card, and
        ``steered`` says no dispatch started."""
        ws = self._ws()
        if ws is None:
            return
        try:
            ws.broadcast(project_id, {
                "type": "sub_agent.dispatched",
                "project_id": project_id,
                "session_id": session_id,
                "handle": handle,
                "dispatch_id": dispatch_id,
                "steered": True,
            })
        except Exception:
            logger.exception("could not broadcast the steer of %s/%s",
                             project_id, handle)

    async def _requeue_undelivered_steers(self, adapter, project_id: str,
                                          session_id: str, handle: str) -> None:
        """A turn closed: a steered message its worker never showed the model
        (pi takes one after its loop ended and keeps it) goes first in the
        queue, as a normal dispatch of its own. Its chat row already exists."""
        transport = self._steer_transport(adapter)
        take = getattr(transport, "take_undelivered_steers", None)
        if not callable(take):
            return
        try:
            texts = await take()
        except Exception:
            logger.exception("undelivered steers of %s/%s could not be read",
                             project_id, handle)
            return
        if not texts:
            return
        from uuid import uuid4
        transcript = self._transcripts.get((project_id, session_id, handle))
        path = transcript.filepath if transcript else "unknown"
        queue = self._prompt_queues.setdefault((project_id, session_id, handle), deque())
        for text in reversed(texts):
            queue.appendleft(_QueuedPrompt(
                message=text, dispatch_id=f"{session_id}:{uuid4().hex[:8]}",
                transcript_path=path, initiator="user_pinned"))
        logger.info("steer: %d message(s) %s/%s took after its turn ended are "
                    "sent as its next turn", len(texts), project_id, handle)

    def queued_position(self, project_id: str, session_id: str | None,
                        handle: str, dispatch_id: str) -> int | None:
        """1-based place of ``dispatch_id`` in this worker's waiting queue, or
        None when it is not waiting (it went out, or was never queued).
        Spec 195: the pinned-send route asks this right after ``send()``
        returns, with no await between, instead of reading send's text."""
        session_id = self._resolve_session_id(session_id)
        queue = self._prompt_queues.get((project_id, session_id, handle)) or ()
        for i, prompt in enumerate(queue, start=1):
            if getattr(prompt, "dispatch_id", None) == dispatch_id:
                return i
        return None

    def holds_user_rows(self, project_id: str, session_id: str | None,
                        handle: str) -> bool:
        """Whether a user's send to ``handle`` may hold its chat row back
        until dispatch: the worker is already running in this session, so
        nothing spawns before the dispatch (a spawn keeps the old order:
        row first, then the start). Yes too while an update holds it."""
        session_id = self._resolve_session_id(session_id)
        if self._gate.holds((project_id, session_id, handle)):
            return True
        return handle in self._adapters.get(make_session_key(project_id, session_id), {})

    def has_waiting_message(self, project_id: str, session_id: str) -> bool:
        """Whether a message waits in a worker's queue here, or an ended
        update is sending the first one it held (spec 232). A hidden memory
        turn that waits does not count."""
        here = (project_id, session_id)
        return any(key[:2] == here for key in self._gate.releasing) or any(
            key[:2] == here and any(not p.hidden for p in queue)
            for key, queue in self._prompt_queues.items())

    def list_held_prompts(self, project_id: str) -> list[dict]:
        """The user's sends waiting behind a worker's current task, for GET
        /pending (reload and reconnect rebuild the queue block from it).
        Only prompts holding their row back are listed; everything else in
        a worker queue (Orbital's dispatches) is not the user's message."""
        out: list[dict] = []
        for (pid, sid, handle), queue in list(self._prompt_queues.items()):
            if pid != project_id:
                continue
            steers = self.steers_now(pid, sid, handle)
            for idx, prompt in enumerate(queue, start=1):
                held = getattr(prompt, "held_row", None)
                if not isinstance(held, HeldUserRow) or held.persisted:
                    continue
                out.append({
                    "session_id": sid,
                    "dispatch_id": prompt.dispatch_id,
                    "handle": handle,
                    "nonce": held.row.get("nonce"),
                    "content": held.row.get("content") or "",
                    "text": held.text,
                    "attachments": held.attachments,
                    "position": idx,
                    "kind": "worker",
                    "queued_at": held.queued_at,
                    # Its "send now" steers into the running turn (the
                    # user's own); otherwise it stops that turn and sends.
                    "steers": steers,
                    **({"answers": [{"id": a["id"], "answer": a["answer"]}
                                    for a in held.answers]} if held.answers else {}),
                })
        return out

    def _find_queued(self, project_id: str, session_id: str, dispatch_id: str):
        for (pid, sid, handle), queue in self._prompt_queues.items():
            if pid != project_id or sid != session_id:
                continue
            for prompt in queue:
                if getattr(prompt, "dispatch_id", None) == dispatch_id:
                    return (pid, sid, handle), queue, prompt
        return None, None, None

    def queued_answers(self, project_id: str, session_id: str | None,
                       dispatch_id: str) -> list[dict]:
        """The asks a still-waiting message of the user's answers."""
        _key, _queue, prompt = self._find_queued(
            project_id, self._resolve_session_id(session_id), dispatch_id)
        held = getattr(prompt, "held_row", None)
        return list(held.answers) if isinstance(held, HeldUserRow) else []

    async def remove_queued_prompt(self, project_id: str, session_id: str | None,
                                   dispatch_id: str) -> bool:
        """Take one still-waiting prompt out of its worker's queue (the queue
        block's delete and edit). True only if it was still waiting; a prompt
        that already went out is not touched. The user removed it, so no row
        and no "not sent" marker are written."""
        session_id = self._resolve_session_id(session_id)
        async with self._get_lock(project_id, session_id=session_id):
            key, queue, prompt = self._find_queued(project_id, session_id, dispatch_id)
            if prompt is None:
                return False
            queue.remove(prompt)
            if not queue:
                self._prompt_queues.pop(key, None)
            return True

    async def send_queued_now(self, project_id: str, session_id: str | None,
                              dispatch_id: str) -> bool:
        """Send now: stop the worker's current task (the card's Stop, one
        route for every transport) and deliver this prompt first; the rest
        of its queue follows in order. False when it is no longer waiting.

        The queue is taken out before the stop (a stop drops whatever is
        still queued) and handed back through ``send()``, which respawns
        the worker resuming its thread, exactly as a rebuild does.

        A worker that takes messages mid-turn (``steers_now``: Claude Code,
        Codex, Pi, running the user's own turn) is not stopped: this one
        message goes into its running turn and the rest stay queued in
        order. If the worker refuses it (the turn just ended), it simply
        stays queued and goes out as the next turn.

        The bool form of ``send_queued_now_outcome``: True while the row was
        still waiting when asked, whatever then happened to it."""
        outcome = await self.send_queued_now_outcome(project_id, session_id, dispatch_id)
        return outcome.get("status") != "gone"

    async def send_queued_now_outcome(self, project_id: str, session_id: str | None,
                                      dispatch_id: str) -> dict:
        """``send_queued_now`` with an honest answer (2026-12-02), the body
        of POST /pending/send-now:

        - ``{"status": "sent", "sent": True}``: it went out, after stopping
          the worker's task; ``"steered": True`` when it went into the
          running turn instead; ``"fallback": "stop_and_send"`` when the
          steer was tried and the worker could not take one at all (an RPC
          error, a CLI without steering), so the task was stopped after all
          rather than the button doing nothing.
        - ``{"status": "refused", "sent": False, "queued": True, "reason":
          "turn_ended" | "timeout" | "not_steerable" | "updating"}``: not
          steered and nothing stopped; it goes out when the turn (or the
          agent's update) ends. The turn was just
          over, or the worker did not answer in time (it may yet have taken
          it, so stopping or re-sending now could deliver it twice), or the
          row is a worker command, which never goes into a running turn.
        - ``{"status": "gone", "sent": False}``: no longer waiting."""
        session_id = self._resolve_session_id(session_id)
        fallback = False
        async with self._get_lock(project_id, session_id=session_id):
            key, queue, prompt = self._find_queued(project_id, session_id, dispatch_id)
            if prompt is None:
                return {"status": "gone", "sent": False}
            handle = key[2]
            if self._gate.holds(key):
                return {"status": "refused", "sent": False, "queued": True,
                        "reason": "updating"}
            adapter = self._adapters.get(
                make_session_key(project_id, session_id), {}).get(handle)
            into = (self._running_user_turn(project_id, session_id, handle)
                    if self._steer_transport(adapter) is not None else None)
            if into is not None and not self._steerable_prompt(prompt):
                # A worker command behind the user's own turn: it must start
                # a prompt of its own, and this turn is not stopped for it
                # (pinned by test_manager_dispatch_and_worker_commands_never_
                # steer). It waits for the turn to end; say so.
                return {"status": "refused", "sent": False, "queued": True,
                        "reason": "not_steerable"}
            if into is not None:
                if await self._steer_into_turn(adapter, prompt, project_id,
                                               session_id, handle, into):
                    queue.remove(prompt)
                    if not queue:
                        self._prompt_queues.pop(key, None)
                    self._broadcast_steered(project_id, session_id, handle, dispatch_id)
                    return {"status": "sent", "sent": True, "steered": True}
                reason = self._last_steer_refusal or "turn_ended"
                if reason != "failed":
                    return {"status": "refused", "sent": False, "queued": True,
                            "reason": reason}
                logger.warning(
                    "send now: %s/%s cannot take a message mid-turn; stopping "
                    "its task and sending it instead", project_id, handle)
                fallback = True
            queue.remove(prompt)
            queue.appendleft(prompt)
            pending = self._prompt_queues.pop(key, None)
        with self._gate.use(handle):   # stopped only to start again
            try:
                await self.stop_for_user(project_id, handle, session_id=session_id)
            except Exception:
                # The queue is in our hands now: a stop that raises (live
                # 2026-12-02, Windows: the process-tree reap raised
                # psutil.AccessDenied) must not take the user's queued messages
                # with it. They are handed to send() all the same, which
                # respawns the worker, queues behind a turn that survived, or
                # writes each one's row and "not sent" marker.
                logger.exception("send now: stopping %s/%s raised; sending its "
                                 "queued messages anyway", project_id, handle)
            while pending:
                item = pending.popleft()
                try:
                    result = await self.send(
                        project_id, handle, item.message,
                        session_id=session_id, dispatch_id=item.dispatch_id,
                        initiator=item.initiator, daemon_turn=item.daemon_turn,
                        held_row=getattr(item, "held_row", None),
                        **({"hidden": True} if getattr(item, "hidden", False) else {}),
                    )
                except Exception:
                    logger.exception("send now to %s/%s raised", project_id, handle)
                    result = "Error: send raised"
                if result.startswith("Error"):
                    pending.appendleft(item)
                    await self._mark_queued_prompts_dropped(
                        pending, project_id, handle, session_id=session_id,
                        why="the sub-agent was no longer available before dispatch",
                    )
                    break
        out = {"status": "sent", "sent": True}
        if fallback:
            out["fallback"] = "stop_and_send"
        return out

    async def _dispatch_prompt_locked(
        self, adapter, prompt: _QueuedPrompt, project_id: str,
        session_id: str, handle: str,
    ) -> None:
        """Start one queued prompt while the session lifecycle lock is held."""
        self._note_worker_activity(project_id, session_id)
        # The user's held-back row lands now, before the recap is built and
        # before the dispatch marker: the same order a send that went out at
        # once always had (row, then "Message sent to …").
        held = getattr(prompt, "held_row", None)
        if isinstance(held, HeldUserRow):
            await held.persist()
        # Spec 074: push this dispatch's initiator into the lifecycle
        # observer's registry BEFORE the dispatch, so the terminal event that
        # eventually closes this turn (fired by process_manager, which has no
        # initiator of its own) can decide whether to stamp suppress_wake.
        # Push model on purpose — the observer is attached to this manager
        # post-construction, so a pull-callback would depend on wiring order.
        if self._lifecycle_observer is not None:
            setter = getattr(
                self._lifecycle_observer, "set_dispatch_initiator", None)
            if setter is not None:
                setter(project_id, handle, prompt.initiator,
                       session_id=session_id,
                       **({"hidden": True}
                          if getattr(prompt, "hidden", False) else {}))
        self._note_turn_owner(prompt)
        self._note_hidden_turn(prompt, project_id, session_id, handle)
        block_sent = None
        self._process_manager.set_active_dispatch(
            project_id, handle, prompt.dispatch_id, session_id=session_id)
        if self._sends_alone(prompt):
            # Batch 1118: the user's own worker command (`/compact`, `/review
            # x`) runs only at the very start of the prompt, so it goes out
            # alone. Nothing held is spent: the first-turn note stays, the
            # block and the skills note are not marked sent, and the recap's
            # watermark does not move (recap.py reads this marker as "context
            # held"), so the next ordinary message carries all of it. A fresh process
            # remembers the command, so that message's block leaves out what
            # its thread now holds natively.
            payload = prompt.message
            try:
                held = getattr(adapter, "_orbital_held_dispatches", None)
                if not isinstance(held, list):
                    held = adapter._orbital_held_dispatches = []
                held.append(prompt.dispatch_id)
            except Exception:
                pass
        else:
            # The chat is one conversation: prepend what this worker has not
            # been shown (see recap.py). Built HERE, at the moment the prompt
            # actually goes out (drain time for a queued one), so the block
            # and the marker written below agree on the watermark, and every
            # entry path — pinned, @mention, manager dispatch — gets the same
            # block.
            preamble = await self._build_recap(
                adapter, project_id, session_id, handle, message=prompt.message,
                session_search=self._offers_session_search(adapter, prompt.initiator))
            skills_note = await self._worker_skills_note(
                adapter, project_id, session_id, handle)
            block, block_sent = await self._worker_memory(
                adapter, prompt, project_id, session_id, handle)
            first_turn = getattr(adapter, "_orbital_first_turn_note", None)
            if isinstance(first_turn, str) and first_turn:
                adapter._orbital_first_turn_note = None
            else:
                first_turn = ""
            from agent_os.agent.topic_views import with_notes
            block = with_notes(block, [skills_note, first_turn])
            if block:
                preamble = f"{block}\n\n{preamble}"
            payload = preamble + prompt.message
        await self._offer_thread_name(adapter, project_id, session_id, prompt.message)
        # Spec 241: a card's panel opens with the brief. The user's own pinned
        # send has no card, and its text is the user's message.
        brief = (strip_supervisor(prompt.message)
                 if prompt.initiator == "management_agent"
                 or prompt.initiator.startswith("worker:") else None)
        transcript = self._transcripts.get((project_id, session_id, handle))
        if brief and transcript is not None:
            transcript.append_brief(handle, brief, prompt.dispatch_id)
        try:
            await self._dispatch_async(
                adapter, project_id, handle, payload,
                session_id=session_id, dispatch_id=prompt.dispatch_id)
        except Exception:
            self._process_manager.clear_dispatch(
                project_id, handle, prompt.dispatch_id, session_id=session_id)
            raise
        if block_sent is not None:
            await asyncio.to_thread(block_sent)

        if self._lifecycle_observer:
            await self._lifecycle_observer.on_message_routed(
                project_id, handle,
                initiator=prompt.initiator,
                message_preview=strip_supervisor(prompt.message)[:100],
                transcript_path=prompt.transcript_path,
                session_id=session_id,
                dispatch_id=prompt.dispatch_id,
                **({"prompt": brief} if brief else {}),
            )

    async def _offer_thread_name(self, adapter, project_id: str, session_id: str,
                                 message: str) -> None:
        """Give an unnamed worker thread its title in the agent's own app
        (Codex: the ChatGPT app's sidebar, which otherwise shows Orbital's
        preamble). The Orbital session's title, else the first line of the
        text this prompt carries. Only when the transport asks for one, so
        the session is read once per thread. Never raises."""
        transport = getattr(adapter, "_transport", None)
        if getattr(transport, "wants_thread_name", False) is not True:
            return
        from agent_os.agent.session import _derive_name
        name = None
        resolver = getattr(self, "_session_resolver", None)
        if resolver is not None:
            try:
                session = await asyncio.to_thread(resolver, project_id, session_id)
                name = getattr(session, "name", None)
            except Exception:  # noqa: BLE001 — the text below still names it
                logger.debug("thread name: session read failed for %s/%s",
                             project_id, session_id, exc_info=True)
        if not isinstance(name, str) or not name.strip():
            derived = _derive_name(message) or ""
            name = derived.strip().split("\n", 1)[0].strip()
        try:
            transport.name_thread(name)
        except Exception:  # noqa: BLE001 — display only
            logger.debug("thread name: offer failed", exc_info=True)

    @staticmethod
    def _sends_alone(prompt: _QueuedPrompt) -> bool:
        """A message the user (or their automation) addressed to the worker
        — ``TOP_INITIATORS``, not a daemon turn, as ``_takeover_due`` reads
        it — that starts with a command (the picker's rule). The manager's
        own dispatches keep their context whatever they start with."""
        from agent_os.daemon_v2.recap import is_worker_command
        return (prompt.initiator in TOP_INITIATORS and not prompt.daemon_turn
                and is_worker_command(prompt.message))

    async def _worker_skills_note(self, adapter, project_id: str, session_id: str,
                                  handle: str) -> str:
        """The skills listing for this dispatch, or "" (workers learn the
        skills). The manager's enabled set minus what this worker loads
        itself (``skills.worker_skills``). Sent once per worker session
        (project, session, worker), again only when the listing's hash
        changed since it was last sent there, or when the worker's thread
        started over. Never raises: a failure dispatches without it."""
        from agent_os.agent import skills as _skills
        store = self._project_store

        def build() -> str:
            project = (store.get_project(project_id) if store is not None else None) or {}
            workspace = project.get("workspace", "") if isinstance(project, dict) else ""
            return _skills.worker_skills_note(
                _skills.worker_skills(workspace or "", handle))

        try:
            note = await asyncio.to_thread(build)
        except Exception:
            logger.warning("skills listing failed for %s/%s — dispatching without",
                           project_id, handle, exc_info=True)
            return ""
        return self._note_due(adapter, "skills", (project_id, session_id, handle), note)

    def _sent_views(self):
        """What each worker thread was last sent (``topic_views.SentViews``)."""
        views = self.__dict__.get("_views_sent")
        if views is None:
            from agent_os.agent import topic_views
            folder = getattr(self._project_store, "_data_dir", None)
            views = self._views_sent = topic_views.SentViews(
                folder if isinstance(folder, str) else None)
        return views

    async def _worker_memory(self, adapter, prompt: _QueuedPrompt, project_id: str,
                             session_id: str, handle: str):
        """Orbital's block for this dispatch: ``(text or "", what to call once
        the message went out, or None)``. Every worker gets it, the pinned one
        and the dispatched ones, because a warning is only useful to the agent
        about to act. A turn the daemon sends carries none.

        A project with topic files: ``topic_views.for_worker``. Any other one:
        the working rules, by the same rule (all of them to a thread not known
        to hold them, then only when their text changed), and the start memory
        when it is due (``_start_memory_due``); a session with no project
        never carries that memory.

        Never raises: a failure dispatches without it."""
        store = self._project_store
        if store is None:
            return "", None

        def build():
            from agent_os.agent import sub_agent_prompt, topic_views, topics
            project = store.get_project(project_id) or {}
            workspace = project.get("workspace") or ""
            scratch = bool(project.get("is_scratch"))
            if not scratch:
                topic_move.first_use(workspace)  # a chat open since before the update
            if prompt.daemon_turn or getattr(prompt, "hidden", False):
                return "", None
            views = self._sent_views()
            key = (project_id, session_id, handle)
            status = getattr(adapter, "_resume_status", None)
            fresh = (isinstance(status, tuple) and bool(status) and status[0] == "fresh"
                     and getattr(adapter, "_memory_primed", None) is not True)
            sent = views.get(key)
            prefs, user_memory = self._user_file_paths()
            render = getattr(adapter, "_orbital_working_rules", None)
            working = render(global_preferences_path=prefs,
                             user_memory_path=user_memory) if render else ""
            start_due = False
            if not scratch and topics.active(workspace):
                text, parts = topic_views.for_worker(
                    workspace, handle, sent, new_thread=fresh, working=working,
                    preferences_path=prefs, user_memory_path=user_memory)
            else:
                known = "" if fresh or not sent else sent["parts"].get("working", "")
                start_due, with_memory = self._start_memory_due(
                    adapter, prompt, project_id, session_id, handle, scratch)
                text = sub_agent_prompt.start_memory_block(
                    workspace, handle, lead=topic_views.working_lead(working, known),
                    memory=with_memory)
                parts = {"working": working}

            def went_out():
                adapter._memory_primed = True
                views.put(key, parts)
                if start_due:
                    self._mark_start_memory_sent(adapter, key)
            return text, went_out

        try:
            return await asyncio.to_thread(build)
        except Exception:
            logger.warning("project memory failed for %s/%s — dispatching without",
                           project_id, handle, exc_info=True)
            return "", None

    def _start_memory_due(self, adapter, prompt: _QueuedPrompt, project_id: str,
                          session_id: str, handle: str, scratch: bool) -> tuple[bool, bool]:
        """Whether a project without topic files sends its memory now:
        ``(this is a pinned worker's first message, the memory goes with it)``.

        That message is the user's first ordinary one to this worker's thread
        in a session pinned to it. Never Orbital's own dispatches (its brief
        covers them), a queue item or automation. It is never sent again when
        the files change: it is part of the thread's cached prefix. A project
        with nothing recorded has its first message too, so files written
        later are not sent mid-thread.

        A resumed thread already had that message when this process sent it,
        or when the chat log holds an earlier direct message to this worker
        (its dispatch marker), so a daemon restart never sends it twice.
        Blocking (reads the chat log)."""
        resolver = getattr(self, "_session_resolver", None)
        if (prompt.initiator != "user_pinned" or resolver is None
                or getattr(adapter, "_start_memory_primed", None) is True):
            return False, False
        from agent_os.daemon_v2.recap import had_direct_message
        session = resolver(project_id, session_id)
        if session is None or getattr(session, "pinned_target", None) != handle:
            return False, False
        status = getattr(adapter, "_resume_status", None)
        fresh = isinstance(status, tuple) and bool(status) and status[0] == "fresh"
        sent = (project_id, session_id, handle) in self.__dict__.get("_start_memory_sent", ())
        if not fresh and (sent or had_direct_message(session.get_messages(), handle)):
            return True, False
        return True, not scratch

    def _mark_start_memory_sent(self, adapter, key: tuple) -> None:
        """The worker's first pinned message went out (called only after the
        dispatch succeeded, so a failed send leaves the block due)."""
        self.__dict__.setdefault("_start_memory_sent", set()).add(key)
        try:
            adapter._start_memory_primed = True
        except Exception:
            pass

    def _note_due(self, adapter, kind: str, key: tuple, note: str) -> str:
        """``note`` if it is due at this worker session ``key``, else "".
        Due the first time, when its hash changed since it was last sent
        there, or when the worker's thread started over (a fresh spawn's
        first counted message). ``kind`` keeps each note's bookkeeping apart,
        so one note changing never re-sends another."""
        digest = hashlib.sha256(note.encode("utf-8")).hexdigest() if note else ""
        status = getattr(adapter, "_resume_status", None)
        primed = f"_{kind}_note_primed"
        thread_new = (isinstance(status, tuple) and bool(status) and status[0] == "fresh"
                      and getattr(adapter, primed, None) is not True)
        try:
            setattr(adapter, primed, True)
        except Exception:
            pass
        sent = self.__dict__.setdefault(f"_{kind}_note_sent", {})
        if not thread_new and sent.get(key) == digest:
            return ""
        sent[key] = digest
        return note

    def _offers_session_search(self, adapter, initiator: str | None) -> bool:
        """Whether this turn's worker can call ``list_sessions`` /
        ``read_session`` over the Orbital MCP endpoint, by the endpoint's own
        rules: the endpoint serves them (``_serves_session_tools``), the
        adapter holds a live seat token (a failed mount, a pipe/PTY transport
        or a worker spawned below the seat has none, or a connectors-only
        one), and this turn is the top of its session (``_holds_seat_now``:
        a worker pinned earlier and now dispatched by Orbital is refused)."""
        if (not getattr(self, "_serves_session_tools", False)
                or initiator not in TOP_INITIATORS):
            return False
        token = getattr(adapter, "_dispatch_token", None)
        tokens = getattr(self, "_dispatch_tokens", None) or {}
        dctx = tokens.get(token) if isinstance(token, str) else None
        return dctx is not None and dctx.can_dispatch

    async def _build_recap(self, adapter, project_id: str, session_id: str,
                           handle: str, *, message: str | None = None,
                           session_search: bool = False) -> str:
        """The "Conversation so far" block for this dispatch, or "".

        A FRESH spawn's first dispatch gets the whole session (its thread is
        empty); after that, and for a resumed thread, only the gap since the
        worker's last dispatch marker. Never raises — a recap failure must
        not block a dispatch.

        The session read runs in a worker thread (spec 101): a pinned chat's
        manager handle is usually evicted, so the resolver parses the whole
        JSONL and re-encodes its image blobs from disk.
        """
        from agent_os.daemon_v2.recap import build_recap, handoff_budget_bytes

        resolver = self._session_resolver
        if resolver is None:
            return ""
        status = getattr(adapter, "_resume_status", (None, None))
        fresh = (
            isinstance(status, tuple) and status and status[0] == "fresh"
            and getattr(adapter, "_recap_primed", None) is not True
        )
        try:
            session = await asyncio.to_thread(resolver, project_id, session_id)
            messages = session.get_messages() if session is not None else []
            # Spec 181: the block is bounded in bytes, says what it left out
            # (naming this chat log), and shrinks only by what the agent
            # itself reported about this thread's window.
            chat_log_path = getattr(session, "filepath", None)
            if not isinstance(chat_log_path, str) or not chat_log_path:
                chat_log_path = None
            transport = getattr(adapter, "_transport", None)
            budget = handoff_budget_bytes(
                message_bytes=len((message or "").encode("utf-8")),
                reported=getattr(transport, "reported_context", None))
            held = getattr(adapter, "_orbital_held_dispatches", None)
            block = build_recap(messages, handle, fresh=bool(fresh),
                                chat_log_path=chat_log_path,
                                budget_bytes=budget, message=message,
                                held_dispatch_ids=(
                                    tuple(held) if isinstance(held, list) else None))
        except Exception:
            logger.warning(
                "recap build failed for %s/%s — dispatching without",
                project_id, handle, exc_info=True,
            )
            return ""
        try:
            adapter._recap_primed = True
            adapter._orbital_held_dispatches = None
        except Exception:
            pass
        # Spec 128: after the recap, the paths of the earlier agents'
        # original session logs (read on demand). Resolved off the loop —
        # it stats the native stores — and fault-isolated from the recap.
        try:
            block += await asyncio.to_thread(
                self._source_logs_block, project_id, session, messages,
                handle, bool(fresh), message, session_search)
        except Exception:
            logger.warning(
                "source-log path block failed for %s/%s — dispatching "
                "without", project_id, handle, exc_info=True,
            )
        return block

    def _source_logs_block(self, project_id: str, session, messages: list[dict],
                           handle: str, fresh: bool,
                           message: str | None = None,
                           session_search: bool = False) -> str:
        """The spec 128 path block for one dispatch, or "".

        Sources are THIS chat's persisted thread records (every record, so
        a reset keeps the earlier threads' logs) and its dispatch markers'
        exact transcript paths; the canonical chat log closes the list. A
        session object without that metadata (legacy fakes) yields "".

        The memory record turn (spec 112 A6) is bookkeeping, not a
        handover: its dispatched text is the persisted ``_kind``-tagged
        user row, and it gets no block.

        ``session_search``: the worker can search the project's other
        sessions on this turn (``_offers_session_search``); the block then
        says its logs are this chat's and ends with the search line.
        """
        from agent_os.daemon_v2.recap import format_source_logs, source_log_entries

        if session is None:
            return ""
        if message is not None:
            for row in reversed(messages):
                if row.get("role") == "user" and row.get("target") == handle \
                        and row.get("content") == message:
                    if row.get("_kind") in ("memory_record", "memory_tidy", "ask_card"):
                        return ""
                    break
        chat_log_path = getattr(session, "filepath", None)
        if not isinstance(chat_log_path, str) or not chat_log_path:
            chat_log_path = None
        history = getattr(session, "sub_agent_thread_history", None)
        if not isinstance(history, dict):
            threads = getattr(session, "sub_agent_threads", None)
            history = ({h: [r] for h, r in threads.items() if r}
                       if isinstance(threads, dict) else {})
        forked_from = getattr(session, "forked_from", None)
        entries = source_log_entries(
            messages, handle, fresh=fresh, thread_history=history,
            chat_log_path=chat_log_path,
            fork_cut=(forked_from.get("at") if isinstance(forked_from, dict)
                      else None),
            native_path_for=lambda h, record: self._native_log_path(
                project_id, h, record, chat_log_path=chat_log_path),
        )
        return format_source_logs(
            entries, session_search=session_search_note() if session_search else None)

    def _native_log_path(self, project_id: str, handle: str, record: dict,
                         *, chat_log_path: str | None = None) -> str | None:
        """Resolve one persisted thread record to its native session log.

        The same per-transport lookups ``_determine_resume`` trusts: a Codex
        record by rollout path / exact thread id, a claude-code record by
        the workspace slug under the configured store. ACP and Pi ids are
        provider-owned and not files. Metadata only; never reads the log.
        """
        if not isinstance(record, dict):
            return None
        manifest = self._registry.get(handle) if self._registry else None
        hint = getattr(getattr(manifest, "runtime", None), "transport", None)
        if hint == "codex-appserver" or record.get("rollout_path"):
            from agent_os.agent.transports.codex_transport import CodexTransport
            return CodexTransport.resume_source_path(record)
        if hint in ("acp-sdk", "pi-rpc"):
            return None
        session_id = record.get("session_id")
        if not session_id:
            return None
        workspace = ""
        if self._project_store is not None:
            project = self._project_store.get_project(project_id)
            workspace = (project or {}).get("workspace", "") or ""
        if not workspace and chat_log_path:
            # ``<workspace>/orbital/sessions/<id>.jsonl``
            workspace = os.path.dirname(os.path.dirname(
                os.path.dirname(chat_log_path)))
        if not workspace:
            return None
        from agent_os.agent.transports.sdk_transport import SDKTransport
        return SDKTransport.resume_source_path(workspace, session_id)

    async def _mark_queued_prompts_dropped(
        self, dropped, project_id: str, handle: str, *, session_id: str,
        why: str,
    ) -> None:
        """Leave a durable timeline row for queued prompts that never dispatch.

        A queued @mention is asymmetric (backlog #26d): the user's own message
        is persisted up front by ``persist_mention_message``, but its dispatch
        marker is only written when the prompt actually fires. Dropping the
        queue entry therefore left an orphaned "You -> handle" bubble with
        nothing after it — no trace in the session JSONL of what became of the
        mention.

        ``why`` carries the honest attribution — a user-initiated stop is not
        a malfunction, so the text must read as an explanation rather than an
        error. #26 borrowed ``on_failed`` to say it because that shape already
        had a renderer rule; backlog #35a gives the event its own amber
        ``on_queue_dropped`` shape, so the chrome around the reason stops
        contradicting it.

        One marker per dropped prompt, not one per drop: each queued entry has
        its own orphaned user bubble upstream, and an aggregate row would
        leave all but one of them unexplained.

        Every ``_prompt_queues`` pop must reach here or be provably empty —
        the marker-parity guard discovers the drop sites from this module's
        AST and fails on any that does neither.
        """
        if not dropped:
            return
        # A held-back user row was never written: write it now, so the marker
        # below explains a message the user can see (what a queued send
        # always left behind before rows were held back).
        for _prompt in dropped:
            held = getattr(_prompt, "held_row", None)
            if isinstance(held, HeldUserRow):
                await held.persist()
        if self._lifecycle_observer is None:
            return
        for _prompt in dropped:
            try:
                # initiator (spec 074): the dropped prompt's own initiator —
                # a queued prompt never reached set_dispatch_initiator, so
                # the observer must not guess from the registry for it.
                await self._lifecycle_observer.on_queue_dropped(
                    project_id, handle, why=why, session_id=session_id,
                    initiator=getattr(_prompt, "initiator", None),
                    dispatch_id=getattr(_prompt, "dispatch_id", None),
                )
            except Exception:
                logger.exception(
                    "lifecycle_observer.on_queue_dropped raised while marking "
                    "a dropped queued prompt for project=%s handle=%s",
                    project_id, handle,
                )

    # Causes after which the turn's own error text is checked for an expired
    # sign-in (1018 bench item 9), and the read budget for that check.
    _AUTH_CHECK_CAUSES = ("error", "stream_ended", "consumer_exception")
    _AUTH_TAIL_BYTES = 64 * 1024

    async def _note_start_auth_failure(self, handle: str, account: str,
                                       exc: Exception) -> bool:
        """A session that never opened is evidence too: when the agent
        refused the start for its sign-in, tell the setup engine, exactly as
        a turn that failed on it does. Any other start failure says nothing
        about the sign-in. Returns whether it was one; never raises."""
        from agent_os.agents.setup_engine import is_auth_failure_text
        text = str(exc)
        if not is_auth_failure_text(text):
            return False
        try:
            offline = getattr(self._setup_engine, "refuses_offline_now", None)
            if callable(offline) and await asyncio.to_thread(offline, handle) is True:
                return False
            note = getattr(self._setup_engine, "note_auth_failure", None)
            if callable(note):
                note(handle, text, detail=text,
                     **({"account": account} if account != "home" else {}))
        except Exception:
            logger.warning("auth outcome tracking failed for %s", handle,
                           exc_info=True)
        return True

    def _track_auth_outcome(self, key: tuple, cause: str | None,
                            refusal: dict | None = None) -> None:
        """Tell the setup engine whether this turn proved the agent's
        sign-in good (a successful turn) or expired (an error turn whose
        text is an authentication failure), and whether its vendor refused
        it (``refusal``; a success clears that too). The probes cannot see
        either; the turn is the only evidence. Never raises — it must not
        disturb the FIFO advance below it."""
        engine = self._setup_engine
        handle = key[2]
        # Spec 212: the account this worker ran on answers for itself.
        adapter = self._adapters.get(make_session_key(key[0], key[1]), {}).get(handle) \
            if len(key) >= 3 else None
        recorded = getattr(adapter, "_account", None)
        account = recorded[0] if isinstance(recorded, tuple) and recorded else "home"
        by_account = {"account": account} if account != "home" else {}
        try:
            if cause == "success":
                clear = getattr(engine, "clear_auth_failure", None)
                if callable(clear):
                    clear(handle, **by_account)
                clear = getattr(engine, "clear_refusal", None)
                if callable(clear):
                    clear(handle)
                return
            if cause == "error" and isinstance(refusal, dict) and refusal.get("reason"):
                note_refusal = getattr(engine, "note_refusal", None)
                # True: a refusal the manifest declares, not a sign-in
                # problem. Any other reason (usage_limit) is checked below.
                if callable(note_refusal) and note_refusal(
                        handle, refusal.get("reason"), refusal.get("text")) is True:
                    return
            if cause in self._AUTH_CHECK_CAUSES:
                note = getattr(engine, "note_auth_failure", None)
                if callable(note):
                    text = self._turn_tail_text(self._transcripts.get(key))
                    if text:
                        note(handle, text, **by_account)
        except Exception:
            logger.warning("auth outcome tracking failed for %s", handle,
                           exc_info=True)

    @classmethod
    def _turn_tail_text(cls, transcript) -> str:
        """The text rows of the transcript's LAST turn (after the previous
        turn boundary), read from the file's tail only."""
        path = getattr(transcript, "filepath", None)
        if not path:
            return ""
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - cls._AUTH_TAIL_BYTES))
                raw = f.read().decode("utf-8", errors="replace")
        except OSError:
            return ""
        rows = []
        for line in raw.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the partial first line of a seek, or junk
            if isinstance(row, dict):
                rows.append(row)
        # Drop the closing boundary of THIS turn, then stop at the previous.
        while rows and rows[-1].get("chunk_type") == "turn_complete":
            rows.pop()
        texts: list[str] = []
        for row in reversed(rows):
            if row.get("chunk_type") == "turn_complete":
                break
            if row.get("chunk_type") in ("error", "response", "message", None):
                content = row.get("content")
                if isinstance(content, str) and content:
                    texts.append(content)
        return "\n".join(reversed(texts))

    async def _on_prompt_turn_closed(
        self, project_id: str, handle: str, *, session_id: str | None = None,
        cause: str | None = None, refusal: dict | None = None,
    ) -> None:
        """Advance a handle FIFO after its provider reports a real boundary.

        ``refusal``: ``{"reason", "text"}`` when the turn's error carried a
        reason (a vendor refusal the manifest declares, e.g. a region)."""
        session_id = self._resolve_session_id(session_id)
        self._note_worker_activity(project_id, session_id)
        key = (project_id, session_id, handle)
        self._track_auth_outcome(key, cause, refusal)
        sk = make_session_key(project_id, session_id)
        lock = self._get_lock(project_id, session_id=session_id)
        async with lock:
            self._prompt_active.discard(key)
            self.__dict__.get("_hidden_turns", set()).discard(key)
            # Before anything reads the queue: a steered message the worker
            # never took in joins it (and its drop markers, if it is dropped).
            await self._requeue_undelivered_steers(
                self._adapters.get(sk, {}).get(handle), project_id, session_id, handle)
            if cause in ("stream_ended", "consumer_exception"):
                # No honest provider boundary exists and the consumer is
                # gone. Never drain queued work into this dead/unknown
                # transport; mark it broken so the next send fails honestly
                # until the handle is stopped/restarted.
                dropped = self._prompt_queues.pop(key, None)
                adapter = self._adapters.get(sk, {}).get(handle)
                if adapter is not None:
                    adapter._broken = True
                await self._mark_queued_prompts_dropped(
                    dropped, project_id, handle, session_id=session_id,
                    why="transport ended before dispatch",
                )
                return
            queue = self._prompt_queues.get(key)
            if not queue:
                self._prompt_queues.pop(key, None)
                return
            adapter = self._adapters.get(sk, {}).get(handle)
            if adapter is None or getattr(adapter, "_broken", False) is True:
                dropped = self._prompt_queues.pop(key, None)
                await self._mark_queued_prompts_dropped(
                    dropped, project_id, handle, session_id=session_id,
                    why="the sub-agent was no longer available before dispatch",
                )
                return
            is_alive = getattr(adapter, "is_alive", None)
            transport_dead = callable(is_alive) and is_alive() is False
            # The turn that just closed killed the transport (spec 098), or
            # the user's settings moved on while it ran (a key saved
            # mid-turn), or (spec 184) the next prompt is the user taking
            # over a worker Orbital started: the queued prompts must reach a
            # rebuilt process. Only the head counts; a user message behind a
            # daemon turn is handled when it reaches the head.
            head = queue[0]
            if transport_dead or head.fresh or self._takeover_due(
                    adapter, head.initiator, head.daemon_turn) \
                    or await self._spawn_config_stale(
                        project_id, handle, adapter, session_id=session_id):
                # Rebuilding takes stop()/start(), which need this lock and
                # cancel the consumer task we are running in, so hand off.
                task = asyncio.create_task(
                    self._rebuild_and_drain(project_id, handle, session_id),
                    name=f"rebuild-{project_id}-{handle}",
                )
                self._rebuild_tasks.add(task)
                task.add_done_callback(self._rebuild_tasks.discard)
                return
            prompt = queue.popleft()
            if not queue:
                self._prompt_queues.pop(key, None)
            self._prompt_active.add(key)
            try:
                await self._dispatch_prompt_locked(
                    adapter, prompt, project_id, session_id, handle)
            except Exception:
                self._prompt_active.discard(key)
                dropped = self._prompt_queues.pop(key, None)
                adapter._broken = True
                logger.exception(
                    "queued sub-agent dispatch failed for %s/%s", project_id,
                    handle,
                )
                if self._lifecycle_observer is not None:
                    await self._lifecycle_observer.on_failed(
                        project_id, handle, reason="queued_dispatch_exception",
                        session_id=session_id,
                    )
                # The fifth drop site (backlog #35b). #26 marked four and
                # missed this one — the on_failed above covers only the prompt
                # whose dispatch raised, while everything still queued behind
                # it was popped here and vanished. Found by the new
                # structural drop-site scan, not by reading.
                await self._mark_queued_prompts_dropped(
                    dropped, project_id, handle, session_id=session_id,
                    why="a prior dispatch failed",
                )

    async def _rebuild_and_drain(self, project_id: str, handle: str,
                                 session_id: str) -> None:
        """Re-send a dead or outdated handle's queued prompts, in order,
        through send().

        send() stops the adapter and re-spawns it resuming the persisted
        thread; the first prompt dispatches and the rest queue behind it as
        they did before. If the rebuild fails, every prompt not yet handed
        over gets a timeline row instead of vanishing.
        """
        with self._gate.use(handle):
            await self._rebuild_and_drain_admitted(project_id, handle, session_id)

    async def _rebuild_and_drain_admitted(self, project_id: str, handle: str,
                                          session_id: str) -> None:
        key = (project_id, session_id, handle)
        async with self._get_lock(project_id, session_id=session_id):
            pending = self._prompt_queues.pop(key, None)
        logger.info("queued prompts for %s/%s wait on a dead or outdated "
                    "transport — rebuilding it with resume", project_id, handle)
        # Only the head resets the thread: a reset further back would stop
        # the turn the head just started.
        fresh = bool(pending) and pending[0].fresh
        while pending:
            prompt = pending.popleft()
            try:
                result = await self.send(
                    project_id, handle, prompt.message,
                    session_id=session_id, dispatch_id=prompt.dispatch_id,
                    initiator=prompt.initiator,
                    daemon_turn=prompt.daemon_turn,
                    held_row=getattr(prompt, "held_row", None),
                    **({"hidden": True} if getattr(prompt, "hidden", False) else {}),
                    **({"fresh": True} if fresh else {}),
                )
                fresh = False
            except Exception:
                logger.exception("rebuild of %s/%s for a queued prompt failed",
                                 project_id, handle)
                result = "Error: rebuild raised"
            if result.startswith("Error"):
                logger.warning("rebuild of %s/%s for a queued prompt failed: %s",
                               project_id, handle, result)
                pending.appendleft(prompt)
                await self._mark_queued_prompts_dropped(
                    pending, project_id, handle, session_id=session_id,
                    why="the sub-agent was no longer available before dispatch",
                )
                return

    async def respond_to_interaction(
        self, project_id: str, handle: str, interaction_id: str, *,
        session_id: str | None = None, text: str | None = None,
        selection=None, accepted: bool | None = None,
        answers: dict | None = None,
    ) -> bool:
        """Resolve a blocked provider request without opening another turn.

        The one answer path for a worker's question, whoever answers it:
        Orbital's ``agent_message(respond)`` and the user's card (spec 195,
        through ``resolve_sub_agent_approval``). ``accepted=False`` is the
        card's deny; ``answers`` the card's form, ``{field id: value}``.
        A transport raises ``ValueError`` when the answer leaves a required
        field empty; it propagates, and the question stays open."""
        session_id = self._resolve_session_id(session_id)
        adapter = self._adapters.get(
            make_session_key(project_id, session_id), {}).get(handle)
        transport = getattr(adapter, "_transport", None) if adapter else None
        if transport is None:
            return False
        pending = getattr(transport, "_pending_interactions", None)
        if pending is not None and interaction_id not in pending:
            return False
        responder = getattr(transport, "respond_to_interaction", None)
        if responder is None:
            responder = getattr(transport, "resolve_interaction", None)
        if responder is None:
            return False
        await responder(interaction_id, text=text, selection=selection,
                        **({} if accepted is None else {"accepted": accepted}),
                        **({} if answers is None else {"answers": answers}))
        return True

    # Spec 195: the user's questions, as the lifecycle observer recorded them.

    def _observer_user_question(self, interaction_id: str) -> dict | None:
        observer = getattr(self, "_lifecycle_observer", None)
        lookup = getattr(observer, "user_question", None)
        if not callable(lookup) or not isinstance(interaction_id, str):
            return None
        entry = lookup(interaction_id)
        return entry if isinstance(entry, dict) else None

    def _user_question_entries(self) -> list:
        observer = getattr(self, "_lifecycle_observer", None)
        entries = getattr(observer, "user_questions", None)
        if not callable(entries):
            return []
        result = entries()
        return result if isinstance(result, list) else []

    def _open_user_question(self, interaction_id: str, entry: dict):
        """The transport still waiting on this question, else None (and the
        stale entry is dropped: the worker stopped, or it was answered)."""
        pid, sid, handle = entry["key"]
        adapter = self._adapters.get(make_session_key(pid, sid), {}).get(handle)
        transport = getattr(adapter, "_transport", None) if adapter else None
        pending = getattr(transport, "_pending_interactions", None)
        item = pending.get(interaction_id) if isinstance(pending, dict) else None
        future = item.get("future") if isinstance(item, dict) else None
        if item is None or (isinstance(future, asyncio.Future) and future.done()):
            self._lifecycle_observer.forget_user_question(interaction_id)
            return None
        return transport

    async def dispatch_fanout(self, project_id: str, tasks: list[dict], *,
                              session_id: str, max_runtime_s: int = 3600,
                              depth: int = 0) -> str:
        """Spawn N native-worker sub-tasks in parallel and register them as
        one join group (spec 009, W2/W3).

        ``tasks``: ``[{"brief": str, "label": str, "files_scope": {"allowed":
        [...], "forbidden": [...]} | None}, ...]``. Errors return
        ``"Error: ..."`` strings — never raises to the calling tool (mirrors
        every other public verb on this class). ``depth`` is accepted for
        signature parity with ``send``/``start`` (nesting depth + 1 from the
        caller); the MAX_DEPTH gate itself lives in the tool layer
        (``FanoutTool`` mirrors ``AgentMessageTool``), not here — same
        division of responsibility as the existing dispatch verbs.
        """
        if not (2 <= len(tasks) <= MAX_CONCURRENT_SUBAGENTS):
            return (
                f"Error: fanout requires 2-{MAX_CONCURRENT_SUBAGENTS} tasks "
                f"(got {len(tasks)}). A single task should use agent_message "
                f"or be done inline."
            )
        for i, task in enumerate(tasks):
            if not isinstance(task, dict) or not task.get("brief") or not task.get("label"):
                return (
                    f"Error: task {i} is missing a required 'brief' and/or "
                    f"'label'"
                )
        if self._worker_deps_factory is None:
            return "Error: fanout is not available (worker factory unwired)"
        if self._fanout_registry is None:
            return "Error: fanout is not available (fanout registry unwired)"

        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)

        import time
        import uuid as _uuid

        from agent_os.daemon_v2.fanout import FanoutTask
        from agent_os.daemon_v2.native_worker import (
            NativeWorkerAdapter,
            make_worker_handle,
        )
        from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript

        fanout_id = _uuid.uuid4().hex[:8]
        adapters: dict[str, object] = {}
        fanout_tasks: list[FanoutTask] = []

        # Atomic cap check + adapter construction/registration/dispatch, ALL
        # under the per-session lock (closes the TOCTOU at :210-216/:621-627
        # for the fanout path). Holding the lock across this whole block is
        # deliberate, not just for the cap check: registering an adapter into
        # ``_adapters[sk]`` and then releasing the lock BEFORE dispatching or
        # creating the join group would open a window where a concurrent
        # ``stop_all``/``stop`` (which also takes this lock) could tear a
        # freshly-registered worker down before its brief was ever sent, or
        # before ``create_group`` existed to absorb that teardown as a
        # fanout event instead of a stray per-worker one. Every call made
        # here is synchronous or a bare ``asyncio.create_task(...)`` (no
        # blocking await) — mirrors ``send()``'s own pattern of dispatching
        # while holding this same lock — and this method never calls
        # ``start()``/``stop()`` (the only other lock acquirers), so holding
        # it across the whole block cannot deadlock.
        lock = self._get_lock(project_id, session_id=session_id)
        async with lock:
            current_count = len(self._adapters.get(sk, {}))
            if current_count + len(tasks) > MAX_CONCURRENT_SUBAGENTS:
                return (
                    f"Error: fanout would exceed the concurrent sub-agent "
                    f"limit (max {MAX_CONCURRENT_SUBAGENTS} per project; "
                    f"{current_count} already running, {len(tasks)} "
                    f"requested). Stop an existing sub-agent first."
                )

            deps = self._worker_deps_factory(project_id, session_id)
            workspace = deps.workspace

            # IMPORTANT (round-3 review): construction must never raise out
            # of dispatch_fanout — every other public verb on this class
            # returns "Error: ..." on failure (mirrors start()'s convention
            # at :258-266). A mid-batch failure (e.g. task 2 of 4's adapter
            # construction raises) must not leave earlier-registered
            # transcripts as residue, so track them and unwind on failure.
            # ``self._adapters`` itself is updated ONLY after the whole
            # try block succeeds (last line before the except), so a
            # failure here never needs to unwind that dict at all.
            registered_handles: list[str] = []
            # Spec 013 (race #5): the management session owns Layer-1 memory.
            # Workers may READ memory files (scope gates only write/edit) but
            # must never write them — a worker writing DECISIONS.md mid-flight
            # would race the management session's background consolidation.
            _memory_forbidden = ProjectPaths(workspace).orbital_dir
            try:
                for i, task in enumerate(tasks):
                    handle = make_worker_handle(fanout_id, i)
                    files_scope = task.get("files_scope") or {}
                    allowed = files_scope.get("allowed")
                    forbidden = list(files_scope.get("forbidden") or [])
                    if _memory_forbidden not in forbidden:
                        forbidden.append(_memory_forbidden)

                    # WorkerDeps is one shared instance per batch (Task 1);
                    # bind on_activity to THIS handle right before
                    # constructing THIS adapter — the adapter reads it once
                    # at __init__, so mutating the shared deps between
                    # constructions is safe.
                    deps.on_activity = self._make_activity_callback(
                        project_id, handle, session_id)

                    adapter = NativeWorkerAdapter(
                        deps=deps, handle=handle, display_name=task["label"],
                        allowed_paths=allowed, forbidden_paths=forbidden,
                    )
                    adapters[handle] = adapter

                    transcript = SubAgentTranscript.open_for_handle(
                        workspace, handle, fresh=True)
                    self._transcripts[(project_id, session_id, handle)] = transcript
                    registered_handles.append(handle)

                    fanout_tasks.append(FanoutTask(
                        handle=handle,
                        label=task["label"],
                        brief=task["brief"],
                        allowed_paths=allowed,
                        forbidden_paths=forbidden,
                        status="running",
                        transcript_path=transcript.filepath,
                        last_activity=time.monotonic(),
                        session_uuid=adapter.session_uuid,
                    ))

                group = self._fanout_registry.create_group(
                    project_id, session_id, fanout_tasks,
                    max_runtime_s=max_runtime_s,
                )
                self._adapters.setdefault(sk, {}).update(adapters)
            except Exception as e:
                logger.exception(
                    "dispatch_fanout: worker construction failed for "
                    "project=%s fanout=%s", project_id, fanout_id,
                )
                for handle in registered_handles:
                    self._transcripts.pop(
                        (project_id, session_id, handle), None)
                return f"Error: fanout worker construction failed: {e}"

            await self._fanout_registry.start_watchdog(group)

            # Spec 140 R3: concurrent first calls all miss the provider's
            # prefix cache (it is written only once a request is processed),
            # so workers 2..N start after worker 1's first token instead of
            # in the same instant. They share one model (one provider per
            # batch), which is what makes worker 1's prefix theirs too.
            briefs = [(fanout_task.handle, task["brief"])
                      for task, fanout_task in zip(tasks, fanout_tasks)]
            stagger = len(briefs) >= 2 and _same_model(adapters.values())
            first = briefs[:1] if stagger else briefs
            for handle, brief in first:
                await self._dispatch_async(
                    adapters[handle], project_id, handle, brief,
                    session_id=session_id,
                )
            if stagger:
                t = asyncio.create_task(
                    self._dispatch_fanout_rest(
                        project_id, session_id, group, adapters[briefs[0][0]],
                        [(adapters[h], h, b) for h, b in briefs[1:]],
                    ),
                    name=f"fanout-stagger-{fanout_id}",
                )
                self._fanout_stagger_tasks.add(t)
                t.add_done_callback(self._fanout_stagger_tasks.discard)

        ws = self._ws()
        if ws is not None:
            try:
                ws.broadcast(project_id, {
                    "type": "fanout.started",
                    "project_id": project_id,
                    "session_id": session_id,
                    "fanout_id": fanout_id,
                    "tasks": [
                        {
                            "handle": t.handle,
                            "label": t.label,
                            "session_uuid": t.session_uuid,
                        }
                        for t in fanout_tasks
                    ],
                })
            except Exception:
                logger.exception(
                    "failed to broadcast fanout.started for project=%s "
                    "fanout=%s", project_id, fanout_id,
                )

        labels = ", ".join(t.label for t in fanout_tasks)
        return (
            f"Fanout {fanout_id} dispatched: {len(fanout_tasks)} tasks — "
            f"{labels}. Results will arrive together when all tasks finish."
        )

    def _orbital_models_for(self, project_id: str) -> tuple[str, ...] | None:
        """The saved models an Orbital worker can run on in this project, or
        None when none resolves (keyless) or nothing is wired. Never raises."""
        resolver = self._orbital_worker_models
        if not callable(resolver):
            return None
        try:
            names = resolver(project_id)
        except Exception:  # noqa: BLE001 — unknown reads as "not offered"
            logger.warning("orbital worker models for %s could not be read",
                           project_id, exc_info=True)
            return None
        if names is None:
            return None
        return tuple(n for n in names if isinstance(n, str) and n)

    async def dispatch_orbital_worker(self, project_id: str, task: str, *,
                                      session_id: str, parent: str,
                                      model: str | None = None) -> str:
        """Batch 1214: the seat-holder ``parent`` hands ``task`` to Orbital's
        own agent. Starts ONE one-shot native worker (the worker fanout uses:
        same restricted tools, no dispatch or fanout of its own) and returns
        at once; several calls run in parallel.

        Its result reaches ``parent`` alone, as it lands, by spec 161's route:
        the dispatch carries ``initiator="worker:<parent>"``, so the
        lifecycle observer stamps ``suppress_wake`` on its marker and terminal
        rows (the Orbital loop never wakes) and hands the terminal to
        ``worker_terminal_hook`` (``AgentManager._deliver_worker_result``),
        which queues it behind a turn ``parent`` is still running. No fanout
        group: nothing joins.

        ``model`` names one of the user's saved credential cards
        (case-insensitive); None runs on what fanout workers get (the
        project's utility model, else its card, else the default card). The
        cap is ``MAX_CONCURRENT_SUBAGENTS`` live adapters in this session,
        the seat-holder included, as for every other spawn. Errors are
        ``"Error: ..."`` strings, never raises."""
        models = await asyncio.to_thread(self._orbital_models_for, project_id)
        if models is None:
            return ("Error: Orbital cannot run in this project: no model is set up "
                    "for it. Hand the task to another agent or tell the user.")
        card = None
        if model:
            card = next((m for m in models if m.casefold() == model.casefold()), None)
            if card is None:
                listed = ", ".join(f'"{m}"' for m in models)
                return (f"Error: there is no saved model named \"{model}\". Use one "
                        f"of: {listed}, or leave `model` out for the project's model.")
        if self._worker_deps_factory is None:
            return "Error: Orbital workers are not available (worker factory unwired)"
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        if sk in self._stopping:
            return "Error: project is shutting down, cannot start new agents"

        # The from-scratch deps build (no live Orbital loop in a pinned
        # session) reads the project's config and a key: off the loop, and
        # before the lock so a slow read never holds the session's lifecycle.
        try:
            deps = await asyncio.to_thread(
                self._worker_deps_factory, project_id, session_id,
                **({"card": card} if card else {}))
        except Exception as e:  # noqa: BLE001 — the model gets text, never a trace
            logger.warning("orbital worker deps for %s/%s failed", project_id,
                           session_id, exc_info=True)
            return f"Error: Orbital could not start a worker ({e})."

        import uuid as _uuid

        from agent_os.daemon_v2.native_worker import (
            NativeWorkerAdapter,
            make_worker_handle,
        )
        from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript

        handle = make_worker_handle(_uuid.uuid4().hex[:8], 0)
        # Round 2: the worker's activity (turn start/end, every tool call)
        # moves its own stall clock, exactly as for a fanout worker.
        from agent_os.daemon_v2.fanout import FanoutTask
        clock = FanoutTask(handle=handle, label="", brief="",
                           last_activity=time.monotonic())

        def _on_activity(_clock=clock) -> None:
            if _clock.status == "running":
                _clock.last_activity = time.monotonic()
        deps.on_activity = _on_activity
        initiator = f"{WORKER_INITIATOR_PREFIX}{parent}"
        model_name = getattr(deps.provider, "model", None) or card or ""
        label = next((ln.strip() for ln in task.splitlines() if ln.strip()), "")[:80]
        lock = self._get_lock(project_id, session_id=session_id)
        async with lock:
            current = len(self._adapters.get(sk, {}))
            if current >= MAX_CONCURRENT_SUBAGENTS:
                return (f"Error: {current} agents are already working in this chat, "
                        f"the limit is {MAX_CONCURRENT_SUBAGENTS}. Wait for a result "
                        f"before starting another Orbital worker.")
            try:
                # The memory folder is the management session's to write
                # (spec 013), exactly as for a fanout worker.
                adapter = NativeWorkerAdapter(
                    deps=deps, handle=handle, display_name=label or handle,
                    allowed_paths=None,
                    forbidden_paths=[ProjectPaths(deps.workspace).orbital_dir])
                transcript = SubAgentTranscript.open_for_handle(
                    deps.workspace, handle, fresh=True)
            except Exception as e:  # noqa: BLE001
                logger.exception("orbital worker construction failed for %s/%s",
                                 project_id, session_id)
                return f"Error: Orbital could not start a worker ({e})."
            self._transcripts[(project_id, session_id, handle)] = transcript
            self._adapters.setdefault(sk, {})[handle] = adapter
            if self._lifecycle_observer is not None:
                self._lifecycle_observer.set_dispatch_initiator(
                    project_id, handle, initiator, session_id=session_id)
            dispatch_id = f"{session_id}:{_uuid.uuid4().hex[:8]}"
            transcript.append_brief(handle, task, dispatch_id)
            # The card's marker first: the worker's result can never land
            # before the row that opens its card.
            if self._lifecycle_observer is not None:
                try:
                    await self._lifecycle_observer.on_message_routed(
                        project_id, handle, initiator=initiator,
                        message_preview=task[:100],
                        transcript_path=transcript.filepath,
                        session_id=session_id, dispatch_id=dispatch_id,
                        model=model_name or None, prompt=task)
                except Exception:
                    logger.exception("orbital worker marker failed for %s", handle)
            await self._dispatch_async(adapter, project_id, handle, task,
                                       session_id=session_id)
            self._watch_orbital_worker(project_id, session_id, handle, adapter, clock)
            bg = getattr(adapter, "_background_send_task", None)
            if bg is not None:
                bg.add_done_callback(
                    lambda _t, _a=adapter: self._schedule_orbital_reap(
                        project_id, session_id, handle, _a))
        logger.info("orbital worker %s started for %s in %s/%s on %s",
                    handle, parent, project_id, session_id, model_name or "?")
        on = f" on {model_name}" if model_name else ""
        return f"Started an Orbital worker ({handle}){on}."

    def _watch_orbital_worker(self, project_id: str, session_id: str, handle: str,
                              adapter, clock) -> None:
        """Round 2: run the fanout watchdog's clock (``fanout.watch_limits``)
        over one Orbital worker; a tripped limit cuts it off. The limits are
        read once, at start."""
        from agent_os.daemon_v2.fanout import watch_limits
        max_runtime_s = self.ORBITAL_WORKER_MAX_RUNTIME_S
        stall_s = self.ORBITAL_WORKER_STALL_S
        created_at = time.monotonic()
        key = (project_id, session_id, handle)

        async def _watch():
            try:
                reason = await watch_limits(
                    lambda: (clock,), created_at=created_at,
                    stall_after_s=stall_s, max_runtime_s=max_runtime_s,
                    done=lambda: clock.status != "running")
                if reason is not None:
                    await self._cut_off_orbital_worker(
                        project_id, session_id, handle, adapter, clock, reason,
                        stall_s if reason == "stalled" else max_runtime_s)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("orbital worker watchdog for %s failed", handle)
            finally:
                if self._orbital_watch.get(key, (None,))[0] is clock:
                    self._orbital_watch.pop(key, None)

        watcher = asyncio.get_running_loop().create_task(
            _watch(), name=f"orbital-watch-{handle}")
        self._orbital_watch[key] = (clock, watcher)

    def _end_orbital_watch(self, project_id: str, session_id: str, handle: str,
                           status: str) -> None:
        """The worker's one terminal is accounted for: stop its clock."""
        entry = self._orbital_watch.pop((project_id, session_id, handle), None)
        if entry is None:
            return
        clock, watcher = entry
        if clock.status != "running":
            # A cut-off is under way in the watcher itself (its stop ends
            # this send): it owns the report, so never cancel it mid-way.
            return
        clock.status = status
        if watcher is not asyncio.current_task() and not watcher.done():
            watcher.cancel()

    async def _cut_off_orbital_worker(self, project_id: str, session_id: str,
                                      handle: str, adapter, clock, reason: str,
                                      limit_s: float) -> None:
        """A limit tripped (``reason`` is ``stalled`` or ``max_runtime``): stop
        the worker, free its slot, and report its one terminal as an error
        that says why and carries its partial text. The report rides the
        ordinary ``on_error`` route, so the seat-holder is told through spec
        161's delivery and the card closes in its error state. A worker that
        already left the slate (a user stop, a session teardown) is left to
        whoever removed it."""
        if clock.status != "running":
            return
        sk = make_session_key(project_id, session_id)
        if self._adapters.get(sk, {}).get(handle) is not adapter:
            clock.status = "interrupted"
            return
        clock.status = "stalled"
        adapter._terminal_reported = True
        partial = ""
        reader = getattr(adapter, "partial_text", None)
        if callable(reader):
            partial = reader()
        text = orbital_cut_off_text(reason, limit_s, partial)
        transcript = self._transcripts.get((project_id, session_id, handle))
        path = transcript.filepath if transcript is not None else ""
        logger.warning("orbital worker %s in %s/%s cut off (%s after %ss)",
                       handle, project_id, session_id, reason, limit_s)
        try:
            await self.stop(project_id, handle, session_id=session_id)
        except Exception:
            logger.exception("stopping cut-off orbital worker %s failed", handle)
        # A tool that never returns is not interrupted by cancelling the
        # turn: end the send itself so nothing of the worker keeps running.
        bg = getattr(adapter, "_background_send_task", None)
        if isinstance(bg, asyncio.Task) and not bg.done():
            bg.cancel()
        if self._lifecycle_observer is not None:
            try:
                await self._lifecycle_observer.on_error(
                    project_id, handle, text, path, session_id=session_id)
            except Exception:
                logger.exception("reporting cut-off orbital worker %s failed", handle)

    def _schedule_orbital_reap(self, project_id: str, session_id: str,
                               handle: str, adapter) -> None:
        """A finished Orbital worker leaves the slate, so it holds no cap
        slot: its result was already delivered (the terminal fires inside the
        send task this follows). A user stop got there first: nothing to do."""
        self._end_orbital_watch(project_id, session_id, handle, "completed")

        async def _reap():
            if self._adapters.get(make_session_key(project_id, session_id), {}).get(
                    handle) is not adapter:
                return
            try:
                await self.stop(project_id, handle, session_id=session_id)
            except Exception:
                logger.exception("reaping orbital worker %s failed", handle)
        try:
            task = asyncio.get_running_loop().create_task(
                _reap(), name=f"orbital-reap-{handle}")
        except RuntimeError:
            return
        self._orbital_reap_tasks.add(task)
        task.add_done_callback(self._orbital_reap_tasks.discard)

    async def _dispatch_fanout_rest(self, project_id: str, session_id: str,
                                    group, lead, rest: list) -> None:
        """Start fanout workers 2..N once worker 1 (``lead``) has returned its
        first token, or its turn ended or it was stopped (both set the same
        event), or ``FANOUT_STAGGER_TIMEOUT_S`` passed. Never raises.

        A worker torn down while it waited (project stop, user stop) is not
        started: it is reported interrupted, exactly like a running worker
        that was stopped, so the join still resolves."""
        try:
            await asyncio.wait_for(lead.first_token.wait(),
                                   timeout=FANOUT_STAGGER_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.info(
                "fanout %s: worker 1 gave no first token within %.0fs; "
                "starting the rest", group.fanout_id, FANOUT_STAGGER_TIMEOUT_S)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("fanout %s: stagger wait failed", group.fanout_id)
        sk = make_session_key(project_id, session_id)
        lock = self._get_lock(project_id, session_id=session_id)
        skipped: list[str] = []
        async with lock:
            for adapter, handle, brief in rest:
                registered = self._adapters.get(sk, {}).get(handle) is adapter
                # ``_stopping``: a stop_all is tearing this session down
                # (it stops adapters one by one, and stopping worker 1 is
                # what woke us), so the not-yet-stopped rest stay unstarted.
                if (group.resolved or not registered or sk in self._stopping
                        or getattr(adapter, "_stop_requested", False)):
                    skipped.append(handle)
                    continue
                try:
                    await self._dispatch_async(
                        adapter, project_id, handle, brief,
                        session_id=session_id,
                    )
                except Exception:
                    logger.exception(
                        "fanout %s: dispatch of %s failed", group.fanout_id, handle)
                    skipped.append(handle)
        for handle in skipped:
            await self._report_unstarted_worker(project_id, session_id, handle)

    async def _report_unstarted_worker(self, project_id: str, session_id: str,
                                       handle: str) -> None:
        transcript = self._transcripts.get((project_id, session_id, handle))
        path = transcript.filepath if transcript is not None else ""
        try:
            if self._lifecycle_observer is not None:
                await self._lifecycle_observer.on_turn_interrupted(
                    project_id, handle, path, session_id=session_id)
            elif self._fanout_registry is not None:
                self._fanout_registry.absorb_terminal(
                    project_id, handle, session_id, kind="interrupted",
                    summary="", transcript_path=path)
        except Exception:
            logger.exception("fanout: reporting unstarted worker %s failed", handle)

    def _make_activity_callback(self, project_id: str, handle: str,
                                session_id: str):
        """Zero-arg closure bound to one worker handle, handed to that
        worker's ``WorkerDeps.on_activity`` (see ``dispatch_fanout``)."""
        def _on_activity() -> None:
            if self._fanout_registry is not None:
                self._fanout_registry.note_activity(
                    project_id, handle, session_id)
        return _on_activity

    async def _dispatch_async(self, adapter, project_id: str, handle: str, message: str,
                              *, session_id: str | None = None,
                              dispatch_id: str | None = None) -> None:
        """Dispatch message to adapter without blocking on response.

        For transports that support non-blocking dispatch (SDK with queue),
        writes to the adapter and returns. For blocking transports (Pipe, ACP)
        and legacy PTY paths, wraps the send in a background task.

        ``dispatch_id`` (TASK-dispatch-id-pairing, FIFO desync guard) is used
        ONLY by the blocking-transport branch below: its failure happens
        asynchronously inside a detached background task, so this function
        must clean up the queued id itself when that task fails before ever
        producing a response. The non-blocking (SDK) branch's failure is a
        synchronous raise straight out of this ``await`` — the caller
        (``send()``) wraps that call and does the equivalent cleanup there.
        """
        # Every prompt bound for a worker crosses here — immediate send, a
        # drained queue, fanout — so this is the one dispatch count.
        telemetry.emit("subagent_dispatched", {"agent": handle})
        transport = getattr(adapter, '_transport', None)

        if transport is not None and hasattr(transport, 'dispatch'):
            adapter._idle = False  # Reset idle on new task
            from agent_os.agent.transports.sdk_transport import prompt_uuid_for
            if dispatch_id and _is_sdk_transport(transport):
                # Spec 156 §5.4: the native prompt carries a uuid derived
                # from the dispatch id the marker records, so a fork can
                # find the cut in Claude Code's log by construction.
                await transport.dispatch(
                    message, prompt_uuid=prompt_uuid_for(dispatch_id))
            else:
                await transport.dispatch(message)
            return

        # Fallback: wrap send() in background task (covers PTY, Pipe, ACP)
        transcript = self._transcripts.get((project_id, session_id, handle))

        async def _background_send():
            from datetime import datetime, timezone
            # Fanout activity plumbing (Task 2, spec 009 §0.5-5): bump the
            # watchdog's last-activity clock at dispatch time. A no-op for
            # non-fanout handles (owner_group lookup misses) and when no
            # registry is wired yet. This is turn-START coverage from the
            # dispatch side; NativeWorkerAdapter's own on_activity callback
            # (wired by the spawner) covers turn-start/end from inside the
            # loop — belt-and-braces per the brief, not a duplicate bug.
            if self._fanout_registry is not None:
                try:
                    self._fanout_registry.note_activity(
                        project_id, handle, session_id)
                except Exception:
                    logger.exception(
                        "fanout note_activity raised for %s/%s",
                        project_id, handle,
                    )
            try:
                await adapter.send(message)
                boundary_noted = False
                # Pipe/ACP transports store the response in _last_response
                response = getattr(adapter, '_last_response', None)
                # Batch 1214 round 2: an Orbital worker cut off by its limits,
                # or stopped by the user, already had its one terminal
                # reported; the cancelled turn's "Error: task was
                # cancelled" is not a second result.
                if response and _terminal_reported(adapter):
                    response = None
                if response:
                    ts = datetime.now(timezone.utc).isoformat()
                    if transcript is not None:
                        transcript.append({
                            "source": handle,
                            "content": response,
                            "timestamp": ts,
                            "chunk_type": "response",
                        })
                    self._process_manager._ws.broadcast(project_id, {
                        "type": "chat.sub_agent_message",
                        "project_id": project_id,
                        "session_id": session_id,
                        "content": response,
                        "source": handle,
                        "timestamp": ts,
                    })
                    if self._lifecycle_observer and transcript is not None:
                        # Honest routing (TASK-honest-subagent-completion-
                        # reporting, fix 6): blocking transports surface
                        # failures as "Error:"-prefixed response strings
                        # (pipe timeout / non-zero exit, SDK send errors).
                        # Those are failures, not completion summaries.
                        #
                        # IMPORTANT (round-3 review): a NativeWorkerAdapter
                        # stopped via stop_all/user-stop ALSO produces an
                        # "Error: task was cancelled..." response (its
                        # AgentLoop.run() returns normally after
                        # cancel_turn(), and _read_final_response()'s
                        # exit_reason=="cancelled" fallback is "Error:"-
                        # prefixed) — that's a deliberate stop, not a
                        # failure, and must not be reported to the fanout
                        # join / management session as "broke". Route those
                        # to on_turn_interrupted instead. getattr defaults
                        # to False for adapters with no such flag (CLI
                        # adapters), so this is additive-only for them.
                        if response.startswith("Error") and getattr(
                                adapter, "_stop_requested", False):
                            await self._lifecycle_observer.on_turn_interrupted(
                                project_id, handle,
                                transcript.filepath,
                                session_id=session_id,
                            )
                        elif response.startswith("Error"):
                            await self._lifecycle_observer.on_error(
                                project_id, handle,
                                response[:500],
                                transcript.filepath,
                                session_id=session_id,
                            )
                        else:
                            await self._lifecycle_observer.on_completed(
                                project_id, handle,
                                summary=response if response else "(no output)",
                                transcript_path=transcript.filepath,
                                session_id=session_id,
                            )
                        # The turn is accounted for — a later clean teardown's
                        # stream-end must not re-report it (these transports
                        # never emit turn_complete).
                        self._process_manager.note_turn_closed(
                            project_id, handle, session_id=session_id)
                        boundary_noted = True
                # A blocking send returning is itself its genuine request /
                # response boundary, including an empty response.  Account
                # for it exactly once, then advance the execution FIFO.
                if not boundary_noted:
                    self._process_manager.note_turn_closed(
                        project_id, handle, session_id=session_id)
                await self._on_prompt_turn_closed(
                    project_id, handle, session_id=session_id,
                    cause="success",
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(
                    "_background_send failed for project=%s handle=%s",
                    project_id, handle, exc_info=True,
                )
                adapter._broken = True
                # FIFO desync guard (Important review finding,
                # TASK-dispatch-id-pairing): adapter.send() failed before a
                # response was ever produced, so note_turn_closed() above
                # never ran — no boundary will pop the id set_active_dispatch
                # enqueued for this dispatch. Left queued it would be handed
                # to the NEXT dispatch's boundary instead of its own.
                if dispatch_id:
                    self._process_manager.clear_dispatch(
                        project_id, handle, dispatch_id, session_id=session_id)
                if (self._lifecycle_observer is not None
                        and not _terminal_reported(adapter)):
                    try:
                        # on_failed injects into the management session (not
                        # just WS) so the dispatcher learns the task died —
                        # path (e) of the honest-reporting contract.
                        await self._lifecycle_observer.on_failed(
                            project_id, handle,
                            reason="background_send_exception",
                            session_id=session_id,
                        )
                    except Exception:
                        logger.exception(
                            "lifecycle_observer.on_failed raised for project=%s handle=%s",
                            project_id, handle,
                        )
                key = (project_id, self._resolve_session_id(session_id), handle)
                self._prompt_active.discard(key)
                dropped = self._prompt_queues.pop(key, None)
                # The on_failed above covers only the send that raised; the
                # prompts still waiting behind it are discarded here and are
                # the same silent-drop class as every other pop of this queue.
                await self._mark_queued_prompts_dropped(
                    dropped, project_id, handle, session_id=session_id,
                    why="a prior send failed before dispatch",
                )
                return

        adapter._background_send_task = asyncio.create_task(
            _background_send(),
            name=f"bgsend-{project_id}-{handle}",
        )
        adapter._background_send_task.add_done_callback(
            lambda t: self._on_bg_send_done(adapter, project_id, handle, t)
        )

    def _on_bg_send_done(self, adapter, project_id: str, handle: str, task: asyncio.Task) -> None:
        """Done-callback for the background send task.

        Clears the strong reference on the adapter and defensively marks the
        adapter broken if the task raised an exception that the inner handler
        somehow missed. Must not itself raise — it runs on the event loop
        during task finalization.
        """
        try:
            if task.cancelled():
                logger.debug(
                    "_background_send cancelled for project=%s handle=%s",
                    project_id, handle,
                )
            else:
                exc = task.exception()
                if exc is not None:
                    # Inner handler should already have set _broken. Defensive
                    # fallback in case the exception escaped the inner try.
                    adapter._broken = True
                    logger.error(
                        "_background_send task ended with exception for "
                        "project=%s handle=%s",
                        project_id, handle, exc_info=exc,
                    )
        except Exception:
            logger.exception(
                "_on_bg_send_done callback raised for project=%s handle=%s",
                project_id, handle,
            )
        finally:
            adapter._background_send_task = None

    async def stop(self, project_id: str, handle: str, *,
                   session_id: str | None = None) -> str:
        """Stop adapter with CONFIRMED death, then deregister the consumer.

        Piece 3 Part E: no path pops the adapter and walks away while the
        process may be alive — the old force-drop on timeout is what leaked
        a live process with a stale resume record (the double-attach
        precondition). The kill-to-confirmation runs in its OWN task and is
        shielded from caller cancellation: an impatient caller stops
        WAITING, never the KILL. The adapter slot is released only after
        the snapshotted process tree is verified dead; an unkillable tree
        keeps the slot (marked broken — dispatch refuses it) and logs
        loudly.

        ``session_id`` selects which session's adapter slate to stop in.
        """
        return (await self._stop(project_id, handle, session_id=session_id))[1]

    async def _stop(self, project_id: str, handle: str, *,
                    session_id: str | None = None) -> tuple[str, str]:
        """``stop``'s body: ``(outcome, message)``, the outcome being the
        teardown's (``stopped`` | ``not_running`` | ``unkillable``) or
        ``timeout`` when the kill was still going after the wait budget."""
        session_id = self._resolve_session_id(session_id)
        prompt_key = (project_id, session_id, handle)
        # A stop is also cancellation of work that has not reached the
        # provider yet.  Pending in-flight interactions are rejected by the
        # transport's stop() implementation so the original JSON-RPC request
        # cannot remain stranded.
        dropped = self._prompt_queues.pop(prompt_key, None)
        self._prompt_active.discard(prompt_key)
        self._permission_bypass_until.pop(prompt_key, None)
        # Mark before the kill, not after: the teardown below can exceed its
        # wait budget and return early, and these rows are the only record
        # that the queued messages existed at all.
        await self._mark_queued_prompts_dropped(
            dropped, project_id, handle, session_id=session_id,
            why="agent stopped before dispatch",
        )
        teardown = asyncio.create_task(
            self._kill_confirm_and_release(project_id, session_id, handle),
            name=f"teardown-{project_id}-{handle}",
        )
        self._gate.track_teardown(prompt_key, teardown)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(teardown), timeout=self.TEARDOWN_WAIT_BUDGET,
            )
        except asyncio.TimeoutError:
            logger.error(
                "stop: teardown of %s exceeded the %.0fs wait budget; the "
                "kill CONTINUES in the background until confirmed dead "
                "(adapter slot retained meanwhile — no force-drop)",
                handle, self.TEARDOWN_WAIT_BUDGET,
            )
            return "timeout", f"Stopping {handle} (kill continuing in background)"
        except asyncio.CancelledError:
            # Caller cancelled — the shielded teardown still runs to
            # completion on its own; never abandon a kill mid-flight.
            raise
        if result == "not_running":
            return result, f"Agent '{handle}' not running"
        # NOTE (shutdown-ordering coupling, TASK-honest-completion fix 4 /
        # trigger-fix piece 3): adapter.stop() inside the teardown cancels
        # the SDK bg task, whose finally pushes a turn_complete tagged
        # cause="stopped" that the still-alive consumer ingests during the
        # SIGTERM grace window. ProcessManager routes cause="stopped" to NO
        # lifecycle event — that tag is the only thing standing between a
        # clean reap and a phantom "[Sub-agent] completed". The consumer is
        # deregistered only AFTER the teardown completed.
        await self._process_manager.stop(
            project_id, handle, session_id=session_id,
        )
        if result == "unkillable":
            return result, (f"Stop FAILED for {handle}: process not confirmed dead; "
                            f"slot retained (broken)")
        return result, f"Stopped {handle}"

    @staticmethod
    def _snapshot_kill_targets(adapter) -> list:
        """psutil handles for the adapter's process tree, captured BEFORE
        adapter.stop() (which clears the transport's proc references)."""
        import psutil as _psutil
        roots = []
        transport = getattr(adapter, "_transport", None)
        proc = getattr(transport, "_proc", None)  # SDK: psutil.Process
        # Strict isinstance: partially-mocked adapters (tests) and foreign
        # transports must not feed non-psutil objects into the kill path.
        if isinstance(proc, _psutil.Process):
            roots.append(proc)
        for raw in (getattr(transport, "_process", None),
                    getattr(adapter, "_process", None)):
            pid = getattr(raw, "pid", None)
            if isinstance(pid, int):
                try:
                    roots.append(_psutil.Process(pid))
                except _psutil.Error:
                    pass
        victims = []
        for r in roots:
            victims.append(r)
            try:
                victims.extend(r.children(recursive=True))
            except Exception:
                pass
        return victims

    @staticmethod
    def _reap_stragglers(victims: list, grace_s: float) -> bool:
        """Blocking (run in a thread): escalate terminate→kill on whatever in
        ``victims`` is still alive and CONFIRM death. True iff all dead."""
        import psutil as _psutil
        if not victims:
            return True

        def _wait(procs: list) -> list:
            """Who is still alive after ``grace_s``. ``wait_procs`` raises
            ``AccessDenied`` on Windows for a process we may not open for
            waiting (seen mid-tool under a Codex worker, 2026-12-02); that
            must not abort the stop, so those are polled instead."""
            try:
                return _psutil.wait_procs(procs, timeout=grace_s)[1]
            except _psutil.Error:
                deadline = time.monotonic() + grace_s
                alive = [p for p in procs if process_alive(p)]
                while alive and time.monotonic() < deadline:
                    time.sleep(0.05)
                    alive = [p for p in alive if process_alive(p)]
                return alive

        alive = _wait(victims)
        for p in alive:
            try:
                p.terminate()
            except _psutil.Error:
                pass
        alive = _wait(alive)
        for p in alive:
            try:
                p.kill()
            except _psutil.Error:
                pass
        return not _wait(alive)

    async def _kill_confirm_and_release(self, project_id: str,
                                        session_id: str, handle: str) -> str:
        """The teardown body: kill → confirm → release-or-retain.

        Holds the per-session lifecycle lock across the whole sequence
        (invariant 7: a concurrent dispatch cannot open a turn mid-kill).
        Returns 'stopped' | 'unkillable' | 'not_running'.
        """
        sk = make_session_key(project_id, session_id)
        lock = self._get_lock(project_id, session_id=session_id)
        async with lock:
            adapters = self._adapters.get(sk, {})
            adapter = adapters.get(handle)
            if adapter is None:
                return "not_running"

            # Loud-loss accounting BEFORE the kill (Part E): live tracked
            # background work that this teardown will destroy.
            from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
            registry = getattr(self._process_manager, "background_work", None)
            doomed: list[str] = []
            if isinstance(registry, BackgroundWorkRegistry):
                doomed = registry.live_commands(project_id, session_id, handle)

            # With what an earlier stop could not confirm dead: that stop's
            # transport has forgotten its process.
            key = (project_id, session_id, handle)
            victims = [*self._snapshot_kill_targets(adapter),
                       *self._gate.undead.get(key, [])]
            self._gate.undead[key] = victims
            try:
                await asyncio.wait_for(
                    adapter.stop(), timeout=self.ADAPTER_STOP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "stop: adapter %s stop() exceeded %.0fs; escalating to "
                    "direct tree kill", handle, self.ADAPTER_STOP_TIMEOUT,
                )
            except Exception:
                logger.exception(
                    "stop: adapter %s stop() raised; escalating to direct "
                    "tree kill", handle,
                )
            confirmed = await asyncio.to_thread(
                self._reap_stragglers, victims, self.STOP_CONFIRM_GRACE,
            )
            if confirmed:
                del self._gate.undead[key]
                self._release_slot(project_id, session_id, handle, adapter)
            else:
                # NEVER pop-and-leak: keep the slot so the process stays
                # addressable; broken refuses reuse; Part F's backstop
                # protects resume.
                adapter._broken = True
                logger.error(
                    "stop: adapter %s NOT confirmed dead after escalation; "
                    "slot retained (broken) — pids may include %s",
                    handle,
                    [getattr(v, 'pid', '?') for v in victims][:8],
                )
                return "unkillable"

        # Outside the lock: loud loss reporting + resume-record note.
        if doomed:
            await self._report_background_loss(
                project_id, session_id, handle, doomed,
            )
        return "stopped"

    def _release_slot(self, project_id: str, session_id: str, handle: str,
                      adapter=None) -> None:
        """Free a worker's slot once its processes are confirmed dead.
        ``adapter``: the one that was stopped (``list_active`` may have
        cleared its slot meanwhile); default the slot's own."""
        sk = make_session_key(project_id, session_id)
        adapters = self._adapters.get(sk, {})
        held = adapters.pop(handle, None)
        adapter = adapter if adapter is not None else held
        if not adapters:
            self._adapters.pop(sk, None)
        self._revoke_dispatch_token(adapter)
        # The per-spawn composition dies with the spawn that read it.
        # Only once the process is CONFIRMED dead: an unkillable slot
        # keeps its file, and the spawn-time gc_stale sweeps it later.
        from agent_os.agents.composition import unlink_rendered
        unlink_rendered(getattr(adapter, "_rendered_config_path", None))
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        registry = getattr(self._process_manager, "background_work", None)
        if isinstance(registry, BackgroundWorkRegistry):
            registry.clear(project_id, session_id, handle)
        self._publish_status(project_id, session_id, handle)

    async def _report_background_loss(self, project_id: str, session_id: str,
                                      handle: str, commands: list[str]) -> None:
        """A teardown destroyed live background work — report LOUDLY (Part E):
        management-session event + WS broadcast + a note on the resume record
        so the next resume is briefed about the loss."""
        if self._lifecycle_observer is not None:
            try:
                await self._lifecycle_observer.on_background_work_lost(
                    project_id, handle, commands=commands,
                    session_id=session_id,
                )
            except Exception:
                logger.exception(
                    "on_background_work_lost raised for %s/%s",
                    project_id, handle,
                )
        # Flag the persisted thread record (cleared naturally by the next
        # completed turn's on_thread_update overwrite).
        try:
            resolver = self._session_resolver
            # Read off the loop (spec 101); the record write below stays on it.
            session = (await asyncio.to_thread(resolver, project_id, session_id)
                       if resolver else None)
            record = (session.get_sub_agent_thread(handle)
                      if session is not None else None)
            if session is not None and record and record.get("session_id"):
                session.set_sub_agent_thread(
                    handle,
                    session_id=record["session_id"],
                    model=record.get("model"),
                    background_loss=True,
                )
        except Exception:
            logger.exception(
                "failed to flag background loss on thread record for %s/%s",
                project_id, handle,
            )

    def _adapter_status(self, adapter, project_id: str, session_id: str,
                        handle: str) -> str:
        """Three-state status (Piece 3 Part A): 'running' (turn open),
        'background-running' (turn done but registered background work is
        live), 'idle' (turn done, nothing real underneath).

        Three-state applies ONLY to transports that declare
        ``supports_background_status`` (SDK claude-code) AND only when the
        registry's platform gate is open (the Windows liveness shape is
        unverified — degraded two-state there). Warm infrastructure (MCP
        servers, browsers) is never consulted: classification is by
        provenance records, not by any-live-child.
        """
        if not adapter.is_idle():
            return "running"
        return self._settled_status(adapter, project_id, session_id, handle)

    def _settled_status(self, adapter, project_id: str, session_id: str,
                        handle: str) -> str:
        """The status of a worker with no visible turn open:
        'background-running' or 'idle' (see ``_adapter_status``)."""
        transport = getattr(adapter, "_transport", None)
        if _transport_background_agents(transport):
            # Claude Code's own background agents, as the CLI reports them
            # (task_started → task_notification): not a process-tree read,
            # so no platform gate.
            return "background-running"
        if transport is not None and getattr(
                transport, "supports_background_status", False):
            from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
            registry = getattr(self._process_manager, "background_work", None)
            if (isinstance(registry, BackgroundWorkRegistry)
                    and registry.three_state_supported
                    and registry.has_live(project_id, session_id, handle)):
                return "background-running"
        return "idle"

    def _published_status(self, adapter, project_id: str, session_id: str,
                          handle: str) -> tuple[str, bool]:
        """``(status, awaiting_approval)`` as every user-facing surface
        shows it: ``_adapter_status``, except that a hidden daemon turn (the
        pinned worker's memory record turn) reads as the status the worker
        had without it. The daemon's own busy logic (prompt slot, queue,
        steer, updater) keeps reading the real state. A hidden turn that
        stops on an approval does show: the user has to answer it. So does a
        request still open after its turn ended (a background agent of the
        worker asked): it reads running + awaiting until answered."""
        if self._awaiting_approval(adapter, project_id, session_id, handle):
            return "running", True
        status = self._adapter_status(adapter, project_id, session_id, handle)
        if (status == "running"
                and self._hidden_turn_running(project_id, session_id, handle)):
            status = self._settled_status(adapter, project_id, session_id, handle)
        return status, False

    def background_commands(self, project_id: str, session_id: str,
                            handle: str) -> list[str]:
        """What runs in the background under a worker, for the status chip
        and its stop dialog: its registered background shells, then the
        descriptions of Claude Code's own background jobs (a shell the
        registry already lists, matched by its Bash call, is not repeated)."""
        return [text for _call, text in self._background_work(
            project_id, session_id, handle)]

    def background_uncarded(self, project_id: str, session_id: str,
                            handle: str) -> int:
        """How much of ``background_commands`` no running own agent's card
        shows (spec 241): the agents that have none and the shells outside a
        running one. The chat hides the Background status at 0."""
        shown = self._process_manager.own_agent_calls(project_id, session_id, handle)
        return sum(1 for call, _text in self._background_work(
            project_id, session_id, handle) if call not in shown)

    def own_agents_running(self) -> set[str]:
        """The dispatch ids of the worker-started agents running now."""
        return self._process_manager.own_agents_running()

    async def stop_own_agent(self, project_id: str, handle: str, *,
                             session_id: str | None = None) -> dict:
        """Stop one agent a worker started itself (``<worker>:<task id>``,
        spec 241). Only that agent: the worker and its other agents go on.
        Raises when the worker's CLI refuses or does not answer."""
        session_id = self._resolve_session_id(session_id)
        worker, task_id = handle.split(":", 1)
        adapter = self._adapters.get(
            make_session_key(project_id, session_id), {}).get(worker)
        stop = getattr(getattr(adapter, "_transport", None), "stop_own_agent", None)
        stopped = stop is not None and await stop(task_id)
        return {"handle": handle, "status": "stopped" if stopped else "not_running"}

    def _background_work(self, project_id: str, session_id: str,
                         handle: str) -> list[tuple[str | None, str]]:
        """``(tool call id, text)`` of each item in ``background_commands``."""
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        work: list[tuple[str | None, str]] = []
        listed: set[str] = set()
        registry = getattr(self._process_manager, "background_work", None)
        if isinstance(registry, BackgroundWorkRegistry):
            # A registry shell is always the worker's own call.
            work.extend((None, c) for c in registry.live_commands(
                project_id, session_id, handle))
            listed = registry.live_tool_use_ids(project_id, session_id, handle)
        adapter = self._adapters.get(
            make_session_key(project_id, session_id), {}).get(handle)
        transport = getattr(adapter, "_transport", None)
        jobs = getattr(transport, "background_jobs", None)
        if isinstance(jobs, list):
            work.extend((tool_id, desc) for tool_id, desc in jobs
                        if isinstance(desc, str) and not (tool_id and tool_id in listed))
        else:
            work.extend((None, text) for text in _transport_background_agents(transport))
        return work

    def _awaiting_approval(self, adapter, project_id: str, session_id: str,
                           handle: str) -> bool:
        """The worker waits on a permission prompt the user has to answer. A
        request the 10-minute "approve all" bypass is about to answer, or one
        already answered (a done future), is not waiting. An idle worker can
        still wait: its background agent asked and the main turn ended. Only
        a future counts there, because the asker withdraws it; Codex's plain
        records are not withdrawn, so on an idle worker they are leftovers."""
        key = (project_id, session_id, handle)
        if any(e["key"] == key and not e["future"].done()
               for e in self._connector_waits().values()):
            return True
        if any(entry["key"] == key
               and self._open_user_question(iid, entry) is not None
               for iid, entry in self._user_question_entries()):
            return True
        transport = getattr(adapter, "_transport", None)
        pending = getattr(transport, "_pending_approvals", None)
        if not isinstance(pending, dict) or not pending:
            return False
        if self._permission_bypass_until.get(
                (project_id, session_id, handle), 0.0) > time.monotonic():
            return False
        idle = adapter.is_idle()
        return any(
            not v.done() if isinstance(v, asyncio.Future) else not idle
            for v in pending.values()
        )

    def _wire_status(self, adapter, project_id: str, session_id: str,
                     handle: str) -> None:
        """Hand a newly registered adapter (and its transport) the listener
        that pushes its status, then push the first one."""
        def _listener() -> None:
            self._publish_status(project_id, session_id, handle,
                                 adapter=adapter)
        try:
            adapter._on_status_change = _listener
            transport = getattr(adapter, "_transport", None)
            if transport is not None and callable(
                    getattr(transport, "set_status_listener", None)):
                transport.set_status_listener(_listener)
        except Exception:
            logger.debug("status listener wiring failed for %s", handle,
                         exc_info=True)
        self._publish_status(project_id, session_id, handle, adapter=adapter)

    def _on_background_work_change(self, project_id: str, session_id: str,
                                   handle: str) -> None:
        if session_id:  # the consumer keys sessionless work under ""
            self._publish_status(project_id, session_id, handle)

    def _publish_status(self, project_id: str, session_id: str | None,
                        handle: str, *, adapter=None) -> None:
        """The one place a worker's status is pushed: compute it, broadcast
        ``sub_agent.status`` when it differs from the last one sent for
        (project, session, handle). Called at every transition — the adapter
        flags (dispatch, turn_complete, a self-initiated turn), its stream
        ending, a permission request opening or closing, background work
        going live or ending, stop and eviction. Transport-agnostic: it reads
        only ``is_alive()`` / ``is_idle()`` / ``_pending_approvals`` and the
        background registry.

        ``status`` is ``running`` | ``background-running`` | ``idle`` |
        ``stopped`` (the worker left the session: the chip goes).
        ``awaiting_approval`` rides alongside ``running``.

        ``adapter`` names the notifying instance: a listener of an adapter
        the slot no longer holds (a replaced or released one) reports
        ``stopped`` only when the slot is empty, never over its successor.
        Never raises — it runs inside property setters and transports.
        """
        try:
            if handle.startswith("worker:"):
                return  # fanout workers have their own surface (FanoutCard)
            session_id = self._resolve_session_id(session_id)
            current = self._adapters.get(
                make_session_key(project_id, session_id), {}).get(handle)
            if adapter is not None and current is not None \
                    and current is not adapter:
                return
            mode = None
            if current is None or not current.is_alive():
                status, awaiting, commands, name = "stopped", False, [], handle
                uncarded = 0
            else:
                mode = getattr(getattr(current, "_transport", None), "permission_mode", None)
                mode = mode if isinstance(mode, str) and mode else None
                status, awaiting = self._published_status(
                    current, project_id, session_id, handle)
                commands = (self.background_commands(
                    project_id, session_id, handle)
                    if status == "background-running" else [])
                uncarded = (self.background_uncarded(project_id, session_id, handle)
                            if commands else 0)
                name = getattr(current, "display_name", handle)
            key = (project_id, session_id, handle)
            if key in getattr(self, "_quiet_respawn", ()):
                # Spec 184: a takeover rebuild is between the old process and
                # its successor; the chip stays as it was
                # (``_takeover_rebuild`` publishes once it is over).
                return
            # Spec 222 §5.6: the worker's turn start, kept while it works
            # (also through an approval wait and its background work).
            self._note_turn_state(key, status)
            snapshot = (status, awaiting, tuple(commands), name, mode, uncarded)
            if self._last_status.get(key) == snapshot:
                return
            if status == "stopped" and key not in self._last_status:
                return  # never announced, nothing to take back
            self._last_status[key] = snapshot
            if status == "stopped":
                # Keep no memory of a gone worker; a respawn announces itself.
                self._last_status.pop(key, None)
            ws = self._ws()
            if ws is None:
                return
            ws.broadcast(project_id, {
                "type": "sub_agent.status",
                "project_id": project_id,
                "session_id": session_id,
                "handle": handle,
                "display_name": name,
                "status": status,
                "awaiting_approval": awaiting,
                "background_commands": list(commands),
                # Spec 241 (additive): how many of them no running card shows.
                "background_uncarded": uncarded,
                # The worker's own permission mode as it reports it
                # (additive; the composer pill follows it).
                "permission_mode": mode,
            })
        except Exception:
            logger.exception("sub_agent.status publish failed for %s/%s",
                             project_id, handle)

    def status(self, project_id: str, handle: str, *,
               session_id: str | None = None) -> str:
        """Return 'running' | 'background-running' | 'idle' | 'stopped' | 'unknown'."""
        session_id = self._resolve_session_id(session_id)
        adapters = self._adapters.get(make_session_key(project_id, session_id), {})
        adapter = adapters.get(handle)
        if adapter is None:
            return "unknown"
        if not adapter.is_alive():
            return "stopped"
        return self._adapter_status(adapter, project_id, session_id, handle)

    def get_pending_sub_agent_approval(self, project_id: str, *,
                                       session_id: str | None = None) -> dict | None:
        """Return the first pending sub-agent approval for a session, or None.

        Used by the REST recovery endpoint so clients can fetch sub-agent
        approval card data when they miss the WebSocket event.

        No ``session_id`` means a chat that has no session yet: it owns no
        approval, so the answer is None (never raises). It must not widen to
        the project: sessions run in parallel, and another chat's card shown
        there cannot be answered from there.
        """
        if not session_id:
            return None
        connector = self._pending_connector_approval(project_id, session_id)
        if connector is not None:
            return connector
        for interaction_id, entry in self._user_question_entries():
            pid, sid, _handle = entry["key"]
            if pid != project_id or sid != session_id:
                continue
            if self._open_user_question(interaction_id, entry) is not None:
                return {k: v for k, v in entry["card"].items()
                        if k not in ("type", "project_id")}
        adapters = self._adapters.get(make_session_key(project_id, session_id), {})
        for handle, adapter in adapters.items():
            transport = getattr(adapter, '_transport', None)
            if transport is None:
                continue
            pending = getattr(transport, '_pending_approvals', {})
            if not pending:
                continue
            # Get metadata from _pending_approval_data if available
            approval_data = getattr(transport, '_pending_approval_data', {})
            for request_id in pending:
                data = approval_data.get(request_id, {})
                raw_tool_args = data.get("tool_input", {})
                tool_args = (
                    dict(raw_tool_args)
                    if isinstance(raw_tool_args, dict)
                    else {"input": raw_tool_args}
                )
                if data.get("options"):
                    tool_args["permission_options"] = data["options"]
                return {
                    "tool_call_id": data.get("request_id", request_id),
                    "tool_name": data.get("tool_name", ""),
                    "tool_args": tool_args,
                    "what": f"Sub-agent {handle} requests approval: {data.get('tool_name', 'unknown')}",
                    "source": handle,
                }
        return None

    async def _on_permission_request(
        self, project_id: str, handle: str, request_id: str, *,
        session_id: str | None = None, metadata: dict | None = None,
    ) -> bool:
        """Auto-resolve a request covered by Orbital's temporary bypass.

        Returns True when ProcessManager should suppress the permission card.
        A provider's ordinary ``auto`` mode normally resolves before emitting
        an event; this callback is the ask-mode, 10-minute bypass backstop.
        """
        session_id = self._resolve_session_id(session_id)
        key = (project_id, session_id, handle)
        if self._permission_bypass_until.get(key, 0.0) <= time.monotonic():
            self._permission_bypass_until.pop(key, None)
            # The card goes up: the worker waits on the user (also when the
            # bypass lapsed between the request opening and reaching here).
            self._publish_status(project_id, session_id, handle)
            return False
        return await self.resolve_sub_agent_approval(
            project_id, request_id, approved=True, session_id=session_id,
        )

    async def resolve_sub_agent_approval(self, project_id: str, tool_call_id: str,
                                         approved: bool, *,
                                         session_id: str | None = None,
                                         decision: str | None = None,
                                         reply_text: str | None = None,
                                         approve_all: bool = False,
                                         response_payload: str | None = None,
                                         answers: dict | None = None,
                                         feedback: str | None = None) -> bool:
        """Try to resolve a permission request on any sub-agent transport.

        Returns True if the approval was routed to a sub-agent, False if not found.

        Unlike ``start``/``send``/``stop`` (which act on one named session and so
        require a session_id), approval routing is a *lookup by tool_call_id*: the
        REST approve/deny endpoints may not know which session owns the pending
        request. So ``session_id`` is optional here — when omitted (None), every
        adapter slate in the project is scanned. The tool_call_id is globally
        unique, so a project-wide scan is unambiguous. This is the one sub-agent
        path that legitimately tolerates None (seam 3 / D1: no "default" sentinel —
        a None search just widens to all sessions, it does not route to a phantom).

        Optional ``decision`` passes a richer provider vocabulary string (e.g.
        ``"cancel"`` to end the turn as ``interrupted``) to transports that
        implement ``respond_to_permission_decision``.  When ``decision`` is None
        the legacy boolean ``respond_to_permission`` path is used unchanged.
        ``reply_text`` is forwarded only to transports whose permission
        surface accepts guidance (ACP itself currently does not). ``approve_all`` activates Orbital's existing
        ten-minute, in-memory bypass; it is deliberately not translated into
        a provider-persistent ``allow_always`` grant.

        A worker's connector write (``request_connector_approval``) is
        answered here too, by the same id. ``feedback`` (what to change
        first) reaches only a worker's new request to a person.

        Spec 195: so is a question the user answers (a pinned or
        worker-dispatched turn asked it; ``LifecycleObserver`` put its card
        up): ``reply_text`` is the typed answer, ``response_payload`` a chosen
        option id, a deny cancels it. It goes through
        ``respond_to_interaction``, the call Orbital's own respond makes. A
        question already answered is not found (False: the route's 404).
        """
        question = self._observer_user_question(tool_call_id)
        if question is not None:
            pid, sid, handle = question["key"]
            if pid != project_id or (session_id is not None and sid != session_id):
                return False
            if self._open_user_question(tool_call_id, question) is None:
                return False
            # Answer first: an answer that leaves a required field empty
            # raises (the route's 400) and the card stays open, reload too.
            answered = await self.respond_to_interaction(
                pid, handle, tool_call_id, session_id=sid,
                text=(reply_text or None) if approved else None,
                selection=(response_payload or None) if approved else None,
                **({} if approved else {"accepted": False}),
                **({"answers": answers} if approved and answers is not None else {}),
            )
            self._lifecycle_observer.forget_user_question(tool_call_id)
            adapter = self._adapters.get(make_session_key(pid, sid), {}).get(handle)
            listener = getattr(adapter, "_on_status_change", None)
            if callable(listener):
                listener()
            return bool(answered)
        entry = self._connector_waits().get(tool_call_id)
        if entry is not None:
            pid, sid, handle = entry["key"]
            if pid != project_id or (session_id is not None and sid != session_id):
                return False
            if approve_all and approved:
                self._permission_bypass_until[entry["key"]] = time.monotonic() + 600.0
            if entry["future"].done():
                return False
            if feedback and not approved and self.is_worker_person_card(tool_call_id):
                entry["feedback"] = feedback
            entry["future"].set_result(bool(approved))
            return True
        if session_id is None:
            slates = [
                adapters for (pid, _sid), adapters in self._adapters.items()
                if pid == project_id
            ]
        else:
            slates = [self._adapters.get(make_session_key(project_id, session_id), {})]
        for adapters in slates:
            for handle, adapter in adapters.items():
                transport = getattr(adapter, '_transport', None)
                if transport is not None and hasattr(transport, 'respond_to_permission'):
                    # Check if this transport has the pending approval
                    pending = getattr(transport, '_pending_approvals', {})
                    if tool_call_id in pending:
                        if approve_all and approved:
                            if session_id is None:
                                # Locate the concrete owning slate for the
                                # project-wide lookup case.
                                owning_sid = next(
                                    (sid for (pid, sid), slate in self._adapters.items()
                                     if pid == project_id and adapter in slate.values()),
                                    None,
                                )
                            else:
                                owning_sid = session_id
                            if owning_sid is not None:
                                self._permission_bypass_until[
                                    (project_id, owning_sid, handle)
                                ] = time.monotonic() + 600.0

                        # Check the advertised surface, not just getattr():
                        # MagicMock fabricates arbitrary attributes and would
                        # otherwise look like it implements this optional API.
                        rich = (
                            getattr(transport, "respond_to_permission_response", None)
                            if "respond_to_permission_response" in dir(transport)
                            else None
                        )
                        if rich is not None:
                            await rich(
                                tool_call_id,
                                approved=approved,
                                reply_text=reply_text,
                                # Temporary duration is explicit so a
                                # transport cannot mistake it for permanent
                                # provider authorization.
                                temporary_allow_s=600 if approve_all and approved else None,
                                decision=decision,
                            )
                        elif decision is not None and hasattr(
                                transport, "respond_to_permission_decision"):
                            # Richer codex vocabulary: "cancel" ends the turn
                            # `interrupted` (Deny & stop); "decline" lets it
                            # continue. Transports without the method (SDK)
                            # fall back to the boolean wire.
                            await transport.respond_to_permission_decision(
                                tool_call_id, decision)
                        else:
                            await transport.respond_to_permission(
                                tool_call_id, approved)
                        # Answered: no longer waiting on the user (the
                        # transports push this too; dedup keeps it one).
                        listener = getattr(adapter, "_on_status_change", None)
                        if callable(listener):
                            listener()
                        return True
        return False

    async def stop_all(self, project_id: str, *,
                       session_id: str | None = None) -> list[str]:
        """Stop all sub-agent adapters for a session. Returns the handles
        whose teardown was NOT confirmed (still being killed, unkillable, or
        the stop raised); ``list_active`` cannot say, as it drops a worker
        whose main process is gone while its teardown is still going.

        ``session_id`` selects which session's adapter slate to drain;
        defaults to ``DEFAULT_SESSION_ID``. Other sessions in the same
        project are unaffected.
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        self._stopping.add(sk)
        unconfirmed: list[str] = []
        try:
            lock = self._get_lock(project_id, session_id=session_id)
            async with lock:
                # With the agents whose messages an update holds: no worker
                # runs, but the messages must not go out after this.
                handles = [*self._adapters.get(sk, {}),
                           *(h for (pid, sid, h) in self._prompt_queues
                             if (pid, sid) == (project_id, session_id)
                             and h not in self._adapters.get(sk, {}))]
            for handle in handles:
                try:
                    outcome, _ = await self._stop(project_id, handle, session_id=session_id)
                    if outcome not in ("stopped", "not_running"):
                        unconfirmed.append(handle)
                except Exception as e:
                    logger.warning("Failed to stop sub-agent %s: %s", handle, e)
                    unconfirmed.append(handle)
            return unconfirmed
        finally:
            self._stopping.discard(sk)
            self._lifecycle_locks.pop(sk, None)

    def snapshot_worker_procs(self) -> list:
        """psutil handles for the process trees of every registered adapter.
        Take it before any stop: ``adapter.stop()`` clears the transports'
        process references."""
        procs: list = []
        for slate in list(self._adapters.values()):
            for adapter in list(slate.values()):
                try:
                    procs.extend(self._snapshot_kill_targets(adapter))
                except Exception:
                    logger.warning("shutdown: could not snapshot a worker's processes",
                                   exc_info=True)
        return procs

    async def shutdown(self, timeout: float, *, procs: list | None = None) -> None:
        """Daemon exit: stop every registered worker, then confirm no process
        of theirs is left. ``procs`` is a snapshot taken earlier (before the
        caller's own stops); None takes one now.

        The graceful stops run under ``timeout``. Their shielded kills die
        with the event loop once the daemon returns, so a mid-turn CLI whose
        graceful stop overran would outlive the daemon with parent 1 (1109
        keyless smoke): whatever in the snapshot is still alive is then
        terminated, killed and confirmed here."""
        if procs is None:
            procs = self.snapshot_worker_procs()
        sessions = list({*self._adapters, *(make_session_key(pid, sid)
                                            for pid, sid, _ in self._prompt_queues)})
        if sessions:
            logger.info("SubAgentManager shutdown: stopping workers in %d session(s)",
                        len(sessions))
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(self.stop_all(pid, session_id=sid)
                                     for pid, sid in sessions),
                                   return_exceptions=True),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("SubAgentManager shutdown: worker stop timed out after "
                               "%.1fs; killing what is left", timeout)
        alive = []
        for p in procs:
            try:
                if p.is_running():
                    alive.append(p)
            except Exception:
                pass
        if not alive:
            return
        logger.warning("SubAgentManager shutdown: %d worker process(es) still alive; "
                       "killing", len(alive))
        try:
            dead = await asyncio.to_thread(self._reap_stragglers, alive,
                                           self.STOP_CONFIRM_GRACE)
        except Exception:
            logger.exception("SubAgentManager shutdown: worker kill raised")
            return
        if not dead:
            logger.error("SubAgentManager shutdown: a worker process survived the kill")

    def list_active(self, project_id: str, *,
                    session_id: str | None = None,
                    published: bool = False) -> list[dict]:
        """Return [{'handle', 'display_name', 'status'}, ...] for a session.

        ``published=True`` reports each status as the user sees it
        (``_published_status``: a hidden memory record turn is not
        running); the default is the daemon's own, real view.

        Lazily evicts dead adapters: an adapter is otherwise removed only by
        ``stop()``, so a sub-agent process that exits on its own would leave a
        stale entry forever (REPORT-is-idle-and-adapter-lifecycle.md Q6).
        ``is_alive()==False`` means the process is gone, so the entry is popped
        as we scan; an emptied SessionKey bucket is dropped too.
        """
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        adapters = self._adapters.get(sk, {})
        result = []
        dead: list[str] = []
        for handle, adapter in adapters.items():
            if adapter.is_alive():
                status = (self._published_status(
                    adapter, project_id, session_id, handle)[0] if published
                    else self._adapter_status(adapter, project_id, session_id, handle))
                result.append({
                    "handle": handle,
                    "display_name": getattr(adapter, "display_name", handle),
                    "status": status,
                    # Additive (an older SPA ignores it and still reads
                    # ``running``): the open turn waits on the user.
                    "awaiting_approval": self._awaiting_approval(
                        adapter, project_id, session_id, handle),
                    "permission_mode": self.live_permission_mode(
                        project_id, session_id, handle),
                })
            else:
                dead.append(handle)
        if not published:
            # Spec 232: a message held by an update is work in flight for the
            # daemon (Orbital's turn ended to wait for it). The user sees the
            # message waiting, not a running agent.
            for (pid, sid, handle) in {*self._prompt_queues, *self._gate.releasing}:
                if ((pid, sid) == (project_id, session_id) and handle not in adapters
                        and self._gate.holds((pid, sid, handle))):
                    result.append({"handle": handle, "display_name": handle,
                                   "status": "running", "awaiting_approval": False,
                                   "permission_mode": None})
        for handle in dead:
            adapter = adapters.pop(handle, None)
            key = (project_id, session_id, handle)
            # A dead reader reads not-alive before its CLI has been killed
            # (spec 098): an update must not start under that process.
            left = [p for p in self._snapshot_kill_targets(adapter) if process_alive(p)]
            if left and key not in self._gate.teardowns:
                self._gate.undead[key] = left
            self._revoke_dispatch_token(adapter)
            logger.debug("cleaned stale adapter %s for %s", handle, sk)
        if not adapters:
            self._adapters.pop(sk, None)
        for handle in dead:
            self._publish_status(project_id, session_id, handle)
        return result

    def live_transports(self):
        """Yield every live adapter's transport, across all projects and
        sessions. Spec 099: a codex quota read reuses a live connection
        instead of spawning a short-lived app-server."""
        for adapters in list(self._adapters.values()):
            for adapter in list(adapters.values()):
                transport = getattr(adapter, "_transport", None)
                if transport is not None and adapter.is_alive():
                    yield transport

    def running_session_ids(self, project_id: str, *,
                            published: bool = False) -> set[str]:
        """Session ids (the F1 id the sessions list exposes as ``session_id``)
        with work in flight: a worker has an open turn (spec 102) or a
        background job is running (spec 147). Display only; the manager's status
        and the slot don't read it.

        The per-session form of ``has_running_sub_agents``: the session-list
        row glyph lights for a pinned run the same way the project dot does.
        ``background-running`` counts too (spec 147 Phase 2): a worker whose
        turn ended with a background shell still alive keeps its session
        Active. Dead adapters are evicted on the way via ``list_active``.
        Mutates ``_adapters`` through that eviction — call it on the event
        loop, never from a worker thread.

        ``published=True`` is the user's view (the session-row glyph, the
        project dot, the Workbench): a hidden memory record turn does not
        count. Internal callers keep the default, real view.
        """
        session_ids = [sid for (pid, sid) in self._adapters if pid == project_id]
        running = {
            sid
            for sid in session_ids
            if any(entry["status"] in ("running", "background-running")
                   for entry in self.list_active(project_id, session_id=sid,
                                                 published=published))
        }
        registry = getattr(self, "_job_registry", None)
        if registry is not None:
            running.update(
                job["session_id"] for job in registry.list_jobs(project_id)
                if job["state"] == "running" and job["session_id"]
            )
        return running

    # ── Spec 222: what a session needs, for the list rows ─────────────

    def _turn_starts_map(self) -> dict:
        # Test doubles built without __init__ get theirs on first use.
        return self.__dict__.setdefault("_turn_started_at", {})

    def _note_turn_state(self, key: tuple, status: str) -> None:
        """Record when a worker's turn began (the first published status
        that works), drop it when the worker rests or leaves."""
        starts = self._turn_starts_map()
        if status in ("running", "background-running"):
            if key not in starts:
                starts[key] = datetime.now(timezone.utc).isoformat()
        elif starts.pop(key, None) is not None:
            # Also after a turn the CLI ran on its own (a background job's report).
            self._note_worker_activity(key[0], key[1])

    def turn_starts(self, project_id: str) -> dict[str, str]:
        """``{session_id: ISO}``: the earliest open worker turn per session."""
        out: dict[str, str] = {}
        for (pid, sid, _handle), at in self._turn_starts_map().items():
            if pid != project_id or not sid:
                continue
            if sid not in out or at < out[sid]:
                out[sid] = at
        return out

    def user_waits(self, project_id: str) -> dict[str, dict]:
        """``{session_id: card}`` for each session where a worker waits on
        the user: a permission prompt, a question the user answers
        (spec 195) or a connector write. ``card`` is what
        ``get_pending_sub_agent_approval`` returns for the approval card.
        Read live from the pending structures; call on the event loop."""
        out: dict[str, dict] = {}
        for (pid, sid), adapters in list(self._adapters.items()):
            if pid != project_id or sid in out:
                continue
            for handle, adapter in list(adapters.items()):
                try:
                    if not adapter.is_alive():
                        continue
                    if not self._awaiting_approval(adapter, pid, sid, handle):
                        continue
                    card = self.get_pending_sub_agent_approval(pid, session_id=sid)
                except Exception:  # noqa: BLE001 — display data
                    logger.debug("user_waits: %s/%s failed", sid, handle, exc_info=True)
                    continue
                if card is not None:
                    out[sid] = {**card, "source": card.get("source") or handle}
                    break
        return out

    def has_running_sub_agents(self, project_id: str, *,
                               published: bool = False) -> bool:
        """True iff ANY session of the project has work in flight: a worker's
        open turn or a running background job (spec 147).

        The project-list dot's signal for work no management turn brackets —
        a pinned dispatch, a queue item assigned to a worker (spec 095).
        Delegates to ``running_session_ids`` so the project dot and the
        session rows can never disagree.
        """
        return bool(self.running_session_ids(project_id, published=published))

    # User-facing honesty: what the stop button can and cannot reach
    # (Piece 3 Part D; accepted limitation per
    # REPORT-piece3-child-classification.md — raw `&`-detached work
    # reparents away from the tree and equally escapes the reap kill).
    RAW_DETACH_WARNING = (
        "Stopping cancels the agent's current turn and terminates its "
        "tracked background work. Work the agent detached via a raw shell "
        "'&'/'nohup' runs outside the agent's process tree and cannot be "
        "guaranteed stopped."
    )

    async def stop_for_user(self, project_id: str, handle: str, *,
                            session_id: str | None = None) -> dict:
        """User stop button (Piece 3 Part D): cancel the open turn, terminate
        the agent's TRACKED background work (confirmed), stop the adapter
        (tree kill), and report honestly what was terminated and what the
        mechanism cannot reach."""
        session_id = self._resolve_session_id(session_id)
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        registry = getattr(self._process_manager, "background_work", None)
        terminated: list[str] = []
        if isinstance(registry, BackgroundWorkRegistry):
            try:
                terminated = await registry.terminate_all(
                    project_id, session_id, handle,
                )
            except Exception:
                logger.exception(
                    "stop_for_user: background-work termination raised for "
                    "%s/%s/%s", project_id, session_id, handle,
                )
        # Batch 1214 round 2: an Orbital worker's one terminal is the
        # "stopped by user" below, as for a CLI child; its cancelled turn
        # ending is not reported again, and its clock stops.
        if (project_id, session_id, handle) in self._orbital_watch:
            adapter = self._adapters.get(
                make_session_key(project_id, session_id), {}).get(handle)
            if adapter is not None:
                adapter._terminal_reported = True
            self._end_orbital_watch(project_id, session_id, handle, "interrupted")
        # stop() cancels the in-flight send (the open turn) and tears the
        # process tree down; Part E hardens it to confirmed-death.
        stop_result = await self.stop(project_id, handle, session_id=session_id)
        if self._lifecycle_observer is not None:
            try:
                await self._lifecycle_observer.on_user_stopped(
                    project_id, handle,
                    terminated=terminated, session_id=session_id,
                )
            except Exception:
                logger.exception("on_user_stopped raised for %s/%s",
                                 project_id, handle)
        return {
            "handle": handle,
            "status": "stopped",
            "stop_result": stop_result,
            "background_terminated": terminated,
            "warning": self.RAW_DETACH_WARNING,
        }

    def seconds_since_background_activity(self, project_id: str, *,
                                          session_id: str | None = None) -> float | None:
        """Seconds since the most recent registered background-work activity
        across this session's sub-agents, or None if none was ever observed.
        The eviction timer resets on this (Piece 3 Part B)."""
        import time as _time
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        registry = getattr(self._process_manager, "background_work", None)
        if not isinstance(registry, BackgroundWorkRegistry):
            return None
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        deltas = []
        for handle in self._adapters.get(sk, {}):
            t = registry.last_background_activity(project_id, session_id, handle)
            if t is not None:
                deltas.append(_time.monotonic() - t)
        return min(deltas) if deltas else None

    # Spec 175: workers the idle sweep may stop in a session no manager
    # handle owns. Only agents whose stop-then-resume was verified end to end
    # (the next send respawns and continues the same thread); add others one
    # at a time once theirs is.
    IDLE_STOP_WITHOUT_MANAGER = frozenset({"claude-code"})

    def _note_worker_activity(self, project_id: str, session_id: str) -> None:
        # setdefault: tolerates instances built without __init__ (tests).
        self.__dict__.setdefault("_last_worker_activity", {})[
            make_session_key(project_id, session_id)] = time.monotonic()

    def idle_handleless_sessions(self, owned, timeout: float) -> list:
        """SessionKeys holding adapters that no manager handle owns (``owned``
        is the manager's handle table), whose workers are all in
        ``IDLE_STOP_WITHOUT_MANAGER``, and whose last worker dispatch or turn
        end is at least ``timeout`` seconds old. Status and background-work
        gates are the caller's (the same ones managed sessions pass).

        A session seen with no recorded activity (its workers predate the
        clock) starts its clock now rather than being stopped at once.
        """
        now = time.monotonic()
        clock = self.__dict__.setdefault("_last_worker_activity", {})
        for sk in [k for k in clock if k not in self._adapters]:
            clock.pop(sk, None)
        result = []
        for sk, slate in list(self._adapters.items()):
            if sk in owned or not slate:
                continue
            if not set(slate) <= self.IDLE_STOP_WITHOUT_MANAGER:
                continue
            last = clock.setdefault(sk, now)
            if now - last >= timeout:
                result.append(sk)
        return result

    def has_live_descendants_degraded(self, project_id: str, *,
                                      session_id: str | None = None) -> bool:
        """Conservative eviction gate for degraded-path transports (Piece 3).

        For adapters whose transport does NOT support background-status
        classification (Pipe/ACP/PTY — their event streams discard
        tool_input), we cannot distinguish real work from infrastructure, so
        ANY live descendant blocks eviction. May over-keep agents holding
        warm infra — accepted (costs only RAM). SDK adapters are skipped
        here; the provenance gate covers them.
        """
        import psutil as _psutil
        session_id = self._resolve_session_id(session_id)
        sk = make_session_key(project_id, session_id)
        for handle, adapter in self._adapters.get(sk, {}).items():
            transport = getattr(adapter, "_transport", None)
            if transport is not None and getattr(
                    transport, "supports_background_status", False):
                continue  # SDK — provenance-gated, not descendant-gated
            pid = None
            proc = getattr(transport, "_proc", None)  # psutil handle
            if proc is not None:
                pid = getattr(proc, "pid", None)
            if pid is None:
                raw = (getattr(transport, "_process", None)
                       or getattr(adapter, "_process", None)
                       or getattr(adapter, "_proc_handle", None))
                pid = getattr(raw, "pid", None)
            if not isinstance(pid, int):
                continue  # no reachable process — nothing to gate on
            try:
                if _psutil.Process(pid).children(recursive=True):
                    return True
            except _psutil.Error:
                continue
        return False

    def get_transcript(self, project_id: str, handle: str,
                       session_id: str | None = None):
        """Return the transcript for a sub-agent, or None.

        Session-scoped key (Part E). A session-less caller (e.g. the
        @mention REST path) gets the most recently created transcript for
        (project, handle) across sessions.
        """
        if session_id is not None:
            return self._transcripts.get((project_id, session_id, handle))
        for (pid, _sid, h), transcript in reversed(list(self._transcripts.items())):
            if pid == project_id and h == handle:
                return transcript
        return None

    def fanout_session_uuid_for_handle(self, project_id: str, handle: str,
                                       session_id: str | None = None) -> str | None:
        """Return the live worker session_uuid for a fanout task ``handle``,
        or None.

        Read-only accessor onto the (otherwise-private) ``_fanout_registry``:
        the transcript endpoint (agents_v2.py) needs the worker's real chat
        session id to resolve its ``/chat`` transcript for drill-in, but must
        not reach into registry internals directly.

        This ONLY works mid-batch: ``FanoutRegistry.resolve_group`` pops a
        group's routing entries once it resolves (fanout.py), so a completed
        fanout's handle is unknown to the registry moments after the batch
        finishes. Callers MUST also have a disk fallback (the transcript
        endpoint's session-file-stem scan) — this accessor is not sufficient
        alone.
        """
        if self._fanout_registry is None:
            return None
        group = self._fanout_registry.owner_group(project_id, handle, session_id)
        if group is None:
            return None
        task = group.tasks.get(handle)
        if task is None:
            return None
        return task.session_uuid

    def get_all_transcript_entries(self, project_id: str) -> list[dict]:
        """Read all sub-agent transcript entries for a project.

        Uses disk scan as primary method (survives daemon restarts),
        with in-memory transcript paths as supplementary source.
        """
        import glob as globmod
        from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript

        seen_paths: set[str] = set()
        entries: list[dict] = []

        # 1. Disk scan: find all transcript JSONL files in workspace
        workspace = ""
        if self._project_store is not None:
            project = self._project_store.get_project(project_id)
            workspace = (project.get("workspace", "") if project else "")

        if workspace:
            from agent_os.agent.project_paths import ProjectPaths
            base = ProjectPaths(workspace).sub_agents_dir
            if os.path.isdir(base):
                for jsonl_path in globmod.glob(os.path.join(base, "*", "*.jsonl")):
                    norm = os.path.normpath(jsonl_path)
                    seen_paths.add(norm)
                    try:
                        entries.extend(SubAgentTranscript.read(norm))
                    except (OSError, json.JSONDecodeError):
                        pass

        # 2. In-memory transcripts (covers cases where workspace lookup fails)
        for (pid, _sid, handle), transcript in self._transcripts.items():
            if pid == project_id:
                norm = os.path.normpath(transcript.filepath)
                if norm not in seen_paths:
                    try:
                        entries.extend(SubAgentTranscript.read(norm))
                    except (OSError, json.JSONDecodeError):
                        pass

        return entries

    def read_transcript_entries(self, project_id: str, handle: str,
                                session_id: str | None = None) -> "list[dict] | None":
        """Read one sub-agent's transcript entries for the drill-in endpoint.

        Returns ``None`` when no transcript exists for (project, handle) —
        the caller's 404 signal. Returns ``[]`` (not None) for a transcript
        file that exists but has produced zero chunks yet (started, nothing
        streamed) — that is a legitimate empty transcript, not a 404.

        Works for BOTH live and non-live handles:
        - live / recently-reset: prefers the in-memory ``Transcript`` for
          this exact (project_id, session_id, handle) via ``get_transcript``
          — accurate even right after a §4d ``fresh=True`` reset, where the
          on-disk ``.latest`` pointer and an in-memory handle from a
          different session could otherwise disagree.
        - non-live (daemon restarted, sub-agent already stopped, or no
          in-memory entry at all): falls back to the on-disk ``.latest``
          pointer for (workspace, handle) — the same continuity convention
          ``SubAgentTranscript.open_for_handle`` uses to resume a handle's
          transcript across respawns. Storage is keyed by (workspace,
          handle) only, not by session (see BACKLOG 005 §4b) — this is why
          the disk fallback needs no session_id.
        """
        from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript

        filepath: str | None = None
        transcript = self.get_transcript(project_id, handle, session_id)
        if transcript is not None:
            filepath = transcript.filepath
        else:
            workspace = ""
            if self._project_store is not None:
                project = self._project_store.get_project(project_id)
                workspace = (project.get("workspace", "") if project else "")
            if workspace:
                from agent_os.agent.project_paths import ProjectPaths
                sub_dir = ProjectPaths(workspace).sub_agent_dir(handle)
                latest_id = SubAgentTranscript._read_latest_id(sub_dir)
                if latest_id is not None:
                    filepath = os.path.join(sub_dir, f"{latest_id}.jsonl")

        if filepath is None or not os.path.isfile(filepath):
            return None
        try:
            return SubAgentTranscript.read(filepath)
        except (OSError, json.JSONDecodeError):
            return None


def _is_sdk_transport(transport) -> bool:
    """The Claude Code SDK transport (the one that takes a stamped prompt)."""
    from agent_os.agent.transports.sdk_transport import SDKTransport
    return isinstance(transport, SDKTransport)


def _transport_background_agents(transport) -> list[str]:
    """The descriptions of a worker's own background agents still running
    (``SDKTransport.background_agents``); empty for any other shape."""
    agents = getattr(transport, "background_agents", None)
    if not isinstance(agents, list):
        return []
    return [a for a in agents if isinstance(a, str)]


def _same_model(adapters) -> bool:
    """True when every fanout worker runs the same model (spec 140 R3: only
    then can workers 2..N reuse worker 1's cached prefix)."""
    models = {
        (getattr(getattr(getattr(a, "_deps", None), "provider", None), "model", None))
        for a in adapters
    }
    return len(models) == 1
