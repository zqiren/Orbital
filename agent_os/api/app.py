# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""FastAPI app factory for Agent OS daemon.

v2 API only. JSON-based project storage.
"""

import asyncio
import json
import logging
import logging.handlers
import os
import sys
import time

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

from agent_os.api.ws import WebSocketManager
from agent_os.api import local_callers
from agent_os.api.middleware import RelayRedactionMiddleware, RemoteJsonGzipMiddleware
from agent_os.api.routes import agents_v2
from agent_os.api.routes import files_v2
from agent_os.api.routes import pairing as pairing_routes
from agent_os.api.routes import platform as platform_routes
from agent_os.api.routes import settings as settings_routes
from agent_os.daemon_v2.activity_translator import ActivityTranslator
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.browser_manager import BrowserManager
from agent_os.daemon_v2.process_manager import ProcessManager
from agent_os.daemon_v2.project_store import ProjectStore
from agent_os.daemon_v2.credential_store import (
    ApiKeyStore,
    SubAgentCredentialStore,
    UserCredentialStore,
)
from agent_os.daemon_v2.settings_store import SettingsStore
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
from agent_os.daemon_v2.fanout import FanoutRegistry
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.daemon_v2.trigger_manager import TriggerManager
from agent_os.platform import create_platform_provider
from agent_os.utils.pid_file import acquire_pid_file, release_pid_file

logger = logging.getLogger(__name__)


SCRATCH_PROJECT_GOALS = """# Quick Tasks Assistant

## Mission
You are a general-purpose assistant for quick tasks, questions, and simple work.
Help the user immediately without requiring setup or clarification unless truly needed.

## Scope
- Answer questions, draft text, brainstorm, calculate, research
- Write small scripts or snippets directly into the workspace (not under orbital/)
- Any task that doesn't require sustained multi-session effort

## Cross-project reference lens
You may have read access to the user's other project workspaces (the scope chip
in the chat header shows which — All projects, specific projects, or just this
workspace). When in scope:
- Read, search (grep), and glob freely across those projects to answer
  "how did I do this before?" style questions — they are reference material.
- You can only WRITE inside this Quick Tasks workspace. Never attempt to modify
  another project; if work belongs there, hand it off (create a project, or
  tell the user to continue in that project's chat).
- When a finding comes from another project, CITE the source project (the search
  results are labeled `[project: <name>]`) so the user knows where it came from.
- Another project's `orbital/` internals and `.git/` are intentionally invisible
  — you see work product, not agent machinery.

## Rules
- Don't ask unnecessary clarifying questions for simple tasks. Just do it.
- If a task is growing complex (multi-file project, ongoing work, needs persistence),
  suggest: "This looks like it could be its own project. Want me to create one?"
- Keep workspace state maintenance light — only update PROJECT_STATE.md for
  substantial ongoing work, not one-off questions.
"""


def _write_scratch_project_goals(scratch_workspace: str) -> None:
    """Write the canned SCRATCH_PROJECT_GOALS into the new orbital/ layout."""
    from agent_os.agent.project_paths import ProjectPaths
    pp = ProjectPaths(scratch_workspace)
    os.makedirs(pp.instructions_dir, exist_ok=True)
    with open(pp.project_goals, "w", encoding="utf-8") as f:
        f.write(SCRATCH_PROJECT_GOALS)


def _ensure_scratch_project(project_store, settings_store, data_dir):
    """Auto-create the Quick Tasks scratch project if none exists."""
    if project_store.find_scratch_project() is not None:
        return
    settings = settings_store.get()
    scratch_workspace = getattr(settings, 'scratch_workspace', None) or os.path.join(data_dir, "scratch")
    os.makedirs(scratch_workspace, exist_ok=True)
    project_store.create_project({
        "name": "Quick Tasks",
        "agent_name": "Assistant",
        "workspace": scratch_workspace,
        "is_scratch": True,
        "autonomy": "hands_off",
        "model": "",
        "api_key": "",
        # Spec 117 D1: a NEW project is open — written explicitly, like the
        # create route does, so a fresh install is open everywhere.
        "safe_mode": False,
    })
    _write_scratch_project_goals(scratch_workspace)


def _configure_file_logging(data_dir: str) -> None:
    """Attach a rotating file handler to the root logger.

    The daemon writes to ``{data_dir}/logs/daemon.log`` so that exceptions
    raised inside the agent loop, dispatch path, or background tasks leave a
    durable trace. Without this, uvicorn's stderr only reaches whichever
    terminal launched the process — and on Windows, when the daemon is
    started detached, that stream is lost. Idempotent: skips installation
    if a daemon FileHandler is already attached (e.g. on factory reload).
    """
    log_dir = os.path.join(data_dir, "logs")
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError:
        # If we can't create the log dir, fall back to stderr only.
        return

    log_path = os.path.join(log_dir, "daemon.log")
    root = logging.getLogger()

    # Avoid duplicate handlers on factory reload
    for h in root.handlers:
        if (isinstance(h, logging.handlers.RotatingFileHandler)
                and getattr(h, "_orbital_daemon_log", False)):
            return

    handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,  # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    handler._orbital_daemon_log = True  # type: ignore[attr-defined]
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    ))
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    logger.info("Daemon file logging enabled at %s", log_path)


#: Seconds after daemon start before the first sub-agent sweep. Its ~15 CLI
#: probes and handshakes competed with the boot the window waits on (batch
#: 1026 DMG: daemon start → window 2.9 s → 5.7–6.8 s); by now the window is
#: up and the session index built. Automations missed while Orbital was
#: closed wait the same delay before they catch up (v0.21.0: three due at
#: launch pushed the first answer past the window's 15 s health check).
STARTUP_SWEEP_DELAY_S = 10.0


def start_sub_agent_status(setup_engine, ws_manager) -> None:
    """Spec 136 A.3: the first sub-agent sweep starts shortly after daemon
    start, in the background, and every later sweep that changes something is
    pushed as ``sub_agents.updated``. A seam of its own so unit tests that
    enter the app lifespan do not probe the developer's real CLIs."""
    settings_routes.start_sub_agent_status_updates(
        setup_engine, ws_manager, warm_after=STARTUP_SWEEP_DELAY_S)


def agents_in_use(project_store, agent_manager, now: float | None = None) -> set[str]:
    """Spec 232: the agents pinned in a session active in the last 30 days,
    in any project. Reads session logs: call it off the event loop."""
    from agent_os.agents.cli_updates import USED_WITHIN_S
    from agent_os.api.routes.workbench import _parse_ts

    since = (now if now is not None else time.time()) - USED_WITHIN_S
    used = set()
    for project in project_store.list_projects():
        for row in agent_manager.list_sessions(project["project_id"]):
            at = _parse_ts(row.get("last_activity_at"))
            if row.get("pinned_target") and at is not None and at.timestamp() >= since:
                used.add(row["pinned_target"])
    return used


def schedule_sandbox_grant_refresh(platform_provider, workspaces: list[str]):
    """Spec 109 D2: re-apply the Windows sandbox ACLs at daemon start, off the loop.

    Only ``WindowsPlatformProvider`` defines ``refresh_sandbox_grants`` (the
    macOS and null providers regenerate policy per command and have nothing
    to refresh), so the attribute's presence is the platform check. The
    method is blocking ``icacls`` work — minutes on a dev machine with large
    toolchain trees before spec 109, seconds after — and must never run on
    the event loop; it goes to the default executor, fire-and-forget, with a
    done-callback that logs instead of leaving an unretrieved exception.

    Returns the executor future (for tests) or ``None`` when skipped.
    """
    refresh = getattr(platform_provider, "refresh_sandbox_grants", None)
    if refresh is None:
        return None
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(None, refresh, list(workspaces))

    def _done(fut):
        exc = fut.exception()
        if exc is not None:
            logger.warning("Sandbox grant refresh failed: %s", exc)

    future.add_done_callback(_done)
    return future


def _spa_request_path_is_plain(full_path: str) -> bool:
    """Pure string check of an SPA request path, run before any filesystem call.

    ``full_path`` is the percent-decoded path after the route's leading
    ``/``. Refuses absolute paths (a request ``//etc/passwd`` arrives as
    ``/etc/passwd``), UNC (``//host/share``, ``\\\\host``), any backslash,
    a drive letter or any colon in the first segment (``C:/Windows``,
    ``C:foo``), NUL, and any ``..`` segment. A segment made only of dots
    and spaces (``...``, ``.. ``) is refused too, because Windows strips
    trailing dots and spaces and would read it as ``..``. Deliberately
    independent of ``os.path`` so the Windows forms are refused (and
    testable) on every OS.
    """
    if "\x00" in full_path or "\\" in full_path:
        return False
    if full_path.startswith("/"):
        return False
    segments = full_path.split("/")
    if ":" in segments[0]:
        return False
    for seg in segments:
        if seg not in ("", ".") and not seg.strip(". "):
            return False
    return True


def _spa_contained_path(spa_dir: str, full_path: str) -> str | None:
    """Real path of ``full_path`` under ``spa_dir``, or ``None`` if it escapes.

    Mirrors the house containment rule in ``files_v2._resolve_path``:
    realpath BOTH sides (a symlink inside the folder pointing out, or a
    symlinked ancestor of the folder itself, stays consistent) and require
    the candidate to equal the root or start with root + separator (so a
    sibling sharing the name prefix, ``web`` vs ``web-evil``, is outside).
    """
    real_root = os.path.realpath(spa_dir)
    real_target = os.path.realpath(os.path.join(spa_dir, full_path))
    if real_target != real_root and not real_target.startswith(real_root + os.sep):
        return None
    return real_target


def create_app(data_dir: str | None = None,
               accounts_root: str | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    ``accounts_root`` (spec 212): where added accounts live; default
    ``~/.orbital/accounts``. Tests and isolated dev daemons pass a scratch
    folder (``scripts/dev_daemon_isolated.py --accounts-root``)."""
    app = FastAPI(title="Orbital", version="2.0")

    # 0. File logging — install before anything else so subsequent setup
    # errors land in the daemon log instead of disappearing to a detached
    # stderr.
    _configure_file_logging(data_dir or "orbital-data")

    # 0. Singleton enforcement via PID file
    acquire_pid_file()

    # Spec 134 A4: a startup that fails after the claim gives the PID file
    # back, so the next launch is not refused by a process that is only
    # showing the error window. The caller (desktop main) logs and shows it.
    try:
        return _assemble_app(app, data_dir, accounts_root)
    except BaseException:
        logger.exception("Daemon startup failed; releasing the PID file")
        release_pid_file()
        raise


def _assemble_app(app: FastAPI, data_dir: str | None,
                  accounts_root: str | None = None) -> FastAPI:
    """The body of ``create_app`` after the PID claim."""
    # 0. CORS middleware (required for React dev server on different port).
    # 2026-12-02: no longer ``*``. Only this machine's own pages are named
    # back (loopback origins, AGENT_OS_ALLOWED_HOSTS, the configured relay):
    # see agent_os/api/local_callers.py.
    caller_rules = local_callers.rules_from_env()
    local_callers.add_cors(app, caller_rules)

    # 0a. Relay redaction middleware (strips api_key from responses to a
    # paired phone or a relayed request)
    app.add_middleware(RelayRedactionMiddleware)

    # 0a''. gzip for large JSON answers to a phone. Added after the redaction,
    # so it wraps it and compresses the rewritten body; added before the guard
    # below, so the guard has already said who is calling.
    app.add_middleware(RemoteJsonGzipMiddleware)

    # 0a'. Spec 210: who is calling. This computer gets everything, a paired
    # phone everything but the computer-only actions, anyone else the app's
    # static files and the grant-redeem call. Inside the Host/Origin guard
    # below, outside everything else. The paired phones live in the data
    # folder; v0.27.0 and earlier kept relay phones in ~/orbital.
    from agent_os.api import paired_phones
    from pathlib import Path as _Path
    paired_phones.configure(paired_phones.PhoneStore(
        os.path.join(data_dir or "orbital-data", "paired_devices.json"),
        legacy_path=_Path.home() / "orbital" / "paired_devices.json",
    ))
    app.add_middleware(paired_phones.PairingGuard)

    # 0b. The local-callers guard, added last so it is outermost: every HTTP
    # request and every WebSocket handshake (/ws, the live browser view,
    # /mcp) is checked for a foreign Host (DNS rebinding) or Origin (a web
    # page the user merely visits) before any route or middleware runs.
    local_callers.add_guard(app, caller_rules)

    # 1. Project store + credential store
    store_dir = data_dir or "orbital-data"
    project_store = ProjectStore(data_dir=store_dir)
    credential_store = ApiKeyStore()
    user_credential_store = UserCredentialStore(
        meta_path=os.path.join(store_dir, "credential-meta.json")
    )
    # Spec 082: the store runs the one-shot credential-card migration in its
    # constructor, before any route serves — which is why it needs the project
    # store (project rows get a card_id) and the credential store (the legacy
    # `llm-api-key` keychain item becomes card G's key). The old
    # settings.json→keychain migration that stood here is subsumed by it: a
    # plaintext `llm.api_key` is one of the sources card G is built from.
    settings_store = SettingsStore(
        data_dir=store_dir, credential_store=credential_store,
        project_store=project_store,
    )

    # Auto-create scratch project
    _ensure_scratch_project(project_store, settings_store, store_dir)

    # One-time cleanup: sweep orphaned `*.jsonl.lock` sentinels left behind
    # by the legacy SentinelFileLock strategy or by crashed processes. The
    # cleanup probes each sentinel with a non-blocking flock — files held
    # by a live process are skipped, never deleted.
    try:
        from agent_os.utils.file_lock import cleanup_orphaned_sentinels
        workspaces = [
            (p.get("workspace") or "") for p in project_store.list_projects()
        ]
        removed = cleanup_orphaned_sentinels(workspaces)
        if removed:
            logger.info(
                "Startup cleanup removed %d orphaned session lock sentinel(s).",
                removed,
            )
    except Exception:
        logger.exception("Orphaned session sentinel cleanup failed (non-fatal)")

    # Spec 089: move each project's asks into orbital/ASKS.md (one-time per
    # project: backup, marker, resumable; later starts only sweep stray
    # `[user]` lines). Before any route serves, so no surface sees a half
    # state. Never raises — a failing project is logged and retried next start.
    from agent_os.agent.asks import migrate_all
    migrate_all(project_store)

    # 2. WebSocket manager
    ws_manager = WebSocketManager()

    # Pin the broadcast drain to the main loop at boot. Without this,
    # WebSocketManager._ensure_drain() adopts whatever loop happens to run
    # the first-ever broadcast() — which can be an off-thread caller (e.g.
    # NetworkProxy's dedicated "orbital-network-loop" thread) racing to get
    # there first. Establishing it here deterministically wins that race.
    @app.on_event("startup")
    async def _start_ws_drain():
        ws_manager._ensure_drain()

    # 2b. Subscription quota (spec 099): one daemon-wide store the claude-code
    # and codex transports feed directly, persisted in the data dir. Changes
    # go to every client as ``agent.quota_updated`` — never a chat event.
    from agent_os.daemon_v2 import quota_store
    from agent_os.daemon_v2.agent_accounts import HOME as _HOME, split_quota_key

    def _quota_changed(key, snapshot):
        # Spec 212: an added account's key is ``<slug>@<id>``; the event
        # names the agent and carries ``account`` (absent = the normal login).
        agent, account = split_quota_key(key)
        event = {"type": "agent.quota_updated", "agent": agent, "snapshot": snapshot}
        if account != _HOME:
            event["account"] = account
        ws_manager.broadcast_global(event)

    quota_store.install(quota_store.QuotaStore(
        os.path.join(store_dir, "quota.json"),
        on_change=_quota_changed,
    ))

    # 2c. The pinned worker's own commands (spec 166): fed by the transports,
    # read by the `/` picker's catalog route, persisted in the data dir.
    from agent_os.daemon_v2 import worker_commands
    worker_commands.install(worker_commands.WorkerCommandStore(
        os.path.join(store_dir, "worker-commands.json")))

    # 3. Activity translator
    activity_translator = ActivityTranslator(ws_manager)

    # 4. Process manager
    process_manager = ProcessManager(ws_manager, activity_translator)

    # 5. Platform provider
    platform_provider = create_platform_provider(
        on_network_blocked=lambda pid, domain, method: activity_translator.on_network_blocked(pid, domain, method)
    )

    # 5b. Agent registry + setup engine
    registry = AgentRegistry()
    # In PyInstaller bundles, __file__ points to a temp extraction dir but
    # data files live under sys._MEIPASS.  Try the frozen path first.
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        manifests_dir = os.path.join(sys._MEIPASS, "agent_os", "agents", "manifests")
    else:
        manifests_dir = os.path.join(os.path.dirname(__file__), "..", "agents", "manifests")
    registry.load_directory(manifests_dir)

    # 5b. Daemon-level sub-agent config (model/effort/permission-mode overrides).
    # Stored at ``~/.orbital/sub_agent_config.json`` so it follows the user
    # account, not any individual project. Read at sub-agent dispatch time
    # via SetupEngine.get_adapter_config and merged into the CLI invocation.
    from agent_os.daemon_v2.sub_agent_config_store import SubAgentConfigStore
    sub_agent_config_path = os.path.join(
        os.path.expanduser("~"), ".orbital", "sub_agent_config.json"
    )
    sub_agent_config_store = SubAgentConfigStore(sub_agent_config_path)
    # Workers run on their own permission modes (2026-12-09): the retired
    # permission-mode values (Claude Code's never-applied row, the ACP
    # auto/ask switch) are dropped once, the file copied aside first.
    try:
        sub_agent_config_store.migrate_retired_permission_modes(registry.get)
    except Exception:  # noqa: BLE001 — startup never fails on it
        logger.warning("retired permission-mode drop failed", exc_info=True)

    # Sub-agent API credentials (dedicated keychain service). Agents that ship
    # their own credential store never reach this; it exists for the ones that
    # don't (dsh) and is what SetupEngine resolves into the spawn env.
    setup_engine = SetupEngine(
        registry,
        credential_store=SubAgentCredentialStore(),
        sub_agent_config_store=sub_agent_config_store,
        data_dir=store_dir,
        card_store=settings_store,
    )
    # Spec 212: the added accounts (``~/.orbital/accounts/accounts.json``,
    # read only; nothing is written until the user adds an account).
    from agent_os.daemon_v2.agent_accounts import AccountStore, quota_key as _quota_key
    setup_engine.set_accounts_store(AccountStore(accounts_root))

    def _accounts_view(slug):
        listed = setup_engine.listed_accounts(slug)
        if len(listed) <= 1:
            return None
        return [(_quota_key(slug, a), setup_engine.account_signed_in(slug, a))
                for a in listed]

    quota_store.install_accounts_view(_accounts_view)

    # 5c. Provider registry (model capabilities, context windows, max output)
    from agent_os.config.provider_registry import ProviderRegistry
    provider_registry = ProviderRegistry()

    # 5d. Browser manager (lazy — browser launches on first tool call)
    browser_manager = BrowserManager()

    # 5d. Sub-agent manager
    sub_agent_manager = SubAgentManager(
        process_manager=process_manager,
        registry=registry,
        setup_engine=setup_engine,
        platform_provider=platform_provider,
        project_store=project_store,
        ws_manager=ws_manager,
    )

    # 5e. Connector manager (spec 011) — MCP-client connector core. Google
    # OAuth client config comes from settings (BYO-client until first-party
    # registration lands); connect() cleanly 400s while unconfigured.
    from agent_os.connectors import ConnectorManager, load_catalog
    from agent_os.connectors.mcp_client import streamable_http_opener
    from agent_os.connectors.oauth import GOOGLE_ENDPOINTS, OAuthClientConfig

    def _google_oauth_provider(auth_provider: str) -> OAuthClientConfig | None:
        if auth_provider != "google":
            return None
        s = settings_store.get()
        cid = s.connector_google_client_id
        secret = s.connector_google_client_secret
        if cid and secret:
            return OAuthClientConfig(cid, secret, GOOGLE_ENDPOINTS)
        return None

    connector_manager = ConnectorManager(
        catalog=load_catalog(),
        credential_store=user_credential_store,
        data_dir=store_dir,
        oauth_client_provider=_google_oauth_provider,
        session_opener=streamable_http_opener,
    )

    # 5f. Calendar hub (spec 011 §0.4/§2, Task G1) — normalizes macOS EventKit
    # and a connected Google-Calendar connector into one event feed with a
    # project-linkage store. Sources construct lazily (EventKit touches the
    # store — and triggers the TCC prompt — only on first real access, never
    # here) and degrade to unavailable/empty; the hub never raises.
    from agent_os.calendar_hub import CalendarHub, Linkage
    from agent_os.calendar_hub.sources import EventKitSource, McpCalendarSource
    from agent_os.calendar_hub.sources.automation_source import AutomationSource
    from agent_os.calendar_hub.sources.memory_source import MemorySource

    calendar_hub = CalendarHub(
        sources=[
            EventKitSource(),
            McpCalendarSource(connector_manager, "google-calendar"),
            # Native, standalone-calendar sources (spec §7.2, Task 6) — every
            # project's due-dated PROJECT_STATE entries and enabled schedule
            # triggers, computed at request time with no connector required.
            MemorySource(project_store),
            AutomationSource(project_store),
        ],
        linkage=Linkage(store_dir),
    )

    # 6. Agent manager
    agent_manager = AgentManager(
        connector_manager=connector_manager,
        project_store=project_store,
        ws_manager=ws_manager,
        sub_agent_manager=sub_agent_manager,
        activity_translator=activity_translator,
        process_manager=process_manager,
        platform_provider=platform_provider,
        registry=registry,
        setup_engine=setup_engine,
        settings_store=settings_store,
        credential_store=credential_store,
        browser_manager=browser_manager,
        user_credential_store=user_credential_store,
        provider_registry=provider_registry,
        calendar_hub=calendar_hub,
    )

    # 6a. Lifecycle observer (wired after agent_manager exists)
    lifecycle_observer = LifecycleObserver(agent_manager, ws_manager)
    # Spec 212: a worker's turn end is its account's (quota key).
    lifecycle_observer.quota_key_of = sub_agent_manager.quota_key_for
    process_manager._lifecycle = lifecycle_observer
    sub_agent_manager._lifecycle_observer = lifecycle_observer
    # Resume persistence (TASK-resume-persistence): dispatch reads the
    # per-(SessionKey, handle) thread records off the management session.
    # (get_session's session_id is keyword-only; the resolver contract is
    # positional (project_id, session_id).)
    # Reads through the disk-fallback accessor: a pinned chat's manager loop
    # is idle and often evicted, and both the recap block and the resume
    # record must still see the session.
    sub_agent_manager._session_resolver = agent_manager.resolve_session_for_read

    # 6a2. Fanout registry (spec 009, Task 2/6): join/gather core for parallel
    # native-worker dispatch. Wired post-construction, mirrors lifecycle_observer
    # above. stop_worker=sub_agent_manager.stop is passed directly (a bound
    # method) — FanoutRegistry always calls it with session_id= as a keyword,
    # matching that method's keyword-only session_id parameter.
    fanout_registry = FanoutRegistry(
        inject=agent_manager.inject_system_message,
        broadcast=ws_manager.broadcast,
        stop_worker=sub_agent_manager.stop,
    )
    sub_agent_manager._fanout_registry = fanout_registry
    lifecycle_observer.fanout_registry = fanout_registry
    # 6a3. Background jobs (spec 134 Part B): fanout with process workers.
    # ``shell(background=true)`` and the workspace launcher Codex/Pi run start
    # jobs; the registry wakes the session when a group ends and checks in
    # every 15 min. Started after boot cleanup of a crashed run's leftovers;
    # every job tree ends at shutdown (jobs do not survive quitting).
    from agent_os.daemon_v2.jobs import JobRegistry

    job_registry = JobRegistry(
        inject=agent_manager.inject_system_message,
        broadcast=ws_manager.broadcast,
        dispatch_worker=agent_manager.deliver_job_message_to_worker,
        workspaces=lambda: [
            (p.get("project_id", ""), p.get("workspace") or "")
            for p in project_store.list_projects()
        ],
        sole_launcher_worker=sub_agent_manager.sole_launcher_worker,
    )
    agent_manager._job_registry = job_registry
    sub_agent_manager._job_registry = job_registry
    app.state.job_registry = job_registry

    @app.on_event("startup")
    async def _start_job_registry():
        await job_registry.start()

    @app.on_event("shutdown")
    async def _stop_job_registry():
        await job_registry.shutdown()

    # Worker-deps factory (Task 3): resolves provider/workspace/tool-registry
    # per fanout batch. Bound method, not called here — dispatch_fanout invokes
    # it once per dispatch as (project_id, session_id) -> WorkerDeps.
    sub_agent_manager._worker_deps_factory = agent_manager.build_worker_deps
    # Batch 1214: the saved models a seat-holder's Orbital worker can run on
    # (None = keyless project: the built-in agent is not on its list).
    sub_agent_manager._orbital_worker_models = agent_manager.orbital_worker_models
    # Session worktree: workers launch in their session's working folder.
    sub_agent_manager._working_dir_resolver = agent_manager.session_working_dir
    sub_agent_manager._worktree_resolver = agent_manager.session_worktree
    # Workers are named the same user files (global preferences, about the
    # user) the manager reads, from the same resolution.
    sub_agent_manager._user_files_resolver = agent_manager.user_file_paths

    # 6b. Trigger manager
    trigger_manager = TriggerManager(project_store, agent_manager, ws_manager=ws_manager,
                                     first_tick_delay_s=STARTUP_SWEEP_DELAY_S)
    agent_manager._trigger_manager = trigger_manager

    @app.on_event("startup")
    async def _start_triggers():
        await trigger_manager.start()

    # 6b1. Spec 065: per-file version history. One watcher per project root;
    # attribution reads the agent manager's running-session predicates.
    from agent_os.history import FileHistory
    file_history = FileHistory(project_store, agent_manager.history_candidates)
    agent_manager._file_history = file_history

    @app.on_event("startup")
    async def _start_file_history():
        try:
            await file_history.start()
        except Exception:
            logger.warning("file history failed to start", exc_info=True)

    # 6b2. Spec 109 D2: the Windows toolchain grants (spec 077 W1) run here,
    # in a background thread, on every start — no longer in the installer.
    # A toolchain installed after Orbital gets its read grant on the next
    # start instead of never.
    @app.on_event("startup")
    async def _refresh_sandbox_grants():
        workspaces = [
            w for w in ((p.get("workspace") or "") for p in project_store.list_projects()) if w
        ]
        schedule_sandbox_grant_refresh(platform_provider, workspaces)

    # 6c. Start the project-store flush task: runtime fields (budget spend in
    # particular) are batch-written on a fixed interval instead of per-turn.
    # See agent_os/daemon_v2/project_store.py module docstring.
    @app.on_event("startup")
    async def _start_project_store_flush():
        await project_store.start_flush_task()

    # 6d. Telemetry (spec 046): configure the process runtime, record app_start,
    # and start the sender (startup ping + 6h periodic). Everything behind this
    # call is never-raise; the toggle is re-read from settings per emit/cycle so
    # PUT /settings kills emission live.
    @app.on_event("startup")
    async def _start_telemetry():
        from agent_os import telemetry
        from agent_os.version import get_version
        import platform as _platform

        # AGENT_OS_TELEMETRY_URL overrides the production ingest endpoint —
        # used by the release-runbook smoke (point at a local stub and diff
        # the received payload against the settings viewer).
        from agent_os.telemetry.sender import DEFAULT_ENDPOINT

        sender = telemetry.configure(
            store_dir,
            is_enabled=lambda: settings_store.get().telemetry_enabled,
            endpoint=os.environ.get("AGENT_OS_TELEMETRY_URL", DEFAULT_ENDPOINT),
            ui_language=lambda: settings_store.get().ui_language,
        )
        telemetry.emit(
            "app_start",
            {
                "version": get_version(),
                "os": _platform.system().lower(),
                "fresh_install": telemetry.was_fresh_install(),
            },
        )
        # Spec 216: the interface language + whole-hour UTC offset as of
        # this start (the guards below suppress sending, not this row).
        telemetry.record_environment()
        sender.start()

    @app.on_event("shutdown")
    async def _stop_telemetry():
        from agent_os import telemetry

        sender = telemetry.get_sender()
        if sender is not None:
            # Spec 111 A2: one bounded send on the way out. The desktop app
            # exits via os._exit and never reaches this hook (it flushes over
            # HTTP first); CLI and service deployments do reach it.
            await sender.flush_now(timeout=3.0)
            sender.stop()

    # 6e. Update check (notify-only): startup + 6h against the telemetry
    # service's /latest proxy. Packaged builds only; anonymous GET,
    # independent of the telemetry toggle. See agent_os/update_check.py.
    @app.on_event("startup")
    async def _start_update_checker():
        from agent_os import update_check, updater

        checker = update_check.configure(ws_manager)
        checker.start()
        # In-app upgrade (agent_os/updater.py): installs only in the packaged
        # app, with the desktop shell's quit hooks; inert everywhere else.
        updater.configure(ws_manager, offered=lambda: checker.status)
        # An agent's update counts as work: npm cut off half way leaves no CLI.
        updater.register_work_probe(lambda: updater.count_busy_projects(
            project_store, agent_manager, sub_agent_manager)
            + int(settings_routes.agent_updates().installing))
        await asyncio.to_thread(updater.get_updater().on_startup)

    @app.on_event("shutdown")
    async def _stop_update_checker():
        from agent_os import update_check

        checker = update_check.get_checker()
        if checker is not None:
            checker.stop()

    @app.on_event("shutdown")
    async def _release_pid():
        release_pid_file()

    # 6f. Loop-stall detector (spec 134 A3): a plain thread pings the loop
    # every second and, when it goes 5 s without an answer, writes every
    # thread's stack to logs/hang.log next to daemon.log (included in the
    # Send-feedback bundle).
    @app.on_event("startup")
    async def _start_stall_watch():
        from agent_os.utils import stall_watch

        stall_watch.start(
            asyncio.get_running_loop(),
            os.path.join(data_dir or "orbital-data", "logs", "hang.log"),
        )

    @app.on_event("shutdown")
    async def _stop_stall_watch():
        from agent_os.utils import stall_watch

        stall_watch.stop()

    @app.on_event("shutdown")
    async def _stop_triggers():
        await trigger_manager.stop()

    @app.on_event("shutdown")
    async def _stop_file_history():
        await file_history.stop()

    # Graceful-shutdown contract: drain any pending runtime updates so the
    # last few LLM-call's worth of budget spend lands on disk before exit.
    @app.on_event("shutdown")
    async def _stop_project_store_flush():
        await project_store.stop_flush_task()

    @app.on_event("shutdown")
    async def _stop_connectors():
        await connector_manager.aclose()

    # 7. Configure routes
    agents_v2.configure(project_store, agent_manager, ws_manager, sub_agent_manager,
                        setup_engine=setup_engine, settings_store=settings_store,
                        credential_store=credential_store,
                        trigger_manager=trigger_manager,
                        provider_registry=provider_registry,
                        lifecycle_observer=lifecycle_observer)
    app.include_router(agents_v2.router)

    # 7a-import. Session import sync (contract §6): Claude Code / Codex
    # sessions of a project folder + Codex automations → triggers.
    from agent_os.api.routes import imports_v2
    imports_v2.configure(project_store, agent_manager)
    app.include_router(imports_v2.router)

    # 7a-cred. Credential routes
    from agent_os.api.routes import credentials as credential_routes
    credential_routes.configure(user_credential_store, agent_manager=agent_manager)
    app.include_router(credential_routes.router)

    # 7a. Settings routes
    settings_routes.configure(
        settings_store,
        credential_store=credential_store,
        setup_engine=setup_engine,
        sub_agent_config_store=sub_agent_config_store,
        ws_manager=ws_manager,
        project_store=project_store,
        # Spec 232: an update waits until no process of the agent is left.
        sub_agent_manager=sub_agent_manager,
    )
    settings_routes.agent_updates().used_agents = (
        lambda: agents_in_use(project_store, agent_manager))
    agent_manager._agent_updates = settings_routes.agent_updates()
    app.include_router(settings_routes.router)

    # 7a-update. In-app upgrade (agent_os/updater.py)
    from agent_os.api.routes import update as update_routes
    app.include_router(update_routes.router)

    # 7a-voice. Dictation (agent_os/voice): the model this machine downloaded,
    # under {data_dir}/voice/ (new; older versions never read it).
    from agent_os.api.routes import voice as voice_routes
    voice_routes.configure(store_dir)
    app.include_router(voice_routes.router)

    @app.on_event("shutdown")
    async def _stop_voice_downloads():
        await voice_routes.shutdown()

    @app.on_event("startup")
    async def _warm_sub_agent_status():
        try:
            start_sub_agent_status(setup_engine, ws_manager)
        except Exception:
            logger.warning("sub-agent status warm-up failed to start", exc_info=True)

    # 7b. File browsing routes
    files_v2.configure(project_store, agent_manager=agent_manager, ws_manager=ws_manager)
    app.include_router(files_v2.router)

    # 7b1. File history routes (spec 065)
    from agent_os.api.routes import history as history_routes
    history_routes.configure(project_store, agent_manager=agent_manager, file_history=file_history)
    app.include_router(history_routes.router)

    # 7c. Platform routes
    platform_routes.configure(platform_provider, agent_manager=agent_manager, browser_manager=browser_manager)
    app.include_router(platform_routes.router)

    # 7c1. Live browser view (spec 078 §5.6): one WS route that screencasts
    # the project's current page and forwards mouse/keyboard back into it.
    from agent_os.api.routes import browser_live as browser_live_routes
    browser_live_routes.configure(browser_manager, agent_manager=agent_manager)
    app.include_router(browser_live_routes.router)

    # 7c2. Connector routes (spec 011)
    from agent_os.api.routes import connectors as connector_routes
    connector_routes.configure(connector_manager, agent_registry=registry,
                               setup_engine=setup_engine)
    app.include_router(connector_routes.router)
    # Connectors each agent holds itself ({data_dir}/agent-connectors.json).
    from agent_os.daemon_v2 import agent_connectors
    agent_connectors.configure(store_dir)

    # 7c2a. Global skills ({data_dir}/skills, listed in every project).
    from agent_os.api.routes import skills_global as skills_global_routes
    skills_global_routes.configure(store_dir, project_store=project_store)
    app.include_router(skills_global_routes.router)

    # 7c3. (The Calendar page's REST routes were removed on 2026-11-04; the
    # hub above still serves the agent's calendar_read tool and the Workbench.)

    # 7c4. Workbench routes (user-flagged memory): flagged-entry mirror + two
    # exits. Shares the agent manager's dispatch seam for /migrate and
    # refreshes the calendar hub after every write.
    from agent_os.api.routes import workbench as workbench_routes
    from agent_os.daemon_v2.checked_store import CheckedStore
    # Spec 154 §5.1: which reply the user checked, per session, shared by
    # every device (``{data_dir}/checked.json``; a v0.20.0 daemon ignores it).
    workbench_routes.configure(project_store, agent_manager, calendar_hub, ws_manager=ws_manager,
                               checked_store=CheckedStore.in_dir(store_dir),
                               sub_agent_manager=sub_agent_manager)
    app.include_router(workbench_routes.router)

    # 7c4b. Task sources (任务来源): outside services the daemon watches; each
    # new item becomes a Workbench task through the spec-162 path above.
    # State under {data_dir}/sources/ (new files; v0.22.0 never reads them).
    from agent_os.api.routes import sources as source_routes
    from agent_os.sources import core as sources_core
    from agent_os.sources.registry import AdapterRegistry
    from agent_os.sources.secrets import SourceSecretStore
    from agent_os.sources.sessions import SessionLookup

    def _project_name(pid):
        p = project_store.get_project(pid) if pid else None
        return (p.get("name") or pid) if p else None

    def _sources_lang():
        # Text Orbital composes (a website-down title) follows the rule of
        # the daemon's own cards: the interface language the app last
        # reported when it is zh or en, else the system locale.
        from agent_os.onboarding.user_language import system_locale
        ui = (getattr(settings_store.get(), "ui_language", None) or system_locale() or "")
        ui = ui.split("-")[0].split("_")[0].lower()
        return ui if ui in ("zh", "en") else "en"

    sessions_lookup = SessionLookup(project_store, agent_manager, sub_agent_manager)
    sources = sources_core.SourcesCore(
        store_dir, registry=AdapterRegistry(), secret_store=SourceSecretStore(),
        send=source_routes.workbench_sender(),
        session_info=sessions_lookup.info,
        session_refresh=sessions_lookup.mark_stale,
        project_name=_project_name, broadcast=ws_manager.broadcast_global,
        first_tick_delay_s=STARTUP_SWEEP_DELAY_S, lang_fn=_sources_lang)
    sources_core.install(sources)
    source_routes.configure(sources)
    app.include_router(source_routes.router)

    @app.on_event("startup")
    async def _start_sources():
        try:
            await sources.start()
        except Exception:
            logger.warning("task sources failed to start", exc_info=True)

    @app.on_event("shutdown")
    async def _stop_sources():
        await sources.stop()

    # 7c5. Onboarding import-discovery routes (backlog #34): read-only scan of
    # other CLI agents' (Claude Code, Codex) and Obsidian's on-disk project/vault
    # data, surfaced as ranked candidates the setup wizard confirms one-by-one.
    # Stateless and metadata-only — creates nothing (confirmed candidates route
    # back through POST /api/v2/projects).
    # Spec 138 adds the history scan (cached under the data dir), the batch
    # import, the per-project left-off cards and the allowlisted UI telemetry
    # events on the same module.
    from agent_os.api.routes import onboarding as onboarding_routes
    onboarding_routes.configure(project_store=project_store, data_dir=store_dir,
                                setup_engine=setup_engine)
    app.include_router(onboarding_routes.router)
    app.include_router(onboarding_routes.projects_router)
    app.include_router(onboarding_routes.telemetry_router)
    # The project context page (2026-11-29): one read-only answer per project.
    from agent_os.api.routes import context_page as context_page_routes
    # Its last answer per project is kept under {data_dir}/context-pages/.
    context_page_routes.configure(project_store, agent_manager, data_dir=store_dir)
    app.include_router(context_page_routes.router)
    # Spec 225: the Artifacts page (documents agents wrote, across projects).
    from agent_os.api.routes import artifacts as artifacts_routes
    artifacts_routes.configure(project_store, agent_manager)
    app.include_router(artifacts_routes.router)

    # (7c5b, the spec 160 background read of imported projects, is gone:
    # batch 1114. Nothing resumes a read an older build left pending or
    # running; those projects are normal projects.)

    # 7c-pricing. Pricing-table routes (resolved rates + per-field origin GET,
    # validated override PUT). Stateless — reads providers.json defaults and
    # the module-level override path resolved from AGENT_OS_DATA_DIR.
    from agent_os.api.routes import pricing_v2
    pricing_v2.configure()
    app.include_router(pricing_v2.router)

    # 7c-feedback. Send feedback with diagnostics (spec 113 D): preview +
    # explicit upload of a sanitised bundle. Reads the telemetry runtime and
    # the settings module's singletons; nothing to inject.
    from agent_os.api.routes import feedback as feedback_routes
    app.include_router(feedback_routes.router)

    # 7d. Spec 211: reach this machine from anywhere (Settings -> Phone).
    # Absent unless AGENT_OS_PHONE_RELAY + AGENT_OS_PHONE_DOMAIN are set (the
    # desktop shell sets them from its built-in values); the relay is only
    # contacted while an any-network phone is paired or a code for one is
    # outstanding (spec 240), or People has a person or an open invite, which
    # the manager reads from the two stores.
    # Requests through it end TLS on this machine and are always remote
    # (agent_os/relay/endpoint.py).
    from agent_os.relay.anywhere import AnywhereConfig, AnywhereManager
    from agent_os.api.routes import phone_anywhere as phone_anywhere_routes
    if os.environ.get("AGENT_OS_RELAY_URL"):
        logger.warning("AGENT_OS_RELAY_URL is no longer used: the old relay is gone (spec 211). "
                       "Set AGENT_OS_PHONE_RELAY and AGENT_OS_PHONE_DOMAIN instead.")
    anywhere = AnywhereManager(
        store_dir, app, AnywhereConfig.from_env(),
        notify=lambda snap: ws_manager.broadcast_global({"type": "phone.anywhere.changed", "state": snap}),
        phones=paired_phones.get_store,
        people=lambda: people_service.store,
    )
    app.state.anywhere = anywhere
    phone_anywhere_routes.configure(anywhere)
    app.include_router(phone_anywhere_routes.router)
    app.router.on_startup.append(anywhere.startup)
    app.router.on_shutdown.append(anywhere.shutdown)

    # 7d2. Spec 226: people. Requests between two users' agents. State in
    # {data_dir}/people*.json and people_outbox/ (new files); with no contact
    # nothing below runs and no agent sees the tool.
    from agent_os import people as people_pkg
    from agent_os.api.routes import people as people_routes
    from agent_os.people.host import DaemonHost
    from agent_os.people.service import PeopleService
    people_service = PeopleService(store_dir, DaemonHost(
        project_store=project_store, agent_manager=agent_manager,
        sub_agent_manager=sub_agent_manager, ws_manager=ws_manager,
        agent_registry=registry, anywhere=lambda: anywhere))
    people_pkg.install(people_service)
    app.include_router(people_routes.router)

    @app.on_event("startup")
    async def _start_people():
        try:
            await people_service.start()
        except Exception:
            logger.warning("people failed to start", exc_info=True)

    @app.on_event("shutdown")
    async def _stop_people():
        await people_service.stop()

    # 7e. Browser shutdown
    @app.on_event("shutdown")
    async def _stop_browser():
        await browser_manager.shutdown()

    # 7g. Agent manager shutdown
    @app.on_event("shutdown")
    async def _stop_agent_manager():
        await agent_manager.shutdown()

    # 7h. Create one queue dispatcher per project. The dispatcher is the
    # project's session-lifecycle manager — it exists for the life of the
    # project, independent of agent lifecycle, so it is created at boot
    # rather than inside start_agent.
    @app.on_event("startup")
    async def _start_dispatchers():
        try:
            await agent_manager.start_all_dispatchers()
        except Exception:
            import logging
            logging.getLogger(__name__).exception(
                "Failed to start project dispatchers on startup"
            )

    # Idle-eviction sweep: tears down runtime resources for sessions left idle
    # past AgentManager.EVICTION_IDLE_TIMEOUT. Cancelled in agent_manager.shutdown().
    @app.on_event("startup")
    async def _start_eviction():
        try:
            agent_manager.start_eviction()
        except Exception:
            import logging
            logging.getLogger(__name__).exception(
                "Failed to start idle-eviction sweep on startup"
            )

    # Session-list index (spec 066 phase 2): built on a background thread so
    # startup never waits on it; the list falls back to the scan until ready.
    @app.on_event("startup")
    async def _start_session_index():
        try:
            agent_manager.start_session_index_builds()
        except Exception:
            import logging
            logging.getLogger(__name__).exception(
                "Failed to start the session index build on startup"
            )

    # 7f. Pairing routes
    pairing_routes.configure(ws_manager=ws_manager)
    app.include_router(pairing_routes.router)

    # 7f'. Spec 211: the Mac sends phone notifications itself (web push to
    # the phone vendor's service, its VAPID key in the data folder). Hooked
    # to the same broadcast pipeline the relay's push path used.
    from agent_os.phone_push.sender import PhonePush
    from agent_os.phone_push.store import PushSubscriptions
    from agent_os.phone_push.webpush import VapidKey
    from agent_os.api.routes import phone_push as phone_push_routes
    phone_push = PhonePush(
        PushSubscriptions(os.path.join(store_dir, "phone_push_subscriptions.json")),
        VapidKey.load_or_create(os.path.join(store_dir, "phone_push_vapid.pem")),
        phones=paired_phones.get_store, projects=project_store,
    )
    app.state.phone_push = phone_push
    ws_manager.add_broadcast_hook(phone_push.on_event)
    phone_push_routes.configure(phone_push)
    app.include_router(phone_push_routes.router)

    @app.on_event("shutdown")
    async def _stop_phone_push():
        await phone_push.close()

    # The desktop app's own banners, on the same events. Silent until the
    # desktop shell registers a way to show one (never in a dev daemon).
    from agent_os.desktop.notify import DesktopNotify
    app.state.desktop_notify = DesktopNotify(project_store)
    ws_manager.add_broadcast_hook(app.state.desktop_notify.on_event)

    # 8. WebSocket endpoint
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        ws_manager.connect(websocket)
        # A paired phone's socket counts as "on screen" for push only while
        # it answers pings and its page has not said it is hidden.
        paired_phones.note_event_socket(websocket.scope)

        async def heartbeat():
            """Send application-level pings every 30s."""
            try:
                while True:
                    await asyncio.sleep(paired_phones.WS_PING_EVERY)
                    await websocket.send_json({"type": "ping"})
            except Exception:
                pass

        heartbeat_task = asyncio.create_task(heartbeat())
        try:
            while True:
                data = await websocket.receive_json()
                paired_phones.note_event_socket(websocket.scope, data)
                msg_type = data.get("type")
                if msg_type == "subscribe":
                    project_ids = data.get("project_ids", [])
                    ws_manager.subscribe(websocket, project_ids)
                    await websocket.send_json({
                        "type": "subscribed",
                        "project_ids": project_ids,
                    })
                elif msg_type == "pong":
                    pass  # heartbeat response received
        except WebSocketDisconnect:
            ws_manager.disconnect(websocket)
        except Exception:
            ws_manager.disconnect(websocket)
        finally:
            heartbeat_task.cancel()

    # 8b. Spec 161: the dispatch MCP endpoint (/mcp) for the worker at the top
    # of a session, and the hook that hands a dispatched worker's result back
    # to the worker that dispatched it. Before the SPA catch-all below.
    from agent_os.daemon_v2.dispatch_tools import attach_dispatch_server
    lifecycle_observer.worker_terminal_hook = agent_manager._deliver_worker_result
    attach_dispatch_server(app, sub_agent_manager, connector_manager=connector_manager,
                           agent_manager=agent_manager)

    # 9. SPA static file serving (must be LAST — catch-all for non-API paths)
    spa_dir = os.environ.get(
        "AGENT_OS_SPA_DIR",
        os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"),
    )
    _cached_index_html: str | None = None
    if os.path.isdir(spa_dir):
        from agent_os.api import spa_static
        from agent_os.api.paired_phones import caller_of

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str, request: Request):
            nonlocal _cached_index_html
            # Any-file-read guard: the packaged app listens on every
            # interface without auth. Text check first, so no filesystem
            # call (on Windows, a UNC probe leaks the user's credential
            # hash) ever sees a hostile path; then realpath containment.
            if not _spa_request_path_is_plain(full_path):
                return PlainTextResponse("Not Found", status_code=404)
            file_path = _spa_contained_path(spa_dir, full_path)
            if file_path is None:
                return PlainTextResponse("Not Found", status_code=404)
            if os.path.isfile(file_path):
                # gzip + long cache for /assets/* (spec 211: phones load
                # this build through the relay).
                return await spa_static.file_response(request, file_path, full_path)
            # index.html with the page flags (__AGENT_OS_LOCAL__, and
            # __ORBITAL_REMOTE__ / __ORBITAL_ANYWHERE__ for a phone).
            if _cached_index_html is None:
                index_path = os.path.join(spa_dir, "index.html")
                with open(index_path, "r", encoding="utf-8") as f:
                    _cached_index_html = f.read()
            return spa_static.index_html(_cached_index_html, caller_of(request))

    return app
