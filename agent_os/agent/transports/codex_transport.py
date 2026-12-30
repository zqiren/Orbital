# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Codex app-server transport: JSON-RPC 2.0 over stdio.

Replaces the PTY screen-scrape path for Codex with a real protocol client
(`codex app-server`), giving a genuine turn boundary. Every wire shape here
is [OBSERVED] against codex-cli 0.125.0 — see
artifacts-2026-06-06-codex-lifecycle/codex_appserver/FINDINGS-codex-appserver-lifecycle-parity.md.
The protocol is version-pinned: on a codex upgrade, re-run
`codex app-server generate-json-schema --out <dir>` and the codex test suite.
Re-verified on 0.144.5 (2026-07-16): schema diff additive on every surface
used here (new server-sent approval fields startedAtMs/environmentId;
AbsolutePathBuf renamed LegacyAppPathString, still a string); every value we
SEND (on-request/never, workspace-write) unchanged; live suite green.

Duck-typed surface mirrors SDKTransport so SubAgentManager / CLIAdapter /
ProcessManager contracts are untouched: dispatch(), _event_queue,
turn_complete {cause, session_id, model, rollout_path}, _pending_approvals,
_pending_approval_data, _proc (psutil), _resume_session_id.

Auth: on-disk ChatGPT-OAuth reuse, headless. NEVER writes auth state. The
normal login's env is today's (a locate card's CODEX_HOME passes through as
given); an added account's CODEX_HOME comes only from the account list
(spec 212, ``SetupEngine.launch_env``), set by the spawn, never here.
"""

from __future__ import annotations

import asyncio
import glob as _glob
import json
import logging
import os
import re
import time
import uuid
from typing import AsyncIterator

import psutil

from agent_os.agents.permission_modes import (
    CODEX_PRESETS,
    EMPTY as _NO_MODES,
    ModeSpec,
    codex_config_sets_mode,
    codex_preset_of,
)
from agent_os.daemon_v2.models import detect_os
from agent_os.agent.transports.base import AgentTransport, TransportEvent
from agent_os.agent.transports.jsonl_stream import (
    LineTooLongError,
    read_jsonl_line,
)
from agent_os.agent.transports.process_kill import kill_spawned_tree
from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)

SUPPORTED_CODEX_VERSION = "0.162.1"

# A one-off question gives up when Codex says it will try again and nothing
# has arrived for this long. After a refusal (HTTP 429) Codex can wait for
# minutes, and would then ask next to the user's own message.
ONE_OFF_RETRY_WAIT_S = 20.0

# The app-server's refusal when another app-server (the Codex desktop app
# with the thread loaded, typically) holds the thread's writer lock. Spec 126:
# only this exact refusal is answered with a thread/fork.
_ACTIVE_WRITER_REFUSAL = "already has an active writer"

# ``thread/name/set`` (the thread's title in the ChatGPT app): the manager
# offers Orbital's session title (~50 chars); this only bounds a stray one.
_THREAD_NAME_MAX = 100
_THREAD_NAME_TIMEOUT_S = 10.0
# Waits before each further try after Codex refuses the name (see
# ``_set_thread_name``): the rollout is written within the turn's first seconds.
_THREAD_NAME_RETRY_S = (1.0, 3.0, 8.0)
_METHOD_NOT_FOUND = -32601


def _codex_usage_limit(error_info) -> bool:
    """Spec 197: Codex's structured "this turn hit the limit" —
    ``codexErrorInfo`` ``usageLimitExceeded`` / ``rateLimitExceeded``, or
    retries exhausted on HTTP 429 (T3 Code's CodexAdapterV2 rule)."""
    if isinstance(error_info, str):
        return error_info in ("usageLimitExceeded", "rateLimitExceeded")
    if isinstance(error_info, dict):
        exhausted = error_info.get("responseTooManyFailedAttempts")
        return isinstance(exhausted, dict) and exhausted.get("httpStatusCode") == 429
    return False


class CodexRpcError(RuntimeError):
    """A JSON-RPC error reply to one of our requests. ``str()`` is unchanged
    from the plain RuntimeError it replaces; ``code``/``message`` are the
    reply's fields when it had the standard shape."""

    def __init__(self, method: str, error) -> None:
        super().__init__(f"codex {method} failed: {error}")
        self.method = method
        self.error = error
        self.code = error.get("code") if isinstance(error, dict) else None
        self.message = (str(error.get("message") or "") if isinstance(error, dict)
                        else str(error))

    def is_active_writer_refusal(self) -> bool:
        return _ACTIVE_WRITER_REFUSAL in self.message

# Codex's own presets are the modes (agents/permission_modes.py
# CODEX_PRESETS). When Codex refuses Orbital's unattended default (Approve
# for me: an older build or an account without its reviewer), what workers
# ran as before runs instead, with no card: workspace-write + never. Not on
# Windows: there Codex has no sandbox unless the user ran its elevated setup,
# and ``never`` then REJECTS every command ("blocked by policy", batch-1022,
# 2026-10-23), so Full Access, which runs them, is the no-card fallback.
def _fallback_policy(os_name: str | None = None) -> dict[str, str]:
    if (os_name or detect_os()) == "windows":
        return {"approvalPolicy": "never", "sandbox": "danger-full-access"}
    return {"approvalPolicy": "never", "sandbox": "workspace-write"}


# Cold-start model resolution (TASK-codex-startup-model): the server default
# (gpt-5.x-codex) 400s on ChatGPT-account auth, and OpenAI's guidance marks
# gpt-5.4-mini as the subagent recommendation. Preference order over the
# account's LIVE model/list — a hardcoded single model would re-plant the
# trap on the next model churn.
_PREFERRED_STARTUP_MODELS: tuple[str, ...] = ("gpt-5.4-mini", "gpt-5.4", "gpt-5.5")

# Codex's own Windows sandbox failing to provision: every command fails
# before it starts, in plain ``codex exec`` too (openai/codex #32855, #42513,
# #52179 — ``[windows] sandbox = "elevated"`` whose elevated setup is broken).
# Orbital inherits Codex's access settings and never rewrites its config, so
# the only honest move is to say what is wrong and where the fix lives. The
# note rides the worker's result once per worker, so the manager tells the
# user in their own words (Windows smoke 2026-11-03, decision 1).
_WINDOWS_SANDBOX_SIGNATURES = ("helper_unknown_error", "setup refresh had errors")
WINDOWS_SANDBOX_NOTE = (
    "[Orbital] Codex's own Windows sandbox is not working on this machine: "
    "Codex reports `helper_unknown_error: setup refresh had errors`, so every "
    "command it runs fails before it starts (the same happens in a plain "
    "`codex exec`). Orbital inherits Codex's access settings and does not "
    "change them. The fix is in Codex: run `codex doctor`, or set "
    "`sandbox = \"unelevated\"` under `[windows]` in ~/.codex/config.toml, "
    "then start a new session."
)

# Server->client approval surfaces we answer with {"decision": ...}.
# item/permissions/requestApproval exists in the schema with a different,
# non-decision response shape and never fired in the probe — it (and any
# other unknown surface) gets a JSON-RPC error: fail-visible, never hang
# (an unanswered server request blocks codex indefinitely).
# Spec 161: mirrors agent_os.daemon_v2.dispatch_tools.TOKEN_ENV (kept literal
# so the transport layer does not import the daemon layer).
_DISPATCH_TOKEN_ENV = "ORBITAL_DISPATCH_TOKEN"
#: Spec 184 §5.3: the whole budget of the one ``mcpServerStatus/list`` that
#: says whether Orbital's dispatch tool mounted. Measured on macOS (codex
#: 0.157.1): ~1.4 s with a healthy endpoint, 1.5-1.8 s with a dead one; the
#: query does its own handshake, so a slow MCP config costs more. On a
#: timeout the chat continues as before the check existed.
DISPATCH_CHECK_BUDGET_S = 6.0
#: Connectors shared with workers: a connector write waits on the user's
#: approval inside the MCP call, and Codex's own MCP tool timeout is 60 s by
#: default. Set only for a worker that got connectors (argv otherwise as before).
CONNECTOR_TOOL_TIMEOUT_S = 3600

#: Spec 222: the worker's plan (``turn/plan/updated``) only exists when the
#: model has Codex's ``update_plan`` tool, which Codex made opt-in
#: (openai/codex #41744; 0.157.1 live 2026-12-15: no plan without the pair,
#: plan updates with it). ``tools.update_plan.enabled`` has been a bool since
#: it was added (#35054); a Codex older than that ignores the unknown key.
UPDATE_PLAN_ARGV = ("-c", "tools.update_plan.enabled=true")

_APPROVAL_METHODS = {
    "item/commandExecution/requestApproval": "commandExecution",
    "item/fileChange/requestApproval": "fileChange",
}

_VALID_DECISIONS = ("accept", "decline", "cancel")

# Codex's questions to the user: never permissions, always the form card.
_QUESTION_METHODS = ("item/tool/requestUserInput", "mcpServer/elicitation/request")


class CodexTransport(AgentTransport):
    """Transport for `codex app-server` (JSON-RPC 2.0, newline-delimited)."""

    # Honest two-state (FINDINGS A5c/D2): Codex kills the exec process group
    # at turn teardown, so no between-turn background work exists — a
    # "Background" badge would assert a state that never happens. DO NOT set
    # this True for UI parity with Claude Code; the transports display
    # differently because they behave differently.
    supports_background_status = False

    def __init__(self,
                 resume_record: dict | None = None,
                 external_sandbox: bool = False,
                 dispatch_url: str | None = None,
                 serves_dispatch: bool = True,
                 long_tool_calls: bool = False,
                 ephemeral: bool = False,
                 extra_writable_roots: list[str] | None = None,
                 permission_mode: str | None = None,
                 mode_spec: ModeSpec | None = None,
                 record_fork: dict | None = None):
        record = resume_record or {}
        # Spec 224: this transport IS a record fork (``record_fork()`` builds
        # it): ``{"thread_id", "last_turn_id", "model", "allow_write",
        # "ledger_session_id"}``. It opens an ephemeral ``thread/fork`` of
        # the parent's thread cut at its last finished turn, under a
        # read-only sandbox where every write asks; Orbital answers those
        # asks itself (memory files yes, anything else no).
        self._record_fork: dict | None = record_fork
        # fileChange item id -> its paths (the approval names only the item).
        self._fork_change_paths: dict[str, list] = {}
        # The last turn that finished, and how: a record fork is cut there.
        self.record_cut: str | None = None
        self.last_turn_cause: str | None = None
        # (command, args, workspace, env) as start() got them.
        self.start_spec: tuple | None = None
        # Session worktree: the worker runs in the worktree, and the project's
        # ``orbital/`` (its memory) sits outside that cwd, so Codex's
        # workspace-write sandbox gets it as one more writable root. None for
        # every other session: the app-server argv is unchanged.
        self._extra_writable_roots = [r for r in (extra_writable_roots or []) if r]
        # One-off question mode (keyless Workbench routing, 2026-11-23): an
        # ``ephemeral`` thread (no rollout file, not in Codex's thread list),
        # read-only sandbox, never asks for approval, no plugins, connectors,
        # hooks or MCP servers, and none of a worker's background reads.
        # Workers never set it.
        self._ephemeral = bool(ephemeral)
        # The MCP servers the user's Codex config names (``config/read``):
        # each is switched off for a one-off question's thread.
        self._config_servers: list[str] = []
        self._background_reads = not self._ephemeral and record_fork is None
        # Spec 161: the daemon's dispatch MCP endpoint when this worker sits
        # at the top of its session (the token is in the spawn env under
        # ORBITAL_DISPATCH_TOKEN), else None.
        self._dispatch_url: str | None = dispatch_url
        # Spec 184 §5.3: the ``dispatch_mounted`` contract ACP and Pi keep.
        # True until Codex answers that the ``orbital`` server is there
        # without the ``dispatch`` tool (``_check_dispatch_mount``).
        self.dispatch_mounted = bool(dispatch_url)
        # Connectors shared with workers: a worker below the seat mounts the
        # same server for its connectors only (no ``dispatch`` tool there), and
        # a connector write can wait on the user longer than Codex's default.
        self._serves_dispatch = serves_dispatch
        self._long_tool_calls = long_tool_calls
        # Same attribute name as SDKTransport: the manager's honesty
        # downgrade (sub_agent_manager.py ~731) compares it to the record.
        self._resume_session_id: str | None = record.get("session_id")
        # Model is CONFIG, not thread identity (AMENDS piece 2 — see
        # INVESTIGATION-resume-semantics): the record's model is display
        # metadata and is NEVER consulted here. start() resolves the model
        # from the current config-store argv; when none is set the param is
        # omitted and the provider serves the thread's last-used model
        # (wire-verified on both transports).
        self._model: str | None = None
        # True when Orbital picked ``_model`` itself (no user override; also
        # a one-off question's model, set by ``ask_once``): only
        # then is a model_not_found answered by re-picking (once) and
        # re-sending the turn. ``_rejected`` holds the error while that runs.
        self._model_auto = False
        self._model_repicked = False
        self._rejected: dict | None = None
        self._last_input: list | None = None
        # ORBITAL_* from the spawn env, re-sent as the thread's
        # shell_environment_policy.set so every command Codex runs sees them.
        self._orbital_env: dict[str, str] = {}
        # Spec 149: reasoning effort from argv, sent on each turn/start.
        self._effort: str | None = None
        # Codex's own permission preset (2026-12-09): the user's pick, else
        # Codex's own config (rule 4b: Orbital then sends none), else the
        # manifest's unattended preset. ``_mode_values`` is what thread/start
        # and thread/resume carry; None = nothing (Codex applies its config).
        self._mode_pick: str | None = permission_mode
        self._mode_spec: ModeSpec = mode_spec or _NO_MODES
        self._mode_source: str | None = None
        self._mode_values: dict[str, str] | None = None
        self._external_sandbox = external_sandbox
        self._alive = False
        self._workspace = ""
        self._popen: asyncio.subprocess.Process | None = None
        self._proc: psutil.Process | None = None  # manager kill anchor
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._event_queue: asyncio.Queue[TransportEvent] = asyncio.Queue()
        # Notes for the manager about this worker's environment, taken at the
        # turn boundary by ProcessManager (``take_notes``). Each is said once.
        self._pending_notes: list[str] = []
        self._noted_windows_sandbox = False
        # Session identity (thread/start | thread/resume response)
        self._thread_id: str | None = None
        self._rollout_path: str | None = None
        self._effective_model: str | None = None
        # How the thread was opened, in the manager's taxonomy
        # (_provider_confirmed_resume_outcome): ("resumed", None) after a
        # resume or a fork of a held thread (full history either way),
        # ("fresh", "resume_failed") when the fork failed too and a fresh
        # thread had to be started.
        self._resume_outcome: tuple[str, str | None] = ("fresh", None)
        # In-flight turn — REQUIRED for turn/interrupt (FINDINGS R2: both
        # threadId AND turnId; missing turnId -> -32600). Cleared on
        # turn/completed, so interrupt-without-turnId is impossible by
        # construction.
        self._turn_id: str | None = None
        self._turn_open = False
        self._stopping = False
        # JSON-RPC client plumbing
        self._next_id = 0
        self._response_futures: dict[int, asyncio.Future] = {}
        # Pending approvals — the manager scans these two dicts by name
        # (resolve_sub_agent_approval / get_pending_sub_agent_approval).
        self._pending_approvals: dict[str, dict] = {}       # request_id -> {rpc_id, method}
        self._pending_approval_data: dict[str, dict] = {}   # request_id -> card payload
        # Open questions to the user (requestUserInput, MCP elicitation):
        # interaction_id -> {"rpc_id", "method", "data"} — the dict name
        # SubAgentManager's question routing reads on every transport.
        self._pending_interactions: dict[str, dict] = {}
        # Per-turn message accumulation. Keyed by the delta's `itemId`,
        # which IS the completed item's `id` on the wire — _on_item pops by
        # item["id"] intentionally (same identifier, two param names).
        self._message_parts: dict[str, str] = {}
        self._final_texts: list[str] = []          # message texts (send() return)
        # Spec 100: reasoning items whose summary streamed as deltas, so the
        # completed item does not repeat it whole.
        self._reasoning_streamed: set[str] = set()
        self._turn_done: asyncio.Event | None = None
        # Codex's words while it waits to try a request again; None once
        # anything of the answer arrives.
        self._retrying: str | None = None
        self._retry_noted = asyncio.Event()
        # Display-only usage capture (P3-B). thread/tokenUsage/updated fires
        # once per model request carrying the thread's cumulative `total` and
        # that REQUEST's `last` (a turn with tool calls makes many requests);
        # we want exactly ONE ledger event per (threadId, turnId), the sum of
        # the turn's requests. Accumulate each request's `last` keyed by
        # (threadId, turnId) — a notification repeating the previous one's
        # `total` is the same request, counted once — then emit on the turn
        # boundary (turn/completed) and drop the key. The map is bounded (one
        # live turn at a time) and a stuck entry is harmless (display-only,
        # never counts toward enforcement). Keyed by (threadId, turnId) so a
        # resumed/late notification for a finished turn can't double-emit.
        # (Until 2026-11-30 only the turn's LAST request was kept: a Codex
        # row of the ledger written before then under-records its turn.)
        self._codex_last_usage: dict[tuple[str, str], dict] = {}
        # threadId -> the `total` of the last request counted (dedup mark).
        self._codex_usage_mark: dict[str, object] = {}
        # Spec 099: strong ref to the post-start quota read.
        self._rate_limit_task: asyncio.Task | None = None
        # Spec 197: this turn failed on the usage limit (codexErrorInfo), an
        # error event went out this turn, and the one rate-limit read a limit
        # failure starts (the reset lives in the snapshot, not the error).
        self._turn_limited = False
        self._turn_error_sent = False
        self._turn_limit_read = False
        self._limit_read_task: asyncio.Task | None = None
        self._skills_task: asyncio.Task | None = None
        self._repick_task: asyncio.Task | None = None
        # The thread's name in the user's Codex (the ChatGPT app titles an
        # unnamed thread from its first message, which is Orbital's preamble).
        # True when the opened thread came back without a name; the manager
        # then offers one (``name_thread``) and it goes out once, after the
        # next turn starts, in the background (``_name_task``).
        self._name_wanted = False
        self._pending_name: str | None = None
        self._name_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # turn bookkeeping
    # ------------------------------------------------------------------

    def _begin_turn(self) -> None:
        self._turn_open = True
        self._turn_limited = False
        self._turn_error_sent = False
        self._turn_limit_read = False
        self._turn_id = None
        self._message_parts = {}
        self._final_texts = []
        self._turn_done = asyncio.Event()

    def _turn_meta(self, cause: str) -> dict:
        # ProcessManager persists session_id+model+rollout_path for
        # cause in ("success", "error", "interrupted").
        return {
            "cause": cause,
            "session_id": self._thread_id,
            "model": self._effective_model or self._model,
            "rollout_path": self._rollout_path,
        }

    # ------------------------------------------------------------------
    # message routing (unit-testable without a process)
    # ------------------------------------------------------------------

    async def _route_server_message(self, msg: dict) -> None:
        if "id" in msg and "method" not in msg:
            # Response to one of our requests.
            fut = self._response_futures.get(msg["id"])
            if fut is not None and not fut.done():
                fut.set_result(msg)
            else:
                logger.debug("CodexTransport: orphan response id=%s", msg.get("id"))
            return
        if "id" in msg and "method" in msg:
            await self._on_server_request(msg)
            return
        await self._on_notification(msg)

    async def _on_server_request(self, msg: dict) -> None:
        method = msg["method"]
        rpc_id = msg["id"]
        params = msg.get("params") or {}
        if self._record_fork is not None:
            await self._answer_for_record_fork(method, rpc_id, params)
            return
        if method in _QUESTION_METHODS:
            # A question is not a permission: it always waits for its answer.
            await self._ask_user(method, rpc_id, params)
            return
        tool_name = _APPROVAL_METHODS.get(method)
        if tool_name is None:
            # Unknown surface — answer with an error; an unanswered server
            # request blocks codex forever (probe pump timeout finding).
            await self._send_raw({"jsonrpc": "2.0", "id": rpc_id, "error": {
                "code": -32601,
                "message": f"orbital: unsupported approval surface {method}"}})
            await self._event_queue.put(TransportEvent(
                event_type="error",
                data={"error": f"unsupported codex approval surface: {method}"},
                raw_text=f"Error: codex requested unsupported approval surface {method}",
            ))
            return
        # Whatever Codex's own mode asks reaches the card; nothing here
        # answers for the user.
        if tool_name == "commandExecution":
            tool_input = {
                "command": params.get("command"),
                "cwd": params.get("cwd"),
                "reason": params.get("reason"),
                # String decisions only; amendment objects (e.g.
                # acceptWithExecpolicyAmendment) are not offered in v1.
                "availableDecisions": [
                    d for d in (params.get("availableDecisions") or [])
                    if isinstance(d, str)],
            }
        else:  # fileChange — params: {grantRoot, itemId, reason, threadId, turnId}
            tool_input = {
                "reason": params.get("reason"),
                "grantRoot": params.get("grantRoot"),
                # Schema-supported subset we implement (FileChangeApprovalDecision)
                "availableDecisions": ["accept", "decline", "cancel"],
            }
        request_id = str(uuid.uuid4())
        self._pending_approvals[request_id] = {"rpc_id": rpc_id, "method": method}
        self._pending_approval_data[request_id] = {
            "request_id": request_id,
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        self._status_changed()
        await self._event_queue.put(TransportEvent(
            event_type="permission_request",
            data=dict(self._pending_approval_data[request_id]),
            raw_text=("Permission requested: "
                      f"{params.get('reason') or params.get('command') or tool_name}"),
        ))

    async def _answer_for_record_fork(self, method: str, rpc_id, params: dict) -> None:
        """A record fork's asks, answered by Orbital (spec 224): a file
        change whose every path is a memory file is accepted; any other
        change, any command that asks, any question is refused. Nothing
        reaches the user: the turn is hidden."""
        decision = "decline"
        if method == "item/fileChange/requestApproval":
            paths = self._fork_change_paths.get(params.get("itemId") or "") or []
            allow = (self._record_fork or {}).get("allow_write")
            if paths and callable(allow) and all(
                    isinstance(p, str) and p and allow(p) for p in paths):
                decision = "accept"
        if method in _APPROVAL_METHODS:
            if decision == "decline":
                logger.info("record fork refused %s (%s)", method,
                            params.get("command") or self._fork_change_paths.get(
                                params.get("itemId") or ""))
            await self._send_raw({"jsonrpc": "2.0", "id": rpc_id,
                                  "result": {"decision": decision}})
            return
        await self._send_raw({"jsonrpc": "2.0", "id": rpc_id, "error": {
            "code": -32601, "message": "orbital: a memory record turn asks nothing"}})

    async def _ask_user(self, method: str, rpc_id, params: dict) -> None:
        """The one form (``user_form``) for Codex's two ways of asking."""
        from agent_os.agent.transports.user_form import form_from_json_schema, url_form
        if method == "item/tool/requestUserInput":
            fields = []
            for q in params.get("questions") or []:
                if not isinstance(q, dict) or not q.get("id"):
                    continue
                field: dict = {"id": str(q["id"]), "label": str(q.get("question") or "")}
                if q.get("header"):
                    field["header"] = str(q["header"])
                options = [o for o in q.get("options") or []
                           if isinstance(o, dict) and o.get("label")]
                if options:
                    field["type"] = "choice"
                    field["required"] = True
                    if q.get("isOther"):
                        field["other"] = True
                    field["options"] = [
                        {"id": str(o["label"]), "label": str(o["label"]),
                         **({"description": str(o["description"])} if o.get("description") else {})}
                        for o in options]
                else:
                    field["type"] = "secret" if q.get("isSecret") else "text"
                    field["required"] = True
                fields.append(field)
            form = {"title": "", "fields": fields}
            prompt = " / ".join(f["label"] for f in fields if f["label"])
        else:  # mcpServer/elicitation/request
            message = str(params.get("message") or "")
            mode = params.get("mode")
            if mode == "url" and params.get("url"):
                form = url_form(str(params["url"]), title=message)
            elif mode == "form":
                form = form_from_json_schema(params.get("requestedSchema"), title=message)
            else:
                # A mode Orbital cannot draw (openai/form is opt-in and not
                # declared): decline now rather than leave the server waiting.
                await self._send_raw({"jsonrpc": "2.0", "id": rpc_id,
                                      "result": {"action": "decline"}})
                return
            prompt = message
        interaction_id = str(uuid.uuid4())
        data = {"interaction_id": interaction_id, "kind": "question",
                "method": method, "prompt": prompt, "form": form}
        if params.get("serverName"):
            data["server"] = params["serverName"]
        self._pending_interactions[interaction_id] = {
            "rpc_id": rpc_id, "method": method, "data": data}
        self._status_changed()
        await self._event_queue.put(TransportEvent(
            event_type="interaction_required", data=data, raw_text=prompt))

    async def respond_to_interaction(self, interaction_id: str, *, text=None,
                                     selection=None, accepted: bool | None = None,
                                     answers: dict | None = None) -> None:
        """Answer an open question in Codex's own reply shape. Raises
        ``ValueError`` (the question stays open) when a required field is
        left empty."""
        from agent_os.agent.transports.user_form import (
            missing_required, option_label, resolve_answers, schema_content)
        pending = self._pending_interactions.get(interaction_id)
        if pending is None:
            raise KeyError(f"unknown question: {interaction_id}")
        form = pending["data"]["form"]
        declined = accepted is False or (
            isinstance(selection, str) and selection.lower() in ("decline", "cancel"))
        if pending["method"] == "item/tool/requestUserInput":
            if declined:
                result: dict = {"answers": {}}
            else:
                resolved = resolve_answers(form, answers=answers, text=text, selection=selection)
                missing = missing_required(form, resolved)
                if missing:
                    raise ValueError("not answered: " + "; ".join(missing)
                                     + ". Answer every question (selection={\"<field id>\": value}).")
                result = {"answers": {
                    f["id"]: {"answers": [option_label(f, v) for v in (
                        resolved[f["id"]] if isinstance(resolved[f["id"]], list)
                        else [resolved[f["id"]]])]}
                    for f in form["fields"] if f["id"] in resolved}}
        else:
            if declined:
                result = {"action": "cancel" if selection == "cancel" else "decline"}
            elif form.get("url"):
                result = {"action": "accept"}
            else:
                resolved = resolve_answers(form, answers=answers, text=text, selection=selection)
                missing = missing_required(form, resolved)
                if missing:
                    raise ValueError("not answered: " + "; ".join(missing)
                                     + ". Answer every required field (selection={\"<field id>\": value}).")
                result = {"action": "accept", "content": schema_content(form, resolved)}
        self._pending_interactions.pop(interaction_id, None)
        self._status_changed()
        await self._send_raw({"jsonrpc": "2.0", "id": pending["rpc_id"], "result": result})

    async def _on_notification(self, msg: dict) -> None:
        method = msg.get("method", "")
        params = msg.get("params") or {}
        thread_id = params.get("threadId")
        if thread_id and self._thread_id and thread_id != self._thread_id:
            # One of Codex's own sub-agents (``spawn_agent``): its thread's
            # notifications arrive on this connection too. Its turn, messages
            # and steps are not the worker's (as in SDKTransport); only its
            # tokens count. What it asks the user is a server request, not a
            # notification, and still reaches the card.
            if method == "thread/tokenUsage/updated":
                self._track_token_usage(params)
            elif method == "turn/completed":
                self._emit_token_usage((params.get("turn") or {}).get("id"), thread_id)
            elif method == "error":
                logger.info("CodexTransport: error in Codex's sub-agent %s: %s",
                            thread_id, json.dumps(params.get("error"))[:500])
            return
        if method.startswith("item/"):
            self._retrying = None
        if method == "turn/plan/updated":
            # The worker's plan: one Plan row per turn, rewritten each update.
            from agent_os.agent.transports.plan_row import plan_row_event
            entries = [{"content": str(p.get("step") or ""), "status": p.get("status")}
                       for p in params.get("plan") or [] if isinstance(p, dict)]
            await self._event_queue.put(plan_row_event(
                entries, f"plan-{params.get('turnId') or self._turn_id or ''}"))
            return
        if method == "turn/started":
            turn = params.get("turn") or {}
            if turn.get("id"):
                self._turn_id = turn["id"]
            return
        if method == "turn/completed":
            await self._on_turn_completed(params)
            return
        if method == "item/agentMessage/delta":
            item_id = params.get("itemId") or ""
            self._message_parts[item_id] = (
                self._message_parts.get(item_id, "") + params.get("delta", ""))
            return
        if method in ("item/started", "item/completed"):
            await self._on_item(method, params.get("item") or {})
            return
        if method == "item/reasoning/summaryTextDelta":
            # Spec 100: reasoning summaries are display-only thinking. Sent
            # only for some models/accounts; absence renders nothing.
            delta = params.get("delta") or ""
            if delta:
                self._reasoning_streamed.add(params.get("itemId") or "")
                await self._event_queue.put(TransportEvent(
                    event_type="thinking",
                    data={"text": delta, "delta": True}, raw_text=delta))
            return
        if method == "item/reasoning/summaryPartAdded":
            # A new summary part is a paragraph break, once text has streamed.
            if ((params.get("summaryIndex") or 0) > 0
                    and (params.get("itemId") or "") in self._reasoning_streamed):
                await self._event_queue.put(TransportEvent(
                    event_type="thinking",
                    data={"text": "\n\n", "delta": True}, raw_text="\n\n"))
            return
        if method == "item/reasoning/textDelta":
            return  # raw reasoning text stays out (spec 100, out of scope)
        if method == "error":
            # ErrorNotification nests the text: {error: {message, ...}, willRetry}.
            text = ((params.get("error") or {}).get("message")
                    or params.get("message") or json.dumps(params)[:500])
            self._observe_environment_failure(str(text))
            if self._ephemeral and params.get("willRetry"):
                self._retrying = str(text)
                self._retry_noted.set()
            if (self._model_auto and not self._model_repicked and self._turn_open
                    and "model_not_found" in json.dumps(params)):
                self._rejected = params  # held for the re-pick in _on_turn_completed
                return
            await self._put_error(params, str(text),
                                  (params.get("error") or {}).get("codexErrorInfo"))
            return
        if method == "thread/tokenUsage/updated":
            # Display-only usage capture (P3-B). Add this request's `last`
            # breakdown to the turn's sum; the actual ledger emission happens
            # on the turn boundary (turn/completed). This notification NEVER
            # drives idle.
            self._track_token_usage(params)
            return
        if method == "account/rateLimits/updated":
            # Spec 099: a sparse rolling quota update, merged into the quota
            # store. Display-only: no event, NEVER drives idle, no transcript
            # row.
            from agent_os.daemon_v2.quota_store import publish_codex_snapshot
            publish_codex_snapshot(params.get("rateLimits"), push=True,
                                   key=getattr(self, "quota_key", None) or "codex")
            return
        if (method == "mcpServer/startupStatus/updated"
                and params.get("name") == "orbital"
                and params.get("status") == "failed"):
            # Spec 184 §5.3: logging only — the line a user's log bundle
            # shows. Decides nothing; the status query does.
            logger.warning("CodexTransport: Orbital's dispatch MCP server "
                           "failed to start in Codex: %s", params.get("error"))
            return
        # thread/started, thread/status/changed, mcpServer/* — supplementary
        # only. NEVER drives idle (TEST RULE 1) and not worth a transcript row.
        logger.debug("CodexTransport: ignoring notification %s", method)

    def _track_token_usage(self, params: dict) -> None:
        """Add one model request's `last` token breakdown to its turn's sum.

        The notification fires once per request with the thread's cumulative
        `total` and the request's own `last`. A notification whose `total`
        equals the previous one counted for the thread repeats that request
        and is skipped (Codex's rollout repeats token_count lines the same
        way). The sum is keyed by (threadId, turnId); the single ledger event
        is emitted on the turn boundary (see ``_emit_token_usage``). Never
        raises — a malformed notification is logged and skipped, leaving the
        turn intact.
        """
        try:
            thread_id = params.get("threadId")
            turn_id = params.get("turnId")
            token_usage = params.get("tokenUsage") or {}
            last = token_usage.get("last")
            if not (thread_id and turn_id and isinstance(last, dict)):
                return
            # Spec 181: the thread's window and what its last request used,
            # as Codex reported them (sizes the next hand-off, never grows it).
            window = token_usage.get("modelContextWindow")
            used = last.get("totalTokens")
            if (self._thread_id in (None, thread_id)
                    and isinstance(window, int) and window > 0
                    and isinstance(used, int) and used >= 0):
                self.reported_context = (window, used)
            total = token_usage.get("total")
            mark = total.get("totalTokens") if isinstance(total, dict) else None
            if not isinstance(mark, int):
                mark = tuple(sorted((k, v) for k, v in last.items() if isinstance(v, int)))
            if self._codex_usage_mark.get(thread_id) == mark:
                return  # the same request, reported again
            self._codex_usage_mark[thread_id] = mark
            if self._record_fork is not None and not self._record_fork.get("logged"):
                # Spec 224: the fork's first request (the parent's cache).
                self._record_fork["logged"] = True
                logger.info("record fork %s first request: cached %s of input %s",
                            thread_id, last.get("cachedInputTokens"), last.get("inputTokens"))
            if self._record_fork is not None:
                total = self._record_fork.setdefault("usage", {})
                cached = int(last.get("cachedInputTokens", 0) or 0)
                for key, n in (("calls", 1), ("cache_read", cached),
                               ("input", int(last.get("inputTokens", 0) or 0) - cached),
                               ("output", int(last.get("outputTokens", 0) or 0))):
                    total[key] = total.get(key, 0) + n
            acc = self._codex_last_usage.setdefault((thread_id, turn_id), {})
            for k, v in last.items():
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    acc[k] = acc.get(k, 0) + v
        except Exception:  # noqa: BLE001 — capture must never break a turn
            logger.warning("CodexTransport: token-usage tracking failed; "
                           "continuing without it.", exc_info=True)

    def _emit_token_usage(self, turn_id: str | None, thread_id: str | None = None) -> None:
        """Append one ``subagent:codex`` ledger event for a completed turn.

        ``thread_id``: the sub-agent thread the turn ran on (default: the
        worker's). Its tokens are the worker's cost: same session id, and the
        worker's model name even if the sub-agent ran on another.

        Display-only (Budget Piece 3 Part B): captured tokens are shown in the
        cost view but NEVER counted toward enforcement (the guard passes
        ``sources=["management"]``; the P3-A pinned regression proves
        isolation). NEVER raises.

        Dedup: exactly one event per (threadId, turnId): the sum of the turn's
        requests' `last` breakdowns (``_track_token_usage``). The key is
        popped on emit so a late duplicate notification cannot double-ledger.

        Codex `last` semantics ([OBSERVED] in
        artifacts-2026-06-06-codex-lifecycle/.../traces): one request's
        breakdown is ``{totalTokens, inputTokens, cachedInputTokens,
        outputTokens, reasoningOutputTokens}`` where
        ``totalTokens == inputTokens + outputTokens`` and
        ``cachedInputTokens ⊆ inputTokens`` (SUBSET semantics — every trace line
        has cachedInputTokens < inputTokens, and reasoningOutputTokens is a
        subset of outputTokens, never added on top). That matches OpenAI-compat
        subset normalization: uncached_input = inputTokens − cachedInputTokens,
        cache_read = cachedInputTokens, cache_write = 0, output = outputTokens.
        No reported_cost — Codex emits none.
        """
        if self._ephemeral and not self.ledger_workspace:
            # A one-off question that names no project is not counted: the
            # folder it runs in is thrown away.
            self._codex_last_usage.clear()
            return
        try:
            if self._thread_id is None or turn_id is None:
                return
            last = self._codex_last_usage.pop((thread_id or self._thread_id, turn_id), None)
            if not isinstance(last, dict):
                return  # no usage observed for this turn
            from agent_os.agent.providers.types import TokenUsage
            from agent_os.budget.normalize import (
                ProviderSemantics,
                normalize_usage,
            )
            from agent_os.budget.ledger import (
                SOURCE_SUBAGENT_CODEX,
                LedgerEvent,
                append_event,
            )

            token_usage = TokenUsage(
                input_tokens=int(last.get("inputTokens", 0) or 0),
                output_tokens=int(last.get("outputTokens", 0) or 0),
                cache_read_tokens=int(last.get("cachedInputTokens", 0) or 0),
                cache_write_tokens=0,  # Codex reports no cache-write tier
            )
            normalized = normalize_usage(token_usage, ProviderSemantics.OPENAI_COMPAT)
            model = self._effective_model or self._model or "unknown"
            append_event(
                self.ledger_workspace or self._workspace,
                LedgerEvent(
                    # A record fork's usage is its parent thread's (spec 224).
                    session_id=((self._record_fork or {}).get("ledger_session_id")
                                or self._thread_id or ""),
                    source=SOURCE_SUBAGENT_CODEX,
                    provider="openai",
                    model=model,
                    usage=normalized,
                    # Codex emits no cost — tokens only, never a fabricated $.
                ),
            )
        except Exception:  # noqa: BLE001 — capture must never break a turn
            logger.warning(
                "CodexTransport: sub-agent usage capture failed (thread=%s "
                "turn=%s); continuing without it.",
                thread_id or self._thread_id, turn_id, exc_info=True)

    async def _put_error(self, params: dict, text: str, error_info) -> None:
        """One worker error event. Spec 197: a usage-limit code marks the
        turn, and every error event after it in the same turn carries the
        reason too (ProcessManager keeps the turn's LAST error), and starts
        one rate-limit read for the reset."""
        if _codex_usage_limit(error_info):
            if not self._turn_limited:
                # One line for a real-account check (spec 197 U3).
                logger.info("CodexTransport: usage-limit error: codexErrorInfo=%s "
                            "willRetry=%s", json.dumps(error_info),
                            params.get("willRetry"))
            self._turn_limited = True
            self._read_limit_reset()
        data = {"error": params}
        if self._turn_limited:
            data["reason"] = "usage_limit"
        self._turn_error_sent = True
        await self._event_queue.put(TransportEvent(
            event_type="error", data=data, raw_text=f"Error: {text}"))

    def _read_limit_reset(self) -> None:
        """T3 Code's move: right after a usage-limit failure, one
        ``account/rateLimits/read`` on this live connection, because the
        reset lives in the snapshot. Event-tied and bounded, never a poll;
        a task, since the answer arrives on the read loop this runs on."""
        if not self._alive or self._turn_limit_read:
            return
        self._turn_limit_read = True
        try:
            self._limit_read_task = asyncio.get_running_loop().create_task(
                self._publish_rate_limits(after_limit=True),
                name=f"codex-limit-read-{id(self)}")
        except RuntimeError:
            pass

    async def _on_turn_completed(self, params: dict) -> None:
        turn = params.get("turn") or {}
        status = turn.get("status")
        turn_error = turn.get("error")
        if (status == "failed" and self._rejected is None
                and isinstance(turn_error, dict)):
            if _codex_usage_limit(turn_error.get("codexErrorInfo")):
                self._turn_limited = True
            if not self._turn_error_sent and turn_error.get("message"):
                # Spec 197: the failure arrived only on the turn's close;
                # surface it so the row says what happened.
                await self._put_error(turn_error, str(turn_error["message"]),
                                      turn_error.get("codexErrorInfo"))
        if self._rejected is not None:
            if status == "failed":
                # Not on the read loop: the re-pick awaits RPC answers it reads.
                self._turn_id = None
                self._model_repicked = True
                self._repick_task = asyncio.create_task(
                    self._repick_rejected_model(), name=f"codex-repick-{id(self)}")
                return
            await self._surface_rejected()
        # Flush agentMessages that streamed deltas but never completed
        # (interrupted mid-message): partial text must not be lost.
        for text in self._message_parts.values():
            if text:
                await self._put_message(text)
        self._message_parts = {}
        if status == "completed":
            cause = "success"
        elif status == "interrupted":
            # Two distinct interrupted cases (review correction — the
            # Part-C silent-hang class):
            #   teardown (self._stopping): "stopped" — silence is safe,
            #     stop_for_user's on_user_stopped speaks for the teardown;
            #   agent lives on (cancel approval decision, no teardown):
            #     "interrupted" — ProcessManager routes it to
            #     on_turn_interrupted so an AWAITING management session is
            #     woken honestly instead of hanging forever.
            cause = "stopped" if self._stopping else "interrupted"
        else:  # "failed" (schema TurnStatus) or unrecognized
            cause = "error"
        # Display-only usage capture (P3-B): emit the single ledger event for
        # this turn (the sum of its requests' `last` breakdowns), BEFORE clearing
        # _turn_id. Prefer the completed turn's own id (the notification carries
        # it) so a turn that completed without _turn_id ever being set on self
        # still attributes correctly; fall back to the in-flight _turn_id.
        completed_turn_id = turn.get("id") or self._turn_id
        self._emit_token_usage(completed_turn_id)
        # Spec 224: a record fork of this thread is cut after this turn.
        if cause == "success" and completed_turn_id:
            self.record_cut = completed_turn_id
        self.last_turn_cause = cause
        self._turn_id = None
        self._turn_open = False
        await self._event_queue.put(TransportEvent(
            event_type="turn_complete", data=self._turn_meta(cause)))
        if self._turn_done is not None:
            self._turn_done.set()

    async def _surface_rejected(self) -> None:
        """Emit the held model_not_found as the error it was."""
        params, self._rejected = self._rejected, None
        if params is None:
            return
        text = ((params.get("error") or {}).get("message")
                or params.get("message") or json.dumps(params)[:500])
        await self._event_queue.put(TransportEvent(
            event_type="error", data={"error": params}, raw_text=f"Error: {text}"))

    async def _close_failed_turn(self) -> None:
        await self._surface_rejected()
        self._turn_id = None
        self._turn_open = False
        await self._event_queue.put(TransportEvent(
            event_type="turn_complete", data=self._turn_meta("error")))
        if self._turn_done is not None:
            self._turn_done.set()

    async def _repick_rejected_model(self) -> None:
        """The server refused a model Orbital picked (a stale model/list
        cache can still offer a retired one): pick again from the list
        without it and re-send the same input once, on the same turn
        bookkeeping, so the worker answers as if nothing happened. Any
        failure here surfaces the original error and closes the turn."""
        rejected = self._model
        try:
            model = await self._resolve_startup_model(exclude={rejected} if rejected else None)
            if not model or model == rejected or not self._last_input:
                await self._close_failed_turn()
                return
            logger.info("CodexTransport: %s was rejected (model_not_found); "
                        "re-sending the turn on %s", rejected, model)
            self._model, self._effective_model = model, None
            params = self._turn_start_params(self._last_input)
            params["model"] = model
            # Cleared before sending: the new turn can complete before this
            # task resumes from the await.
            held, self._rejected = self._rejected, None
            try:
                result = await self._request("turn/start", params)
            except Exception:
                self._rejected = held
                raise
        except Exception:  # noqa: BLE001
            logger.warning("CodexTransport: re-pick after model_not_found failed",
                           exc_info=True)
            await self._close_failed_turn()
            return
        turn = result.get("turn") or {}
        if turn.get("id") and self._turn_open:
            self._turn_id = turn["id"]

    async def _on_item(self, phase: str, item: dict) -> None:
        itype = item.get("type")
        if itype == "agentMessage":
            if phase == "item/completed":
                item_id = item.get("id") or ""
                text = item.get("text") or self._message_parts.get(item_id, "")
                self._message_parts.pop(item_id, None)
                if text:
                    self._observe_environment_failure(text)
                    await self._put_message(text, phase_label=item.get("phase"))
            return
        if itype == "commandExecution":
            command = item.get("command", "")
            started = phase == "item/started"
            output = (item.get("aggregatedOutput") or "")[:2000]
            data = {
                "tool_name": "commandExecution",
                "tool_id": item.get("id"),
                # No run_in_background key — Codex has no surviving
                # background work (FINDINGS A5c); the provenance
                # registry stays inert for this transport by design.
                "tool_input": {"command": command, "cwd": item.get("cwd")},
                "status": item.get("status"),
                "exit_code": item.get("exitCode"),
                "aggregated_output": output,
            }
            if not started:
                # Spec 100: the capsule row's result, in the shared key.
                data["result"] = output
                data["is_error"] = item.get("status") == "failed"
                self._observe_environment_failure(output)
            await self._event_queue.put(TransportEvent(
                event_type="tool_use",
                data=data,
                raw_text=(f"[Running command: {command}]" if started else
                          f"[Command finished (exit {item.get('exitCode')}): {command}]"),
            ))
            return
        if itype == "fileChange":
            changes = item.get("changes") or []
            if self._record_fork is not None and item.get("id"):
                # Only adds and updates count as a memory write.
                self._fork_change_paths[item["id"]] = [
                    c.get("path") if ((c.get("kind") or {}).get("type") in ("add", "update")
                                      and not (c.get("kind") or {}).get("move_path"))
                    else None
                    for c in changes if isinstance(c, dict)]
                if callable(self.on_record_write):
                    self.on_record_write({"changes": changes})
            paths = ", ".join(c.get("path", "") for c in changes)
            verb = "Editing" if phase == "item/started" else "Edited"
            data = {
                "tool_name": "fileChange",
                "tool_id": item.get("id"),
                "tool_input": {"changes": changes},
                "status": item.get("status"),
            }
            if phase == "item/completed":
                # The row's result is the diff (FileUpdateChange.diff).
                data["result"] = "\n".join(
                    str(c.get("diff") or c.get("path") or "")
                    for c in changes if isinstance(c, dict))
                data["is_error"] = item.get("status") == "failed"
            await self._event_queue.put(TransportEvent(
                event_type="tool_use",
                data=data,
                raw_text=f"[{verb} files: {paths}]",
            ))
            return
        if itype == "reasoning":
            item_id = item.get("id") or ""
            if phase == "item/completed":
                streamed = item_id in self._reasoning_streamed
                self._reasoning_streamed.discard(item_id)
                summary = [p for p in (item.get("summary") or [])
                           if isinstance(p, str) and p.strip()]
                if summary and not streamed:
                    text = "\n\n".join(summary)
                    await self._event_queue.put(TransportEvent(
                        event_type="thinking", data={"text": text}, raw_text=text))
            return
        tool = _codex_tool_item(itype, item, completed=phase == "item/completed")
        if tool is not None:
            await self._event_queue.put(tool)
            return
        # userMessage echo, todoList, plan, ... — no transcript value.

    async def _put_message(self, text: str, phase_label: str | None = None) -> None:
        self._final_texts.append(text)
        data: dict = {"text": text}
        if phase_label:
            data["phase"] = phase_label
        await self._event_queue.put(TransportEvent(
            event_type="message", data=data, raw_text=text))

    # ------------------------------------------------------------------
    # wire I/O
    # ------------------------------------------------------------------

    async def _send_raw(self, msg: dict) -> None:
        if self._popen is None or self._popen.stdin is None:
            raise RuntimeError("codex app-server not started")
        self._popen.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await self._popen.stdin.drain()

    async def _request(self, method: str, params: dict | None = None,
                       timeout: float = 30.0) -> dict:
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._response_futures[rid] = fut
        try:
            await self._send_raw({"jsonrpc": "2.0", "id": rid,
                                  "method": method, "params": params or {}})
            msg = await asyncio.wait_for(fut, timeout)
        finally:
            self._response_futures.pop(rid, None)
        if "error" in msg:
            raise CodexRpcError(method, msg["error"])
        return msg.get("result") or {}

    async def read_rate_limits(self, timeout: float = 10.0) -> dict | None:
        """``account/rateLimits/read`` over this live connection (spec 099).

        No thread or turn needed; answers immediately. None when the
        transport is down; raises on an RPC error or timeout (the quota
        store's bounded reader maps both to "no fresh value")."""
        if not self._alive:
            return None
        return await self._request("account/rateLimits/read", None,
                                   timeout=timeout)

    async def _publish_rate_limits(self, *, after_limit: bool = False) -> None:
        from agent_os.daemon_v2.quota_store import (
            pick_codex_snapshot,
            publish_codex_snapshot,
        )
        try:
            result = await self.read_rate_limits()
        except Exception as exc:  # noqa: BLE001 — display data only
            logger.info("CodexTransport: rate-limit read failed (%s)", exc)
            return
        snap = pick_codex_snapshot(result)
        if after_limit:
            # Spec 197 U3: what the reading right after a limit failure says.
            logger.info("CodexTransport: rate limits after a usage-limit error: %s",
                        json.dumps({k: (snap or {}).get(k) for k in
                                    ("rateLimitReachedType", "primary", "secondary")})[:600])
        publish_codex_snapshot(snap, key=getattr(self, "quota_key", None) or "codex")

    async def _publish_skills(self) -> None:
        from agent_os.daemon_v2.worker_commands import codex_commands
        try:
            result = await self._request("skills/list", {})
        except Exception as exc:  # noqa: BLE001 — display data only
            logger.info("CodexTransport: skills/list failed (%s)", exc)
            return
        self._publish_commands(codex_commands(result))

    async def _notify(self, method: str, params: dict | None = None) -> None:
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._send_raw(msg)

    # ------------------------------------------------------------------
    # start() + helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _orbital_env_of(env: dict | None) -> dict[str, str]:
        """The spawn env's ORBITAL_* (session, project, agent attribution).

        Never the dispatch token (spec 161): codex reads it itself to build
        the MCP header; in the thread's shell env every command would see it."""
        return {k: str(v) for k, v in (env or {}).items()
                if k.startswith("ORBITAL_") and k != _DISPATCH_TOKEN_ENV}

    def _dispatch_argv(self) -> list[str]:
        """The app-server's own ``-c`` pairs mounting Orbital's dispatch MCP
        server (spec 161). Scoped to that one server: its url, the env var
        holding the bearer token, and approval. Codex refuses an MCP call that
        needs approval under ``approvalPolicy: never`` (probe 2026-11-06), and
        Orbital's own tool is approved by the user putting this worker in the
        seat; Codex's policy for every other tool is untouched."""
        roots = getattr(self, "_extra_writable_roots", None)
        extra = (["-c", "sandbox_workspace_write.writable_roots="
                  + json.dumps([r.replace("\\", "/") for r in roots], ensure_ascii=False)]
                 if roots else [])
        if not self._dispatch_url:
            return extra
        argv = extra + [
            "-c", f"mcp_servers.orbital.url={self._dispatch_url}",
            "-c", f"mcp_servers.orbital.bearer_token_env_var={_DISPATCH_TOKEN_ENV}",
            "-c", 'mcp_servers.orbital.default_tools_approval_mode="approve"',
        ]
        if self._long_tool_calls:
            argv += ["-c", f"mcp_servers.orbital.tool_timeout_sec={CONNECTOR_TOOL_TIMEOUT_S}"]
        return argv

    @staticmethod
    def _argv_model(args: list[str]) -> str | None:
        """Extract `-m <model>` injected by the config store's flag_template
        ("-m {value}", sub_agent_config_store.py). app-server takes model
        per-request, never on argv."""
        for i, a in enumerate(args or []):
            if a == "-m" and i + 1 < len(args):
                return args[i + 1]
        return None

    @staticmethod
    def _argv_effort(args: list[str]) -> str | None:
        """Extract ``-c model_reasoning_effort=<v>`` (the config store's codex
        effort flag_template, spec 149). Sent per turn as ``turn/start``'s
        ``effort`` — the app-server's own knob — never on argv."""
        prefix = "model_reasoning_effort="
        for i, a in enumerate(args or []):
            if a == "-c" and i + 1 < len(args) and args[i + 1].startswith(prefix):
                value = args[i + 1][len(prefix):].strip().strip('"\'')
                return value or None
        return None

    def _observe_environment_failure(self, text: str) -> None:
        """A failure Codex cannot recover from on its own and the user must
        fix in Codex. Queues the matching note, once per worker.

        Read on every command output, error notification and agent message:
        where Codex puts the text depends on its version (the spawn failure
        may never become a command item), and the string is specific enough
        that an ordinary conversation never carries it."""
        if self._noted_windows_sandbox:
            return
        if any(sig in text for sig in _WINDOWS_SANDBOX_SIGNATURES):
            self._noted_windows_sandbox = True
            self._pending_notes.append(WINDOWS_SANDBOX_NOTE)

    def take_notes(self) -> list[str]:
        """Environment notes queued since the last call; the caller appends
        them to the turn's result so the manager sees them with it."""
        notes, self._pending_notes = self._pending_notes, []
        return notes

    def _thread_open_request(self, workspace: str) -> tuple[str, dict]:
        """(method, params) opening the thread — fresh or resume.

        The mode's params (approvalPolicy/sandbox/approvalsReviewer) are
        present in BOTH branches whenever Orbital chose the mode:
        thread/resume applies Codex's own defaults for omitted params
        (observed drift: approvalPolicy never -> on-request). They are
        omitted only when the user set Codex's own in its config (rule 4b),
        which is exactly what Codex then applies. Only the MODEL is
        otherwise conditional (model-is-config): passed when a current
        override exists, omitted so the provider serves the thread's
        last-used model.
        """
        if self._record_fork is not None:
            # Spec 224: an ephemeral fork (no rollout file; probe 2026-12-17)
            # needs ``excludeTurns``. Read-only sandbox + on-request: reads
            # run, every write asks, and the fork's own answers decide.
            fork = self._record_fork
            params = {"threadId": fork["thread_id"], "lastTurnId": fork["last_turn_id"],
                      "cwd": workspace, "ephemeral": True, "excludeTurns": True,
                      "approvalPolicy": "on-request", "sandbox": "read-only"}
            if fork.get("model"):
                params["model"] = fork["model"]
            if self._orbital_env:
                params["config"] = {f"shell_environment_policy.set.{k}": v
                                    for k, v in self._orbital_env.items()}
            return "thread/fork", params
        params: dict = {"cwd": workspace}
        if self._ephemeral or self._read_only:
            # Read-only and never asking: a write is refused by Codex's own
            # sandbox, and there is no card that could let it through.
            params.update(approvalPolicy="never", sandbox="read-only")
        elif self._mode_values is not None:
            params.update(self._mode_values)
        if self._model:
            params["model"] = self._model
        if self._orbital_env:
            # Per key, so the user's own shell_environment_policy (e.g.
            # inherit = "core") still governs everything else.
            params["config"] = {f"shell_environment_policy.set.{k}": v
                                for k, v in self._orbital_env.items()}
        if self._ephemeral:
            params["ephemeral"] = True
            # A question needs no tool, server or hook, and the turn waits
            # for every server to start. Codex merges this over the user's
            # config key by key, so an empty ``mcp_servers`` would remove
            # nothing: the features that bring their own servers and hooks
            # go off, and each server of the config is disabled by name. For
            # this thread only.
            config = params.setdefault("config", {})
            config.update({"features.plugins": False, "features.apps": False,
                           "features.hooks": False})
            if self._config_servers:
                config["mcp_servers"] = {name: {"enabled": False}
                                         for name in self._config_servers}
        if self._resume_session_id:
            params["threadId"] = self._resume_session_id
            return "thread/resume", params
        return "thread/start", params

    async def _apply_one_off_config(self, workspace: str) -> dict:
        """What a one-off question needs of the user's Codex config, in one
        ``config/read``: the names of its MCP servers, and whether Codex runs
        on another provider, which does not serve the model Orbital picked
        for the question (then none is sent, spec 172). Returns the config;
        empty when it could not be read."""
        config = await self._read_config(workspace) or {}
        servers = config.get("mcp_servers")
        self._config_servers = list(servers) if isinstance(servers, dict) else []
        if self._model_auto and config.get("model_provider") not in (None, "", "openai"):
            self._model, self._model_auto = None, False
        return config

    async def _pick_fresh_thread_model(self, workspace: str,
                                       config: dict | None = None) -> None:
        """The model a FRESH thread opens on when Orbital has no override.

        Spec 172 B: when the user's own Codex config names a model, leave
        ``self._model`` unset so ``thread/start`` omits it and Codex uses its
        config (a custom provider's model, which OpenAI's catalog default
        would override). Otherwise never open on the unqualified server
        default (cold-start 400 on ChatGPT auth): pick from ``model/list``.
        ``config``: the config when the caller has read it already."""
        if config is None:
            config = await self._read_config(workspace) or {}
        model = config.get("model")
        configured = model.strip() if isinstance(model, str) else ""
        if configured:
            logger.info("CodexTransport: Codex config names model %s; "
                        "thread/start leaves the model to Codex", configured)
            return
        self._model = await self._resolve_startup_model()
        self._model_auto = True

    async def _read_config(self, workspace: str) -> dict | None:
        """The user's Codex config as the app-server itself resolves it
        (``config/read``: ``$CODEX_HOME``, project layers from ``cwd``,
        profiles). Read-only. None on any failure (an older CLI without the
        method, a broken config.toml, a timeout), which keeps the auto-pick
        of the model: the same as before 172."""
        try:
            result = await self._request("config/read", {"cwd": workspace},
                                         timeout=10.0)
            config = result.get("config")
        except Exception as e:  # noqa: BLE001 — never fail the start on it
            logger.info("CodexTransport: config/read failed (%s); picking "
                        "the startup model from model/list", str(e) or type(e).__name__)
            return None
        return config if isinstance(config, dict) else None

    async def _resolve_startup_model(self, exclude: set[str] | None = None) -> str:
        """Pick a known-good startup model from the account's live
        model/list. Fills ONLY the unset fresh-start case — a user override
        wins upstream, and resume omits the model so the provider serves the
        thread's own last-used (the model-is-config amendment). Never
        returns None: a degraded fallback still beats the unqualified
        server default (the cold-start 400).

        Codex's own ``isDefault`` entry comes first: it tracks the account
        and the catalog (0.162.1 listed only gpt-6.x / gpt-5.6, none of the
        preference names). ``exclude`` drops a model the server refused."""
        exclude = exclude or set()
        try:
            result = await self._request("model/list", {"includeHidden": False},
                                         timeout=15.0)
            entries = [m for m in (result.get("data") or [])
                       if m.get("id") and m.get("id") not in exclude]
            available = [m["id"] for m in entries]
        except Exception as e:
            logger.warning(
                "CodexTransport: model/list failed (%s) — degraded startup "
                "fallback to %s", e, _PREFERRED_STARTUP_MODELS[0])
            return _PREFERRED_STARTUP_MODELS[0]
        for entry in entries:
            if entry.get("isDefault"):
                logger.info("CodexTransport: startup model %s (Codex's default)",
                            entry["id"])
                return entry["id"]
        for preferred in _PREFERRED_STARTUP_MODELS:
            if preferred in available:
                if preferred != _PREFERRED_STARTUP_MODELS[0]:
                    logger.info("CodexTransport: startup model %s (preferred "
                                "%s unavailable)", preferred,
                                _PREFERRED_STARTUP_MODELS[0])
                return preferred
        # Churn fallback: every preference entry retired. Avoid the
        # codex-class ids (the known-rejected class on ChatGPT auth).
        for model_id in available:
            if "codex" not in model_id:
                logger.info("CodexTransport: startup model %s (no preference-"
                            "order entry available)", model_id)
                return model_id
        logger.warning(
            "CodexTransport: model/list offered nothing suitable (%s) — "
            "degraded startup fallback to %s", available,
            _PREFERRED_STARTUP_MODELS[0])
        return _PREFERRED_STARTUP_MODELS[0]

    def _check_version(self, init_result: dict) -> None:
        ua = (init_result or {}).get("userAgent", "")
        m = re.search(r"/(\d+\.\d+\.\d+)", ua)
        found = m.group(1) if m else None
        if found != SUPPORTED_CODEX_VERSION:
            logger.warning(
                "CodexTransport: codex %s != pinned %s — the app-server "
                "protocol is version-pinned; re-run `codex app-server "
                "generate-json-schema` and the codex test suite before "
                "trusting this transport on the new version",
                found, SUPPORTED_CODEX_VERSION,
            )

    async def start(self, command: str, args: list[str], workspace: str,
                    env: dict | None = None) -> None:
        self._workspace = workspace
        self.start_spec = (command, list(args or []), workspace, dict(env) if env else None)
        self._orbital_env = self._orbital_env_of(env)
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        # Never write auth state: headless reuse of the on-disk ChatGPT-OAuth
        # login is the auth path (FINDINGS Q7). CODEX_HOME is only what the
        # given env carries (an added account's folder, spec 212).
        binary = command or "codex"
        self._popen = await asyncio.create_subprocess_exec(
            binary, "app-server",
            # A one-off question runs no tools.
            *(() if self._ephemeral else UPDATE_PLAN_ARGV),
            *self._dispatch_argv(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workspace, env=merged_env,
            # App-server event lines carry full command output; the asyncio
            # default (64 KiB) is routinely exceeded. read_jsonl_line() is
            # tolerant of ANY limit — this just sizes the fast path.
            limit=1024 * 1024,
            creationflags=win_no_window_flags(),
        )
        try:
            self._proc = psutil.Process(self._popen.pid)
        except psutil.Error:
            logger.warning("CodexTransport: could not wrap pid=%s in psutil",
                           self._popen.pid)
        # Windows: the app-server (and its shells) die with the daemon.
        from agent_os.utils.windows_job import assign_worker
        assign_worker(self._popen.pid)
        self._alive = True
        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"codex-read-{id(self)}")
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(), name=f"codex-stderr-{id(self)}")

        self._model = self._argv_model(args)
        self._effort = self._argv_effort(args)

        # clientInfo flows into the rollout `originator` (FINDINGS A6).
        init = await self._request("initialize", {"clientInfo": {
            "name": "orbital", "title": "Orbital", "version": "0.1.0"}})
        self._check_version(init)
        await self._notify("initialized")
        if self._background_reads:
            # Spec 099: one quota read per handle start, in the background so a
            # slow answer never delays the thread open.
            self._rate_limit_task = asyncio.create_task(
                self._publish_rate_limits(), name=f"codex-ratelimits-{id(self)}")
            # Spec 166: the skills Codex offers in this cwd, for the `/` picker.
            # Background too: optional discovery never delays or fails startup.
            self._skills_task = asyncio.create_task(
                self._publish_skills(), name=f"codex-skills-{id(self)}")

        if self._record_fork is not None:
            pass  # the fork's own sandbox and approval policy, nothing else
        elif self._ephemeral:
            self._resolve_mode(config_sets_mode=False)
        else:
            await self._read_config_mode(workspace)
        await self._open_thread(workspace)
        if self._dispatch_url and self._record_fork is None:
            await self._check_dispatch_mount()
        if self._background_reads:
            self._schedule_mcp_status()

    # Agent-held connectors: Codex's own MCP servers, from the same
    # ``mcpServerStatus/list`` the mount check sends (its answer is reported
    # there). A worker without Orbital's mount asks once, in the background.
    _mcp_status_task = None

    def _schedule_mcp_status(self) -> None:
        if self._dispatch_url or self._mcp_servers_sink is None:
            return
        self._mcp_status_task = asyncio.create_task(
            self._publish_mcp_status(), name=f"codex-mcpstatus-{id(self)}")

    async def _publish_mcp_status(self) -> None:
        from agent_os.daemon_v2.agent_connectors import codex_servers
        try:
            result = await self._request(
                "mcpServerStatus/list",
                {"threadId": self._thread_id, "detail": "toolsAndAuthOnly"},
                timeout=DISPATCH_CHECK_BUDGET_S)
        except Exception as e:  # noqa: BLE001 — display data only
            logger.debug("CodexTransport: mcpServerStatus/list failed (%s)",
                         str(e) or type(e).__name__)
            return
        self._publish_mcp_servers(codex_servers(result))

    async def _check_dispatch_mount(self) -> None:
        """Spec 184 §5.3: ask Codex once whether Orbital's dispatch tool is
        there. ``mcpServerStatus/list`` waits for the server's handshake by
        itself (probe 2026-11-16), so no notification is awaited first and
        ``DISPATCH_CHECK_BUDGET_S`` is the whole budget: no retry, no second
        check. Decided from the ``orbital`` entry's ``tools`` only
        (``runtimeStatus`` races Codex's own retry). Anything but "listed
        without ``dispatch``" leaves ``dispatch_mounted`` True: a timeout, an
        error (an older Codex without the method), no entry. Never fails the
        start."""
        started = time.monotonic()
        outcome = "unknown"
        try:
            result = await self._request(
                "mcpServerStatus/list",
                {"threadId": self._thread_id, "detail": "toolsAndAuthOnly"},
                timeout=DISPATCH_CHECK_BUDGET_S)
        except asyncio.TimeoutError:
            outcome = "timed out"
        except Exception as e:  # noqa: BLE001 — never fail the start on it
            outcome = f"failed ({str(e) or type(e).__name__})"
        else:
            from agent_os.daemon_v2.agent_connectors import codex_servers
            self._publish_mcp_servers(codex_servers(result))
            entry = next((e for e in (result.get("data") or [])
                          if isinstance(e, dict) and e.get("name") == "orbital"), None)
            if entry is not None:
                tools = entry.get("tools") or {}
                # A connectors-only mount has no ``dispatch``: any tool listed
                # means the server came up.
                self.dispatch_mounted = (("dispatch" in tools) if self._serves_dispatch
                                         else bool(tools))
                outcome = "mounted" if self.dispatch_mounted else "not mounted"
            else:
                outcome = "no orbital entry"
        log = logger.info if outcome == "mounted" else logger.warning
        log("CodexTransport: dispatch mount check %s in %.2fs", outcome,
            time.monotonic() - started)

    def _resolve_mode(self, *, config_sets_mode: bool) -> None:
        """Rule 4: the user's pick, else Codex's own config, else the
        manifest's unattended preset (Approve for me)."""
        if self._mode_pick and self._mode_pick in CODEX_PRESETS:
            self._mode_source = "user"
            self._mode_values = dict(CODEX_PRESETS[self._mode_pick])
        elif config_sets_mode:
            self._mode_source = "agent"
            self._mode_values = None
        else:
            self._mode_source = "orbital"
            preset = self._mode_spec.unattended or "auto-review"
            self._mode_values = dict(CODEX_PRESETS.get(preset) or CODEX_PRESETS["auto-review"])
        logger.info("CodexTransport: mode %s (%s)",
                    self._mode_pick if self._mode_source == "user" else self._mode_values,
                    self._mode_source)

    async def _read_config_mode(self, workspace: str) -> None:
        """Whether the user set Codex's own approval/sandbox in its config
        (``config/read`` with this cwd, so project layers count; verified
        2026-12-09: unset keys read as null)."""
        sets = False
        if not self._mode_pick:
            try:
                answer = await self._request(
                    "config/read", {"cwd": workspace, "includeLayers": False}, timeout=10.0)
                sets = codex_config_sets_mode((answer or {}).get("config"))
            except Exception as exc:  # noqa: BLE001 — unknown: Orbital's default
                logger.info("CodexTransport: config/read failed (%s)", exc)
        self._resolve_mode(config_sets_mode=sets)

    def _refused_unattended(self, params: dict, error: "CodexRpcError") -> bool:
        """Codex refused Orbital's own unattended default: switch to what
        ran before (``_fallback_policy``) and say so in the log. True when
        the caller should retry the open."""
        if (self._mode_source != "orbital" or "approvalsReviewer" not in params
                or error.is_active_writer_refusal()):
            return False
        self._mode_values = _fallback_policy()
        logger.warning("CodexTransport: Codex refused %s (%s); running %s instead",
                       self._mode_spec.unattended or "auto-review", error.message,
                       self._mode_values)
        return True

    async def _open_thread(self, workspace: str) -> None:
        """Open the handle's thread: resume, fork when the resume is refused
        because another app-server holds the thread, else start."""
        config = await self._apply_one_off_config(workspace) if self._ephemeral else None
        if self._model is None and not self._resume_session_id and self._record_fork is None:
            # Resume stays omit-when-no-override: the thread inherits its OWN
            # last-used model, which is qualified — not the server default
            # the fresh-start pick guards against.
            await self._pick_fresh_thread_model(workspace, config)

        method, params = self._thread_open_request(workspace)
        try:
            result = await self._request(method, params)
        except CodexRpcError as e:
            if self._refused_unattended(params, e):
                method, params = self._thread_open_request(workspace)
                result = await self._request(method, params)
            elif method != "thread/resume" or not e.is_active_writer_refusal():
                raise
            else:
                result = await self._fork_held_thread(params)
        else:
            self._resume_outcome = (
                ("resumed", None) if method == "thread/resume" else ("fresh", None))
        thread = result.get("thread") or {}
        self._thread_id = thread.get("id")
        self._rollout_path = thread.get("path")
        self._effective_model = result.get("model")
        if not self._thread_id:
            raise RuntimeError(
                f"codex thread/start returned no thread id: {result}")
        if self._record_fork is not None:
            return  # hidden: no mode, no name, no thread record
        if not self._ephemeral:
            self._report_mode(codex_preset_of(
                result.get("approvalPolicy", params.get("approvalPolicy")),
                result.get("sandbox", params.get("sandbox")),
                result.get("approvalsReviewer", params.get("approvalsReviewer"))))
        # Name only a thread nobody named (a start, a fork, an old unnamed
        # thread): a name set in the ChatGPT app is never overwritten. A
        # one-off ephemeral thread is not listed anywhere.
        self._name_wanted = not self._ephemeral and not (thread.get("name") or "").strip()
        self._publish_thread(self._thread_id, rollout_path=self._rollout_path)

    async def _fork_held_thread(self, params: dict) -> dict:
        """Spec 126 B: the thread is held by another app-server (the Codex
        desktop app keeps the writer lock while it has the thread loaded,
        not only during a turn), so take a writable copy with the full
        history: ``thread/fork`` with the SAME governance params as the
        resume (fork applies its own defaults for omitted ones). The fork's
        id goes out on turn_complete as the resume record, so later fires
        resume the fork instead of forking again. If the fork fails too, a
        fresh thread keeps the automation running and ``resume_outcome``
        says the history was lost."""
        held = params.get("threadId")
        try:
            # Forking copies the rollout (tens of MB for an old thread).
            result = await self._request("thread/fork", dict(params), timeout=120.0)
        except CodexRpcError as e:
            logger.warning(
                "CodexTransport: codex thread %s is held by another app-server "
                "and thread/fork failed (%s) — starting a fresh thread", held, e)
            fresh = {k: v for k, v in params.items() if k != "threadId"}
            if not fresh.get("model"):
                await self._pick_fresh_thread_model(fresh.get("cwd") or self._workspace)
                if self._model:
                    fresh["model"] = self._model
            result = await self._request("thread/start", fresh)
            self._resume_outcome = ("fresh", "resume_failed")
            return result
        forked = (result.get("thread") or {}).get("id")
        logger.info("CodexTransport: codex thread %s is held by another "
                    "app-server; forked to %s", held, forked)
        self._resume_outcome = ("resumed", None)
        return result

    async def _drain_stderr(self) -> None:
        try:
            while self._popen is not None and self._popen.stderr is not None:
                try:
                    line = await read_jsonl_line(self._popen.stderr)
                except LineTooLongError as e:
                    logger.warning("CodexTransport: dropped oversized "
                                   "stderr line (%s)", e)
                    continue
                if not line:
                    return
                logger.debug("codex stderr: %s",
                             line.decode("utf-8", errors="replace").rstrip())
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _read_loop(self) -> None:
        try:
            while self._popen is not None and self._popen.stdout is not None:
                try:
                    line = await read_jsonl_line(self._popen.stdout)
                except LineTooLongError as e:
                    logger.warning("CodexTransport: dropped oversized "
                                   "stdout line (%s)", e)
                    continue
                if not line:
                    break
                try:
                    msg = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    logger.warning("CodexTransport: unparseable stdout: %.200s", line)
                    continue
                try:
                    await self._route_server_message(msg)
                except Exception:
                    logger.exception("CodexTransport: routing failed: %.200s", msg)
        except asyncio.CancelledError:
            raise
        except Exception:
            # A dead reader is a dead transport: log NOW (not at GC time as
            # "Task exception was never retrieved") and kill the process —
            # codex would otherwise run the turn on orphaned, then block
            # forever on its next server->client request (the 2026-07-17
            # zombie, pid 75807). The finally block closes the turn honestly.
            logger.exception("CodexTransport: read loop died — killing "
                             "codex pid=%s",
                             getattr(self._popen, "pid", None))
            if self._popen is not None and self._popen.returncode is None:
                try:
                    self._popen.kill()
                except ProcessLookupError:
                    pass
        finally:
            # EOF or cancel. An open turn at stream end (and not stopping)
            # is an abnormal death — close it honestly so the adapter is
            # not stuck busy forever (CLIAdapter flips idle only on the
            # turn_complete chunk; its post-stream idle line is unreachable
            # on the transport path).
            if self._turn_open and not self._stopping:
                await self._event_queue.put(TransportEvent(
                    event_type="turn_complete", data=self._turn_meta("error")))
                self._turn_open = False
                if self._turn_done is not None:
                    self._turn_done.set()
            for fut in self._response_futures.values():
                if not fut.done():
                    fut.set_exception(RuntimeError("codex app-server stream ended"))
            self._alive = False

    # ------------------------------------------------------------------
    # dispatch / send
    # ------------------------------------------------------------------

    # ── Spec 224: the end-of-turn record runs on a throwaway fork ─────────

    @property
    def can_fork_record(self) -> bool:
        """A real worker thread (not a one-off question, not a fork) can have
        its record run on an ephemeral fork of itself."""
        return not self._ephemeral and self._record_fork is None

    def record_fork(self, *, fork_id: str, allow_write, dispatch_mcp: dict | None = None,
                    cut: str | None = None, refuse_tools: bool = False) -> "CodexTransport":
        """A transport forking this worker's thread at ``record_cut``: same
        argv (tools, MCP servers), model and effort as this one, so the fork's
        first request reads this thread's cache. ``fork_id`` is Orbital's
        ledger key; Codex names the fork itself. ``cut`` (default
        ``record_cut``) is the turn taken when the record was scheduled.
        ``refuse_tools``: the record is written in the reply; every write is
        refused. Codex asks nobody before a command its read-only sandbox
        allows, so a read cannot be refused, only not asked for."""
        cut = cut or self.record_cut
        if not self._thread_id or not cut:
            raise RuntimeError("no finished turn to fork from")
        fork = CodexTransport(
            dispatch_url=self._dispatch_url, serves_dispatch=self._serves_dispatch,
            long_tool_calls=self._long_tool_calls,
            extra_writable_roots=list(self._extra_writable_roots),
            mode_spec=self._mode_spec,
            record_fork={"thread_id": self._thread_id, "last_turn_id": cut,
                         "model": self._effective_model or self._model,
                         "allow_write": (lambda _p: False) if refuse_tools else allow_write,
                         "ledger_session_id": self._thread_id})
        fork._effort = self._effort
        fork.quota_key = getattr(self, "quota_key", "codex")
        fork.ledger_workspace = self.ledger_workspace
        return fork

    def record_fork_entry(self) -> dict:
        """What deleting this fork removes: nothing for an ephemeral fork;
        its rollout file if Codex wrote one anyway."""
        return {"agent": "codex", "native_id": self._thread_id,
                **({"path": self._rollout_path} if self._rollout_path else {})}

    async def run_record_turn(self, message: str) -> str:
        """One turn on the fork; the cause it completed with."""
        await self.dispatch(message)
        if self._turn_done is not None:
            await self._turn_done.wait()
        self.record_reply = "\n".join(self._final_texts)
        return self.last_turn_cause or "error"

    #: ``run_fork``'s ``on_write``: hears each file change's arguments.
    on_record_write = None
    #: The fork's reply text (for the log line), set by ``run_record_turn``.
    record_reply: str = ""

    @property
    def record_usage(self) -> dict:
        """The fork's model calls and tokens so far (``record_fork.USAGE_KEYS``)."""
        return dict((self._record_fork or {}).get("usage") or {})

    async def dispatch(self, message: str) -> None:
        """Fire-and-forget turn start; events flow via read_stream().
        The manager prefers this over send() (hasattr check)."""
        if not self._alive or self._thread_id is None:
            raise RuntimeError("codex transport not started — call start() first")
        self._begin_turn()
        self._last_input = [{"type": "text", "text": message}]
        params = self._turn_start_params(self._last_input)
        logger.info("CodexTransport: turn/start thread=%s model=%s effort=%s",
                    self._thread_id, self._effective_model or self._model,
                    params.get("effort"))
        try:
            result = await self._request("turn/start", params)
        except Exception as e:
            await self._event_queue.put(TransportEvent(
                event_type="error", data={"error": str(e)},
                raw_text=f"Error: {e}"))
            await self._event_queue.put(TransportEvent(
                event_type="turn_complete", data=self._turn_meta("error")))
            self._turn_open = False
            if self._turn_done is not None:
                self._turn_done.set()
            raise
        turn = (result.get("turn") or {})
        # Guard: turn/started notification may set _turn_id BEFORE the
        # turn/start response arrives; only update if the turn is still open
        # (the notification hasn't already closed it via turn/completed).
        if turn.get("id") and self._turn_open:
            self._turn_id = turn["id"]
        self._send_pending_name()

    #: Steering capability (SubAgentManager reads it before ``steer``).
    supports_steer = True
    #: A steer answers at once (probe 2026-11-26: same millisecond).
    STEER_TIMEOUT_S = 10.0
    #: Why the last ``steer`` returned False (see there); None after a True.
    steer_refusal: "str | None" = None

    async def steer(self, message: str) -> bool:
        """``turn/steer``: add ``message`` to the turn running now.

        ``expectedTurnId`` makes the race explicit: Codex refuses when that
        turn is over ("no active turn to steer") or another is running, and
        the caller then sends it as a new turn. True only on Codex's own
        acceptance; nothing is half-delivered (codex-cli 0.157.1 and
        0.171.0-alpha.13 share the schema).

        False leaves why in ``steer_refusal`` (SubAgentManager reads it):
        ``no_turn`` (nothing to steer: no turn open here, or Codex's own
        -32600 refusal, so the message goes out as the next turn),
        ``timeout`` (no answer in ``STEER_TIMEOUT_S``: Codex may yet apply
        it), ``failed`` (the turn is running and this Codex cannot take it:
        any other RPC error, e.g. -32601 from a CLI without ``turn/steer``,
        or a broken pipe)."""
        turn_id = self._turn_id
        if (not self._alive or self._thread_id is None or not self._turn_open
                or not turn_id or self._ephemeral):
            self.steer_refusal = "no_turn"
            return False
        text_input = {"type": "text", "text": message}
        try:
            await self._request("turn/steer", {
                "threadId": self._thread_id,
                "expectedTurnId": turn_id,
                "input": [text_input],
            }, timeout=self.STEER_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 — the caller falls back
            if isinstance(exc, asyncio.TimeoutError):
                self.steer_refusal = "timeout"
            elif (not self._turn_open or self._turn_id != turn_id
                    or (isinstance(exc, CodexRpcError) and exc.code == -32600)):
                self.steer_refusal = "no_turn"
            else:
                self.steer_refusal = "failed"
            logger.info("CodexTransport: turn/steer refused (%s): %s",
                        self.steer_refusal, exc)
            return False
        self.steer_refusal = None
        if self._last_input is not None:
            # A model re-pick re-sends the turn's input: it carries this too.
            self._last_input = [*self._last_input, text_input]
        logger.info("CodexTransport: turn/steer thread=%s turn=%s",
                    self._thread_id, turn_id)
        return True

    # ------------------------------------------------------------------
    # thread name (the title the ChatGPT app shows)
    # ------------------------------------------------------------------

    @property
    def wants_thread_name(self) -> bool:
        """True while this thread has no name and none has been sent."""
        return self._name_wanted

    def name_thread(self, name: str | None) -> None:
        """Offer this thread's name; it goes out with the next turn start."""
        text = " ".join((name or "").split())[:_THREAD_NAME_MAX]
        if self._name_wanted and text:
            self._pending_name = text

    def _send_pending_name(self) -> None:
        name, thread_id = self._pending_name, self._thread_id
        if not (self._name_wanted and name and thread_id):
            return
        self._name_wanted = False
        self._pending_name = None
        self._name_task = asyncio.create_task(
            self._set_thread_name(thread_id, name), name=f"codex-name-{id(self)}")

    async def _set_thread_name(self, thread_id: str, name: str) -> None:
        """``thread/name/set``. Display only: an older Codex without the
        method, a slow answer or a lasting error leaves the thread as it was.

        A refusal is tried again a few times: in the first moments of a
        thread's first turn Codex has not written its rollout yet and answers
        "rollout … is empty" (0.171 on Windows, 50 ms after ``turn/start``)."""
        waits = iter(_THREAD_NAME_RETRY_S)
        while True:
            try:
                await self._request("thread/name/set",
                                    {"threadId": thread_id, "name": name},
                                    timeout=_THREAD_NAME_TIMEOUT_S)
            except asyncio.CancelledError:
                raise
            except CodexRpcError as e:
                wait = None if e.code == _METHOD_NOT_FOUND else next(waits, None)
                if wait is None or not self._alive or self._thread_id != thread_id:
                    logger.info("CodexTransport: thread %s keeps its default name "
                                "(thread/name/set: %s)", thread_id,
                                (e.message or str(e))[:200])
                    return
                logger.debug("CodexTransport: thread/name/set refused (%s); "
                             "again in %.1fs", e.message or e, wait)
                await asyncio.sleep(wait)
            except Exception as e:  # noqa: BLE001 — never touches the turn
                logger.debug("CodexTransport: thread/name/set failed (%s)",
                             str(e) or type(e).__name__)
                return
            else:
                logger.info("CodexTransport: named thread %s", thread_id)
                return

    def _turn_start_params(self, turn_input: list) -> dict:
        params: dict = {"threadId": self._thread_id, "input": turn_input}
        if self._external_sandbox:
            # Constraint 7: Orbital's own sandbox wraps the process; Codex
            # skips internal enforcement. Tagged-object form exists ONLY on
            # turn/start (param asymmetry).
            params["sandboxPolicy"] = {"type": "externalSandbox"}
        effort = getattr(self, "_effort", None)
        if effort:
            # Spec 149: the thinking level, per turn (protocol: "this turn and
            # subsequent turns"). Omitted = the model's own default.
            params["effort"] = effort
        return params

    async def _retry_ran_out(self) -> str:
        """Returns Codex's words once a retry brought nothing in time. Only a
        one-off question ever notes a retry."""
        while True:
            await self._retry_noted.wait()
            self._retry_noted.clear()
            await asyncio.sleep(ONE_OFF_RETRY_WAIT_S)
            if self._retrying is not None:
                return self._retrying

    async def send(self, message: str) -> str | None:
        """Blocking ABC variant: dispatch + wait for the turn boundary."""
        try:
            await self.dispatch(message)
        except Exception as e:
            return f"Error: codex dispatch failed: {e}"
        waiting = asyncio.ensure_future(self._turn_done.wait())
        gave_up = asyncio.ensure_future(self._retry_ran_out())
        try:
            await asyncio.wait({waiting, gave_up}, timeout=600.0,
                               return_when=asyncio.FIRST_COMPLETED)
            if not waiting.done():
                if gave_up.done():
                    return f"Error: codex is waiting to try again: {gave_up.result()}"
                return "Error: codex turn did not complete within 600s"
        finally:
            waiting.cancel()
            gave_up.cancel()
        if self._ephemeral and self.last_turn_cause != "success":
            # Half an answer of a failed turn is not an answer.
            return f"Error: the turn did not complete ({self.last_turn_cause or 'error'})"
        return "\n".join(self._final_texts) or "(no response)"

    # ------------------------------------------------------------------
    # approval responses
    # ------------------------------------------------------------------

    async def respond_to_permission(self, permission_id: str, approved: bool) -> None:
        """Boolean wire (existing /approve + /deny REST): True -> accept;
        False -> decline — the turn CONTINUES and the agent adapts
        (FINDINGS A4d). 'Deny & stop' is the explicit cancel path below."""
        await self.respond_to_permission_decision(
            permission_id, "accept" if approved else "decline")

    async def respond_to_permission_decision(self, permission_id: str,
                                             decision: str) -> None:
        if decision not in _VALID_DECISIONS:
            raise ValueError(f"unsupported codex approval decision: {decision}")
        pending = self._pending_approvals.pop(permission_id, None)
        self._pending_approval_data.pop(permission_id, None)
        if pending is None:
            return
        self._status_changed()
        await self._send_raw({"jsonrpc": "2.0", "id": pending["rpc_id"],
                              "result": {"decision": decision}})

    _read_only = False

    def set_read_only(self) -> None:
        """Start this process unable to change anything (spec 226), whatever
        the user's mode or Codex's config says. Before ``start`` only."""
        self._read_only = True

    async def set_permission_mode(self, mode: str) -> bool:
        """A preset change applies at the worker's next message: the
        conversation's pick differs from the spawn's, so the manager rebuilds
        it with ``thread/resume`` carrying the new preset (a turn-level
        sandbox object would drop the writable roots the spawn set)."""
        return False

    # ------------------------------------------------------------------
    # stream / lifecycle
    # ------------------------------------------------------------------

    async def read_stream(self) -> AsyncIterator[TransportEvent]:
        while self._alive:
            try:
                event = await asyncio.wait_for(self._event_queue.get(), timeout=0.5)
                yield event
            except asyncio.TimeoutError:
                continue

    async def stop(self) -> None:
        self._stopping = True
        # 1. Pending approvals: Stop while a question is open == the
        #    "Deny & stop" semantic -> cancel (turn ends `interrupted`),
        #    not decline (which would let the turn run on into the kill).
        for request_id in list(self._pending_approvals):
            try:
                await self.respond_to_permission_decision(request_id, "cancel")
            except Exception:
                logger.debug("CodexTransport.stop: cancel of %s failed",
                             request_id, exc_info=True)
        for interaction_id in list(self._pending_interactions):
            try:
                await self.respond_to_interaction(interaction_id, selection="cancel")
            except Exception:
                logger.debug("CodexTransport.stop: cancel of %s failed",
                             interaction_id, exc_info=True)
        self._pending_interactions.clear()
        # 2. Interrupt the open turn — requires threadId AND turnId. The
        #    ~2 ms ack stops the model loop only; the in-flight exec keeps
        #    running and is killed by the tree-walk below.
        if self._turn_id is not None and self._thread_id is not None:
            try:
                await self._request("turn/interrupt",
                                    {"threadId": self._thread_id,
                                     "turnId": self._turn_id}, timeout=2.0)
            except Exception:
                logger.debug("CodexTransport.stop: interrupt best-effort failed",
                             exc_info=True)
        # 3a. Spec 224: a record fork Codex wrote to disk after all (not
        #     ephemeral) is deleted while its app-server is still up.
        if self._record_fork is not None and self._thread_id and self._rollout_path:
            try:
                await self._request("thread/delete", {"threadId": self._thread_id},
                                    timeout=10.0)
            except Exception:
                logger.warning("CodexTransport: record fork %s not deleted by Codex",
                               self._thread_id, exc_info=True)
        # 3. Unsubscribe (there is no shutdown RPC).
        if self._thread_id is not None:
            try:
                await self._request("thread/unsubscribe",
                                    {"threadId": self._thread_id}, timeout=2.0)
            except Exception:
                logger.debug("CodexTransport.stop: unsubscribe best-effort failed",
                             exc_info=True)
        # 4. Reader down BEFORE the kill so EOF handling cannot emit a
        #    spurious error-turn_complete mid-teardown.
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._reader_task = None
        self._stderr_task = None
        # 5. Tree-walk kill: SIGTERM alone leaks in-flight execs (reparent
        #    to pid 1). Reuses the Piece-3 reap — NOT a codex-specific one.
        if self._proc is not None:
            try:
                from agent_os.agent.transports.process_kill import kill_process_tree
                outcome = await kill_process_tree(self._proc, label="codex")
                if not outcome.parent_dead:
                    logger.error("CodexTransport.stop: codex app-server "
                                 "survived kill; PID may leak")
            except Exception:
                logger.exception("CodexTransport.stop: kill_process_tree raised")
        elif self._popen is not None and self._popen.returncode is None:
            # psutil wrap failed at start() — no tree handle, but never
            # leave the root process running. Direct kill is the floor.
            try:
                self._popen.kill()
            except ProcessLookupError:
                pass
        # 6. Close stdio, drop refs.
        if self._popen is not None and self._popen.stdin is not None:
            try:
                self._popen.stdin.close()
            except Exception:
                pass
        self._popen = None
        self._proc = None
        self._alive = False

    def is_alive(self) -> bool:
        return (self._alive and self._popen is not None
                and self._popen.returncode is None)

    @property
    def session_id(self) -> str | None:
        return self._thread_id

    @property
    def resume_outcome(self) -> tuple[str, str | None]:
        return self._resume_outcome

    # ------------------------------------------------------------------
    # resume pre-check
    # ------------------------------------------------------------------

    @staticmethod
    def resume_source_path(record: dict, *, home: str | None = None) -> str | None:
        """The rollout JSONL a thread record resolves to, or None.

        The saved ``rollout_path`` when it is still there; else the exact
        thread id looked up in the sessions store of ``home`` (spec 212: the
        account's folder from ``launch_env``, whose ``sessions`` links to the
        normal home's), else ``$CODEX_HOME`` or ``~/.codex``. Metadata only —
        the file is never opened. Shared by the resume pre-check and the
        spec 128 dispatch path block."""
        path = record.get("rollout_path")
        if path and os.path.isfile(path):
            return path
        thread_id = record.get("session_id")
        if not thread_id:
            return None
        home = home or os.environ.get("CODEX_HOME") or os.path.join(
            os.path.expanduser("~"), ".codex")
        pattern = os.path.join(home, "sessions", "*", "*", "*",
                               f"rollout-*-{thread_id}.jsonl")
        matches = sorted(_glob.glob(pattern))
        return matches[-1] if matches else None

    @staticmethod
    def resume_source_exists(record: dict, *, home: str | None = None) -> bool:
        """Pre-check the rollout file before resuming. Codex pruning policy
        is unmeasured (R4 open) — never trust the resume call to fail
        loudly; a fresh start must never look like a resume."""
        return CodexTransport.resume_source_path(record, home=home) is not None


# ----------------------------------------------------------------------
# Short-lived quota probe (spec 099)
# ----------------------------------------------------------------------

def _codex_text_parts(items) -> str:
    """Text of a codex/MCP content list: the ``text`` of each text-like part."""
    if not isinstance(items, list):
        return ""
    parts = []
    for part in items:
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif part.get("type") in ("image", "inputImage"):
                parts.append("[image]")
    return "\n".join(parts)


def _codex_tool_item(itype, item: dict, *, completed: bool) -> "TransportEvent | None":
    """Spec 100: a codex tool-shaped ThreadItem as a ``tool_use`` event.

    Covers the tool items besides commandExecution/fileChange. Keyed by the
    item id, emitted on item/started and again (with ``result``) on
    item/completed. The payloads are not a stable public contract (schema
    pinned at codex-cli 0.144.5), so every field is read defensively: an
    unknown type or a malformed item yields None — skip the row, never fail
    the turn.
    """
    try:
        result = None
        is_error = False
        item_id = item.get("id")
        if itype == "subAgentActivity":
            # One row per sub-agent, named like Claude Code's. Its start and
            # its end are separate items, so the row is keyed by its thread.
            kind = item.get("kind")
            if kind not in ("started", "completed", "interrupted"):
                return None
            name = "Agent"
            args = {"description": (item.get("agentPath") or "").rsplit("/", 1)[-1]}
            item_id = item.get("agentThreadId")
            completed = kind != "started"
        elif itype == "mcpToolCall":
            server, tool = item.get("server") or "", item.get("tool") or "tool"
            name = f"{server}.{tool}" if server else str(tool)
            args = item.get("arguments")
            if completed:
                error = item.get("error")
                if isinstance(error, dict) and error.get("message"):
                    result, is_error = str(error["message"]), True
                else:
                    res = item.get("result")
                    result = _codex_text_parts(
                        res.get("content") if isinstance(res, dict) else None)
        elif itype == "dynamicToolCall":
            namespace, tool = item.get("namespace"), item.get("tool") or "tool"
            name = f"{namespace}.{tool}" if namespace else str(tool)
            args = item.get("arguments")
            if completed:
                result = _codex_text_parts(item.get("contentItems"))
                is_error = item.get("success") is False
        elif itype == "webSearch":
            name = "webSearch"
            args = {"query": item.get("query") or ""}
            if isinstance(item.get("action"), dict):
                args["action"] = item["action"]
            if completed:
                result = ""
        elif itype == "imageView":
            name = "imageView"
            args = {"path": item.get("path") or ""}
            if completed:
                result = ""
        elif itype == "imageGeneration":
            # ``result`` is the image payload itself; never the row text.
            name = "imageGeneration"
            args = {"prompt": item.get("revisedPrompt") or ""}
            if completed:
                result = str(item.get("savedPath") or "")
        elif itype == "collabAgentToolCall":
            name = str(item.get("tool") or "collabAgent")
            args = {"prompt": item.get("prompt") or "", "model": item.get("model")}
            if completed:
                result = ""
        else:
            return None
        status = item.get("status")
        if completed and status == "failed":
            is_error = True
        if not isinstance(args, dict):
            args = {} if args is None else {"arguments": args}
        data: dict = {
            "tool_name": name,
            "tool_id": item_id,
            "tool_input": args,
            "status": status,
        }
        if completed:
            data["result"] = result or ""
            data["is_error"] = is_error
            raw_text = f"[{name} {'failed' if is_error else 'finished'}]"
        else:
            raw_text = f"[Running {name}]"
        return TransportEvent(event_type="tool_use", data=data, raw_text=raw_text)
    except Exception:
        logger.debug("CodexTransport: skipping malformed %s item", itype, exc_info=True)
        return None


async def fetch_codex_rate_limits(binary: str = "codex", *,
                                  timeout: float = 10.0,
                                  env: dict | None = None,
                                  method: str = "account/rateLimits/read",
                                  params: dict | None = None,
                                  ) -> dict | None:
    """Spawn ``<binary> app-server`` just long enough to answer
    ``account/rateLimits/read`` (initialize → initialized → read → kill).

    For when no live codex handle exists. Async, bounded by ``timeout`` in
    total, and never raises: any failure (binary missing, not logged in,
    protocol drift, timeout) returns None. Same handshake as
    ``codex_models.read_model_ids``. ``env`` (spec 212): the account's
    ``launch_env``; None inherits the daemon's, as before. ``method`` lets
    :func:`fetch_codex_account` ride the same handshake.
    """
    proc = None

    async def exchange() -> dict:
        def send(obj: dict) -> None:
            proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))

        async def read_response(rpc_id: int) -> dict:
            while True:
                line = await read_jsonl_line(proc.stdout)
                if not line:
                    raise RuntimeError(
                        "codex app-server closed the stream before responding")
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("id") == rpc_id:
                    if "error" in msg:
                        raise RuntimeError(f"codex error: {msg['error']}")
                    return msg.get("result") or {}

        send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"clientInfo": {
                  "name": "orbital", "title": "Orbital", "version": "0.1.0"}}})
        await proc.stdin.drain()
        await read_response(1)
        send({"jsonrpc": "2.0", "method": "initialized"})
        request = {"jsonrpc": "2.0", "id": 2, "method": method}
        if params is not None:
            request["params"] = params
        send(request)
        await proc.stdin.drain()
        return await read_response(2)

    try:
        proc = await asyncio.create_subprocess_exec(
            binary, "app-server",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=1024 * 1024,
            creationflags=win_no_window_flags(),
            **({"env": env} if env is not None else {}),
        )
        return await asyncio.wait_for(exchange(), timeout)
    except Exception as exc:  # noqa: BLE001 — display data, never raise
        logger.info("codex %s probe unavailable (%s: %s)", method,
                    type(exc).__name__, exc)
        return None
    finally:
        # The whole tree: on Windows `codex` is npm's codex.CMD, and killing
        # only cmd.exe left node + codex.exe running after every usage read.
        await kill_spawned_tree(proc, label="codex rate-limit probe")


async def fetch_codex_account(binary: str = "codex", *, env: dict | None = None,
                              timeout: float = 10.0) -> dict | None:
    """Spec 212: ``account/read`` over a short-lived app-server with the
    account's env — ``{account: {type, email, planType} | null,
    requiresOpenaiAuth}`` (no workspace id), read without reading any token
    and with ``refreshToken: false`` (no token refresh is asked for). None
    on any failure."""
    return await fetch_codex_rate_limits(binary, timeout=timeout, env=env,
                                         method="account/read",
                                         params={"refreshToken": False})
