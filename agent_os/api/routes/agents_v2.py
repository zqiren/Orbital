# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""REST endpoints for Agent OS v2 API.

All endpoints use /api/v2/ prefix. No v1 routes. snake_case in request/response.
"""

import asyncio
import inspect
import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Query, UploadFile, File
from fastapi.responses import JSONResponse
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from agent_os.agent.providers.types import (
    AUTH_FAILURE_PHRASES, is_rejected_credential, unwrap_provider_message,
)
from agent_os.agent.prompt_builder import Autonomy
from agent_os.agent.skills import SkillLoader
from agent_os import people
from agent_os.agent.skill_catalog import SkillCatalog
from agent_os.agent.supervisor import strip_supervisor
from agent_os.agents.setup_types import not_ready, status_ready
from agent_os.daemon_v2.agent_md_seeder import (
    AGENT_MD_FILENAME,
    is_seeded_agent_md,
    reseed_project_agent_md,
    seed_project_agent_md,
)
from agent_os.daemon_v2.default_skills_installer import install_default_skills
from agent_os.daemon_v2.sub_agent_transcript import (
    BRIEF_CHUNK, read_sub_agent_briefs, read_sub_agent_summary,
)
from agent_os.daemon_v2.provider_errors import ProviderConfigError
from agent_os.daemon_v2.recap import is_worker_command
from agent_os.onboarding.deferred_seed import DEFERRED_SEED_FIELD, ensure_project_seeded
from agent_os.utils.file_lock import (
    FileLockError,
    LOCK_RETRY_DELAYS as _LOCK_RETRY_DELAYS,
    retry_session_lock,
)
from agent_os.utils.text_io import read_user_file
from agent_os.agent.project_paths import ProjectPaths
from agent_os.api import daemon_rows
from agent_os.api.routes._attachment_formatter import (
    validate_attachments,
    format_prefix,
)
from agent_os.api.routes._skill_formatter import format_skill_prefix

logger = logging.getLogger(__name__)


def provider_error_detail(e: ProviderConfigError) -> dict:
    """The 400 body of a refused start/inject: ``{code, message}`` plus the
    error's extra fields (``agent_signed_out``: ``agent``, ``agent_name``)."""
    return {"code": e.code, "message": str(e), **getattr(e, "fields", {})}

router = APIRouter(prefix="/api/v2")


# ---- Request/Response models ----

class CreateProjectRequest(BaseModel):
    # Spec 082: legacy `model` / `api_key` / `base_url` / `provider` / `sdk`
    # are NOT declared here any more. They are extra fields — pydantic ignores
    # them by default, so an older SPA never 422s; `_warn_legacy_llm_fields`
    # logs them once. What a project stores now is a card reference.
    name: str
    workspace: str
    # None = follow the global default card.
    card_id: str | None = None
    # Batch 1110 (dsh pass): the sticky pin at creation, validated like the
    # PUT's; it used to be silently dropped as an unknown field.
    default_pinned_target: str | None = None
    autonomy: str | None = None
    instructions: str | None = None
    agent_slug: str | None = None
    enabled_sub_agents: list[str] | None = None
    disabled_sub_agents: list[str] | None = None
    sub_agent_deployment_instructions: str | None = Field(
        default=None, max_length=4000,
    )
    agent_credentials: dict | None = None
    agent_name: str | None = None
    is_scratch: bool = False
    notification_prefs: dict | None = None
    llm_fallback_models: list[dict] | None = None
    budget_limit_usd: float | None = None
    budget_action: str | None = None
    budget_period: str | None = None
    budget_currency: str | None = None
    # Spec 084 §3.3: a derived name (the import wizard's folder basename) may
    # be suffixed -2, -3, … when taken. Default False keeps an explicit,
    # user-typed duplicate 409ing loudly in the create-project modal.
    auto_unique_name: bool = False
    # Spec 117 D1 — 安全模式 / Safe mode. Omitted → stored as False: a NEW
    # project is open. (The dataclass/store default is True so a record
    # WITHOUT the key — written by an older build — stays in safe mode.)
    safe_mode: bool | None = None

    @field_validator("sub_agent_deployment_instructions", mode="before")
    @classmethod
    def normalize_sub_agent_deployment_instructions(cls, value):
        return value.strip() if isinstance(value, str) else value


class ProjectUpdate(BaseModel):
    # Spec 082: legacy `model` / `api_key` / `base_url` / `provider` / `sdk`
    # are gone (see CreateProjectRequest). `card_id` is applied whenever it is
    # PRESENT in the body — explicit null means "follow the global default" —
    # so it cannot ride the generic drop-None merge below.
    name: str | None = None
    card_id: str | None = None
    autonomy: str | None = None
    instructions: str | None = None
    agent_slug: str | None = None
    enabled_sub_agents: list[str] | None = None
    disabled_sub_agents: list[str] | None = None
    sub_agent_deployment_instructions: str | None = Field(
        default=None, max_length=4000,
    )
    # Spec 011 — per-project connector enablement (gates tool reflection).
    enabled_connectors: list[str] | None = None
    agent_credentials: dict | None = None
    agent_name: str | None = None
    project_goals_content: str | None = None
    user_directives_content: str | None = None
    notification_prefs: dict | None = None
    llm_fallback_models: list[dict] | None = None
    budget_limit_usd: float | None = None
    budget_action: str | None = None
    # P3-F coupled removal: the legacy ``budget_spent_usd`` /
    # ``runtime_budget_spent_usd`` PUT request aliases are GONE. The ledger owns
    # spend; the only reset surface is ``reset_budget_anchor: true`` (total
    # mode). The release rule guarantees no shipped frontend depends on these.
    # Budget Piece 1, Task 4 — additive derived-cost window config.
    budget_period: str | None = None  # "daily"|"weekly"|"monthly"|"total"
    budget_currency: str | None = None  # ISO 4217; explicit set overrides the
    #                                     provider-derived default
    # "reset spend window" = set budget_anchor_ts to now. A direct ISO value is
    # also honored (mirrors the legacy runtime reset's direct-value pattern).
    reset_budget_anchor: bool | None = None
    budget_anchor_ts: str | None = None
    # TOFU network grants (Plan 2 Task 2): bare registrable domains the user
    # has approved for this project; wildcarded at NetworkRules-build time.
    approved_domains: list[str] | None = None
    # TOFU pending requests (Plan 2 Task 7): lets Settings → Network access
    # persist dismissals (and any other pending-list edit) through this same
    # PUT rather than a dedicated route.
    pending_domain_requests: list[dict] | None = None
    # Workbench privacy toggle (Task 5): exclude this project from the global
    # Workbench view (its verbatim user quotes stay off the aggregated, relay-
    # served surface). Persists automatically via the generic ``updates`` merge.
    workbench_exclude_global: bool | None = None
    # Spec 117 — the safe-mode switch and the "always allow" executables
    # (replace-list semantics, like ``approved_domains``). Pending
    # unsandboxed runs are answered through their own resolve route, never
    # edited raw here.
    safe_mode: bool | None = None
    unsandboxed_executables: list[str] | None = None
    # The project's sticky pin (keyless onboarding contract §2). Tri-state on
    # PRESENCE like ``card_id``: omitted = untouched, null = clear (Orbital),
    # a slug = that worker. An unknown slug is a 400.
    default_pinned_target: str | None = None

    @field_validator("sub_agent_deployment_instructions", mode="before")
    @classmethod
    def normalize_sub_agent_deployment_instructions(cls, value):
        return value.strip() if isinstance(value, str) else value


class StartAgentRequest(BaseModel):
    project_id: str
    initial_message: str | None = None
    # Optional Format-1 user-facing chat id. Omitting it means
    # "use ``DEFAULT_SESSION_ID``" — see
    # ``TASK/ACTIVE-session-and-queue-model.md`` and the F7 audit.
    session_id: str | None = None


_MIME_PATTERN = re.compile(r"^[\w.+-]+/[\w.+-]+$")


class InjectAttachment(BaseModel):
    """A single attachment reference passed to /inject.

    Uploaded (default): ``path`` is workspace-relative (the upload endpoint
    stores files under ``uploads/``). The route validates the path resolves
    inside the workspace and that the declared size matches the file on disk
    before building the ``<attached_files>...</attached_files>`` prefix. No size
    cap here: the file is already on disk, and the upload route enforces the
    relay's cap (``files_v2.upload_file``).

    ``local=True`` (desktop app, attach by path): ``path`` is the absolute path
    of the user's own file, read in place; the route realpaths it, requires a
    regular file, and takes the size from disk. No size cap. An old SPA never
    sends ``local``; an old daemon would refuse the absolute path (422).
    """

    path: str
    mime: str
    size: int
    local: bool = False

    @field_validator("path")
    @classmethod
    def reject_empty_or_nul(cls, v: str) -> str:
        if not v or len(v) > 4096:
            raise ValueError("path empty or too long")
        if "\x00" in v:
            raise ValueError("path contains NUL")
        return v

    @field_validator("mime")
    @classmethod
    def validate_mime(cls, v: str) -> str:
        if not _MIME_PATTERN.match(v):
            raise ValueError("invalid mime type")
        return v

    @field_validator("size")
    @classmethod
    def validate_size(cls, v: int) -> int:
        if v < 0:
            raise ValueError("size out of range")
        return v

    @model_validator(mode="after")
    def check_kind(self) -> "InjectAttachment":
        v = self.path
        if self.local:
            if not os.path.isabs(v):
                raise ValueError("local file path must be absolute")
            return self
        if len(v) > 1024:
            raise ValueError("path empty or too long")
        if v.startswith("/") or v.startswith("\\"):
            raise ValueError("path must be relative")
        # Normalise backslash separators before splitting so a Windows-style
        # relative path like ``uploads\\foo.png`` is treated the same as
        # ``uploads/foo.png`` for the purpose of '..' detection.
        parts = v.replace("\\", "/").split("/")
        if any(p == ".." for p in parts):
            raise ValueError("path may not contain '..' segments")
        return self


class InjectSkill(BaseModel):
    """The skill picked in the composer's ``/`` menu (spec 132).

    ``path`` is the SKILL.md path the catalog returned; the route re-resolves
    it against ``SkillCatalog`` and refuses anything else. ``key`` is the
    catalog key, informational only — the catalog entry names the block.
    """

    key: str = Field(default="", max_length=512)
    path: str = Field(max_length=4096)


class InjectWorktree(BaseModel):
    new: bool = False
    path: str | None = None


class InjectAskAnswer(BaseModel):
    """One answered ask: its id and the user's own words."""

    id: str
    answer: str


class InjectRequest(BaseModel):
    content: str
    target: str | None = None
    nonce: str | None = None
    # Spec 074 added this to tell a composer-pin send from an @mention. Spec
    # 091 deleted the @mention path: every ``target`` send is now
    # ``initiator="user_pinned"`` (wake-suppressed dispatch; the management
    # LLM takes zero turns) whatever this says. Still accepted, and ignored,
    # so a cached older SPA — which sends it, or omits it on an old @mention —
    # never gets a 422.
    pinned: bool = False
    # Spec 146: this message answers the ask showing in the composer. The
    # client builds the row's wording; the daemon closes the ask.
    ask_id: str | None = None
    ask_answer: str | None = None  # the user's own words, without the wire prefix
    # Several asks answered in one message (the composer's card lists them
    # all). Wins over the two fields above, which the client still fills with
    # the first answer for a daemon that does not know this one.
    ask_answers: list[InjectAskAnswer] | None = None
    # Spec 225: this send hands a to-do (an ask id in this project) to a new
    # session. After the send, the session gets the ask's card row, so the
    # To-do page links the to-do to it. Unlike ``ask_id`` the ask stays open.
    # An older daemon ignores the field (the to-do just stays session-less).
    todo_id: str | None = None
    attachments: list[InjectAttachment] | None = None
    # Spec 230: the latest message sent again. Its row is stored
    # (``_meta.retry``) and answered like any other; the chat does not draw it.
    retry: bool = False
    # Spec 132: one skill per message, sent as a ``<use_skill>`` block after
    # the attachments block. An old SPA never sends it; an old daemon ignores
    # it (pydantic default).
    skill: InjectSkill | None = None
    # F1 (user-facing chat thread id) — select which chat session within
    # the project to deliver the message to. Omitting it means "use
    # ``DEFAULT_SESSION_ID``", i.e. single-loop back-compat. See
    # ``TASK/ACTIVE-session-and-queue-model.md`` and
    # ``TASK/INVESTIGATION-session-id-canonical-audit.md`` (F7). Sessions of
    # a project run in parallel (spec 155): naming one never waits for
    # another.
    session_id: str | None = None
    # Spec 180: the Workbench routed this send ("Orbital chose this
    # project"). Stamped on the session only when this send creates it; an
    # older daemon ignores it.
    routed_by: Literal["model", "agent", "fallback"] | None = None
    # Session worktree (2026-12-03): the composer's working-folder choice for
    # a session this send creates — ``{"new": true}`` (Orbital makes a
    # worktree) or ``{"path": <an existing checkout>}``. Ignored for a session
    # that already exists (the choice is fixed); an older daemon ignores it.
    worktree: InjectWorktree | None = None
    # Supervisor mode: the composer's toggle, stored on the session. Absent
    # (a queued item, an automation, an older client) keeps the stored state.
    supervisor: bool | None = None

    @field_validator("content")
    @classmethod
    def reject_encoding_corruption(cls, v: str) -> str:
        if "\ufffd" in v:
            raise ValueError(
                "Request contains invalid UTF-8 characters (possible terminal"
                " encoding issue). Use Python with explicit UTF-8 encoding for"
                " non-ASCII text, or send from the desktop app."
            )
        return v

    @field_validator("attachments")
    @classmethod
    def cap_attachment_count(cls, v):
        if v is not None and len(v) > 10:
            raise ValueError("too many attachments (max 10)")
        return v


class ApproveRequest(BaseModel):
    tool_call_id: str
    reply_text: str | None = None
    approve_all: bool = False
    response_payload: str | None = None  # User text input for MFA codes etc.
    session_id: str | None = None  # which session's approval (defaults to holder)
    # A worker's question form, answered on its card: {field id: value}.
    answers: dict | None = None


class DenyRequest(BaseModel):
    tool_call_id: str
    reason: str
    session_id: str | None = None  # which session's approval (defaults to holder)
    # Codex "Deny & stop": route decision="cancel" (turn ends `interrupted`)
    # instead of the default decline (turn continues). Ignored by transports
    # without a decision vocabulary.
    stop_turn: bool = False
    # What to change in a new request to a person before it is sent (spec 226).
    # Only ``send_to_person`` reads it; a plain cancel leaves it out.
    feedback: str | None = None


class SessionScopedRequest(BaseModel):
    """Body for lifecycle verbs that act on a specific chat session.

    ``session_id`` identifies which session in the project to act on, so the
    UI can target the session it has open (not just the default sentinel).
    Optional for backward compatibility; the frontend passes the active id.
    """
    session_id: str | None = None


class TriggerToggleRequest(BaseModel):
    enabled: bool


class TriggerScheduleBody(BaseModel):
    """The `schedule` sub-object of a schedule trigger.

    `human` is the display caption the UI shows instead of the raw cron. The
    web form derives it from the chosen preset (localized), so it is optional
    here — the agent tool supplies its own free-text version.
    """
    cron: str
    human: str | None = None
    timezone: str = "UTC"


class TriggerCreateRequest(BaseModel):
    name: str
    type: Literal["schedule", "file_watch"]
    task: str
    enabled: bool = True
    schedule: TriggerScheduleBody | None = None
    watch_path: str | None = None
    patterns: list[str] | None = None
    recursive: bool = False
    debounce_seconds: int = 5
    # Spec 079: the sub-agent handle chosen to run this automation. Omitted or
    # null = the management agent runs it (today's behaviour and the default).
    agent: str | None = None
    # Session import (contract §6): fires continue this session instead of
    # minting one; ``imported_from`` marks an imported automation.
    session_id: str | None = None
    imported_from: dict | None = None


class TriggerUpdateRequest(BaseModel):
    """Partial update. Every field is optional; only the ones actually sent
    are applied (`exclude_unset`), so the long-standing `{"enabled": false}`
    body keeps working untouched.
    """
    name: str | None = None
    task: str | None = None
    enabled: bool | None = None
    schedule: TriggerScheduleBody | None = None
    watch_path: str | None = None
    patterns: list[str] | None = None
    recursive: bool | None = None
    debounce_seconds: int | None = None
    # Spec 079. Applied explicitly rather than through the shared
    # drop-the-nulls merge below, because an explicit null is how the picker
    # hands an automation back to Orbital.
    agent: str | None = None


class BulkDeleteRequest(BaseModel):
    prefix: str | None = None
    project_ids: list[str] | None = None
    before: str | None = None  # ISO datetime string


# ---- Dependency holders (set during app creation) ----

_project_store = None
_agent_manager = None
_ws_manager = None
_sub_agent_manager = None
_setup_engine = None
_settings_store = None
_credential_store = None
_trigger_manager = None
_provider_registry = None
_lifecycle_observer = None
_pinned_consolidation = None


def configure(project_store, agent_manager, ws_manager, sub_agent_manager=None,
              setup_engine=None, settings_store=None, credential_store=None,
              trigger_manager=None, provider_registry=None, lifecycle_observer=None):
    """Called by app factory to inject dependencies."""
    global _project_store, _agent_manager, _ws_manager, _sub_agent_manager, _setup_engine, _settings_store, _credential_store, _trigger_manager, _provider_registry, _lifecycle_observer, _pinned_consolidation
    _project_store = project_store
    _agent_manager = agent_manager
    _ws_manager = ws_manager
    _sub_agent_manager = sub_agent_manager
    _setup_engine = setup_engine
    _settings_store = settings_store
    _credential_store = credential_store
    _trigger_manager = trigger_manager
    _provider_registry = provider_registry
    _lifecycle_observer = lifecycle_observer
    # Spec 074: pinned-chat consolidation coordinator (unpin/retarget +
    # quiescence triggers). Built here — configure() is the one place that
    # holds both the agent manager and the lifecycle observer — and wired to
    # the observer's pinned-terminal hook so every suppressed terminal event
    # starts/resets the quiet-period timer.
    if agent_manager is not None:
        # A queued answer the user takes back reopens the asks it closed.
        from agent_os.api.routes.workbench import reopen_answers
        agent_manager.on_answers_withdrawn = reopen_answers
        from agent_os.daemon_v2.pinned_consolidation import (
            PinnedConsolidationCoordinator,
        )
        _pinned_consolidation = PinnedConsolidationCoordinator(
            agent_manager, project_store,
        )
        if lifecycle_observer is not None:
            lifecycle_observer.pinned_terminal_hook = (
                _pinned_consolidation.note_pinned_terminal
            )
            # An assigned queue item is closed by its worker's terminal event
            # (2026-09-05). The dispatcher gets the event first and reports
            # whether it settled the item; only then is the wake suppressed.
            lifecycle_observer.queue_terminal_hook = (
                agent_manager.on_queue_worker_terminal
            )
    else:
        _pinned_consolidation = None


def _provider_currency(provider: str, model: str) -> str:
    """Resolve the ISO-4217 currency for a project's primary provider/model.

    Used when a budget limit is set without an explicit ``budget_currency`` —
    the limit defaults to the provider's currency at that moment and is never
    auto-changed afterward. Resolves via the tiered-rates table (which already
    carries the override-aware currency) and falls back to USD on any failure.
    """
    try:
        from agent_os.agent.pricing import resolve_rates
        return resolve_rates(provider, model).currency
    except Exception:  # noqa: BLE001 — currency default must never 500 a save
        logger.warning(
            "currency resolution failed for provider=%s model=%s; defaulting USD",
            provider, model, exc_info=True,
        )
        return "USD"


# ---- Helpers ----

def _workspace_is_empty(workspace: str) -> bool:
    """True if the workspace has no user content (ignoring Orbital's own scaffold
    — orbital/ and the AGENTS.md seeded at project creation — and dotfiles).
    Reported on the project as ``is_empty_workspace``.
    """
    if not workspace or not os.path.isdir(workspace):
        return True
    try:
        for name in os.listdir(workspace):
            if name == "orbital" or name.startswith("."):
                continue
            # The seed is written at creation, so counting it made every new
            # project look imported. An AGENTS.md the user wrote or edited is
            # still content.
            if name == AGENT_MD_FILENAME and is_seeded_agent_md(
                os.path.join(workspace, name)
            ):
                continue
            return False
    except OSError:
        return True
    return True


_LEGACY_PROJECT_LLM_WARNED: set[str] = set()


def _warn_legacy_llm_fields(route: str) -> None:
    """Log ONCE per route that pre-cards LLM fields were sent and ignored.

    Spec 082 §3.8: `api_key` / `model` / `provider` / `base_url` / `sdk` on a
    project body are extra fields now. They are ignored rather than rejected
    so an older SPA against a newer daemon never 422s mid-rollout — but a
    silent ignore is how a client keeps sending a key it thinks is being
    saved, so it is said out loud exactly once.
    """
    if route in _LEGACY_PROJECT_LLM_WARNED:
        return
    _LEGACY_PROJECT_LLM_WARNED.add(route)
    logger.warning(
        "%s: legacy per-project LLM fields (api_key/model/provider/base_url/"
        "sdk) are ignored since spec 082 — projects reference a credential "
        "card (card_id) instead.", route,
    )


def _require_known_card(card_id: str | None) -> None:
    """400 when a project body names a card that does not exist."""
    if not card_id or _settings_store is None:
        return
    if _settings_store.resolve_card(card_id) is None:
        raise HTTPException(
            status_code=400,
            detail={"code": "card_not_found",
                    "message": "That credential card no longer exists."},
        )


def _card_provider_model(card_id: str | None) -> tuple[str, str]:
    """The (provider, model) a project on ``card_id`` would actually run."""
    if _settings_store is None:
        return "custom", ""
    card = (_settings_store.resolve_card(card_id) if card_id else None) \
        or _settings_store.default_card()
    return (card.provider, card.model) if card is not None else ("custom", "")


def _card_refs(entries) -> list[dict]:
    """Normalize a fallback list to ``[{card_id}]``.

    Legacy five-field entries carry a key we must never persist to
    projects.json again, so they are dropped rather than half-converted; the
    one-shot migration already turned the ones that existed into cards.
    """
    out: list[dict] = []
    dropped = 0
    for entry in (entries or []):
        if isinstance(entry, dict) and entry.get("card_id"):
            out.append({"card_id": entry["card_id"]})
        else:
            dropped += 1
    if dropped:
        logger.warning(
            "%d legacy fallback entr%s ignored — fallback entries reference "
            "a credential card since spec 082.",
            dropped, "y was" if dropped == 1 else "ies were",
        )
    return out


def _granted_folders_for(project_id: str | None) -> list[dict]:
    """``[{path, mode}]`` of the folders granted to a project (spec 117)."""
    if not project_id or _agent_manager is None:
        return []
    try:
        return _agent_manager.granted_folders(project_id)
    except Exception:
        logger.warning("granted_folders lookup failed for %s", project_id, exc_info=True)
        return []


def _redact_project(project: dict) -> dict:
    """Return the wire shape of a project row.

    Spec 082: a project no longer holds a credential at all — it holds a
    ``card_id``. The legacy LLM fields are not emitted even when an
    un-migrated record still carries them on disk, so there is no masked-key
    field left to leak through, and no client can round-trip a stale
    provider/model snapshot back into the store.
    """
    from agent_os.daemon_v2.project_store import (
        DEFAULT_NOTIFICATION_PREFS, _LEGACY_LLM_FIELDS,
    )
    result = dict(project)
    # list_projects() bypasses ProjectStore.get_project(), so normalize these
    # legacy-safe scalars here as well to keep list/detail response parity.
    result.setdefault("sub_agent_deployment_instructions", "")
    result.setdefault("card_id", None)
    result.setdefault("migration_note", None)
    # Spec 117: absent key = safe mode ON (D1); fresh lists per row.
    if result.get("safe_mode") is None:
        result["safe_mode"] = True
    result["safe_mode"] = bool(result["safe_mode"])
    result["unsandboxed_executables"] = list(result.get("unsandboxed_executables") or [])
    # Each parked run carries the program "always allow" would record ("" when
    # the command cannot be allowlisted), so the UI never labels it ``cmd``.
    from agent_os.agent.tools.shell import ShellTool
    result["pending_unsandboxed_runs"] = [
        {**run, "executable": ShellTool.executable_of(str(run.get("command") or ""))}
        for run in (result.get("pending_unsandboxed_runs") or [])
        if isinstance(run, dict)
    ]
    # The provider's current portals for this project (Folder-access section):
    # live state, never persisted on the row.
    result["granted_folders"] = _granted_folders_for(result.get("project_id"))
    # Legacy dead config (TASK-network-config-cleanup): tolerated on old
    # records, never exposed externally; dropped from disk on next save.
    result.pop("network_extra_domains", None)
    for field in _LEGACY_LLM_FIELDS:
        result.pop(field, None)
    prefs = result.get("notification_prefs", {})
    result["notification_prefs"] = {**DEFAULT_NOTIFICATION_PREFS, **prefs}
    result["is_empty_workspace"] = _workspace_is_empty(result.get("workspace", ""))
    # Budget Piece 2 migration at the READ point: a legacy project that still
    # persists budget_action="ask" (and was never re-saved) surfaces as the
    # migrated "pause" in every GET response. Only normalize when the key is
    # present so we never inject a default onto a project that never set one.
    if "budget_action" in result:
        from agent_os.budget.guard import normalize_budget_action
        result["budget_action"] = normalize_budget_action(result["budget_action"])
    result.update(_pin_fields(result))
    return result


def _pin_fields(project: dict) -> dict:
    """Keyless-mode fields of a project row (contract §2), computed on read.

    ``manager_ready``: the project's credential card carries a key.
    ``default_pinned_target``: the persisted sticky pin.
    ``effective_pinned_target``: who a NEW session starts pinned to. Cheap by
    construction (cached ``has_key``, stale-ok setup status); the row routes
    warm the setup status off the loop first (``_warm_agent_status``).
    """
    pid = project.get("project_id")
    default = project.get("default_pinned_target") or None
    if _agent_manager is None or not pid:
        return {"manager_ready": False, "default_pinned_target": default,
                "effective_pinned_target": None, "available_workers": []}
    try:
        ready = bool(_agent_manager.manager_ready(pid))
        effective = _agent_manager.effective_pinned_target(pid, ready=ready)
    except Exception:
        logger.warning("pin fields failed for %s", pid, exc_info=True)
        ready, effective = False, None
    # Spec 153 §4.4: the workers a pinned send could reach (the pin
    # switcher's list); the private-notes card needs two of them.
    try:
        workers = list(_agent_manager.available_worker_slugs(pid, project=project) or [])
    except Exception:
        logger.warning("available workers failed for %s", pid, exc_info=True)
        workers = []
    return {"manager_ready": ready, "default_pinned_target": default,
            "effective_pinned_target": effective, "available_workers": workers}


async def _warm_agent_status() -> None:
    """Fill the setup engine's status cache off the event loop.

    ``effective_pinned_target`` reads it stale-ok, but a never-filled cache
    still probes every agent CLI by subprocess (seconds). The row routes call
    this first so that probe, when it happens at all, never blocks the loop.
    """
    if _setup_engine is None:
        return
    try:
        await asyncio.to_thread(_setup_engine.check_all, True)
    except Exception:
        logger.warning("agent status warm-up failed", exc_info=True)


def _validate_pin_slug(slug: str | None) -> None:
    """400 unless ``slug`` names a registered worker (or is None).

    Registered, not "available": a pin may name an agent that is signed out
    right now (``effective_pinned_target`` falls through until it is back).
    ``orbital`` and ``built-in`` name the management agent, which is "no pin"
    (null), never a slug.
    """
    if slug is None:
        return
    reserved = {"orbital", "built-in"}
    # Spec 136 D.2: "registered" is the registry's answer — no probe. This
    # runs on the event loop, and right after an invalidation the sweep
    # behind ``check_all`` would have run there in full.
    registry = getattr(_setup_engine, "_registry", None) if _setup_engine is not None else None
    known = False
    try:
        if registry is not None:
            known = registry.get(slug) is not None
        elif _setup_engine is not None:
            # An engine without a registry (test doubles): its listing.
            known = slug in {getattr(s, "slug", None)
                             for s in _setup_engine.check_all(allow_stale=True)}
    except Exception:
        logger.warning("pin slug validation: registry lookup failed", exc_info=True)
    if (not slug or slug.lstrip("@").lower() in reserved
            or not known):
        raise HTTPException(
            status_code=400,
            detail=f"Unknown agent {slug!r} for default_pinned_target",
        )


def _enrich_with_disk_content(result: dict, workspace: str, *, saved: bool = False) -> dict:
    """Attach project_goals_content and user_directives_content from disk files.

    An unreadable file fails the request, unless the request has already
    ``saved`` something: then its field is left out.
    """
    from agent_os.agent.project_paths import ProjectPaths
    pp = ProjectPaths(workspace)
    for field, path in (("project_goals_content", pp.project_goals),
                        ("user_directives_content", pp.user_directives)):
        try:
            result[field] = read_user_file(path)
        except OSError:
            if not saved:
                raise
            logger.warning("could not read %s", path, exc_info=True)
    return result


def _write_workspace_file(workspace: str, filename: str, content: str) -> None:
    """Write content to {workspace}/orbital/instructions/{filename}."""
    from agent_os.agent.project_paths import ProjectPaths
    pp = ProjectPaths(workspace)
    os.makedirs(pp.instructions_dir, exist_ok=True)
    if filename == "project_goals.md":
        filepath = pp.project_goals
    elif filename == "user_directives.md":
        filepath = pp.user_directives
    else:
        filepath = os.path.join(pp.instructions_dir, filename)
    read_user_file(filepath)  # raises: never replace a file nobody could be shown
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def _maybe_sync_instructions_to_goals(workspace: str, *, goals_content: str | None,
                                      instructions: str | None) -> None:
    """Sync the legacy `instructions` field to project_goals.md, guarded.

    Explicit goals_content always wins. Otherwise the legacy field only seeds
    project_goals.md when it does NOT already exist — so a scan- or onboarding-
    authored file is never clobbered by a later unrelated Settings save.
    """
    effective = goals_content
    if effective is None and instructions is not None:
        if os.path.exists(ProjectPaths(workspace).project_goals):
            return  # disk is canonical; do not clobber
        effective = instructions
    if effective is not None:
        _write_workspace_file(workspace, "project_goals.md", effective)


# ---- Manual project order (spec 056) ----

# Sort position for a record with no key (created by an older version and never
# dragged). +inf parks every such project after all placed ones, where the
# stable sort preserves creation order. Projects created since 2026-12-19 carry
# a key from birth (``top_sort_position``).
_UNPLACED_SORT_KEY = float("inf")


class ProjectReorderRequest(BaseModel):
    """The complete ordered id list for the reordered block."""

    ordered_ids: list[str]


def _project_sort_key(project: dict) -> float:
    """Manual position, or ``_UNPLACED_SORT_KEY`` for a never-placed project.

    Deliberately NOT a ``DEFAULT_PROJECT_FIELDS`` entry: defaulting the key to
    0 on read would hoist every legacy project to the top. "No key" has to stay
    distinguishable from "position 0".
    """
    value = project.get("sort_key")
    # bool is an int subclass — a stray ``sort_key: true`` is not a position.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _UNPLACED_SORT_KEY
    value = float(value)
    if value != value:  # NaN never orders consistently; treat it as unplaced.
        return _UNPLACED_SORT_KEY
    return value


def top_sort_position() -> int:
    """The position just above the list's top, for a new project (2026-12-19).

    A new project is placed where a drag to the top would put it: below the
    smallest finite ``sort_key`` of any regular project (0 when none is
    placed). Creating therefore writes only the new project's own key — the
    dragged order and every keyless legacy project stay where they were, and
    the list route's sort rule is unchanged (an older daemon reading the same
    ``projects.json`` shows the same order). Returns the exclusive bound: the
    caller takes ``top_sort_position() - 1`` (or ``- n`` for a block).
    """
    placed = [k for k in (_project_sort_key(p) for p in _project_store.list_projects()
                          if not p.get("is_scratch"))
              if math.isfinite(k)]
    return math.floor(min(placed)) if placed else 0


# ---- Project Endpoints ----

def _hidden_sub_agents() -> list[str]:
    """The global hidden-agents default (spec 138) a new project's
    ``disabled_sub_agents`` starts from."""
    if _settings_store is None:
        return []
    try:
        hidden = getattr(_settings_store.get(), "sub_agents_hidden", None) or []
    except Exception:
        logger.warning("could not read sub_agents_hidden", exc_info=True)
        return []
    return [h for h in hidden if isinstance(h, str) and h]


@router.post("/projects", status_code=201)
async def create_project(req: CreateProjectRequest):
    # A relative path ("." above all) would resolve against the daemon's own
    # working directory, not a folder the user chose.
    if not os.path.isabs(req.workspace) or not os.path.isdir(req.workspace):
        raise HTTPException(status_code=400, detail="Workspace path does not exist")
    _warn_legacy_llm_fields("POST /projects")
    return await create_project_from_request(req)


async def create_project_from_request(req: CreateProjectRequest, *,
                                      deferred_seed: bool = False,
                                      extra_fields: dict | None = None) -> dict:
    """The one project-creation path (``POST /projects`` and the spec 138
    batch import). ``deferred_seed`` skips the AGENTS.md seed, the default
    skills (``orbital/``) and the queue dispatcher (it writes
    ``orbital/queue.json``) until first use — see
    :mod:`agent_os.onboarding.deferred_seed`. Raises HTTPException."""
    _require_known_card(req.card_id)
    # Session worktree (2026-12-03): a folder that is a linked git worktree
    # of a repository whose main checkout is already a project is that
    # project (git common dir test) — never a second one. Its sessions pick
    # the worktree in the composer.
    if req.workspace and not req.is_scratch:
        from agent_os.daemon_v2.worktrees import project_for_worktree
        existing = await asyncio.to_thread(
            project_for_worktree, _project_store.list_projects(), req.workspace)
        if existing is not None:
            logger.info("create project: %s is a worktree of project %s",
                        req.workspace, existing.get("project_id"))
            return _redact_project(_project_store.get_project(existing["project_id"]) or existing)
    project_data = {
        "name": req.name,
        "workspace": req.workspace,
        # Spec 082: no model / provider / endpoint / key here any more. The
        # BYOK dedup that used to blank a project key equal to the global one
        # is gone with them — there is nothing left to deduplicate.
        "card_id": req.card_id,
        "migration_note": None,
        "autonomy": req.autonomy or "hands_off",
        "instructions": req.instructions or "",
        "is_scratch": req.is_scratch,
        # Spec 117 D1: written explicitly — a new project is open unless the
        # creation form switched safe mode on.
        "safe_mode": bool(req.safe_mode) if req.safe_mode is not None else False,
        "unsandboxed_executables": [],
        "pending_unsandboxed_runs": [],
    }
    if req.agent_name is not None:
        project_data["agent_name"] = req.agent_name
    if req.auto_unique_name:
        project_data["auto_unique_name"] = True
    if req.agent_slug is not None:
        project_data["agent_slug"] = req.agent_slug
    if req.enabled_sub_agents is not None:
        project_data["enabled_sub_agents"] = req.enabled_sub_agents
    if req.default_pinned_target is not None:
        _validate_pin_slug(req.default_pinned_target)
        project_data["default_pinned_target"] = req.default_pinned_target
    if req.disabled_sub_agents is not None:
        project_data["disabled_sub_agents"] = req.disabled_sub_agents
    else:
        # Spec 138: agents unchecked in the wizard stay hidden in new
        # projects; an explicit per-project list still wins.
        hidden = _hidden_sub_agents()
        if hidden:
            project_data["disabled_sub_agents"] = hidden
    if req.sub_agent_deployment_instructions is not None:
        project_data["sub_agent_deployment_instructions"] = (
            req.sub_agent_deployment_instructions.strip()
        )
    if req.agent_credentials is not None:
        project_data["agent_credentials"] = req.agent_credentials
    if req.notification_prefs is not None:
        project_data["notification_prefs"] = req.notification_prefs
    if req.llm_fallback_models is not None:
        project_data["llm_fallback_models"] = _card_refs(req.llm_fallback_models)
    if req.budget_limit_usd is not None:
        project_data["budget_limit_usd"] = req.budget_limit_usd
    if req.budget_action is not None:
        # Budget Piece 2 migration: normalize on SAVE so persisted configs
        # converge ("ask"→"pause", unknown→"pause", "stop" stays).
        from agent_os.budget.guard import normalize_budget_action
        project_data["budget_action"] = normalize_budget_action(req.budget_action)
    if req.budget_period is not None:
        project_data["budget_period"] = req.budget_period
    # The limit owns its currency. If a limit is set at creation and no explicit
    # currency was supplied, default it from the primary provider's currency
    # (resolved once, here). It is NEVER auto-changed afterward.
    if req.budget_currency is not None:
        project_data["budget_currency"] = req.budget_currency
    elif req.budget_limit_usd is not None:
        card_provider, card_model = _card_provider_model(req.card_id)
        project_data["budget_currency"] = _provider_currency(card_provider, card_model)
    if extra_fields:
        project_data.update(extra_fields)
    if deferred_seed:
        project_data[DEFERRED_SEED_FIELD] = True
    # A new project goes on top of the list (2026-12-19). An import passes its
    # own ``sort_key`` in ``extra_fields`` so its block keeps the import order.
    # Computed with no await before the create, so two creates cannot share it.
    if not req.is_scratch and "sort_key" not in project_data:
        project_data["sort_key"] = top_sort_position() - 1
    try:
        pid = _project_store.create_project(project_data)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    _projects_changed()

    if not deferred_seed:
        _seed_new_project(pid)

    project = _project_store.get_project(pid)
    await _warm_agent_status()
    # Create the project's dispatcher now (project-scoped lifecycle manager) so
    # queue work can be picked up without waiting for a daemon restart.
    if not deferred_seed:
        try:
            await _agent_manager._ensure_dispatcher(pid, project.get("workspace", ""))
        except Exception:
            logger.warning(
                "failed to create dispatcher for new project %s", pid, exc_info=True,
            )
    await _file_history_add(pid)
    # Session import (contract §6): list the folder's Claude Code / Codex
    # sessions and import its Codex automations now, not on the first list.
    try:
        await asyncio.to_thread(_agent_manager.sync_imports, pid)
    except Exception:
        logger.warning("session import: sync failed for new project %s", pid,
                       exc_info=True)
    # The files the folder's native sessions' commands made (commands_made.py):
    # looked for now, in the background, so the project page has them.
    try:
        from agent_os.api.routes.onboarding import get_scanner
        get_scanner().find_made_later()
    except Exception:
        logger.warning("commands' files: could not start for new project %s", pid,
                       exc_info=True)
    return _redact_project(project)


def _projects_changed() -> None:
    """Tell every open window the project list changed (created, renamed,
    reordered, deleted). Events are per project and a window subscribes to
    the ids it already lists, so without this a project made on the phone
    never shows on the Mac until a reload. ``broadcast_global`` is
    main-loop-only; every caller is an async route on the loop. Best effort:
    a failed send never fails the change."""
    if _ws_manager is None:
        return
    try:
        _ws_manager.broadcast_global({"type": "projects.changed"})
    except Exception:
        logger.warning("projects.changed broadcast failed", exc_info=True)


def _seed_new_project(pid: str) -> None:
    # Seed default skills via the shared installer. Any failure here must not
    # fail project creation — missing skills will reconcile on first agent
    # start because `default_skills_reconciled` stays False.
    try:
        install_default_skills(_project_store, pid)
    except Exception:
        logger.error(
            "default skills install failed during create_project for %s",
            pid, exc_info=True,
        )

    # Seed the workspace-root AGENTS.md signpost. Same failure posture as the
    # skills seed — the file is a convenience for external agentic tools, and
    # a missing one is never worth failing project creation over. Seeded once
    # here (or on first use for a deferred import, spec 138); there is
    # deliberately no reconcile-on-start counterpart.
    try:
        seed_project_agent_md(_project_store, pid)
    except Exception:
        logger.error(
            "AGENTS.md seeding failed during create_project for %s",
            pid, exc_info=True,
        )


async def _ensure_seeded(project_id: str) -> None:
    """First use of a deferred-seed project (spec 138): write its AGENTS.md
    and ``orbital/`` now, then start the file-history watch and the queue
    dispatcher that creation skipped. A no-op for every other project;
    never raises.

    Spec 153: the seed also folds the agent's private notes (up to a few
    hundred file copies), so it runs in a worker thread; it takes its own
    lock. The history scanner's notes list feeds it when the scan is done."""
    from agent_os.api.routes import onboarding as onboarding_routes

    seeded = await asyncio.to_thread(ensure_project_seeded, _project_store, project_id,
                                     scanner=onboarding_routes._scanner)
    if not seeded:
        return
    # Batch 1114: the file history's watch waited for this first use.
    await _file_history_add(project_id)
    project = _project_store.get_project(project_id) or {}
    try:
        await _agent_manager._ensure_dispatcher(project_id, project.get("workspace", ""))
    except Exception:
        logger.warning("failed to create dispatcher for seeded project %s",
                       project_id, exc_info=True)


@router.get("/projects")
async def list_projects():
    await _warm_agent_status()
    projects = [_redact_project(p) for p in _project_store.list_projects()]
    # Spec 056 — manual order. Two components, in this order:
    #   1. ``not is_scratch`` — Quick Tasks stays pinned above everything. It
    #      is the FIRST component, so no reorder can float a project above the
    #      scratch project even if a client puts it there; the invariant is a
    #      property of the sort, not of endpoint validation.
    #   2. ``sort_key`` — the manual position written by POST /projects/reorder.
    #      A new project is created with a key above every placed one
    #      (``top_sort_position``), so it lists on top, newest first. A record
    #      with no key (left by an older version) sorts to the bottom; Python's
    #      sort is stable, so keyless projects keep their creation order there.
    projects.sort(key=lambda p: (not p.get("is_scratch", False), _project_sort_key(p)))
    for p in projects:
        p.setdefault("agent_name", p.get("name", ""))
        p.setdefault("is_scratch", False)
    return projects


@router.post("/projects/reorder")
async def reorder_projects(req: ProjectReorderRequest):
    """Persist a manual project order (spec 056 §6 decision 3).

    Takes the COMPLETE ordered id list for the block being reordered and
    writes it in one atomic store pass. Returns the canonical list in its new
    order so a ``GET /projects`` refetch racing this call converges on the
    same answer the caller already applied optimistically.

    Unknown ids are rejected rather than silently dropped — a client sending a
    stale id is sending a stale order, and half-applying it would leave the
    user looking at a list nobody asked for.
    """
    known = {p.get("project_id") for p in _project_store.list_projects()}
    unknown = [pid for pid in req.ordered_ids if pid not in known]
    if unknown:
        raise HTTPException(
            status_code=404, detail=f"Unknown project ids: {', '.join(unknown)}",
        )
    _project_store.reorder_projects(req.ordered_ids)
    _projects_changed()
    return await list_projects()


@router.get("/projects/{project_id}")
async def get_project(project_id: str):
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")
    await _warm_agent_status()
    result = _redact_project(project)
    _enrich_with_disk_content(result, workspace)
    result.setdefault("agent_name", result.get("name", ""))
    result.setdefault("is_scratch", False)
    # P3-F coupled removal: the legacy ``budget_spent_usd`` flatten is GONE. The
    # token ledger is the single source of recorded spend; the frontend reads it
    # via GET /cost. Any persisted ``runtime.budget_spent_usd`` in old project
    # files is tolerated-on-read but never surfaced.
    return result


@router.put("/projects/{project_id}")
async def update_project(project_id: str, body: ProjectUpdate):
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    raw_body = body.model_dump()
    updates = {k: v for k, v in raw_body.items() if v is not None}
    _warn_legacy_llm_fields("PUT /projects/{id}")
    # Spec 082: `card_id` is the one field where an explicit null MEANS
    # something ("follow the global default"), so it is applied on PRESENCE in
    # the raw body rather than riding the drop-None merge above. Any PUT that
    # carries it also clears the migration note — the user has just answered
    # the question the note was asking.
    if "card_id" in body.model_fields_set:
        _require_known_card(body.card_id)
        updates["card_id"] = body.card_id
        updates["migration_note"] = None
    # The sticky pin: applied on PRESENCE (explicit null clears it), after the
    # slug is checked against the registry.
    updates.pop("default_pinned_target", None)
    if "default_pinned_target" in body.model_fields_set:
        await _warm_agent_status()
        _validate_pin_slug(body.default_pinned_target)
        updates["default_pinned_target"] = body.default_pinned_target
    if "llm_fallback_models" in updates:
        updates["llm_fallback_models"] = _card_refs(updates["llm_fallback_models"])
    if "sub_agent_deployment_instructions" in updates:
        updates["sub_agent_deployment_instructions"] = updates[
            "sub_agent_deployment_instructions"
        ].strip()
    # TOFU allowlist: normalize every incoming approved_domains entry so a
    # Settings save (or a legacy raw-form pending entry it promotes) can never
    # persist a URL/port-suffixed string the proxy's exact-host/``*.`` matcher
    # would never match. Drop ungrantable entries, dedupe preserving order.
    if "approved_domains" in updates:
        from agent_os.daemon_v2.network_rules_builder import normalize_domain
        normalized: list[str] = []
        for entry in updates["approved_domains"]:
            d = normalize_domain(str(entry))
            if d is not None and d not in normalized:
                normalized.append(d)
        updates["approved_domains"] = normalized
    # Spec 117: the executable list is replaced wholesale — trimmed, deduped,
    # empties dropped. Stored as the command's first token (``git``, ``gh``).
    if "unsandboxed_executables" in updates:
        executables: list[str] = []
        for entry in updates["unsandboxed_executables"]:
            name = str(entry).strip()
            if name and name not in executables:
                executables.append(name)
        updates["unsandboxed_executables"] = executables
    # P3-F coupled removal: the legacy ``budget_spent_usd`` /
    # ``runtime_budget_spent_usd`` reset sentinels are GONE. The token ledger is
    # the single source of recorded spend; the ONLY reset surface is
    # ``reset_budget_anchor: true``, which sets ``budget_anchor_ts = now`` in
    # ``budget_period == "total"`` mode (the only window an anchor affects). In
    # any non-total mode the reset is a NO-OP that surfaces the machine code
    # ``not_total_mode`` (codes only, no sentences — i18n rule).

    # Budget Piece 2 migration: normalize budget_action on SAVE so persisted
    # configs converge ("ask"→"pause", unknown→"pause", "stop" stays).
    if "budget_action" in updates:
        from agent_os.budget.guard import normalize_budget_action
        updates["budget_action"] = normalize_budget_action(updates["budget_action"])

    # --- Reset spend window (P2-D unification) ---
    # "reset spend window" = set budget_anchor_ts to now, total-mode-only. A
    # direct ISO budget_anchor_ts value is also honored (unconditionally — that
    # is an explicit anchor set, not the reset operation). The bool flag is a
    # control input, not a persisted field — pop it either way.
    reset_anchor_flag = updates.pop("reset_budget_anchor", None)
    reset_requested = bool(reset_anchor_flag)
    # The effective window after this PUT (an incoming period change wins over
    # the stored one, so a single PUT that sets total + resets behaves sanely).
    eff_period = updates.get("budget_period", project.get("budget_period")) or "daily"
    # ``budget_reset`` is the machine-readable outcome the frontend can read off
    # the PUT response (codes only): applied flag, the code on a no-op, and the
    # new anchor when applied. None when no reset was requested.
    budget_reset: dict | None = None
    if reset_requested:
        if eff_period == "total":
            new_anchor = datetime.now(timezone.utc).isoformat()
            updates["budget_anchor_ts"] = new_anchor
            budget_reset = {
                "applied": True, "code": None, "budget_anchor_ts": new_anchor,
            }
        else:
            # No-op in non-total mode — the anchor only bounds the ``total``
            # window. Surface the code so the UI can explain why nothing changed.
            budget_reset = {
                "applied": False, "code": "not_total_mode",
                "budget_anchor_ts": project.get("budget_anchor_ts"),
            }
    # The limit owns its currency (set-once semantics):
    #   - An explicit budget_currency in the PUT body always wins (user owns it).
    #   - Otherwise, when this update SETS a budget limit and the project has no
    #     budget_currency yet, default it from the project's primary provider's
    #     currency. The provider may have just changed in this same PUT, so read
    #     it from the merged view (incoming update first, else stored).
    #   - Switching provider WITHOUT (re)setting a limit must NEVER touch it.
    if "budget_currency" not in updates:
        setting_limit = "budget_limit_usd" in updates
        already_has_currency = bool(project.get("budget_currency"))
        if setting_limit and not already_has_currency:
            eff_card = updates.get("card_id", project.get("card_id"))
            eff_provider, eff_model = _card_provider_model(eff_card)
            updates["budget_currency"] = _provider_currency(eff_provider, eff_model)

    # Handle workspace file content fields separately
    workspace = project.get("workspace", "")
    goals_content = updates.pop("project_goals_content", None)
    rules_content = updates.pop("user_directives_content", None)
    # Sync the legacy `instructions` field to project_goals.md, but guarded so
    # a later Settings save cannot clobber scan-/onboarding-authored goals. The
    # `instructions` key itself stays in `updates` for projects.json back-compat.
    _maybe_sync_instructions_to_goals(
        workspace, goals_content=goals_content, instructions=updates.get("instructions"),
    )
    if rules_content is not None:
        _write_workspace_file(workspace, "user_directives.md", rules_content)
    if updates:
        try:
            _project_store.update_project(project_id, updates)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        _projects_changed()
    # Push autonomy change to running agent (if any)
    if "autonomy" in updates and _agent_manager is not None:
        try:
            new_autonomy = Autonomy(updates["autonomy"])
            _agent_manager.update_autonomy(project_id, new_autonomy)
        except ValueError:
            pass  # invalid value already persisted — interceptor keeps old preset

    # Push a TOFU grant-list change to a running agent's proxy immediately
    # (Task 8's Settings save and Task 4's approve both funnel through this
    # PUT route) rather than waiting for the next agent start.
    if "approved_domains" in updates and _agent_manager is not None:
        _agent_manager._apply_network_rules(project_id)

    # Spec 117 §3.5: a safe-mode flip tears the proxy down (→ open) or
    # rebuilds it from the kept grants (→ safe). The shell and read tools
    # need no push — they read the switch per call.
    if "safe_mode" in updates and _agent_manager is not None:
        try:
            await _agent_manager.on_safe_mode_changed(project_id)
        except Exception:
            logger.warning(
                "safe-mode network update failed for %s", project_id, exc_info=True,
            )

    # P2-D nudge: a budget config change (limit raise, period roll, anchor move)
    # must reach a budget-paused dispatcher so its lazy auto-resume guard re-runs
    # PROMPTLY rather than only on the next _wait_idle timeout. Reuse the exact
    # nudge the add-item route uses (``notify_new_item`` sets the dispatcher's
    # idle event) — no new watcher, no timer. The dispatcher itself decides
    # whether to resume (reason=="budget" + under-limit + action!=stop); the
    # route only wakes it. Fire whenever any budget-affecting key changed OR a
    # reset was applied.
    _BUDGET_KEYS = {
        "budget_limit_usd", "budget_action", "budget_period",
        "budget_currency", "budget_anchor_ts",
    }
    if _agent_manager is not None and (
        _BUDGET_KEYS & set(updates) or (budget_reset and budget_reset["applied"])
    ):
        dispatcher = _agent_manager.get_dispatcher(project_id)
        if dispatcher is not None:
            try:
                dispatcher.notify_new_item()
            except Exception:
                logger.warning(
                    "budget config nudge to dispatcher failed for %s",
                    project_id, exc_info=True,
                )

    updated = _project_store.get_project(project_id)
    await _warm_agent_status()
    result = _redact_project(updated)
    _enrich_with_disk_content(result, workspace, saved=True)
    # P3-F coupled removal: no ``budget_spent_usd`` flatten in the PUT response.
    # P2-D: surface the reset outcome (codes only) so the frontend can read the
    # ``not_total_mode`` no-op code. None when no reset was requested this PUT.
    if budget_reset is not None:
        result["budget_reset"] = budget_reset
    return result


class UnsandboxedRunResolveRequest(BaseModel):
    """Spec 117 D6 — answer a hands-off ask that was parked in
    ``pending_unsandboxed_runs`` from project settings."""
    decision: Literal["once", "always", "disable_safe_mode", "deny"]


@router.post("/projects/{project_id}/unsandboxed-runs/{run_id}/resolve")
async def resolve_unsandboxed_run(project_id: str, run_id: str,
                                  body: UnsandboxedRunResolveRequest):
    """Run, record or drop a parked unsandboxed-run request (spec 117 D6).

    ``once`` runs the stored command through the open path and injects the
    result as a terminal event into the stored session; ``always`` records
    the executable first; ``disable_safe_mode`` flips the project first;
    ``deny`` only drops the request. Returns the project's wire shape (plus
    ``run_output`` for the three running answers).
    """
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not available")
    try:
        updated = await _agent_manager.resolve_parked_unsandboxed_run(
            project_id, run_id, body.decision,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="No pending unsandboxed run with that id")
    run_output = updated.pop("run_output", None) if isinstance(updated, dict) else None
    result = _redact_project(_project_store.get_project(project_id) or updated)
    _enrich_with_disk_content(result, project.get("workspace", ""), saved=True)
    if run_output is not None:
        result["run_output"] = run_output
    return result


@router.get("/projects/{project_id}/cost")
async def get_project_cost(project_id: str, window: Optional[str] = Query(default=None)):
    """Derived cost view for a project over a spend window (read-only).

    ``window`` defaults to the project's ``budget_period`` (itself defaulting to
    ``daily``). Cost is computed at QUERY time (tokens × current resolved rate),
    so editing the rates table changes historical cost — intended.

    Response shape (P3-B reshape): the MANAGEMENT block —
    ``{window, by_currency, converted_total, breakdown}`` — carries management
    spend ONLY, exactly the numbers it returned before sub-agent capture
    existed. Sub-agent rows move OUT of that block into a separate top-level
    ``subagents`` list. Each subagent entry is
    ``{provider, model, source, tokens, reported_cost}`` where ``reported_cost``
    is the provider-reported cost VERBATIM (with currency) when present, else
    ``null`` — NEVER recomputed from our rate table. This keeps the display
    honest: subscription-auth sub-agents show tokens with a null cost rather
    than a fabricated dollar figure.

    The response carries codes / enums / ISO currency codes only (no display
    strings), per the binding i18n rule. A bad ``window`` returns 400 with a
    machine code in ``detail`` (not a sentence). Unknown project → 404.
    """
    from agent_os.budget.ledger import (
        SOURCE_MANAGEMENT,
        SOURCE_SUBAGENT_CLAUDE_CODE,
        SOURCE_SUBAGENT_CODEX,
        WINDOWS,
        spend,
    )

    project = _project_store.get_project(project_id)
    if not project:
        # Match existing 404 shape in this module.
        raise HTTPException(status_code=404, detail="Project not found")

    resolved_window = window or project.get("budget_period") or "daily"
    if resolved_window not in WINDOWS:
        # i18n rule: machine code, not a human sentence. Client renders the
        # message. ``allowed`` lets the client build a precise hint.
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_window", "allowed": list(WINDOWS)},
        )

    workspace = project.get("workspace", "")
    # Target currency defaults to the project's budget_currency, falling back to
    # USD if unset (spec). budget_currency is never auto-derived here — only the
    # limit-set path defaults it.
    target_currency = project.get("budget_currency") or "USD"
    anchor_ts = project.get("budget_anchor_ts")

    # FX rates are daemon-level config (settings.json). Static, user-editable.
    fx_rates: dict = {}
    if _settings_store is not None:
        try:
            fx_rates = dict(_settings_store.get().fx_rates or {})
        except Exception:  # noqa: BLE001 — a bad settings read must not 500 a read-only view
            logger.warning("failed to read fx_rates from settings; using none",
                           exc_info=True)

    try:
        # Management block: filtered to management spend so by_currency /
        # converted_total / breakdown are byte-identical to the pre-P3-B
        # numbers (the P3-A pinned regression guarantees subagent rows never
        # affect this view).
        result = spend(
            workspace,
            resolved_window,
            target_currency=target_currency,
            fx_rates=fx_rates,
            anchor_ts=anchor_ts,
            sources=[SOURCE_MANAGEMENT],
        )
        # Sub-agent block: same window, but the subagent sources only. We reuse
        # spend()'s grouping (per provider/model/source, with tokens + the
        # verbatim per-currency reported_cost) and reshape into the flat
        # display entries the client renders. No rate-derived dollar figure is
        # exposed here — only the provider-reported cost, verbatim or null.
        sub = spend(
            workspace,
            resolved_window,
            target_currency=target_currency,
            fx_rates=fx_rates,
            anchor_ts=anchor_ts,
            sources=[SOURCE_SUBAGENT_CLAUDE_CODE, SOURCE_SUBAGENT_CODEX],
        )
    except ValueError:
        # Defensive: spend() validates the window too; we already gated it.
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_window", "allowed": list(WINDOWS)},
        )

    result["subagents"] = [
        _subagent_entry(row) for row in sub["breakdown"]
    ]
    # P3-F footnote: surface the daemon's static FX table (the same one the
    # conversion above used) so the client can render the rate it converted at.
    # Codes/numbers only — pair keys like "CNY_per_USD" with numeric values;
    # non-numeric junk in settings is filtered, never surfaced.
    result["fx_rates"] = {
        k: float(v) for k, v in fx_rates.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    return result


def _subagent_entry(row: dict) -> dict:
    """Reshape one spend() breakdown row into a display-only subagent entry.

    Carries provider / model / source / tokens, plus the provider-reported cost
    VERBATIM when the row recorded one (claude-code's total_cost_usd), else
    ``reported_cost: None``. The rate-derived ``cost`` block from spend() is
    deliberately dropped — sub-agent cost is shown as reported by the provider
    or not at all, never recomputed from our rates.
    """
    reported = row.get("reported_cost")
    if reported:
        # spend() aggregates reported_cost per currency. In practice claude-code
        # reports a single currency (USD); pick the sole entry. If a row ever
        # spans currencies, surface the first deterministically (sorted keys).
        ccy = sorted(reported.keys())[0]
        reported_cost = {"amount": reported[ccy], "currency": ccy}
    else:
        reported_cost = None
    return {
        "provider": row["provider"],
        "model": row["model"],
        "source": row["source"],
        "tokens": row["tokens"],
        "reported_cost": reported_cost,
    }


_cleanup_logger = logging.getLogger(__name__)


def _cleanup_project_files(workspace: str) -> None:
    """Remove all Orbital data for the project at this workspace.

    Deletes {workspace}/orbital/ and nothing else. User files in the
    workspace directory (including agent-authored deliverables placed
    contextually outside orbital/) are preserved.
    """
    paths = ProjectPaths(workspace)
    _rmtree_safe(paths.orbital_dir)


async def _file_history_add(pid: str) -> None:
    """Spec 065: start watching a new project's folder (best effort)."""
    fh = getattr(_agent_manager, "_file_history", None)
    if fh is None:
        return
    try:
        await fh.add_project(pid)
    except Exception:
        _cleanup_logger.warning("file history: could not watch project %s", pid, exc_info=True)


async def _file_history_remove(pid: str) -> None:
    """Spec 065: stop watching BEFORE orbital/ is removed, so no late flush
    recreates the history store in a deleted project's folder."""
    fh = getattr(_agent_manager, "_file_history", None)
    if fh is None:
        return
    try:
        await fh.remove_project(pid)
    except Exception:
        _cleanup_logger.warning("file history: could not unwatch project %s", pid, exc_info=True)


def _rmtree_safe(path: str) -> None:
    """Remove a directory tree, ignoring if it doesn't exist."""
    if os.path.isdir(path):
        try:
            shutil.rmtree(path)
        except OSError:
            _cleanup_logger.warning("Failed to remove directory: %s", path)


def _remove_safe(path: str) -> None:
    """Remove a single file, ignoring if it doesn't exist."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        _cleanup_logger.warning("Failed to remove file: %s", path)


def _job_registry():
    """Spec 134 Part B: the daemon's JobRegistry, or None (tests, old wiring)."""
    return getattr(_agent_manager, "_job_registry", None)


async def _cancel_jobs(project_id: str, session_id: str | None = None) -> None:
    """Cancel a project's (or one session's) running background jobs, without
    waking anyone, before the project or session is deleted — so no rmtree
    ever runs under a live job."""
    registry = _job_registry()
    if registry is None:
        return
    try:
        await asyncio.to_thread(registry.cancel_scope, project_id, session_id)
    except Exception:
        _cleanup_logger.warning("cancelling background jobs of %s/%s failed",
                                project_id, session_id, exc_info=True)


@router.get("/projects/{project_id}/jobs")
async def list_project_jobs(project_id: str, session_id: str | None = None) -> dict:
    """Background jobs of a project (spec 134 Part B), optionally one session's."""
    registry = _job_registry()
    if registry is None:
        return {"jobs": []}
    return {"jobs": registry.list_jobs(project_id, session_id=session_id)}


@router.post("/projects/{project_id}/jobs/{job_id}/cancel")
async def cancel_project_job(project_id: str, job_id: str) -> dict:
    """Stop a background job and everything it started (the job card's
    Cancel). The session is told, like any other job end."""
    registry = _job_registry()
    job = None
    if registry is not None:
        job = await asyncio.to_thread(registry.cancel, project_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": job.describe()}


@router.delete("/projects/bulk")
async def bulk_delete_projects(body: BulkDeleteRequest):
    """Delete multiple projects by filter criteria."""
    if not body.prefix and not body.project_ids and not body.before:
        raise HTTPException(
            status_code=400,
            detail="At least one filter (prefix, project_ids, before) is required",
        )

    all_projects = _project_store.list_projects()
    to_delete = []

    for p in all_projects:
        pid = p["project_id"]
        # Never bulk-delete scratch project
        if p.get("is_scratch"):
            continue
        if body.project_ids is not None:
            if pid not in body.project_ids:
                continue
        if body.prefix is not None:
            if not p.get("name", "").startswith(body.prefix):
                continue
        if body.before is not None:
            created = p.get("created_at", "")
            if not created or created >= body.before:
                continue
        to_delete.append(p)

    deleted = 0
    failed = 0
    for p in to_delete:
        pid = p["project_id"]
        try:
            # Spec 155 B12: several sessions can run at once — stop every
            # live one, not just one of them.
            await _agent_manager.stop_all_sessions(pid)
            await _cancel_jobs(pid)
            await _file_history_remove(pid)
            workspace = p.get("workspace", "")
            if workspace:
                _cleanup_project_files(workspace)
            _project_store.delete_project(pid)
            deleted += 1
        except Exception:
            failed += 1

    if deleted:
        _projects_changed()
    return {"deleted": deleted, "failed": failed}


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str):
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    # Stop every live session (spec 155 B12: sessions run in parallel, so
    # stopping one left the others writing into a workspace being removed).
    await _agent_manager.stop_all_sessions(project_id)

    # Tear down the project's dispatcher. It is project-scoped and survives
    # agent stop, so deletion must shut it down explicitly.
    await _agent_manager.shutdown_dispatcher(project_id)

    # Spec 134 §3.7: background jobs end before their folders are removed.
    await _cancel_jobs(project_id)
    await _file_history_remove(project_id)

    # Session worktrees Orbital made: the same never-lose-work rule as a
    # session delete (clean + merged/pushed goes; everything else stays).
    try:
        await asyncio.to_thread(_agent_manager.remove_project_worktrees, project_id)
    except Exception:
        logger.warning("worktree cleanup failed for project %s", project_id, exc_info=True)

    # Clean up project files on disk
    workspace = project.get("workspace", "")
    if workspace:
        _cleanup_project_files(workspace)

    try:
        _project_store.delete_project(project_id)
    except ValueError as e:
        raise HTTPException(status_code=403, detail=str(e))
    _projects_changed()
    return {"status": "deleted"}


# ---- Agent Endpoints ----

@router.post("/agents/start")
async def start_agent(req: StartAgentRequest):
    project = _project_store.get_project(req.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")

    # Config comes from the canonical builder, same as every other start path
    # (inject auto-start, queue, triggers, cold-start scan). This route used to
    # carry a partial copy of the provider/endpoint rules — it had the
    # crosses-provider guard but not the provider-tracks-model rule — so a
    # project inheriting the global model while pinning its own stale provider
    # reached the wrong endpoint. See tests/unit/test_agent_config_parity.py.
    # Off the loop (spec 171 A2). No re-check needed here: start_agent's own
    # guard runs after this await and refuses a session started meanwhile.
    config = await _agent_manager._abuild_agent_config_from_project(req.project_id)

    try:
        await _agent_manager.start_agent(
            req.project_id, config,
            initial_message=req.initial_message,
            session_id=req.session_id,
        )
    except ProviderConfigError as e:
        raise HTTPException(status_code=400,
                            detail=provider_error_detail(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "started"}


def _card_lang(project: dict) -> str:
    """The confirm card's language: the import's UI language (spec 160);
    for a project with none (spec 167: one created by hand), the interface
    language the app last reported, when it is zh or en; else the system's."""
    from agent_os.onboarding.import_scan import LANG_FIELD, LANGS, guess_lang
    if project.get(LANG_FIELD) not in LANGS:
        store = getattr(_agent_manager, "_settings_store", None)
        try:
            ui = (getattr(store.get(), "ui_language", None) or "") if store is not None else ""
        except Exception:
            ui = ""
        ui = ui.split("-")[0].split("_")[0].lower()
        if ui in LANGS:
            return ui
    return guess_lang(project)


# The goals file, workspace-relative: the confirm card's file card.
_GOALS_CARD_PATH = "orbital/instructions/project_goals.md"


async def post_goals_confirm(project_id: str, session_id: str) -> str | None:
    """Spec 160 round 4: the goals were drafted; the DAEMON asks whether they
    are right — an ask card (这样理解对吗？ · 对 | 需要改) through the asks write
    path, plus the ``ask_opened`` row an agent-opened ask gets, so the
    composer and the Workbench show it. Returns the ask id.

    Round 5: when the scan recorded next steps (PROJECT_STATE's ``## Next
    steps``), the card lists them as its detail and offers step 1
    (对，做第 1 步 | 对，先不做 | 需要改).

    Spec 167: one card, posted by whoever created the goals file — the
    record turn of a project's first real run (the manager loop's
    ``on_goals_created``, a pinned worker's memory turn); the import's
    background read that also posted it is gone (batch 1114). A second post
    while the project's card is still open returns None.

    Spec 169: never in Quick Tasks (the scratch project records no memory,
    so it has no goals to confirm) — this is the card's one exclusion,
    whichever route asks. The detail opens with the goals file as a link
    (the chat renders it as a file card that opens the right panel), and
    the card speaks the draft's language: zh when the goals file is mostly
    CJK, else ``_card_lang``."""
    from agent_os.agent import asks
    from agent_os.agent.context import ask_card_row
    from agent_os.onboarding.import_scan import (
        ASK_FIELD, confirm_ask, confirm_ask_steps, goals_lang, next_steps,
    )
    project = _project_store.get_project(project_id)
    if not project or project.get("is_scratch"):
        return None
    workspace = project.get("workspace", "")
    lang = await asyncio.to_thread(goals_lang, workspace) or _card_lang(project)
    steps = await asyncio.to_thread(next_steps, workspace)
    goals_link = f"[project_goals.md]({_GOALS_CARD_PATH})"
    if steps:
        question, go, yes, no = confirm_ask_steps(lang)
        text = f"{question} options: {go} | {yes} | {no}"
        detail = goals_link + "\n\n" + "\n".join(
            f"{i}. {step}" for i, step in enumerate(steps, 1))
        record = {"yes": yes, "change": no, "go": go, "steps": steps}
    else:
        question, yes, no = confirm_ask(lang)
        text, detail = f"{question} options: {yes} | {no}", goals_link
        record = {"yes": yes, "change": no}
    orbital = ProjectPaths(workspace).orbital_dir
    # Spec 167 §5.2: one card per project while it is open. The scan and a
    # first run's record turn can both see the goals appear; open_ask's
    # same-text check misses this card (its options are not its text).
    rec = project.get(ASK_FIELD)
    if isinstance(rec, dict) and rec.get("id"):
        live = {a.id for a in await asyncio.to_thread(asks.read_asks, orbital) if a.is_open}
        if rec["id"] in live:
            return None
    opened = await asyncio.to_thread(asks.open_ask, orbital, text, detail=detail)
    if opened is None:
        return None  # the same question is already open in this project
    folded = {a.id: a for a in await asyncio.to_thread(asks.read_asks, orbital)}
    row = ask_card_row(folded.get(opened.id, opened))
    row["timestamp"] = datetime.now(timezone.utc).isoformat()
    row["_meta"]["import_scan_confirm"] = True
    await _retry_session_lock(
        lambda: _agent_manager.persist_mention_message(project_id, session_id, row))
    _project_store.update_project(project_id, {ASK_FIELD: {
        "id": opened.id, "session_id": session_id, **record}})
    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {"type": "workbench.changed",
                                           "project_id": project_id})
    logger.info("import scan: confirm card %s posted in %s/%s", opened.id, project_id,
                session_id)
    return opened.id


async def _record_scan_yes(project_id: str, req: "InjectRequest", *,
                           event: str = "import_scan_confirmed") -> dict:
    """A card of Orbital's own answered with one of its options: the daemon
    records the user's row and dispatches nothing — no run, no LLM call."""
    user_msg: dict = {
        "role": "user",
        "content": req.content,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "_meta": {"event": event},
    }
    if req.nonce:
        user_msg["nonce"] = req.nonce
    if req.target:
        user_msg["target"] = req.target
    try:
        session_id = await _retry_session_lock(
            lambda: _agent_manager.persist_mention_message(
                project_id, req.session_id, user_msg))
    except FileLockError:
        raise HTTPException(status_code=503, detail="Chat session is busy — please retry")
    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {
            "type": "chat.user_message", "project_id": project_id,
            "session_id": session_id, "content": user_msg["content"],
            "nonce": user_msg.get("nonce", ""), "timestamp": user_msg["timestamp"],
        })
    return {"status": "recorded", "session_id": session_id}


# The session JSONL's advisory lock is held in short bursts by concurrent
# same-process writers — the pin PATCH's load + meta-rewrite is the known
# collider (the composer fires it fire-and-forget, so a send routinely lands
# inside the burst). The lock itself is non-blocking with zero retries, so
# the inject route absorbs contention here: brief exponential backoff, then
# a clean retryable failure instead of an unhandled 500. The helper lives in
# ``agent_os.utils.file_lock`` (spec 129 §5E: the daemon-internal paths use
# the same one); this module keeps its name and its delay table so the
# route's backoff can still be tuned here.


async def _retry_session_lock(fn):
    """``retry_session_lock`` with this module's ``_LOCK_RETRY_DELAYS``."""
    return await retry_session_lock(fn, delays=_LOCK_RETRY_DELAYS)


async def _materialize_if_imported(project_id: str, session_id: str | None) -> None:
    """Session import (contract §6): the first open of — or first send into —
    an imported session writes its converted transcript, so everything after
    this sees an ordinary on-disk session. A no-op for every other id and for
    one already written; a failure is logged, never raised into the route."""
    from agent_os.onboarding.session_import import is_imported_session_id
    if not is_imported_session_id(session_id):
        return
    await _ensure_seeded(project_id)
    try:
        outcome = await asyncio.to_thread(
            _agent_manager.materialize_imported_session, project_id, session_id)
    except Exception:
        logger.warning("session import: could not materialize %s/%s",
                       project_id, session_id, exc_info=True)
        return
    if outcome == "materialized":
        # Its replies were read where they were written: they only now get a
        # row here, which must not light up as new (spec 228; opening the
        # session used to clear it).
        from agent_os.api.routes import workbench as workbench_routes
        await workbench_routes.mark_read(
            project_id, await workbench_routes.latest_reply(project_id, session_id))


def _skill_inline_body(project_id: str, project: dict, session_id: str | None,
                       skill_path: str) -> str | None:
    """The SKILL.md body when a safe-mode manager cannot read ``skill_path``.

    Spec 132 §2: in safe mode the manager's read tools see only the workspace,
    the granted folders and (scratch) the in-scope projects. A skill outside
    all of them is inlined; anything readable stays a pointer. Workers always
    get the pointer, so this is only called for the manager.
    """
    from agent_os.agent.tools._path_utils import resolve_safe_read
    from agent_os.daemon_v2.models import safe_mode_enabled
    if not safe_mode_enabled(project):
        return None
    roots = [project.get("workspace") or ""]
    compute = getattr(_agent_manager, "_compute_scope_roots", None)
    if compute is not None:
        try:
            roots = compute(project_id, session_id, include_portals=True)[0]
        except Exception:
            logger.warning("skill inline: scope roots failed for %s", project_id,
                           exc_info=True)
    if resolve_safe_read(roots, skill_path) is not None:
        return None
    try:
        with open(skill_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


async def _link_todo(project_id: str, session_id: str, todo_id: str) -> None:
    """Spec 225: write the to-do's ask card row into the session it was
    handed to (after the user's row, so a targeted first send still pins
    the session). An unknown or ticked ask writes nothing; a failure never
    fails the send that already happened."""
    from agent_os.agent import asks
    from agent_os.agent.context import ask_card_row
    try:
        project = _project_store.get_project(project_id) or {}
        orbital = ProjectPaths(project.get("workspace", "")).orbital_dir
        folded = {a.id: a for a in await asyncio.to_thread(asks.read_asks, orbital)}
        ask = folded.get((todo_id or "").lower())
        if ask is None or not asks.is_todo(ask):
            logger.info("inject: to-do %s is not on %s's list; no link", todo_id, project_id)
            return
        row = ask_card_row(ask)
        row["timestamp"] = datetime.now(timezone.utc).isoformat()
        row["_meta"]["todo_handoff"] = True
        await _retry_session_lock(
            lambda: _agent_manager.persist_mention_message(project_id, session_id, row))
        if _ws_manager is not None:
            _ws_manager.broadcast(project_id, {"type": "workbench.changed",
                                               "project_id": project_id})
    except Exception:
        logger.warning("inject: could not link to-do %s to %s", todo_id, session_id,
                       exc_info=True)


@router.post("/agents/{project_id}/inject")
async def inject_message(project_id: str, req: InjectRequest):
    """Send a message. One the user typed (it carries a ``nonce``) also marks
    the session read up to what was there before it (spec 228), whichever
    client sent it. A script's send carries none and clears nothing."""
    if not req.nonce:
        return await _send_or_reopen(project_id, req)
    from agent_os.api.routes import workbench as workbench_routes
    seen = await workbench_routes.latest_reply(project_id, req.session_id)
    body = await _send_or_reopen(project_id, req)
    await workbench_routes.mark_read(project_id, seen)
    return body


async def _send_or_reopen(project_id: str, req: InjectRequest):
    """A refused send delivered nothing: the asks it answered are open again
    (each only while this answer is still what closed it), so the words can
    be sent again from the card or the To-do page they were typed on."""
    try:
        return await _inject_message(project_id, req)
    except HTTPException:
        answers = _answers_of(req)
        if answers:
            from agent_os.api.routes.workbench import reopen_answers
            await asyncio.to_thread(reopen_answers, project_id, [
                {"id": ask_id, "answer": words, "closed": True} for ask_id, words in answers])
        raise


def _answers_of(req: InjectRequest) -> list[tuple[str, str]]:
    """The asks this message answers, as ``(id, words)``, in card order."""
    if req.ask_answers:
        return [(a.id, a.answer) for a in req.ask_answers if a.id]
    if req.ask_id:
        return [(req.ask_id, req.ask_answer or req.content)]
    return []


async def _inject_message(project_id: str, req: InjectRequest):
    # Spec 225: a to-do handed to an agent. The send goes through exactly as
    # any other; the link is written after it, into the session it reached.
    if req.todo_id and req.session_id:
        body = await inject_message(project_id, req.model_copy(update={"todo_id": None}))
        where = body.get("project_id", project_id) if isinstance(body, dict) else project_id
        await _link_todo(where, req.session_id, req.todo_id)
        return body
    # Spec 230: counted before the gate below and until the send has returned,
    # so an edit in place never cuts the chat under it.
    begin = getattr(_agent_manager, "begin_send", None)
    if not callable(begin):
        return await _deliver_message(project_id, req)
    begin(project_id, req.session_id)
    try:
        return await _deliver_message(project_id, req)
    finally:
        _agent_manager.end_send(project_id, req.session_id)


async def _deliver_message(project_id: str, req: InjectRequest):
    # Verify project exists before attempting inject
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    # Spec 180: a send into a session that is being (or was) moved to
    # another project goes there; the answer names that project so the
    # sender's client follows.
    moved_to = None
    redirect = getattr(_agent_manager, "move_redirect", None)
    if req.session_id and callable(redirect):
        pending = redirect(project_id, req.session_id)
        moved_to = await pending if inspect.isawaitable(pending) else None
    if isinstance(moved_to, str) and moved_to != project_id:
        logger.info("inject: %s moved %s -> %s; delivering there",
                    req.session_id, project_id, moved_to)
        body = await inject_message(moved_to, req)
        body = dict(body) if isinstance(body, dict) else {"status": body}
        body["project_id"] = moved_to
        return body
    await _ensure_seeded(project_id)
    await _materialize_if_imported(project_id, req.session_id)
    from agent_os.onboarding.session_import import is_imported_session_id
    if is_imported_session_id(req.session_id):
        # Spec 138: the first send in a session that came from another
        # agent's history.
        from agent_os import telemetry
        telemetry.latch("first_imported_send")

    # The "Conversation so far" block a worker receives is built by
    # SubAgentManager at dispatch time (agent_os/daemon_v2/recap.py) for
    # every entry path; this route only persists the authored row and
    # hands the raw text to send().
    inject_session_id = req.session_id
    # A row the daemon writes itself (a person's message, spec 226) carries
    # its ``_meta``; anything else is the user writing in this chat.
    daemon_meta = daemon_rows.current()
    if daemon_meta is None and people.current() is not None:
        people.current().person_wrote(req.session_id)

    turn_note = ""
    answered = _answers_of(req)
    # What this message answered, and which of those it closed: kept with it
    # while it waits in a queue, so taking it back can reopen them.
    answer_meta: list[dict] = []
    if answered:
        from agent_os.api.routes.workbench import close_answered_ask
        from agent_os.daemon_v2 import topic_keeper
        from agent_os.onboarding.import_scan import (
            classify_answer, guess_lang, picked_step_block, scan_ask_of, turn_note_block,
        )
        scan_ask, scan_words = None, ""
        for ask_id, words in answered:
            rec = scan_ask_of(project, ask_id)
            if rec is not None:
                scan_ask, scan_words = rec, words
            closed = close_answered_ask(project, ask_id, words)
            answer_meta.append({"id": ask_id.lower(), "answer": words, "closed": closed})
            if topic_keeper.answered(project.get("workspace", ""), ask_id, words) \
                    and len(answered) == 1:
                # "Sort the old memory notes?": Orbital's own question, so
                # the answer starts no agent. A yes starts the sorting.
                body = await _record_scan_yes(project_id, req, event="memory_sort_answered")
                _agent_manager.topic_upkeep(project_id, body["session_id"], req.target or "")
                return body
        if scan_ask is not None:
            # Spec 160 round 4/5: the import scan's confirm card.
            # * yes / not-now (or a bare 对 typed): the daemon alone, no run;
            # * do step 1: one run carrying an explicit approval of step 1
            #   (hidden from the bubble);
            # * needs-changes: one turn with the orbital-only instruction
            #   folded into this message only;
            # * anything else typed: the user's own message, as is.
            # Answered together with other asks, a yes needs no run of its
            # own but the other answers do: the message goes out as usual.
            lang = guess_lang(project)
            kind = classify_answer(scan_ask, scan_words, lang)
            if kind == "yes" and len(answered) == 1:
                return await _record_scan_yes(project_id, req)
            if kind == "go":
                turn_note = "\n\n" + picked_step_block(lang, scan_ask["steps"][0])
            elif kind == "change":
                turn_note = "\n\n" + turn_note_block(lang)

    # Session worktree: a send that creates the session carries the
    # composer's working-folder choice. Resolved (and a new worktree made)
    # before anything is written; a refusal is a 400 with git's words. Only
    # with a ``session_id``: a send without one names no new session to fix
    # the folder on (the composer always mints one first).
    new_worktree = None
    if req.worktree is not None and req.session_id and (req.worktree.new or req.worktree.path):
        exists = await asyncio.to_thread(
            _agent_manager.session_has_messages, project_id, req.session_id)
        if not exists:
            from agent_os.daemon_v2.worktrees import WorktreeError
            try:
                new_worktree = await asyncio.to_thread(
                    _agent_manager.prepare_session_worktree, project_id,
                    req.session_id, req.worktree.model_dump(), req.content)
            except (WorktreeError, ValueError) as e:
                raise HTTPException(status_code=400, detail=f"Worktree: {e}")
    # Build the ``<attached_files>...</attached_files>`` prefix BEFORE the branch split so
    # both the management-agent branch and the sub-agent branch see the
    # prefixed content. Validation runs against the project workspace; a
    # failure here must not write anything to the session JSONL.
    if req.attachments:
        workspace = project.get("workspace", "")
        try:
            resolved_attachments = validate_attachments(workspace, req.attachments)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Invalid attachment: {e}")
        # Session worktree: uploads land in the project folder, which is not
        # where the session works, so their lines carry absolute paths.
        if new_worktree is not None:
            working_dir = new_worktree.get("path") or ""
        elif req.session_id:
            working_dir = await asyncio.to_thread(
                _agent_manager.session_working_dir, project_id, req.session_id)
        else:
            working_dir = workspace
        in_worktree = bool(working_dir) and working_dir != workspace
        attach_prefix = format_prefix(resolved_attachments,
                                      base=workspace if in_worktree else None)
        attachment_dicts: list[dict] | None = [
            a.as_row() for a in resolved_attachments
        ]
        # A file attached by its local path is the user's grant: every agent
        # of this project may read exactly that file (manager read tool in
        # safe mode, and each worker's own permission mechanism).
        local_paths = [a.path for a in resolved_attachments if a.local]
        if local_paths:
            from agent_os.daemon_v2 import attachment_grants
            attachment_grants.grant(project_id, local_paths)
    else:
        attach_prefix = ""
        attachment_dicts = None

    # Spec 132: the picked skill, re-resolved against the catalog (a path the
    # catalog did not return is a 400 and nothing is written). Its block sits
    # after the attachments block, so that block stays at the very start.
    skill_prefix = ""
    if req.skill is not None:
        workspace = project.get("workspace", "")
        entry = await asyncio.to_thread(SkillCatalog(workspace).resolve, req.skill.path)
        if entry is None:
            raise HTTPException(status_code=400,
                                detail="Invalid skill: not in this project's skill catalog")
        to_manager = not (req.target and _sub_agent_manager is not None)
        inline_body = (await asyncio.to_thread(
            _skill_inline_body, project_id, project, req.session_id, entry["path"])
            if to_manager else None)
        skill_prefix = format_skill_prefix(entry["name"], entry["path"],
                                           inline_body=inline_body)
    # A retried message comes back with the line it was sent with; the line of
    # this send is decided afresh below.
    effective_content = strip_supervisor(attach_prefix + skill_prefix + req.content)
    # Supervisor mode: the line at the end of the message as the model reads
    # it. A worker's own command (`/compact`) goes out alone, so it gets none.
    supervisor_line, new_supervisor = await _agent_manager.supervise_message(
        project_id, req.session_id, req.target, req.supervisor,
        alone=bool(req.target) and is_worker_command(effective_content))
    turn_note += supervisor_line

    if req.target and _sub_agent_manager is not None:
        # Route to sub-agent (Path B: a direct send — the composer pin).
        #
        # Seam 3 / D1: resolve the send's chat session EXACTLY ONCE through
        # the canonical inject funnel (passthrough / disk-hydrate / canonical
        # mint) and thread the single concrete id to persistence, dispatch, and
        # lifecycle. This persists the authored message to the project's REAL
        # chat session — never a fabricated subagent_<hex> log — and does NOT
        # auto-wake the management loop: the record sits in the shared session
        # JSONL for the management agent to read on demand (it must not be
        # re-dispatched off the send).
        user_ts = datetime.now(timezone.utc).isoformat()
        user_msg: dict = {
            "role": "user",
            "content": effective_content,
            "target": req.target,
            "timestamp": user_ts,
        }
        if daemon_meta is not None:
            user_msg["_meta"] = daemon_meta
        if req.nonce:
            user_msg["nonce"] = req.nonce
        if attachment_dicts is not None:
            user_msg["attachments"] = attachment_dicts
        if req.retry:
            user_msg["_meta"] = {"retry": True}
        # Persist the authored user message BEFORE dispatch, and adopt the
        # resolved concrete session id for dispatch + ack + lifecycle. A pure
        # resolve-then-append: it never starts/queues the management loop.
        # ``inject_session_id`` is the raw request value; the mention
        # persist below resolves it through the canonical funnel. It is async
        # (spec 101: the disk hydrate runs off the loop), so each attempt's
        # coroutine is awaited by _retry_session_lock; the append stays here.
        #
        # The composer's queue block (2026-11-24): when the worker is already
        # running in this chat, the row is HELD and written by send() when
        # the prompt actually goes out (at once, or after the task it waits
        # behind), so a waiting message is not in the chat until it is sent.
        # A send that spawns the worker keeps the old order (row first), and
        # so does one an agent update holds in a conversation that does not
        # exist yet: the row is what creates it.
        held_row = None
        holds = getattr(_sub_agent_manager, "holds_user_rows", None)
        if (isinstance(inject_session_id, str) and inject_session_id
                and callable(holds)
                and holds(project_id, inject_session_id, req.target) is True
                and (_sub_agent_manager.is_updating(req.target) is not True
                     or await asyncio.to_thread(_agent_manager.session_has_messages,
                                                project_id, inject_session_id))):
            from agent_os.daemon_v2.sub_agent_manager import HeldUserRow

            async def _persist_held(row, _sid=inject_session_id):
                await _retry_session_lock(
                    lambda: _agent_manager.persist_mention_message(
                        project_id, _sid, row))

            held_row = HeldUserRow(
                row=user_msg, persist_fn=_persist_held, text=req.content,
                attachments=attachment_dicts, answers=answer_meta)
            mention_session_id = inject_session_id
        try:
            if held_row is None:
                mention_session_id = await _retry_session_lock(
                    lambda: _agent_manager.persist_mention_message(
                        project_id, inject_session_id, user_msg,
                        **({"routed_by": req.routed_by} if req.routed_by else {}),
                        **({"worktree": new_worktree} if new_worktree else {}),
                    ))
        except FileLockError:
            # Still contended after the whole backoff budget: refuse cleanly
            # (retryable, message NOT persisted) rather than letting the
            # error escape as an opaque 500 with the user's message dropped.
            raise HTTPException(
                status_code=503,
                detail="Chat session is busy — please retry",
            )

        # dispatch_id (TASK-dispatch-id-pairing): minted HERE, up front, so
        # it is available for logging/correlation alongside this request;
        # send() would otherwise mint its own when passed None. The single
        # "Message sent to …" marker this dispatch gets (fired inside
        # send() — see below) carries this same id in its meta.
        from uuid import uuid4
        dispatch_id = f"{mention_session_id}:{uuid4().hex[:8]}"
        _agent_manager.note_worker_asks_baseline(
            project_id, mention_session_id, project.get("workspace", ""))

        # send() spawns-on-demand (TASK-collapse-dispatch-to-send): the
        # manual try-send -> on-error-start -> re-send dance that used to
        # live here is now the manager's single built-in implementation.
        # The initiator is threaded through to send()'s one internal
        # on_message_routed notification (fired here immediately, or later
        # when a queued prompt drains; backlog #23 D3). This route used to
        # ALSO fire its own direct on_message_routed call for the same
        # dispatch_id — a double marker for one physical dispatch (backlog
        # #24 D3) — now deleted; send()'s internal notification is the only
        # one this dispatch ever gets.
        # initiator (spec 074, spec 091): always "user_pinned" — the
        # wake-suppressed, zero-manager-turn dispatch class. The @mention
        # path ("user_mention", manager-supervised) is gone, and req.pinned
        # is ignored: an old SPA's @mention degrades to a pinned send.
        initiator = "user_pinned"
        if _pinned_consolidation is not None:
            # A new pinned dispatch: the exchange is active again — cancel
            # any pending quiescence consolidation timer.
            _pinned_consolidation.note_pinned_dispatch(
                project_id, mention_session_id)
        try:
            result = await _sub_agent_manager.send(
                project_id, req.target, effective_content + turn_note,
                session_id=mention_session_id, dispatch_id=dispatch_id,
                initiator=initiator,
                **({"held_row": held_row} if held_row is not None else {}),
            )
        except Exception as exc:
            # Spec 116 D7: the reason used to be swallowed here — a 404 with a
            # generic detail and nothing in the log.
            logger.exception("Pinned dispatch to %s raised for %s/%s",
                             req.target, project_id, mention_session_id)
            if held_row is not None:
                await held_row.persist()
            raise HTTPException(
                status_code=404, detail=str(exc) or "No active session for project")
        if result.startswith("Error"):
            # The reason used to travel only in this 404: no log line and no
            # chat row, so after a reload the user's message just sat there
            # unanswered (every Claude Code send on Windows, v0.16.0).
            logger.warning("Pinned dispatch to %s failed for %s/%s: %s",
                           req.target, project_id, mention_session_id, result)
            if held_row is not None:
                # Refused before it went out: the user's row, then the reason.
                await held_row.persist()
            failure_row = {
                "role": "system",
                "source": "daemon",
                "content": f"[Sub-agent] {req.target} could not start: {result}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "_meta": {
                    "event": "sub_agent_dispatch_failed",
                    "handle": req.target,
                    "dispatch_id": dispatch_id,
                    "suppress_wake": True,
                },
            }
            # Spec 116 D5: the reason enum and versions let the chat render a
            # translated sentence for a known reason; unknown reasons keep
            # the raw content. Same helper send() uses for telemetry, so the
            # row and the ping agree.
            meta_reader = getattr(_sub_agent_manager, "last_start_failure_meta", None)
            start_meta = (meta_reader(project_id, req.target) or {}) if meta_reader else {}
            failure_row["_meta"].update({
                k: start_meta[k] for k in ("reason", "min_version", "version")
                if start_meta.get(k) is not None
            })
            # Spec 197: a start refused on the agent's usage limit. Text only
            # (nothing structured reaches this site); same helper and same
            # row fields as a turn that failed on the limit.
            if not start_meta.get("reason"):
                from agent_os.daemon_v2.agent_accounts import quota_key
                from agent_os.daemon_v2.quota_store import note_turn_failure
                account = await _effective_account_or_home(
                    project_id, mention_session_id, req.target)
                limit = note_turn_failure(req.target, result,
                                          at=failure_row["timestamp"],
                                          key=quota_key(req.target, account))
                if limit is not None:
                    failure_row["_meta"].update(limit)
            try:
                await _retry_session_lock(
                    lambda: _agent_manager.persist_mention_message(
                        project_id, mention_session_id, failure_row,
                    ))
            except Exception:
                logger.warning("could not record the dispatch failure in %s/%s",
                               project_id, mention_session_id, exc_info=True)
            else:
                # Same pattern as LifecycleObserver's terminal rows: persist
                # the system row, then broadcast the session-scoped
                # ``sub_agent.failed`` so the open chat refetches its history
                # and renders the (translated) failure row live. Before this
                # the row only appeared after a reload — the 404 below carries
                # just the generic "failed to send" to the composer.
                _ws_manager.broadcast(project_id, {
                    "type": "sub_agent.failed",
                    "project_id": project_id,
                    "handle": req.target,
                    "reason": result,
                    "session_id": mention_session_id,
                })
            raise HTTPException(status_code=404, detail=f"Failed to dispatch to {req.target}: {result}")

        # Spec 195: a message waiting behind another task to this worker
        # (Orbital's, another worker's, the user's own earlier one) gets a
        # structured status so the chat can show it waiting. Asked right
        # after send() returned, with no await between, so the answer is the
        # queue send() left; send()'s text (also the manager's tool result) is
        # neither parsed nor changed. The clock clears on the
        # ``sub_agent.dispatched`` / ``sub_agent.queue_dropped`` broadcast
        # carrying this dispatch_id.
        position_of = getattr(_sub_agent_manager, "queued_position", None)
        position = (position_of(project_id, mention_session_id, req.target, dispatch_id)
                    if callable(position_of) else None)
        if new_supervisor:
            await _agent_manager.store_supervisor(project_id, req.session_id, new_supervisor)
        if isinstance(position, int) and position > 0:
            body = {"status": "queued_behind", "handle": req.target,
                    "dispatch_id": dispatch_id, "position": position}
            # ``held``: its chat row is not written yet (the composer shows
            # it in the queue block, not as a bubble, until it is sent).
            if held_row is not None and not held_row.persisted:
                body["held"] = True
            # ``steers``: the row's "send now" puts it into the worker's
            # running turn (the user's own turn, on Claude Code, Codex or
            # Pi) instead of stopping that turn; the label says which.
            steers_of = getattr(_sub_agent_manager, "steers_now", None)
            if callable(steers_of) and steers_of(
                    project_id, mention_session_id, req.target) is True:
                body["steers"] = True
            return body
        if held_row is not None and not held_row.persisted:
            await held_row.persist()
        return {"status": result, "dispatch_id": dispatch_id}
    else:
        # Route to management agent (auto-starts if no session).
        # The prefix is part of effective_content; agent_manager.inject_message
        # itself does not learn about attachments — see PR description for the
        # deliberate v1 audit-field asymmetry.
        try:
            result = await _agent_manager.inject_message(
                project_id, effective_content + turn_note, nonce=req.nonce,
                session_id=req.session_id,
                **({"routed_by": req.routed_by} if req.routed_by else {}),
                **({"worktree": new_worktree} if new_worktree else {}),
                **({"row_meta": {"retry": True}} if req.retry else {}),
                # A message that queues keeps its attachments and the asks it
                # answers (in memory) so the composer's queue block can put
                # both back on edit.
                **({"queue_meta": {"text": req.content,
                                   "attachments": attachment_dicts,
                                   **({"answers": answer_meta} if answer_meta else {})}}
                   if attachment_dicts or answer_meta else {}),
            )
        except ProviderConfigError as e:
            # Auto-start could not construct the LLM provider (missing/invalid
            # credentials). Surface a structured 400 the frontend can translate
            # — never a swallowed 500.
            await _drop_unused_worktree(project_id, req.session_id, new_worktree)
            raise HTTPException(status_code=400,
                                detail=provider_error_detail(e))
        if new_supervisor:
            await _agent_manager.store_supervisor(project_id, req.session_id, new_supervisor)
        # inject_message returns either a str (legacy: "queued"/"delivered"/
        # "started") or a dict (new: auto-deny-on-paused-approval branch,
        # includes status + approval_dismissed + dismissed_tool_call_id).
        if isinstance(result, dict):
            return result
        return {"status": result}


async def _drop_unused_worktree(project_id: str, session_id: str | None,
                                worktree: dict | None) -> None:
    """A worktree made for a send that then created no session (refused
    before its first row) is removed again — it is fresh, so the no-loss
    rule always allows it; anything else keeps it."""
    if not worktree or worktree.get("orbital") is not True:
        return
    try:
        if not await asyncio.to_thread(_agent_manager.session_has_messages,
                                       project_id, session_id):
            await asyncio.to_thread(_agent_manager.remove_session_worktree,
                                    project_id, worktree)
    except Exception:
        logger.warning("could not drop an unused worktree %s", worktree.get("path"),
                       exc_info=True)


@router.get("/projects/{project_id}/worktrees")
async def get_project_worktrees(project_id: str):
    """Session worktree (2026-12-03): what the composer of a session that
    has not started may offer. ``{"available": false}`` when the project
    folder is not in a git repository or no git is found (no control shown);
    else ``{"available": true, "can_create": bool, "worktrees": [{"path",
    "branch", "main"}]}``."""
    if _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return await asyncio.to_thread(_agent_manager.worktree_options, project_id)


class SessionScopeBody(BaseModel):
    """Cross-project read scope for a Quick Tasks (scratch) session (Spec 12)."""
    mode: Literal["all", "selected", "off"]
    selected_project_ids: list[str] = Field(default_factory=list)


@router.get("/agents/{project_id}/sessions/{session_id}/scope")
async def get_session_scope(project_id: str, session_id: str):
    """Return the session's cross-project read-scope record.

    Defaults when unset: scratch → ``all`` (reads every project), normal
    project → ``off`` (single-root).
    """
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return _agent_manager.get_session_scope(project_id, session_id)


@router.put("/agents/{project_id}/sessions/{session_id}/scope")
async def put_session_scope(project_id: str, session_id: str, body: SessionScopeBody):
    """Set a session's cross-project read scope.

    Only the Quick Tasks (scratch) project may carry cross-project scope
    (409 otherwise); unknown project ids in ``selected_project_ids`` are 422.
    Reads become ambient across the listed projects; writes stay in the Quick
    Tasks workspace. Takes effect on the next turn (read roots + sandbox
    portals recompute without an agent restart).
    """
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("is_scratch"):
        raise HTTPException(
            status_code=409,
            detail="Cross-project scope is only settable on the Quick Tasks project",
        )
    if body.selected_project_ids:
        known = {p.get("project_id") for p in _project_store.list_projects()}
        unknown = [pid for pid in body.selected_project_ids if pid not in known]
        if unknown:
            raise HTTPException(
                status_code=422, detail=f"Unknown project ids: {unknown}"
            )
    # Off the event loop: a wider scope grants a read portal (icacls on
    # Windows) on each newly in-scope project workspace.
    return await asyncio.to_thread(
        _agent_manager.set_session_scope,
        project_id, session_id, body.mode, body.selected_project_ids,
    )


@router.get("/agents/{project_id}/run-status")
async def agent_run_status(project_id: str, session_id: str | None = None):
    """Return the current runtime status for a project agent.

    ``session_id`` given: ``status`` is THAT session's status (spec 155 B3 —
    sessions run in parallel, so one session's status says nothing about
    another's). Omitted: the project aggregate (``running`` if any session
    runs, else ``waiting``, else ``pending_approval``, else ``idle``).

    ``session_statuses`` maps every live session to its status, so a client
    can hydrate per-session state in one call. ``current_holder_session_id``
    is kept for older clients: a running session of the project, or None.

    ``session_id`` also selects which session's ``last_terminal_event`` to
    include — the frontend uses it to re-hydrate a classified error
    (error_code + details) after a page reload, since the agent.status
    broadcast that carried it is ephemeral.

    ``sub_agents_running`` is True while any worker in the project has an
    open turn, whether or not a management turn is running (spec 095).
    """
    status = _agent_manager.get_run_status(project_id, session_id=session_id)
    holder = _agent_manager.current_holder_session_id(project_id)
    live = getattr(_agent_manager, "live_session_ids", None)
    session_statuses = {
        sid: _agent_manager.get_run_status(project_id, session_id=sid)
        for sid in (live(project_id) if live is not None else [])
    }
    pending = _agent_manager.list_pending(project_id)
    if session_id is not None:
        pending = [p for p in pending if p.get("session_id") == session_id]
    return {
        "project_id": project_id,
        "status": status,
        "session_statuses": session_statuses,
        "current_holder_session_id": holder,
        # Number of messages queued in a running session's own queue (the
        # named session's, when one is named).
        "pending_count": len(pending),
        "last_terminal_event": _agent_manager.get_last_terminal_event(
            project_id, session_id=session_id,
        ),
        # A worker has an open turn somewhere in the project (spec 095). Kept
        # apart from ``status``, which stays manager-only: a pinned dispatch
        # runs no management turn, so the project-list dot reads this instead.
        # Additive — older frontends ignore it.
        "sub_agents_running": (
            _sub_agent_manager.has_running_sub_agents(project_id, published=True)
            if _sub_agent_manager is not None else False
        ),
    }


@router.get("/agents/{project_id}/sessions/{session_id}/context")
async def get_session_context(project_id: str, session_id: str):
    """Context in use for one chat session, for the composer's context line.

    Owns no state. The prompt size is the last MANAGEMENT row in the token
    ledger — provider-reported, so it is the real billed prompt rather than the
    ``len/4`` estimate ``ContextManager`` uses internally — and the window
    comes from the registry entry for the model that actually served that call
    (fallback rotation can change it mid-session).

    ``threshold`` is where the loop will compact, computed by the SAME function
    the loop triggers on, so the mark the UI draws cannot drift from the event
    it predicts.

    ``used: null`` means the session has never made a management call. That is
    deliberately distinct from ``0``: the client renders nothing rather than a
    confident empty meter.

    No polling and no new WS event: every ledger append already emits
    ``budget.spend_updated``, and the client refetches this on that.
    """
    from agent_os.agent.context import compaction_threshold_tokens
    from agent_os.budget.ledger import last_context_usage

    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    workspace = project.get("workspace", "")
    latest = last_context_usage(workspace, session_id) if workspace else None

    if latest is None:
        return {
            "project_id": project_id,
            "session_id": session_id,
            "used": None,
            "window": None,
            "threshold": None,
            "provider": None,
            "model": None,
        }

    provider, model = latest["provider"], latest["model"]
    if _provider_registry is not None:
        window = _provider_registry.get_context_window(provider, model)
    else:
        # No registry wired (lightweight daemons / tests). Fall back rather
        # than 500 — the meter is better conservative than absent.
        from agent_os.config.provider_registry import _FALLBACK_CONTEXT_WINDOW
        window = _FALLBACK_CONTEXT_WINDOW

    return {
        "project_id": project_id,
        "session_id": session_id,
        "used": latest["used"],
        "window": window,
        "threshold": compaction_threshold_tokens(window),
        "provider": provider,
        "model": model,
    }


class PendingCancelRequest(BaseModel):
    """Body for cancelling a queued pending inject (spec 006).

    ``session_id`` identifies the chat session whose pending message(s) to
    drop; ``nonce`` optionally narrows it to a single queued message.
    """
    session_id: str
    nonce: str | None = None
    # A message waiting behind an outside agent's task (the queue block);
    # names it instead of ``nonce``.
    dispatch_id: str | None = None


@router.post("/agents/{project_id}/pending/cancel")
async def cancel_pending(project_id: str, req: PendingCancelRequest) -> dict:
    """Cancel / recall a queued message: one in a running session's own queue
    (``nonce``) or one waiting behind an outside agent's task (``dispatch_id``).

    Drops the still-queued entry and broadcasts ``chat.pending_cancelled``. Returns
    ``{"status": "cancelled", "removed": bool}`` where ``removed`` is True only
    when an actually-still-queued entry was dequeued — the FE relies on this to
    avoid a recall-vs-dispatch double-send (spec 006 §12 R2). A removed message
    that answered asks also returns ``reopened``: the asks it had closed, open
    again, each ``{id, answer}``.
    """
    return await _agent_manager.cancel_pending(
        project_id, req.session_id, nonce=req.nonce, dispatch_id=req.dispatch_id,
    )


@router.post("/agents/{project_id}/pending/send-now")
async def send_pending_now(project_id: str, req: PendingCancelRequest) -> dict:
    """The queue block's "send now": send this queued message next (the
    others keep their order behind it).

    ``nonce``: a message queued behind this chat's own agent; the step in
    progress is cut short (its partial reply or output is kept) and the same
    run takes this one first. ``dispatch_id``: a message waiting behind an outside agent;
    that agent's current task is stopped (the card's Stop) and this one goes
    out first; a worker that takes messages mid-turn (Claude Code, Codex,
    Pi, running the user's own turn) is not stopped: the message goes into
    its running turn (or, refused, stays queued for the next one).
    ``{"status": "sent"|"gone"|"refused", "sent": bool}``; ``sent`` is False
    when the message had already gone out or been removed, so nothing is
    sent twice, and when the worker refused the steer: then ``status`` is
    ``refused``, ``queued`` is True (it is still waiting) and ``reason`` says
    why (``turn_ended``, ``timeout``, ``not_steerable``). ``fallback:
    "stop_and_send"`` on a sent answer: the worker could not take a message
    mid-turn at all, so its task was stopped and the message sent.
    """
    return await _agent_manager.send_queued_now(
        project_id, req.session_id, nonce=req.nonce, dispatch_id=req.dispatch_id,
    )


@router.get("/agents/{project_id}/pending")
async def get_pending(project_id: str):
    """Return the project's queued messages (spec 006).

    Mobile/relay reconnect recovery, mirroring ``/pending-approval``: lets a
    client rebuild the waiting affordances after a WS drop. Entries carry FULL
    ``content`` (for recall) and ``kind: "same"`` (the session's own turn is
    mid-flight; spec 155 removed the cross-session kind). ``{holder,
    pending:[{session_id, nonce, content, position, kind}]}`` (spec 006 §12);
    ``holder`` is kept for older clients.
    """
    holder = _agent_manager.current_holder_session_id(project_id)
    return {
        "holder": holder,
        "pending": _agent_manager.list_pending(project_id),
    }


@router.get("/agents/{project_id}/pending-approval")
async def get_pending_approval(
    project_id: str,
    session_id: str | None = Query(default=None, description="The chat's session_id; without it nothing is pending"),
):
    """Return the session's pending approval payload, if any.

    Used by clients to recover approval cards missed via WebSocket.

    An approval belongs to one session, and only that session can answer it.
    A request that names none comes from a chat with no session yet, so it
    gets ``{"pending": false}``, never another chat's card. The payload names
    its owner in ``session_id``.
    """
    if not session_id:
        return {"pending": False}
    approval = _agent_manager.get_pending_approval(project_id, session_id=session_id)
    if approval is None and _sub_agent_manager is not None:
        approval = _sub_agent_manager.get_pending_sub_agent_approval(
            project_id, session_id=session_id,
        )
    if approval is None:
        return {"pending": False}
    return {"pending": True, **approval, "session_id": session_id}


@router.get("/projects/{project_id}/sessions")
async def list_project_sessions(project_id: str):
    """Enumerate active and idle chat sessions for a project.

    Phase 3c multi-loop discovery endpoint. Each entry exposes:
      - ``session_id``: the chat-session identifier (defaults to
        ``"default"`` under the single-loop back-compat path).
      - ``status``: one of ``running`` | ``pending_approval`` | ``waiting``
        | ``queued`` | ``idle`` | ``stopped``.
      - ``session_uuid``: the per-loop ``Session.session_id`` used as the
        session JSONL filename stem (useful for transcript correlation).

    ``queued`` (spec 081) is a session that exists only as a queued first
    message: another session holds the project's single slot, so nothing has
    been written to disk yet (persist-at-dispatch, spec 006). It carries no
    holder name or queue position — the chat pane's waiting line explains the
    wait — and it disappears if the queued message is cancelled.

    A project with no active sessions returns ``{"sessions": []}``.
    The response shape is intentionally a wrapped list — leaves room for
    future top-level fields (project metadata, totals) without a breaking
    response change.
    """
    if _project_store is not None:
        if _project_store.get_project(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
    # Offloaded: list_sessions() scans + parses every on-disk session JSONL
    # that has no live handle, which must not run on the event loop (this
    # endpoint is refetched on every agent.status WS event).
    # Session worktree: the branch mark is what the worktree has checked out
    # now (the agent may rename or switch it), read in the same thread and
    # outside the cached rows.
    from agent_os.daemon_v2 import session_live
    from agent_os.daemon_v2.worktrees import live_branches
    workspace = ((_project_store.get_project(project_id) or {}).get("workspace", "")
                 if _project_store is not None else "")
    # Spec 222: the open asks a session opened are read in the same thread
    # (one ASKS.md stat per project; re-read only when it changed).
    sessions = await asyncio.to_thread(
        lambda: session_live.with_ask_needs(
            workspace, live_branches(_agent_manager.list_sessions(project_id))))
    # ``worker_running`` (spec 102, additive): a worker has an open turn in
    # this session while the manager-only ``status`` reads idle (a pinned
    # dispatch runs zero management turns). Computed HERE on the event loop,
    # not inside list_sessions: ``running_session_ids`` evicts dead adapters
    # by mutating the manager's slate, which must not happen off-loop.
    running = (
        _sub_agent_manager.running_session_ids(project_id, published=True)
        if _sub_agent_manager is not None else set()
    )
    for entry in sessions:
        entry["worker_running"] = entry.get("session_id") in running
        # Spec 226 (additive): this session is a request with a person.
        person = people.mark_for_session(entry.get("session_id"))
        if person is not None:
            entry["person_request"] = person
    # Spec 222 (additive): ``needs_you``, ``plan``, ``turn_started_at``,
    # ``last_turn`` — read from the live pending structures, on the loop.
    session_live.annotate(project_id, sessions, agent_manager=_agent_manager,
                          sub_agent_manager=_sub_agent_manager)
    # Spec 154 §5.1 (additive): ``checked_reply_at``, the reply the user has
    # checked in this session, from the daemon's checked store (seeded once
    # per project on its first read). One dict lookup per row.
    from agent_os.api.routes import workbench as workbench_routes
    workbench_routes.annotate_checked(project_id, sessions)
    return {"project_id": project_id, "sessions": sessions}


class SessionPatchRequest(BaseModel):
    """Body for updating a session's display state.

    All fields are optional and independent — send any subset. ``name`` is
    the human-readable label; ``pinned`` holds the session at the top of the
    sidebar (spec 067). Neither has any effect on routing or hydration.

    ``pinned_target`` (spec 074) pins the chat session to a sub-agent: the
    composer's sticky "Talking to" selection. Tri-state via
    ``model_fields_set``: absent → untouched; explicit ``null`` → unpin; a
    slug → pin (validated against the installed registry; ``orbital`` is the
    management agent itself, never a pin target).
    """
    name: str | None = None
    pinned: bool | None = None
    pinned_target: str | None = None
    # Spec 180: clear-only. ``{"routed_by": null}`` removes the "Orbital chose
    # this project" mark (the user opened the card); any value is a 422.
    routed_by: None = None
    # Spec 212 §7.10: the account of ``pinned_target`` this session runs it
    # on, written with the pin in one locked write. Valid only with a
    # non-null ``pinned_target`` in the same body; must be listed for that
    # agent (``home`` always is). Signed-out and limited accounts are
    # accepted: an explicit pick is never refused.
    account_id: str | None = None


# Back-compat alias: this body used to be rename-only.
SessionRenameRequest = SessionPatchRequest


@router.patch("/agents/{project_id}/sessions/{session_id}")
async def patch_session(project_id: str, session_id: str, req: SessionPatchRequest):
    """Update a session's display label and/or its pinned state.

    Updates the live handle in memory when one exists and rewrites the
    ``session_start`` meta line in the JSONL so the change persists. Both
    fields are display-only — F1/F2 identifiers are unchanged.

    Returns ``{"status", "session_id"}`` plus whichever fields were set. 400 if
    the body sets nothing, or if ``name`` is present but empty. 404 if no
    session with this id (F1 or F2/uuid) exists for the project — but a
    validated ``pinned_target`` has already been remembered as the project's
    sticky pin by then (spec 131 B), so a pick on a not-yet-materialized
    session still decides what the next new session starts on.
    """
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    target_set = "pinned_target" in req.model_fields_set
    clear_routed = "routed_by" in req.model_fields_set
    account_set = "account_id" in req.model_fields_set
    if account_set and (not target_set or req.pinned_target is None
                        or not isinstance(req.account_id, str) or not req.account_id):
        raise HTTPException(
            status_code=422,
            detail="account_id is valid only together with a pinned_target")
    if req.name is None and req.pinned is None and not target_set and not clear_routed:
        raise HTTPException(status_code=400, detail="nothing to update")
    name = None
    if req.name is not None:
        name = req.name.strip()
        # Unchanged from the rename-only contract: an explicitly-sent empty
        # name is still a 400, never a silent no-op.
        if not name:
            raise HTTPException(status_code=400, detail="name must not be empty")
    if target_set and req.pinned_target is not None:
        # Spec 074 validation: the pin target must be an installed, non-built-in
        # registry agent; ``orbital`` (with or without ``@``) names the
        # management agent itself and is rejected here explicitly, before (and
        # regardless of) the registry-slug check.
        slug = req.pinned_target
        if slug.lstrip("@").lower() == "orbital":
            raise HTTPException(
                status_code=422,
                detail="'orbital' is reserved for the management agent and "
                       "cannot be pinned",
            )
        installed = {e["slug"] for e in await asyncio.to_thread(_installed_sub_agents)}
        if slug not in installed:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown or uninstalled sub-agent {slug!r}",
            )
        if account_set:
            listed = await asyncio.to_thread(_listed_accounts, slug)
            if req.account_id not in listed:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown account {req.account_id!r} for {slug!r}")
    patch_kwargs: dict = {"name": name, "pinned": req.pinned}
    if account_set:
        patch_kwargs["sub_agent_account"] = (req.pinned_target, req.account_id)
    if clear_routed:
        patch_kwargs["clear_routed_by"] = True
    if target_set:
        patch_kwargs["pinned_target"] = req.pinned_target
        # The project's sticky pin follows the user's last choice (keyless
        # onboarding contract §2), including an explicit null (= Orbital).
        # Written BEFORE the session write (spec 131 B): "+ new session"
        # mints an id with no file behind it, and the composer PATCHes that
        # id the moment the user picks a target. The session patch below
        # then 404s (correct — the first send materializes it and re-persists
        # the pin), but the pick itself must still land on the project, or
        # an Orbital pick on a fresh session never clears a worker default.
        # The project is known from the URL and the slug has passed
        # validation above; on the loop, as set_default_pinned_target wants.
        try:
            _agent_manager.set_default_pinned_target(
                project_id, req.pinned_target)
        except Exception:
            logger.warning("could not remember the default pin for %s",
                           project_id, exc_info=True)
    try:
        # Same lock-contention discipline as the inject route: the disk-path
        # patch write-locks the session JSONL and can lose the race against a
        # concurrent (now-retrying) pinned send — retry instead of 500ing.
        patched = await _retry_session_lock(
            lambda: asyncio.to_thread(
                _agent_manager.patch_session, project_id, session_id,
                **patch_kwargs,
            ))
    except FileNotFoundError:
        if account_set:
            # A minted session with no file yet: the pick is held by the
            # manager and written by the first send (like a model pick).
            _note_session_account(project_id, session_id, req.pinned_target,
                                  req.account_id, persisted=False)
        raise HTTPException(status_code=404, detail="Session not found")
    except FileLockError:
        raise HTTPException(
            status_code=503, detail="Chat session is busy — please retry")
    if account_set:
        _note_session_account(project_id, session_id, req.pinned_target,
                              req.account_id, persisted=True)
    result: dict = {"status": "patched", "session_id": session_id}
    if account_set:
        result["account_id"] = req.account_id
    if clear_routed:
        result["routed_by"] = None
        # The other device drops the mark too.
        _broadcast_workbench_changed(project_id)
    if name is not None:
        result["name"] = name
    if req.pinned is not None:
        result["pinned"] = bool(req.pinned)
    if target_set:
        result["pinned_target"] = req.pinned_target
        # Pin time (spec 074 §3.6): hash-guarded AGENTS.md refresh — codex's
        # only context channel is reading that file from the workspace root.
        # Guarded inside reseed_project_agent_md; a user-edited file is never
        # rewritten. Best-effort — a pin must not fail on a seeding hiccup.
        if req.pinned_target is not None:
            try:
                await asyncio.to_thread(
                    reseed_project_agent_md, _project_store, project_id,
                )
            except Exception:
                logger.warning(
                    "AGENTS.md reseed at pin time failed for %s", project_id,
                    exc_info=True,
                )
            # Spec 184 §5.1: a worker Orbital started in this chat, now
            # pinned, is rebuilt in the background (resume) so it can hand
            # work on. Never awaited; a no-op when there is nothing to do.
            take_seat = getattr(_sub_agent_manager, "take_seat", None)
            if callable(take_seat):
                try:
                    take_seat(project_id, req.pinned_target, session_id=session_id)
                except Exception:
                    logger.warning("pin-time takeover check failed for %s/%s",
                                   project_id, session_id, exc_info=True)
        # Unpin / retarget (spec 074 §3.5 trigger 1): any change AWAY from a
        # currently pinned worker fires the consolidation pass — detached,
        # single-flight; this PATCH response never waits on it.
        previous = (patched or {}).get("previous_pinned_target")
        if (previous and previous != req.pinned_target
                and _pinned_consolidation is not None):
            _pinned_consolidation.trigger(
                project_id, session_id,
                reason="retarget" if req.pinned_target else "unpin",
            )
        # Spec 195: back to Orbital. What arrived for it while the user
        # talked to the worker was held (a result, a question, a job ending);
        # one Orbital turn reads all of it now. A retarget to another worker
        # keeps holding. Detached: the PATCH never waits on a turn start.
        if previous and req.pinned_target is None:
            wake = getattr(_agent_manager, "wake_if_unread", None)
            if callable(wake):
                _spawn_unpin_wake(wake(project_id, session_id))
    return result


def _listed_accounts(slug: str) -> list[str]:
    """``["home", ...]`` for ``slug`` (spec 212); ``["home"]`` without an
    engine or accounts."""
    listed_of = getattr(_setup_engine, "listed_accounts", None)
    listed = listed_of(slug) if callable(listed_of) else None
    return listed if isinstance(listed, list) and listed else ["home"]


def _note_session_account(project_id: str, session_id: str, slug: str,
                          account: str, *, persisted: bool) -> None:
    note = getattr(_sub_agent_manager, "note_session_account", None)
    if callable(note):
        try:
            note(project_id, session_id, slug, account, persisted=persisted)
        except Exception:
            logger.warning("could not note %s's account for %s/%s", slug,
                           project_id, session_id, exc_info=True)


async def _effective_account_or_home(project_id: str, session_id: str | None,
                                     slug: str) -> str:
    resolve = getattr(_sub_agent_manager, "effective_account", None)
    if not callable(resolve):
        return "home"
    try:
        account = await asyncio.to_thread(resolve, project_id, session_id, slug)
    except Exception:
        logger.warning("effective account lookup failed for %s", slug, exc_info=True)
        return "home"
    return account if isinstance(account, str) and account else "home"


def _multi_account_slugs() -> list[str]:
    """Agents with two or more accounts (spec 212)."""
    store = getattr(_setup_engine, "accounts_store", None)
    if store is None:
        return []
    try:
        return [s for s in store.slugs() if len(_listed_accounts(s)) > 1]
    except Exception:
        logger.warning("accounts: list read failed", exc_info=True)
        return []


def _session_accounts_map(project_id: str, session_id: str) -> dict[str, str]:
    """``{slug: effective_account}`` for every agent with 2+ accounts: what
    each switcher row shows, and what a click on it sends."""
    resolve = getattr(_sub_agent_manager, "effective_account", None)
    if not callable(resolve):
        return {}
    return {slug: resolve(project_id, session_id, slug)
            for slug in _multi_account_slugs()}


_unpin_wakes: set = set()


def _spawn_unpin_wake(coro) -> None:
    """Run the unpin wake detached, holding a reference until it ends."""
    if not asyncio.iscoroutine(coro):
        return  # a stubbed manager (tests) answers with a plain value
    task = asyncio.ensure_future(coro)
    _unpin_wakes.add(task)
    task.add_done_callback(_unpin_wakes.discard)


class SubAgentParamsRequest(BaseModel):
    """Spec 149: one worker's model / thinking for this conversation. Tri-state
    per field via ``model_fields_set``: absent → untouched; ``null`` or ``""``
    → back to the Settings value; a value → this conversation uses it.

    ``mode`` (2026-12-09) is the worker's own permission mode, one of the
    agent's own ids: it applies to this conversation (a live worker switches
    at once where the agent can) and becomes the user's default for that
    agent in every project until changed."""
    slug: str
    model: str | None = None
    effort: str | None = None
    mode: str | None = None


async def _session_params_extra_allowed(slug: str, model: str, *,
                                        account_env: dict | None = None
                                        ) -> dict | None:
    """The live model lists a Settings save validates against (the same probes,
    reused from the settings routes) — so a pick here is held to the same
    rule as a pick there. Spec 212: ``account_env`` (the session's added
    account's ``launch_env``) asks that account's list, cached per folder:
    Codex models differ by account and plan."""
    from agent_os.api.routes import settings as settings_routes
    if not model:
        return None
    if slug == "codex":
        live = (await settings_routes._codex_live_models(env=account_env)
                if account_env is not None else await settings_routes._codex_live_models())
        if live is not None and model not in live:
            raise HTTPException(status_code=400, detail=(
                f"invalid value for codex.model: '{model}'. This account's "
                f"codex CLI accepts: {live}"))
        return None
    if slug == "claude-code":
        live_claude = (await settings_routes._claude_live_models(env=account_env)
                       if account_env is not None
                       else await settings_routes._claude_live_models())
        return {"model": [m["value"] for m in live_claude]} if live_claude else None
    if settings_routes._offers_live_acp_models(slug):
        live_acp = await settings_routes._acp_live_options(slug)
        if live_acp and live_acp.get("models"):
            return {"model": [c["value"] for c in live_acp["models"]]}
    return None


@router.get("/agents/{project_id}/sessions/{session_id}/sub-agent-params")
async def get_session_sub_agent_params(project_id: str, session_id: str):
    """Spec 149: this conversation's per-worker model / thinking overrides
    (``{slug: {model?, effort?}}``; a slug absent follows Settings). The pin
    menu lays them over ``GET /settings/sub-agents``'s values and choices."""
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if _sub_agent_manager is None:
        return {"session_id": session_id, "params": {}}
    params = await asyncio.to_thread(
        _sub_agent_manager.session_params, project_id, session_id)
    # Spec 212: the effective account of every agent with 2+ accounts —
    # the one fact the switcher's rows, chip and limit row read. Absent when
    # no agent has a second account.
    accounts = await asyncio.to_thread(_session_accounts_map, project_id, session_id)
    out = {"session_id": session_id, "params": params}
    # 2026-12-26: the card Orbital's own agent runs on in this session (null
    # = the global default card).
    if _project_store is not None and _agent_manager is not None:
        out["card_id"] = await asyncio.to_thread(
            _agent_manager.session_card_id, project_id, session_id)
    if accounts:
        out["accounts"] = accounts
    return out


@router.patch("/agents/{project_id}/sessions/{session_id}/sub-agent-params")
async def patch_session_sub_agent_params(project_id: str, session_id: str,
                                         req: SubAgentParamsRequest):
    """Spec 149: set or clear one worker's model / thinking for this
    conversation. Validated like a Settings save; stored on the session
    beside its pin. A live worker uses it from its next message (rebuilt with
    resume, so the conversation continues). Returns the slug's overrides and
    whether they reached the session file (``persisted: false`` for a session
    whose first message has not been sent; the first send writes them)."""
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if _sub_agent_manager is None:
        raise HTTPException(status_code=503, detail="Sub-agents not available")
    current = await asyncio.to_thread(
        _sub_agent_manager.session_params, project_id, session_id, req.slug)
    cleaned = await _cleaned_worker_params(
        req, current, account_env=await _session_account_env(
            project_id, session_id, req.slug))
    try:
        persisted = await _retry_session_lock(
            lambda: asyncio.to_thread(
                _sub_agent_manager.set_session_params,
                project_id, session_id, req.slug, cleaned))
    except FileLockError:
        raise HTTPException(
            status_code=503, detail="Chat session is busy — please retry")
    # Item 158: the pick is also the project's, which the next new session
    # starts on; "Default" clears it back to Settings. Existing sessions keep
    # their own (2026-12-26).
    if req.model_fields_set & {"model", "effort"}:
        _store_project_worker_params(project_id, req.slug, cleaned)
    _store_agent_mode_default(req.slug, req, cleaned)
    live = False
    if "mode" in req.model_fields_set and cleaned.get("mode"):
        apply_live = getattr(_sub_agent_manager, "apply_conversation_mode", None)
        if callable(apply_live):
            live = await apply_live(project_id, session_id, req.slug, cleaned["mode"])
    logger.info("session %s/%s: %s conversation params -> %s (persisted=%s, live=%s)",
                project_id, session_id, req.slug, cleaned, persisted, live)
    return {"session_id": session_id, "slug": req.slug, "params": cleaned,
            "persisted": bool(persisted)}


class SessionCardRequest(BaseModel):
    """``card_id``: a saved card, or null for the global default card."""
    card_id: str | None


@router.patch("/agents/{project_id}/sessions/{session_id}/card")
async def patch_session_card(project_id: str, session_id: str, req: SessionCardRequest):
    """2026-12-26: choose the model (credential card) Orbital's own agent runs
    on in ONE session, from its next turn. The pick is also remembered on the
    project, where the next new session starts on it; other existing sessions
    keep theirs. ``persisted: false``: the session has no message yet, and its
    first one writes the pick."""
    if _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_known_card(req.card_id)
    try:
        persisted = await _retry_session_lock(lambda: asyncio.to_thread(
            _agent_manager.set_session_card, project_id, session_id, req.card_id))
    except FileLockError:
        raise HTTPException(
            status_code=503, detail="Chat session is busy — please retry")
    _project_store.update_project(
        project_id, {"card_id": req.card_id, "migration_note": None})
    return {"session_id": session_id, "card_id": req.card_id, "persisted": persisted}


async def _session_account_env(project_id: str, session_id: str,
                               slug: str) -> dict | None:
    """The session's account env for ``slug`` when it is an added account
    (its own model list), else None (the normal login's, as before)."""
    account = await _effective_account_or_home(project_id, session_id, slug)
    if account == "home":
        return None
    try:
        return await asyncio.to_thread(_setup_engine.launch_env, slug, account)
    except Exception:
        return None


async def _cleaned_worker_params(req: SubAgentParamsRequest,
                                 current: dict, *,
                                 account_env: dict | None = None) -> dict[str, str]:
    """``current`` with the request's fields laid over it, validated like a
    Settings save (400 otherwise)."""
    from agent_os.daemon_v2.sub_agent_config_store import (
        SubAgentConfigError, validate_session_params,
    )
    merged = dict(current)
    for field in ("model", "effort", "mode"):
        if field in req.model_fields_set:
            merged[field] = (getattr(req, field) or "").strip()
    try:
        extra = await _session_params_extra_allowed(
            req.slug, merged.get("model", ""),
            **({"account_env": account_env} if account_env is not None else {}))
        cleaned = validate_session_params(req.slug, merged, extra_allowed=extra)
    except SubAgentConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if "mode" in req.model_fields_set and cleaned.get("mode"):
        known = _known_modes(req.slug)
        if known is not None and cleaned["mode"] not in known:
            raise HTTPException(status_code=400, detail=(
                f"invalid permission mode for {req.slug}: '{cleaned['mode']}'. "
                f"Its modes: {sorted(known)}"))
    return cleaned


def _known_modes(slug: str) -> set[str] | None:
    """The pill's mode ids for the agent (its manifest list, or the list its
    last session advertised, plus Orbital's "Allow all" / "Ask" where the
    agent has them); None when unknown (accept what the pill sent)."""
    try:
        from agent_os.agents import acp_model_lists
        from agent_os.agents.permission_modes import is_acp, spec_of, with_orbital_entries
        registry = getattr(_setup_engine, "_registry", None)
        manifest = registry.get(slug) if registry is not None else None
        spec = spec_of(manifest)
        if spec.modes:
            return {m.id for m in spec.modes}
        if spec.option:
            binary = (getattr(_setup_engine, "_resolved_paths", None) or {}).get(slug)
            seen = acp_model_lists.lookup(slug, binary) or {}
            modes = [m for m in seen.get("modes") or [] if isinstance(m, dict) and m.get("id")]
            return {m["id"] for m in with_orbital_entries(spec, modes)} if modes else None
        if is_acp(manifest):
            # No list of its own (Cursor, CodeBuddy): "Ask" and "Allow all".
            return {m["id"] for m in with_orbital_entries(spec, [])}
        return set()
    except Exception:  # noqa: BLE001
        return None


def _store_agent_mode_default(slug: str, req: SubAgentParamsRequest,
                              cleaned: dict[str, str]) -> None:
    """The pill's pick is also the user's default for that agent, across
    projects (``~/.orbital/sub_agent_config.json``, key ``mode``)."""
    if "mode" not in req.model_fields_set:
        return
    store = getattr(_setup_engine, "sub_agent_config_store", None)
    setter = getattr(store, "set_mode", None)
    if callable(setter):
        try:
            setter(slug, cleaned.get("mode"))
        except Exception:
            logger.warning("could not store %s's default mode", slug, exc_info=True)


def _project_worker_params(project_id: str) -> dict[str, dict[str, str]]:
    project = (_project_store.get_project(project_id) if _project_store else None) or {}
    from agent_os.daemon_v2.sub_agent_config_store import clean_worker_params
    return clean_worker_params(project.get("sub_agent_params"))


def _store_project_worker_params(project_id: str, slug: str,
                                 cleaned: dict[str, str]) -> None:
    if _project_store is None:
        return
    project = _project_store.get_project(project_id) or {}
    stored = dict(project.get("sub_agent_params") or {})
    # The mode is the agent's across projects, never the project's.
    cleaned = {k: v for k, v in cleaned.items() if k != "mode"}
    if stored.get(slug, {}) == cleaned or (not cleaned and slug not in stored):
        return
    if cleaned:
        stored[slug] = dict(cleaned)
    else:
        stored.pop(slug, None)
    _project_store.update_project(project_id, {"sub_agent_params": stored})


@router.get("/agents/{project_id}/sub-agent-params")
async def get_project_sub_agent_params(project_id: str):
    """1125: the pin menu's picks before the project has any session (a
    fresh install's Quick Tasks): the project's own pick per worker (item
    158), which the first session starts on."""
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"params": _project_worker_params(project_id)}


@router.patch("/agents/{project_id}/sub-agent-params")
async def patch_project_sub_agent_params(project_id: str, req: SubAgentParamsRequest):
    """1125: set or clear one worker's pick with no session open. Validated
    like the per-conversation route; stored only on the project, where the
    first send's new session reads it."""
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    current = _project_worker_params(project_id).get(req.slug, {})
    cleaned = await _cleaned_worker_params(req, current)
    if req.model_fields_set & {"model", "effort"}:
        _store_project_worker_params(project_id, req.slug, cleaned)
    _store_agent_mode_default(req.slug, req, cleaned)
    logger.info("project %s: %s worker params -> %s (no session)",
                project_id, req.slug, cleaned)
    return {"slug": req.slug, "params": cleaned}


class ForkSessionRequest(BaseModel):
    """``at`` is a user row's ``timestamp`` exactly as the chat history
    returned it: cut before it. Omitted: the whole chat. ``name`` is the
    fork's display name, built by the client. ``in_place`` (spec 230): cut
    this session itself, for an edited message; needs ``at``."""
    at: str | None = None
    name: str | None = None
    in_place: bool = False


@router.post("/agents/{project_id}/sessions/{session_id}/fork")
async def fork_session(project_id: str, session_id: str, req: ForkSessionRequest):
    """Fork (spec 230 §5.3): a new session with the history before ``at``, or
    all of it; this session is read, never written, and the new one is marked
    read. With ``in_place`` (§5.1) an edited message: this session itself is
    cut before ``at``. Neither sends anything: the client sends the edited
    message into the same session with the ordinary send, so the optimistic
    bubble, queueing, pinned dispatch and recap are the ones every send uses.

    - 404 ``Project not found`` / ``Session not found`` / ``message_not_found``
    - 409 ``session_running`` while the manager or a worker turn is running;
      in place also for background work, a send in flight, or a worker whose
      stop was not confirmed
    - 400 ``at_required`` / ``message_not_editable`` (an automation's or a
      queue item's row), in place only; ``request_not_started`` (another
      person's request before Start, a fork only)
    - 503 while the session file stays locked
    - 200 ``{session_id, session_uuid, target}``, and ``name`` for a fork
    """
    from agent_os.agent.session import (
        ForkError, ForkMessageNotFound, ForkSessionRunning,
    )
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if req.in_place and not req.at:
        raise HTTPException(status_code=400, detail="at_required")
    await _materialize_if_imported(project_id, session_id)
    try:
        if req.in_place:
            return await _agent_manager.rewind_session(
                project_id, session_id, at=req.at)
        forked = await _agent_manager.fork_session(
            project_id, session_id, at=req.at or None,
            name=(req.name or "").strip() or None)
        # It ends with a reply the user has just forked from: not news.
        from agent_os.api.routes import workbench as workbench_routes
        await workbench_routes.mark_read(
            project_id, await workbench_routes.latest_reply(
                project_id, forked["session_id"]))
        return forked
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
    except ForkSessionRunning as exc:
        raise HTTPException(status_code=409, detail=exc.code)
    except ForkMessageNotFound as exc:
        raise HTTPException(status_code=404, detail=exc.code)
    except ForkError as exc:
        raise HTTPException(status_code=400, detail=exc.code)
    except FileLockError:
        raise HTTPException(
            status_code=503, detail="Chat session is busy — please retry")


class MoveSessionRequest(BaseModel):
    """Spec 180: the project the session moves to."""
    to_project_id: str


def _broadcast_workbench_changed(project_id: str) -> None:
    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {"type": "workbench.changed",
                                           "project_id": project_id})


@router.post("/agents/{project_id}/sessions/{session_id}/move")
async def move_session(project_id: str, session_id: str, req: MoveSessionRequest):
    """Spec 180: move a session (its transcript, its sub-agent transcripts,
    its images) to another project. The session keeps its id; a running task
    is stopped and restarts in the new project; no file the agent made is
    touched in either project. Its read state (checked reply, marked unread)
    goes with it. The old log is kept under
    ``orbital/sessions/.moved/``.

    - 404 ``Project not found`` / ``Session not found``
    - 400 ``same_project`` / ``destination_missing`` / ``not_movable``
    - 409 ``moving`` (a move of this session is in flight) /
      ``destination_exists`` / ``worktree`` (the session works in a git
      worktree and the destination is not the same place in that
      repository: its work would be left behind; nothing is touched)
    - 503 while the session file stays locked
    - 200 ``{project_id: <destination>, session_id, woke}``; then
      ``workbench.changed`` for both projects.
    """
    from agent_os.daemon_v2.session_move import MoveError
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    await _materialize_if_imported(project_id, session_id)
    # Both projects get their checked entry BEFORE the move: a destination
    # seeded after it would count the moved session's reply as read.
    from agent_os.api.routes import workbench as workbench_routes
    for pid in (project_id, req.to_project_id):
        if _project_store is not None and _project_store.get_project(pid) is not None:
            await workbench_routes.seed_checked(pid)
    try:
        result = await _agent_manager.move_session(
            project_id, session_id, to_project_id=req.to_project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
    except MoveError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.code)
    except FileLockError:
        raise HTTPException(
            status_code=503, detail="Chat session is busy — please retry")
    await workbench_routes.carry_checked(
        project_id, result["project_id"], result["session_id"])
    _broadcast_workbench_changed(project_id)
    _broadcast_workbench_changed(req.to_project_id)
    return result


# ---- Sessions → a new project (2026-12-17) ----
#
# The Move picker's 新建项目… row: the client creates the project (POST
# /projects), moves each ticked session (the move above), and, for sessions
# with no project, may copy the files they created. These three small routes
# are the only new backend: the folder test, the count the sheet's checkbox
# shows, and the add-only copy.


@router.get("/project-for-folder")
async def project_for_folder(path: str):
    """The project a chosen folder already is, so a 新建项目… pick never makes
    a second one: the project whose folder is ``path`` (realpath, case-folded
    where the disk is), else the project whose repository ``path`` is a
    linked worktree of, else null. ``{"project": {...} | null}``."""
    from agent_os.daemon_v2 import worktrees
    if not path or not os.path.isabs(path):
        return {"project": None}
    projects = _project_store.list_projects() if _project_store is not None else []

    def _find():
        want = worktrees._key(path)
        for p in projects:
            ws = p.get("workspace") if isinstance(p, dict) else None
            if isinstance(ws, str) and ws and worktrees._key(ws) == want:
                return p
        return worktrees.project_for_worktree(projects, path)

    found = await asyncio.to_thread(_find)
    return {"project": _redact_project(found) if found else None}


def _created_files_ids(session_ids: list[str] | None) -> set[str]:
    return {s for s in (session_ids or []) if isinstance(s, str) and s and len(s) < 300}


@router.get("/agents/{project_id}/created-files")
async def created_files_of_sessions(project_id: str, session_id: list[str] = Query(default=[])):
    """The files the given sessions created, as the scratch project's file
    history records them (still present, Orbital's own folder excluded).
    Only sessions with no project bring files: for any other project the
    answer is empty. ``{"scratch": bool, "count": n, "files": [rel, ...]}``."""
    from agent_os.daemon_v2.session_move import created_files
    project = _project_store.get_project(project_id) if _project_store is not None else None
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("is_scratch"):
        return {"scratch": False, "count": 0, "files": []}
    files = await asyncio.to_thread(
        created_files, project.get("workspace") or "", _created_files_ids(session_id))
    return {"scratch": True, "count": len(files), "files": files}


class CopyCreatedFilesRequest(BaseModel):
    """The sessions (their ids and uuids) whose created files are copied, and
    the project whose folder receives them."""
    session_ids: list[str]
    to_project_id: str


@router.post("/agents/{project_id}/created-files/copy")
async def copy_created_files_of_sessions(project_id: str, req: CopyCreatedFilesRequest):
    """Copy the files the sessions created in the scratch folder into
    ``to_project_id``'s folder, at the same relative paths. Add-only: the
    originals stay; a path already at the destination is never overwritten
    (``kept_existing``); a file gone since is skipped (``missing``); a path
    resolving outside either folder is refused (``refused``). Safe to run
    twice. 404 for an unknown project; 400 ``not_scratch`` when the source is
    a real project, ``same_project``, ``destination_missing``."""
    from agent_os.daemon_v2.session_move import copy_created_files, created_files
    project = _project_store.get_project(project_id) if _project_store is not None else None
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("is_scratch"):
        raise HTTPException(status_code=400, detail="not_scratch")
    if req.to_project_id == project_id:
        raise HTTPException(status_code=400, detail="same_project")
    dest = _project_store.get_project(req.to_project_id)
    dst_ws = (dest or {}).get("workspace") or ""
    if dest is None or dest.get("is_scratch") or not dst_ws or not os.path.isdir(dst_ws):
        raise HTTPException(status_code=400, detail="destination_missing")
    src_ws = project.get("workspace") or ""

    def _run():
        rels = created_files(src_ws, _created_files_ids(req.session_ids))
        return copy_created_files(src_ws, dst_ws, rels)

    out = await asyncio.to_thread(_run)
    logger.info("copy created files %s -> %s: %d copied, %d kept, %d missing, %d refused",
                project_id, req.to_project_id, len(out["copied"]),
                len(out["kept_existing"]), len(out["missing"]), len(out["refused"]))
    return out


@router.get("/agents/{project_id}/sessions/{session_id}/worktree")
async def get_session_worktree_state(project_id: str, session_id: str):
    """The delete dialog's worktree line: ``{"worktree": {"branch",
    "uncommitted", "unmerged", "removable"}}`` for a session whose
    Orbital-made worktree still exists (counts: uncommitted files, commits
    neither merged into the base nor on a remote), else ``{"worktree":
    null}`` (no worktree, one Orbital did not make, folder gone, no git,
    another session works in it). 404 for an unknown project or session."""
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if await asyncio.to_thread(_agent_manager._resolve_session_uuid_on_disk,
                               project_id, session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    state = await asyncio.to_thread(_agent_manager.session_worktree_state,
                                    project_id, session_id)
    return {"worktree": state}


@router.delete("/agents/{project_id}/sessions/{session_id}")
async def delete_session(project_id: str, session_id: str, remove_worktree: bool = False):
    """Delete a single session (removes its JSONL from disk).

    ``?remove_worktree=true``: the user ticked "Also delete this worktree" —
    the session's own Orbital-made worktree is removed even with unfinished
    work (forced, branch deleted). Without it, the never-lose-work rule.

    - 404 if no session with this id (F1 or F2/uuid) exists for the project.
    - 409 if the session is currently running — the caller must cancel first.
    - 200 ``{"status": "deleted", "session_id"}`` otherwise. An idle handle is
      torn down (idle-poll cancelled, sub-agents stopped) before the unlink.

    Workspace files the agent created are NOT deleted — they belong to the
    project, not the session. Deleting the only session is allowed; the next
    message creates a fresh one.
    """
    if _project_store is not None and _project_store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        if remove_worktree:
            result = await _agent_manager.delete_session(
                project_id, session_id, remove_worktree=True)
        else:
            result = await _agent_manager.delete_session(project_id, session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    # Spec 134 §3.7: the session's background jobs end with it (after the
    # delete succeeded: a refused delete must not kill them; the session's
    # deletion removes no job folder).
    await _cancel_jobs(project_id, session_id)
    return result


@router.get("/blocked")
async def list_blocked_globally():
    """Global blocked-session summary across ALL projects.

    Returns the count and list of sessions currently in ``pending_approval``
    state daemon-wide.  Useful for a global badge / notification badge
    that shows how many sessions are awaiting user approval.

    Response shape::

        {
            "blocked_count": int,
            "blocked_sessions": [{"project_id": str, "session_id": str}, ...],
            "budget_paused_projects": [{"project_id": str}, ...]
        }

    ``budget_paused_projects`` (Budget Piece 3 — P3-G) lists projects whose
    queue is paused for budget enforcement (codes only, no spend numbers). The
    sidebar Blocked surface reason-codes these distinctly from the
    approval-pending ``blocked_sessions``. ``blocked_count`` continues to count
    ONLY pending-approval sessions — budget pauses are a separate, additive
    marker so existing approval semantics are untouched.
    """
    blocked = _agent_manager.list_blocked_sessions()
    budget_paused = _agent_manager.list_blocked_budget_projects()
    return {
        "blocked_count": len(blocked),
        "blocked_sessions": blocked,
        "budget_paused_projects": budget_paused,
    }


@router.post("/agents/{project_id}/cancel")
async def cancel_message(project_id: str, req: SessionScopedRequest | None = None) -> dict:
    """Cancel the current turn. Loop exits, agent stays alive.

    Wired to the UI Stop button. ``session_id`` (body) targets the session the
    UI has open. The cancel breaks the loop at the next iteration boundary (the
    CancelledError handlers in loop.py write a [cancelled by user] marker to the
    session JSONL, then exit the while body). Sub-agents, browser pages, and
    sandbox state are preserved.
    """
    return await _agent_manager.cancel_message(
        project_id, session_id=(req.session_id if req else None),
    )


# NOTE: the user-facing POST /agents/{project_id}/stop route was removed.
# Under the multi-session + idle-eviction model there is no user-facing
# "tear down this session" action: /cancel interrupts the turn (handle and
# session stay resumable), and idle eviction reclaims runtime resources
# automatically after AgentManager.EVICTION_IDLE_TIMEOUT. The full-teardown
# AgentManager.stop_agent() remains an INTERNAL method, called only by the
# eviction sweep, daemon shutdown, and project deletion — never by an HTTP
# request. See TASK-idle-eviction-and-remove-stop.md.


@router.post("/agents/{project_id}/new-session")
async def new_session(project_id: str, req: SessionScopedRequest | None = None):
    """Create a fresh session for the project (pure-create). Mints a new
    ``session_id`` + ``session_uuid`` and returns them; writes no file and
    touches no running session. The UI navigates to the new ``session_id`` and
    the session materializes on the first message. The body ``session_id`` is
    accepted for compatibility but ignored — a new session is always fresh.

    The ``session_created`` telemetry emit lives in ``new_session()`` itself
    (spec 063 §3), not here — a route handler only ever measures one of the
    four callers.

    Spec 153: opening a new session is a first use of an imported project
    (the wizard and the import dialog land here), so the deferred seed runs
    first — its private-notes fold must be done before that first screen."""
    await _ensure_seeded(project_id)
    result = await _agent_manager.new_session(
        project_id, session_id=(req.session_id if req else None),
    )
    return result


# ---- Queue routes (Phase 1) ----

class QueueStopRequest(BaseModel):
    # Snooze duration in seconds; omitted/None = pause until explicitly
    # resumed. gt=0 → 422 on zero/negative.
    duration_seconds: Optional[float] = Field(default=None, gt=0)


class QueueAddItemRequest(BaseModel):
    content: str
    file_refs: list[str] | None = None
    priority: int | None = 0
    review_before_advance: bool | None = False
    source: str | None = "user"
    idempotency_key: str | None = None
    # Spec 079: the sub-agent handle chosen to run this item. Omitted or null =
    # the management agent runs it, which is the default and every pre-079
    # client's behaviour.
    agent: str | None = None


class QueueEditItemRequest(BaseModel):
    content: str | None = None
    file_refs: list[str] | None = None
    priority: int | None = None
    review_before_advance: bool | None = None
    # Spec 079. Unlike its siblings this field is read through
    # ``model_fields_set``, not by testing for None: an explicit null is how the
    # picker says "hand this back to Orbital", and collapsing that onto "field
    # omitted" would make a chosen agent impossible to clear.
    agent: str | None = None


class QueueReorderRequest(BaseModel):
    item_ids: list[str]


class QueueRetryRequest(BaseModel):
    mode: str  # "edit" | "answer"
    input: str


def _resolve_queue_store(project_id: str):
    """Return a QueueStore for the project even if no agent is running.

    Falls through to project_store for the workspace lookup so that GET on
    the queue endpoint works before an agent is ever started.
    """
    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not ready")
    project = _project_store.get_project(project_id) if _project_store else None
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
    workspace = project.get("workspace") or ""
    if not workspace:
        raise HTTPException(status_code=400, detail="Project has no workspace")
    return _agent_manager.get_queue_store(project_id, workspace=workspace)


async def _ensure_dispatcher_for(project_id: str):
    """Return the project's dispatcher, creating it on demand.

    The dispatcher is project-scoped (created at daemon startup / project
    creation), but create it lazily here too so the queue endpoints work for a
    project created before this code path existed. The dispatcher always
    existing is what lets stop/resume/start be thin and never 409.
    """
    if _agent_manager is None:
        return None
    dispatcher = _agent_manager.get_dispatcher(project_id)
    if dispatcher is None:
        project = _project_store.get_project(project_id) if _project_store else None
        workspace = (project or {}).get("workspace", "")
        if workspace:
            await _agent_manager._ensure_dispatcher(project_id, workspace)
            dispatcher = _agent_manager.get_dispatcher(project_id)
    return dispatcher


@router.get("/projects/{project_id}/queue")
async def get_queue(project_id: str) -> dict:
    project = _project_store.get_project(project_id) if _project_store else None
    if isinstance(project, dict) and project.get(DEFERRED_SEED_FIELD):
        # Spec 138: an imported project has no queue until first use. Loading
        # the store would write orbital/queue.json into the user's folder, and
        # its default "running" would lock the composer behind "Pause queue".
        from agent_os.queue.models import QueueRunState, QueueState
        return QueueState(state=QueueRunState.IDLE).model_dump(mode="json")
    store = _resolve_queue_store(project_id)
    return store.snapshot()


@router.post("/projects/{project_id}/queue/items")
async def add_queue_item(project_id: str, req: QueueAddItemRequest) -> dict:
    """Persist a queue item. Does NOT auto-start the agent or transition
    queue state. Staging-only: the user explicitly starts the queue via
    POST /queue/start (or implicitly via /queue/resume if paused)."""
    if not req.content or not req.content.strip():
        raise HTTPException(status_code=400, detail="content must be non-empty")
    await _ensure_seeded(project_id)
    store = _resolve_queue_store(project_id)
    item = store.add_item(
        content=req.content,
        file_refs=req.file_refs or [],
        priority=int(req.priority or 0),
        review_before_advance=bool(req.review_before_advance),
        source=(req.source or "user"),
        idempotency_key=req.idempotency_key,
        agent=req.agent,
    )

    # If a dispatcher already exists (queue is RUNNING or PAUSED with the
    # agent up), notify it so it can pick up this new item on its next tick.
    # If no dispatcher (queue IDLE or no agent), the item sits queued until
    # the user clicks Start.
    dispatcher = _agent_manager.get_dispatcher(project_id) if _agent_manager else None
    if dispatcher is not None:
        dispatcher.notify_new_item()
    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {
            "type": "queue.item_added",
            "project_id": project_id,
            "item_id": item.id,
        })
    return {"item": item.model_dump(mode="json")}


@router.patch("/projects/{project_id}/queue/items/{item_id}")
async def edit_queue_item(project_id: str, item_id: str, req: QueueEditItemRequest) -> dict:
    store = _resolve_queue_store(project_id)
    # Spec 079: only forward ``agent`` when the client actually sent it, so a
    # PATCH that edits the text alone leaves the chosen agent untouched while a
    # PATCH carrying ``"agent": null`` clears it.
    agent_kwargs = (
        {"agent": req.agent} if "agent" in req.model_fields_set else {}
    )
    item = store.edit_item(
        item_id,
        content=req.content,
        file_refs=req.file_refs,
        priority=req.priority,
        review_before_advance=req.review_before_advance,
        **agent_kwargs,
    )
    if item is None:
        raise HTTPException(
            status_code=409,
            detail="Item not found or not in queued state (only queued items can be edited)",
        )
    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {
            "type": "queue.item_edited",
            "project_id": project_id,
            "item_id": item_id,
        })
    return {"item": item.model_dump(mode="json")}


@router.delete("/projects/{project_id}/queue/items/{item_id}")
async def delete_queue_item(project_id: str, item_id: str) -> dict:
    """Delete a queue item. IDLE-ONLY — a RUNNING item is rejected (409).

    Per ACTIVE-session-and-queue-model.md, delete is idle-only. The route is
    the liveness gate because the store has no agent_manager reference:

    - REJECT-RUNNING: the item is "running" iff its latest attempt's session is
      itself live (running, on an approval, or waiting on its workers — spec
      155 B13: chat sessions run beside it, so "the holder" proves nothing),
      NOT the stored ``item.state`` flag (which can be stale). A running item is rejected with
      409 and ZERO mutation — no remove, no CANCELLED stamp, the session is left
      untouched. Mirrors the session-delete reject convention.
    - IDLE DELETE: remove the store record FIRST, then clean up each DISTINCT
      bound session JSONL via ``delete_session`` (best-effort). An item with no
      attempts (never dispatched) skips session cleanup.

    Ordering matters for concurrency safety: the liveness gate and
    ``remove_item`` run with NO ``await`` between them, so they are atomic on the
    event loop. Removing the record before the first ``await`` (the session
    cleanup) means the dispatcher's ``next_queued()`` can never pick this item
    into the gap — closing the TOCTOU where a QUEUED-with-attempts
    (interrupted-requeued) item could be re-dispatched mid-delete and orphaned.

    Sub-agent JSONLs are intentionally NOT deleted (handle-keyed, shared on
    disk, no per-session mapping survives restart) — ``delete_session`` leaves
    them in place, which is the chosen behavior.
    """
    # Fail-closed: the route is the liveness gate, which needs the manager. If
    # it is unwired, refuse rather than silently degrade to "allow a running
    # delete" (mirrors the sibling queue routes' 503).
    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not ready")

    store = _resolve_queue_store(project_id)

    # Resolve the item by id so we can inspect its attempts / liveness.
    item = next((it for it in store.load().items if it.id == item_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found")

    # Liveness gate (NOT item.state): the item is running iff its latest-attempt
    # session is itself live. No ``await`` between this check and
    # ``remove_item`` below — the pair is atomic on the loop.
    if item.attempts and _agent_manager.session_is_live(
        project_id, item.attempts[-1].session_id,
    ):
        # ZERO mutation: do not remove, do not stamp CANCELLED, do not touch the
        # session. The caller must stop/pause it first.
        raise HTTPException(
            status_code=409,
            detail="Cannot delete a running queue item. "
                   "Stop or pause it first, then delete.",
        )

    # Remove the store record FIRST (sync, no await since the gate) so the
    # dispatcher cannot dispatch a record that is being deleted.
    removed = store.remove_item(item_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Item not found")

    # Best-effort: clean up each distinct bound session JSONL. The record is
    # already gone, so any failure here only leaves an orphaned JSONL (acceptable
    # — sub-agent transcripts are likewise left) and never a half-removed record.
    seen: set[str] = set()
    for attempt in item.attempts:
        sid = attempt.session_id
        if sid in seen:
            continue
        seen.add(sid)
        try:
            await _agent_manager.delete_session(project_id, sid)
        except Exception:
            logger.warning(
                "delete_queue_item(%s): session JSONL cleanup for %s failed; "
                "store record already removed",
                project_id, sid, exc_info=True,
            )

    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {
            "type": "queue.item_removed",
            "project_id": project_id,
            "item_id": item_id,
        })
    return {"status": "removed"}


@router.post("/projects/{project_id}/queue/reorder")
async def reorder_queue(project_id: str, req: QueueReorderRequest) -> dict:
    store = _resolve_queue_store(project_id)
    store.reorder(req.item_ids)
    if _ws_manager is not None:
        _ws_manager.broadcast(project_id, {
            "type": "queue.reordered",
            "project_id": project_id,
        })
    return {"status": "reordered"}


@router.post("/projects/{project_id}/queue/stop")
async def stop_queue(project_id: str, req: Optional[QueueStopRequest] = None) -> dict:
    """Pause the queue and bring the active session to rest.

    Thin: the dispatcher is project-scoped and always exists, so this no longer
    409s on "no dispatcher" — pausing an agentless/empty queue just records the
    pause intent and returns.

    Body {"duration_seconds": N} = timed pause (auto-resumes after N seconds);
    no body = pause until resumed.
    """
    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not ready")
    dispatcher = await _ensure_dispatcher_for(project_id)
    if dispatcher is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return await dispatcher.stop(duration_seconds=req.duration_seconds if req else None)


def _project_has_completed_onboarding(project: dict) -> bool:
    """Onboarding signal: PROJECT_STATE.md exists.

    PROJECT_STATE.md is written by run_session_end_routine (the LLM-driven
    summarizer) after the first session ends — which only happens after
    the user has had at least one back-and-forth in chat. Before that the
    project has no captured context and unattended queue dispatch is
    premature. After that, the project has memory files and the agent
    can resume into a real state.
    """
    workspace = project.get("workspace", "")
    if not workspace:
        return False
    return os.path.exists(ProjectPaths(workspace).project_state)


@router.post("/projects/{project_id}/queue/start")
async def start_queue(project_id: str) -> dict:
    """Start (or resume) draining the queue.

    Three branches based on current queue state:
    - RUNNING: no-op, returns {"status": "already_running"}.
    - PAUSED:  hot-resume the parked attempt session via dispatcher.resume().
    - IDLE:    ensure the agent is running (auto-start if needed), flip queue
               state to RUNNING, kick the dispatcher.

    Gated by onboarding completion: PROJECT_STATE.md must exist on disk
    (written by the session-end routine after the first chat session
    completes). Before onboarding the queue cannot start — the user must
    chat with the agent first so the project has captured context to
    operate against.
    """
    from agent_os.queue.models import QueueRunState

    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not ready")
    if _project_store is None:
        raise HTTPException(status_code=503, detail="Project store not ready")

    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")

    # Thin: the dispatcher is project-scoped and always exists. It auto-starts
    # the agent (onboarding-gated, inside the dispatcher) when it sees work, so
    # the endpoint no longer owns the onboarding gate or the auto-start.
    dispatcher = await _ensure_dispatcher_for(project_id)
    if dispatcher is None:
        raise HTTPException(status_code=500, detail="Dispatcher unavailable")

    store = _resolve_queue_store(project_id)
    current_state = store.load().state

    # No-op when the queue is already RUNNING and backed by a live agent —
    # calling resume() here would mis-read the in-flight item's RUNNING head as
    # a parked attempt and double-dispatch it.
    if current_state == QueueRunState.RUNNING and _agent_manager.has_handle(project_id):
        return {"status": "already_running"}

    # PAUSED → hot-resume any parked attempt. IDLE / RUNNING-without-handle →
    # un-pause and wake; the dispatcher drains and auto-starts the agent.
    result = await dispatcher.resume()
    if current_state != QueueRunState.PAUSED:
        dispatcher.notify_new_item()
    return result


@router.post("/projects/{project_id}/queue/resume")
async def resume_queue(project_id: str) -> dict:
    """Resume the queue. If an attempt was parked, hot-resume it.

    Kept as an alias for /queue/start. Thin: the project-scoped dispatcher
    always exists, so this no longer 409s.
    """
    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not ready")
    dispatcher = await _ensure_dispatcher_for(project_id)
    if dispatcher is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return await dispatcher.resume()


@router.post("/projects/{project_id}/queue/items/{item_id}/retry")
async def retry_queue_item(
    project_id: str, item_id: str, req: QueueRetryRequest,
) -> dict:
    """Retry a BLOCKED queue item, hot-resuming the prior attempt's session.

    mode="answer": inject `input` raw — for question-card answers.
    mode="edit":  re-wrap `input` with `[QUEUE ITEM | id | attempt=N+1]`.
    """
    if _agent_manager is None:
        raise HTTPException(status_code=503, detail="Agent manager not ready")
    dispatcher = _agent_manager.get_dispatcher(project_id)
    if dispatcher is None:
        raise HTTPException(
            status_code=409,
            detail="No active dispatcher; start the agent first",
        )
    if not req.input or not req.input.strip():
        raise HTTPException(status_code=400, detail="input must be non-empty")
    if req.mode not in ("edit", "answer"):
        raise HTTPException(
            status_code=400, detail="mode must be 'edit' or 'answer'",
        )
    try:
        return await dispatcher.retry_blocked_item(
            item_id, req.input, mode=req.mode,
        )
    except KeyError:
        raise HTTPException(
            status_code=404, detail=f"item {item_id} not found",
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/agents/{project_id}/approve")
async def approve(project_id: str, req: ApproveRequest):
    try:
        await _agent_manager.approve(
            project_id, req.tool_call_id, reply_text=req.reply_text,
            approve_all=req.approve_all, session_id=req.session_id,
            # Spec 117 D5: "once" | "always" | "disable_safe_mode" for an
            # unsandboxed_run pending; ignored by every other kind.
            response_payload=req.response_payload,
        )
    except KeyError:
        # Try sub-agent approval path
        if _sub_agent_manager is not None:
            try:
                routed = await _sub_agent_manager.resolve_sub_agent_approval(
                    project_id, req.tool_call_id, approved=True,
                    session_id=req.session_id,
                    reply_text=req.reply_text,
                    approve_all=req.approve_all,
                    # Spec 195: a worker question's chosen option id.
                    response_payload=req.response_payload,
                    answers=req.answers,
                )
            except ValueError as exc:
                # A form answer that leaves a required field empty: the
                # question stays open.
                raise HTTPException(status_code=400, detail=str(exc))
            if not routed:
                raise HTTPException(status_code=404, detail="No pending approval found")
        else:
            raise HTTPException(status_code=404, detail="No pending approval found")
    _ws_manager.broadcast(project_id, {
        "type": "approval.resolved",
        "project_id": project_id,
        "session_id": req.session_id,
        "tool_call_id": req.tool_call_id,
        "resolution": "approved",
    })
    return {"status": "approved"}


@router.post("/agents/{project_id}/deny")
async def deny(project_id: str, req: DenyRequest):
    feedback = (req.feedback or "").strip()
    extra = {"feedback": feedback} if feedback else {}
    try:
        await _agent_manager.deny(
            project_id, req.tool_call_id, req.reason, session_id=req.session_id, **extra,
        )
    except KeyError:
        # Try sub-agent approval path
        if _sub_agent_manager is not None:
            routed = await _sub_agent_manager.resolve_sub_agent_approval(
                project_id, req.tool_call_id, approved=False,
                session_id=req.session_id,
                decision="cancel" if req.stop_turn else None,
                **extra,
            )
            if not routed:
                raise HTTPException(status_code=404, detail="No pending approval found")
        else:
            raise HTTPException(status_code=404, detail="No pending approval found")
    _ws_manager.broadcast(project_id, {
        "type": "approval.resolved",
        "project_id": project_id,
        "session_id": req.session_id,
        "tool_call_id": req.tool_call_id,
        "resolution": "denied",
    })
    return {"status": "denied"}


@router.post("/agents/{project_id}/claudemd-warning/dismiss")
async def dismiss_claudemd_warning(project_id: str, body: dict):
    """Dismiss a workspace_claudemd_warning banner for the current session.

    Body: {"content_hash": "<hash from the WS event>"}.
    Suppression is keyed by (project_id, content_hash) and lives in
    daemon memory; restart or content change re-emits.
    """
    if _sub_agent_manager is None:
        raise HTTPException(status_code=503, detail="Sub-agent manager not available")
    content_hash = (body or {}).get("content_hash")
    if not content_hash or not isinstance(content_hash, str):
        raise HTTPException(status_code=400, detail="content_hash required")
    _sub_agent_manager.dismiss_claudemd_warning(project_id, content_hash)
    return {"status": "dismissed"}


def _with_images(messages: list[dict], orbital_dir: str) -> list[dict]:
    """Rows as the API has always returned them: images that a session now
    stores in the blob store (spec 066 phase 1b) are put back as base64 data
    URLs — same JSON shape, no binary bodies (the relay tunnel mangles them).
    Rows without references are returned untouched."""
    from agent_os.agent.blob_store import rehydrate_row_images
    return [rehydrate_row_images(m, orbital_dir) for m in messages]


def _read_chat_messages(sessions_dir: str, limit: int, offset: int) -> tuple[list[dict], int]:
    """Read chat messages from session JSONL files. Runs in a thread.

    Returns (messages, total_count). When limit > 0, reads only what's needed
    from the end (true tail pagination). When limit=0, reads everything.
    """
    if not os.path.isdir(sessions_dir):
        return [], 0
    orbital_dir = os.path.dirname(os.path.normpath(sessions_dir))

    from agent_os.daemon_v2.native_worker import is_worker_session_stem
    # List and sort session files by mtime (oldest first)
    session_files = []
    for fname in os.listdir(sessions_dir):
        if fname.endswith(".jsonl"):
            if is_worker_session_stem(fname[:-6]):
                continue  # fanout worker transcript — not management chat
            fpath = os.path.join(sessions_dir, fname)
            session_files.append((os.path.getmtime(fpath), fpath))
    session_files.sort(key=lambda x: x[0])

    # Read lines from all files (fast scan)
    file_lines = []  # [(line_count, lines)]
    total = 0
    for _mtime, fpath in session_files:
        with open(fpath, "r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        file_lines.append((len(lines), lines))
        total += len(lines)

    # If no pagination, parse everything
    if limit <= 0:
        all_messages = []
        for count, lines in file_lines:
            for line in lines:
                try:
                    all_messages.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return _with_images(all_messages, orbital_dir), total

    # True tail pagination: only parse the lines we need
    end = total - offset
    start = max(0, end - limit)
    if end <= 0:
        return [], total

    result = []
    cursor = 0
    for count, lines in file_lines:
        file_start = cursor
        file_end = cursor + count
        cursor = file_end

        # Skip files entirely before our window
        if file_end <= start:
            continue
        # Stop if we're past the window
        if file_start >= end:
            break

        # Calculate which lines in this file we need
        local_start = max(0, start - file_start)
        local_end = min(count, end - file_start)

        for line in lines[local_start:local_end]:
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    return _with_images(result, orbital_dir), total


def _read_chat_messages_single(jsonl_path: str, limit: int, offset: int) -> tuple[list[dict], int]:
    """Read chat messages from a single JSONL file with pagination. Runs in a thread.

    Returns (messages, total_count). Mirrors ``_read_chat_messages`` pagination
    semantics but operates on one file instead of a directory.
    """
    if not os.path.isfile(jsonl_path):
        return [], 0
    orbital_dir = os.path.dirname(os.path.dirname(os.path.abspath(jsonl_path)))

    with open(jsonl_path, "r", encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]

    total = len(lines)

    if limit <= 0:
        messages = []
        for line in lines:
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return _with_images(messages, orbital_dir), total

    end = total - offset
    start = max(0, end - limit)
    if end <= 0:
        return [], total

    result = []
    for line in lines[start:end]:
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return _with_images(result, orbital_dir), total


# Matches the per-dispatch "message_routed" marker's PROSE — either
#   [Sub-agent] Message sent to {handle}: "{preview}". Transcript: {path}
# or the user-@mention variant
#   [Sub-agent] User sent @{handle}: "{preview}". Transcript: {path}
# Group 1 = handle, group 2 = transcript path. DOTALL + tail-anchored on the
# final "Transcript:" because the message preview may contain newlines.
#
# NOT used by _interleave_sub_agent_summaries below (TASK-dispatch-id-pairing
# replaced the positional-count pairing this regex used to drive with an
# explicit ``_meta.dispatch_id`` identity join — see that function). Kept
# here only because the one-shot legacy-data migration script imports this
# constant to backfill dispatch_ids into transcripts written before this
# task shipped, by recovering (handle, transcript_path) from old markers
# that have no ``_meta`` at all.
_SUB_AGENT_DISPATCH_RE = re.compile(
    r'^\[Sub-agent\]\s+(?:Message sent to |User sent @)([\w.-]+):'
    r'.*\bTranscript:\s*(.+?)\s*$',
    re.DOTALL,
)


def _interleave_sub_agent_summaries(messages: list[dict],
                                    own_agents_running=frozenset()) -> list[dict]:
    """Inline each sub-agent dispatch's per-turn final message as a display bubble.

    Identity join (TASK-dispatch-id-pairing): a dispatch marker (the
    ``message_routed`` system message) carries ``_meta.dispatch_id`` +
    ``_meta.transcript_path``, stamped at dispatch time by
    ``LifecycleObserver.on_message_routed`` / ``SubAgentManager.send()``.
    Each transcript turn (``read_sub_agent_summary``) carries the
    ``dispatch_id`` of the boundary row that closed it. This function looks
    up the turn whose id matches the marker's and, when that turn carries a
    final response, inserts a synthetic ``source="sub_agent"`` message right
    after the marker. The frontend renders it as an agent header + tool
    capsule + response bubble, so the management chat carries the durable
    per-turn record of the sub-agent's work — not just the one-line
    completion marker.

    This replaces the old positional pairing ("the i-th dispatch in the
    CURRENT session's messages pairs with the i-th turn-slice in the WHOLE
    transcript file"), which was only correct for a transcript's very FIRST
    chat session — a sub-agent transcript is a persistent per-(workspace,
    handle) file that outlives any one session, so every later session's
    markers paired against stale early turns.

    Honest degradation (never alias another turn's text into the wrong slot,
    and never fall back to position or timestamp):
    - No ``_meta`` at all (a legacy marker written before this task shipped,
      or a non-dispatch system message) → no bubble; the marker line stands
      untouched. A separate migration script backfills ids into old data.
    - The id isn't found in the transcript's turns (still in flight — no
      closing boundary yet, or the id is simply unknown) → no bubble.
    - A matched turn with NO response (errored / interrupted / tool-only) →
      no bubble; the existing one-line terminal marker stands.
    - Idempotent join: once a (transcript_path, dispatch_id) pair has
      rendered a bubble, a LATER marker carrying the SAME pair renders no
      bubble of its own (first marker wins). Scoped by transcript_path too
      — dispatch_ids are minted globally-unique in practice, but the join
      key stays scoped the same way the lookup itself is, so a
      synthetically-colliding id on a DIFFERENT transcript is unaffected.
      This is join hygiene, not a second render path — it guards against a
      known pre-existing root cause (the @mention route fires a second
      marker for the same physical dispatch that send() already marked
      internally) turning one turn into two bubbles; it does not fix that
      root cause.

    - Spec 100: a dispatch still in flight whose transcript rows carry its
      id (``include_in_flight``) renders its capsule so far — tool rows and
      thinking, ``sub_agent_in_flight: true``, no response yet — so a reload
      mid-run shows what the live view showed. Live events then extend it.
      A turn with no boundary whose session already says it ended (a later
      terminal row or a later dispatch to the same worker,
      ``_dispatch_ended_in_session``) renders as a finished turn instead.
    - Spec 100: tool rows carry ``tool_call_id`` / ``arguments`` / the
      result preview when the transcript has them, and the turn's thinking
      rides ``sub_agent_thinking`` (only when non-empty). Display-only.
    - Spec 104: the row also carries ``sub_agent_stream`` — the turn in
      transcript order (tool / message / thinking rows), so the chat renders
      the worker's intermediate messages as bubbles between its tool
      capsules after a reload, exactly as the live view showed them. An
      old frontend ignores the field and keeps the capsule + final-bubble
      shape; a new frontend on an old daemon (no field) does the same.

    - Steering (2026-12-01): a user message the worker took into its running
      turn (``_meta.steered_into`` = that dispatch's id; or, for rows written
      before the stamp, a ``target`` row with no marker of its own inside an
      open dispatch, ``_steered_rows``) cuts that dispatch's turn at the
      message's time: the first piece stays after the marker, each later
      piece follows its steered row (stamped with that row's time), so the
      worker's reply sits below the question it answers. In flight too.

    - Spec 241: a marker whose transcript opens with the dispatch's brief is
      returned with it as ``_meta.prompt``. The marker of an agent the worker
      started itself (``_kind: own_agent``) also gets ``_meta.status`` and
      ``ended_at``: it has no terminal row, so its transcript's boundary says
      how it ended. With no boundary it runs while its dispatch id is in
      ``own_agents_running``, else it went with its worker (``stopped``). Its
      steps are attached however it ended.

    Read-only and best-effort: a missing/unreadable transcript is a no-op.
    Operates on the already-paginated page, so it never changes the total-count
    math — and it NEVER persists. The full text lives ONLY on this display
    channel; the management LLM context keeps the capped marker (dual-stream
    isolation, DIAGNOSIS Q1).
    """
    out: list[dict] = []
    slices_by_path: dict[str, "list | None"] = {}
    briefs_by_path: dict[str, dict] = {}
    seen_dispatch_keys: set[tuple[str, str]] = set()
    steered = _steered_rows(messages)
    # Steered row index -> the piece of its dispatch's turn drawn after it.
    pieces_after: dict[int, dict] = {}
    for idx, msg in enumerate(messages):
        out.append(msg)
        if idx in pieces_after:
            out.append(pieces_after.pop(idx))
            continue
        if msg.get("role") != "system":
            continue
        meta = msg.get("_meta") or {}
        dispatch_id = meta.get("dispatch_id")
        transcript_path = meta.get("transcript_path")
        if not dispatch_id or not transcript_path:
            # No structured id — legacy marker (pre-migration) or a
            # non-dispatch system message. Honest degradation: no bubble.
            continue
        dispatch_key = (transcript_path, dispatch_id)
        if dispatch_key in seen_dispatch_keys:
            # Same (path, id) already rendered a bubble at an earlier marker
            # (e.g. the @mention double-marker) — never render the same turn
            # twice. The later marker's own one-liner stands untouched.
            continue
        if transcript_path not in slices_by_path:
            try:
                slices_by_path[transcript_path] = read_sub_agent_summary(
                    transcript_path, include_in_flight=True)
            except Exception:
                slices_by_path[transcript_path] = None
            try:
                briefs_by_path[transcript_path] = read_sub_agent_briefs(transcript_path)
            except (OSError, ValueError):
                briefs_by_path[transcript_path] = {}
        slices = slices_by_path[transcript_path] or []
        turn = next((t for t in slices if t.get("dispatch_id") == dispatch_id), None)
        own = msg.get("_kind") == "own_agent"
        shown: dict = {}
        if briefs_by_path[transcript_path].get(dispatch_id):
            shown["prompt"] = briefs_by_path[transcript_path][dispatch_id]
        if own and turn is not None and turn.get("status"):
            shown.update(status=turn["status"], ended_at=turn["ended_at"])
        elif own:
            shown["status"] = ("running" if dispatch_id in own_agents_running
                               else "stopped")
        if shown:
            out[-1] = {**msg, "_meta": {**meta, **shown}}
        if turn is None:
            # Still in flight (no closing boundary yet) or an unknown id.
            continue
        in_flight = (shown["status"] == "running" if own
                     else bool(turn.get("in_flight"))
                     and not _dispatch_ended_in_session(messages, idx))
        if in_flight or own:
            if (not turn.get("tool_rows") and not turn.get("thinking")
                    and not turn.get("stream_rows")):
                continue  # nothing to show yet
        elif not (turn.get("response") or "").strip():
            # Errored / interrupted / tool-only turn: let the existing terminal
            # marker one-liner speak. Never alias a neighboring turn's text.
            continue
        seen_dispatch_keys.add(dispatch_key)
        row = {
            "role": "assistant",
            # An in-flight turn's latest text is not its answer yet.
            "content": "" if in_flight else (turn.get("response") or ""),
            "source": "sub_agent",
            "sub_agent_handle": meta.get("handle", ""),
            "sub_agent_tool_rows": turn.get("tool_rows", []),
            "sub_agent_duration": turn.get("total_duration_seconds", 0.0),
            "sub_agent_stream": turn.get("stream_rows", []),
            "timestamp": msg.get("timestamp", ""),
            "session_id": msg.get("session_id"),
        }
        if turn.get("thinking"):
            row["sub_agent_thinking"] = turn["thinking"]
        if in_flight:
            row["sub_agent_in_flight"] = True
        if msg.get("_kind"):
            # Spec 112 A6: a pinned worker's memory record turn — the marker
            # is tagged, so its run summary is too (the chat collapses it).
            row["_kind"] = msg["_kind"]
        cuts = [(i, messages[i]) for i in steered.get(dispatch_id, ()) if i > idx]
        if not cuts:
            out.append(row)
            continue
        first, *later = _cut_turn_row(row, [m.get("timestamp") for _, m in cuts],
                                      in_flight=in_flight)
        if first is not None:
            out.append(first)
        for (i, steered_msg), piece in zip(cuts, later):
            if piece is not None:
                piece["timestamp"] = steered_msg.get("timestamp", "")
                pieces_after[i] = piece
    return out


#: A terminal row's handle when its ``_meta`` has none: ``[Sub-agent] h …``.
_TERMINAL_HANDLE_RE = re.compile(r"^\[Sub-agent\]\s+([\w.-]+)\s")
#: A dispatch marker's handle and quoted preview (the first 100 chars).
_MARKER_PREVIEW_RE = re.compile(
    r'^\[Sub-agent\]\s+(?:Message sent to |User sent @)([\w.-]+):\s*"(.*)', re.DOTALL)


def _marker_handle_preview(msg: dict) -> "tuple[str, str] | None":
    meta = msg.get("_meta") or {}
    content = meta.get("display_content") or msg.get("content") or ""
    m = _MARKER_PREVIEW_RE.match(content) if isinstance(content, str) else None
    if m is None:
        return None
    preview = m.group(2).rsplit('". Transcript:', 1)[0]
    return (meta.get("handle") or m.group(1)), preview


def _dispatch_ended_in_session(messages: list[dict], idx: int) -> bool:
    """Whether the session says the dispatch whose marker is ``messages[idx]``
    is over, though its transcript turn has no boundary: a later terminal row
    for that worker, or a later dispatch to it (one session's worker runs one
    turn at a time). A self-initiated turn's terminal ("continued") and a
    dropped queued message ("queue_dropped") close no dispatch."""
    def marker_handle(msg: dict) -> str:
        hp = _marker_handle_preview(msg)
        return (msg.get("_meta") or {}).get("handle") or (hp[0] if hp else "")

    dispatch_id = (messages[idx].get("_meta") or {}).get("dispatch_id")
    handle = marker_handle(messages[idx])
    if not handle:
        return False
    for msg in messages[idx + 1:]:
        later = msg.get("_meta") if isinstance(msg, dict) else None
        if not isinstance(later, dict) or msg.get("role") != "system":
            continue
        if later.get("dispatch_id") and later.get("transcript_path"):
            if later["dispatch_id"] != dispatch_id and marker_handle(msg) == handle:
                return True
            continue
        if (later.get("event") != "sub_agent_terminal"
                or later.get("kind") in ("continued", "queue_dropped")):
            continue
        content = later.get("display_content") or msg.get("content") or ""
        m = _TERMINAL_HANDLE_RE.match(content) if isinstance(content, str) else None
        if (later.get("handle") or (m.group(1) if m else "")) == handle:
            return True
    return False


def _same_start(a: str, b: str) -> bool:
    k = min(40, len(a), len(b))
    return k > 0 and a[:k] == b[:k]


def _steered_rows(messages: list[dict]) -> dict[str, list[int]]:
    """Dispatch id -> indexes of the user rows steered into its turn.

    A row stamped ``_meta.steered_into`` says so. A row written before the
    stamp (the 2026-11-26 build steered every busy send) is read from the
    shape it left: a user row to ``target`` written while that worker had a
    dispatch open, followed by that worker's terminal row with no dispatch
    marker of its own in between, and no later marker sending its text (a
    message queued before rows were held was written at send time and got
    its marker after the turn; a dropped one gets a queue_dropped row)."""
    out: dict[str, list[int]] = {}
    open_by_handle: dict[str, list[str]] = {}
    pending: dict[str, list[int]] = {}
    inferred: list[tuple[int, str, str]] = []
    markers: list[tuple[int, str, str]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        meta = msg.get("_meta") if isinstance(msg.get("_meta"), dict) else {}
        if role == "user":
            into = meta.get("steered_into")
            if isinstance(into, str) and into:
                out.setdefault(into, []).append(idx)
                continue
            handle = msg.get("target")
            if (isinstance(handle, str) and handle and msg.get("source") != "daemon"
                    and open_by_handle.get(handle)):
                pending.setdefault(handle, []).append(idx)
            continue
        if role != "system":
            continue
        if meta.get("dispatch_id") and meta.get("transcript_path"):
            hp = _marker_handle_preview(msg)
            handle = meta.get("handle") or (hp[0] if hp else "")
            if not handle:
                continue
            # The rows just before a marker are its own message.
            pending.pop(handle, None)
            open_by_handle.setdefault(handle, []).append(meta["dispatch_id"])
            if hp is not None:
                markers.append((idx, handle, hp[1]))
            continue
        if meta.get("event") != "sub_agent_terminal":
            continue
        handle = meta.get("handle")
        if not handle:
            content = meta.get("display_content") or msg.get("content") or ""
            m = _TERMINAL_HANDLE_RE.match(content) if isinstance(content, str) else None
            handle = m.group(1) if m else ""
        if not handle:
            continue
        kind = meta.get("kind")
        rows = pending.pop(handle, [])
        if kind == "queue_dropped":
            continue
        if kind == "continued":
            # A turn the worker started itself: no dispatch of ours closes.
            pending[handle] = rows
            continue
        opened = open_by_handle.get(handle)
        if not opened:
            continue
        dispatch_id = opened.pop(0)
        for i in rows:
            inferred.append((i, handle, dispatch_id))
    for i, handle, dispatch_id in inferred:
        content = messages[i].get("content") or ""
        if not isinstance(content, str):
            continue
        if any(m_idx > i and m_handle == handle and _same_start(preview, content)
               for m_idx, m_handle, preview in markers):
            continue  # it was queued and went out as its own dispatch
        out.setdefault(dispatch_id, []).append(i)
    for rows in out.values():
        rows.sort()
    return out


def _cut_turn_row(row: dict, cut_times: list, *, in_flight: bool) -> list:
    """Split one dispatch's ``sub_agent`` row at the given times (its steered
    messages, in order): ``len(cut_times) + 1`` rows, None for a piece with
    nothing in it. Each piece keeps the rows of the turn's stream from its
    start to the next cut; its content is its last message. Only the last
    piece of a turn in flight is in flight."""
    from agent_os.daemon_v2.sub_agent_transcript import _parse_ts

    def _utc(value):
        ts = _parse_ts(value)
        if ts is not None and ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts

    cuts = [_utc(t) for t in cut_times]
    stream = row.get("sub_agent_stream") or []
    buckets: list[list] = [[] for _ in range(len(cuts) + 1)]
    bucket = 0
    for srow in stream:
        ts = _utc(srow.get("timestamp")) if isinstance(srow, dict) else None
        if ts is not None:
            # A row belongs to the last cut at or before it; order only
            # moves forward (a cut with no time never claims anything).
            placed = sum(1 for c in cuts if c is not None and c <= ts)
            bucket = max(bucket, placed)
        buckets[bucket].append(srow)

    stream_times = [_utc(r.get("timestamp")) for r in stream if isinstance(r, dict)]
    stream_times = [t for t in stream_times if t is not None]
    turn_start = stream_times[0] if stream_times else None
    total = float(row.get("sub_agent_duration") or 0.0)
    turn_end = (turn_start + timedelta(seconds=total)) if turn_start is not None else None
    if turn_end is not None and stream_times and stream_times[-1] > turn_end:
        turn_end = stream_times[-1]

    pieces: list = []
    last = len(buckets) - 1
    for n, rows in enumerate(buckets):
        piece_flight = in_flight and n == last
        if not rows:
            pieces.append(None)
            continue
        tool_rows = [r for r in rows if r.get("kind") == "tool"]
        thinking: list = []
        tools_before = 0
        for r in rows:
            if r.get("kind") == "tool":
                tools_before += 1
            elif r.get("kind") == "thinking" and (r.get("content") or "").strip():
                thinking.append({"content": r["content"], "after_tool": tools_before})
        said = [r.get("content") or "" for r in rows if r.get("kind") == "message"]
        begin = turn_start if n == 0 else cuts[n - 1]
        end = turn_end if n == last else cuts[n]
        duration = 0.0
        if begin is not None and end is not None:
            duration = round(max(0.0, (end - begin).total_seconds()), 1)
        piece = dict(row)
        piece["content"] = "" if piece_flight else (said[-1] if said else "")
        piece["sub_agent_tool_rows"] = tool_rows
        piece["sub_agent_stream"] = rows
        piece["sub_agent_duration"] = duration
        piece.pop("sub_agent_thinking", None)
        if thinking:
            piece["sub_agent_thinking"] = thinking
        piece.pop("sub_agent_in_flight", None)
        if piece_flight:
            piece["sub_agent_in_flight"] = True
        pieces.append(piece)
    return pieces


def _find_session_uuid_on_disk(sessions_dir: str, session_id: str) -> str | None:
    """Resolve an F1 ``session_id`` to its F2 JSONL stem by scanning disk.

    Fallback for the chat ``session_id`` filter when no live handle exists
    (e.g. a stopped/popped session, or a freshly minted id whose file does not
    exist yet). Runs in a thread — does blocking disk I/O, must not be called
    on the event loop.

    Accepts either identifier: an F2 stem (the sidebar addresses disk-only
    sessions by uuid) matches its ``{session_id}.jsonl`` directly; otherwise a
    legacy F1 chat id is resolved by reading the HEAD of each log only, with
    the newest-mtime match winning on duplicates (spec 107 BE-1 — one shared
    resolver with hydrate-on-inject, see ``session_index.resolve_session_uuid``).
    Cost is O(files), never O(bytes): landing on a minted id reads one record
    per log, where it used to ``json.loads`` every line of every log.
    """
    from agent_os.daemon_v2.session_index import resolve_session_uuid
    return resolve_session_uuid(sessions_dir, session_id)


def _for_client(messages: list[dict]) -> list[dict]:
    """Rows as the UI/relay sees them: without the OpenAI Responses reasoning
    state (``responses_output``: encrypted reasoning items, a few KB per
    tool-call turn). Only the provider reads it, from the stored JSONL, on
    later turns; nothing client-side renders it, and over the relay it is
    pure payload. The stored row is untouched."""
    from agent_os.agent.providers.responses_adapter import strip_responses_state
    return [strip_responses_state(m) if isinstance(m, dict) else m for m in messages]


@router.get("/agents/{project_id}/chat")
async def chat_history(
    project_id: str,
    limit: int = Query(default=0, ge=0, description="Max messages to return (0 = all)"),
    offset: int = Query(default=0, ge=0, description="Skip first N messages from the end"),
    session_id: str | None = Query(default=None, description="Filter to a specific F1 session_id"),
):
    """Return chat history, newest messages last.

    Pagination returns the *most recent* messages:
    - limit=20, offset=0 → last 20 messages
    - limit=20, offset=20 → messages 21-40 from the end
    - limit=0 (default) → all messages (backward-compatible)

    When ``session_id`` is provided (F1 user-facing id), only messages from
    that session are returned.  The F1→F2 mapping comes from the live handle,
    else from the session files.  Sub-agent transcript entries are included
    only in the unfiltered (no ``session_id``) path.

    Response includes X-Total-Count header for pagination UI.
    """
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")

    workspace = project["workspace"]
    from agent_os.agent.project_paths import ProjectPaths
    sessions_dir = ProjectPaths(workspace).sessions_dir

    # ── session_id filter path ────────────────────────────────────────────
    if session_id is not None:
        await _materialize_if_imported(project_id, session_id)
        # Map F1 session_id → F2 session_uuid so we know which JSONL to read,
        # for this one session only: never through list_sessions, which costs
        # the whole project on every page. A live session answers from its
        # handle (a dict lookup). Any other one is named by its file stem, or,
        # for a legacy F1 id, found by a scan of the logs' heads (offloaded to
        # a thread: blocking disk I/O).
        session_uuid = _agent_manager.live_session_uuid(project_id, session_id)

        if session_uuid is None:
            session_uuid = await asyncio.to_thread(
                _find_session_uuid_on_disk, sessions_dir, session_id
            )

        if session_uuid is None:
            # Unknown session — return empty rather than 404 (may not be active yet).
            resp = JSONResponse(content=[])
            resp.headers["X-Total-Count"] = "0"
            return resp

        # Read only that session's JSONL.
        session_jsonl = os.path.join(sessions_dir, f"{session_uuid}.jsonl")
        messages, total = await asyncio.to_thread(
            _read_chat_messages_single, session_jsonl, limit, offset
        )
        # Inline each dispatched sub-agent's run summary (tools/duration/
        # response) read from its own transcript, so the management chat shows
        # what the sub-agent actually did. Offloaded — does blocking disk I/O.
        messages = await asyncio.to_thread(
            _interleave_sub_agent_summaries, messages,
            _sub_agent_manager.own_agents_running()
            if _sub_agent_manager is not None else frozenset())
        resp = JSONResponse(content=_for_client(messages))
        resp.headers["X-Total-Count"] = str(total)
        return resp

    # ── unfiltered path (existing behaviour) ─────────────────────────────

    # Read sub-agent transcript entries (disk scan + in-memory)
    sub_entries = []
    if _sub_agent_manager is not None:
        raw_entries = await asyncio.to_thread(
            _sub_agent_manager.get_all_transcript_entries, project_id
        )
        # Normalize transcript entries to chat message format, dropping the
        # turn_complete boundary rows (empty per-turn delimiters consumed only
        # by the session-filtered split — never user-facing, must not render)
        # and the brief rows (not the agent's words).
        for entry in raw_entries:
            if entry.get("chunk_type") in ("turn_complete", BRIEF_CHUNK):
                continue
            entry.setdefault("role", "agent")
            sub_entries.append(entry)

    if not sub_entries:
        # Fast path: no transcripts, use original pagination
        messages, total = await asyncio.to_thread(
            _read_chat_messages, sessions_dir, limit, offset
        )
    else:
        # Merge path: read all management messages, merge with transcripts, sort
        management_messages, mgmt_total = await asyncio.to_thread(
            _read_chat_messages, sessions_dir, 0, 0  # read all
        )
        all_messages = management_messages + sub_entries
        all_messages.sort(key=lambda m: m.get("timestamp", ""))
        total = len(all_messages)

        # Apply pagination to merged result
        if limit > 0:
            end = total - offset
            start = max(0, end - limit)
            messages = all_messages[start:end] if end > 0 else []
        else:
            messages = all_messages

    resp = JSONResponse(content=_for_client(messages))
    resp.headers["X-Total-Count"] = str(total)
    return resp


# ---- Agent Registry / Setup Endpoints ----

def _live_codex_transport(key: str = "codex"):
    """A live codex handle's transport, if any (spec 099: its connection
    answers ``account/rateLimits/read`` with no extra process)."""
    if _sub_agent_manager is None or not hasattr(_sub_agent_manager,
                                                 "live_transports"):
        return None
    from agent_os.agent.transports.codex_transport import CodexTransport
    for transport in _sub_agent_manager.live_transports():
        # Spec 212: only a worker on THIS account answers for it.
        if isinstance(transport, CodexTransport) and (
                getattr(transport, "quota_key", "codex") or "codex") == key:
            return transport
    return None


def _codex_quota_reader(binary_path: str | None, *, key: str = "codex",
                        env_of=None):
    async def read():
        live = _live_codex_transport(key)
        if live is not None:
            return await live.read_rate_limits()
        from agent_os.agent.transports import codex_transport
        if env_of is not None:
            # Off the loop: the env reads keys from the Keychain.
            env = await asyncio.to_thread(env_of)
            return await codex_transport.fetch_codex_rate_limits(
                binary_path or "codex", env=env)
        return await codex_transport.fetch_codex_rate_limits(
            binary_path or "codex")
    return read


def _with_quota(entries: list[dict]) -> list[dict]:
    """Spec 099: overlay the current subscription quota (additive ``quota``,
    absent for agents without a snapshot) and start a read-through codex
    refresh when its snapshot is stale. Never waits on the read: a fresh
    value arrives as ``agent.quota_updated``. Applied per request, so the
    60 s status cache never serves an old quota."""
    from agent_os.daemon_v2.quota_store import get_quota_store
    store = get_quota_store()
    if store is None:
        return entries
    for entry in entries:
        if entry["slug"] == "codex" and entry.get("ready"):
            store.ensure_codex_fresh(_codex_quota_reader(entry.get("binary_path")))
    snapshots = store.snapshots()
    out = [{**e, "quota": snapshots[e["slug"]]} if e["slug"] in snapshots else e
           for e in entries]
    return [_with_account_list(e, snapshots) for e in out]


def _with_account_list(entry: dict, snapshots: dict) -> dict:
    """Spec 212: ``accounts: [{id, label, email, is_default, signed_in,
    avoided, quota}]`` on the entry of an agent that supports several (``home``
    first; one element until one is added). ``signed_in`` is the readiness
    fact, ``avoided`` "skipped by Orbital's own picks" — never "not
    pickable". The entry's own ``quota`` stays the default account's for
    old clients. A Codex account not running reads through when its
    snapshot is older than 60 s; one never probed is probed off the
    request (``agent.accounts_updated`` when it lands)."""
    from agent_os.daemon_v2.agent_accounts import quota_key
    from agent_os.daemon_v2.quota_store import avoids_account, get_quota_store
    slug = entry["slug"]
    engine = _setup_engine
    spec_of = getattr(engine, "account_spec", None)
    from agent_os.agents.manifest import ManifestAccounts
    if not callable(spec_of) or not isinstance(spec_of(slug), ManifestAccounts) \
            or getattr(engine, "accounts_store", None) is None:
        return entry
    from agent_os.api.routes import settings as settings_routes
    listed = _listed_accounts(slug)
    default = engine.default_account(slug)
    store = get_quota_store()
    rows = []
    for account in listed:
        key = quota_key(slug, account)
        signed_in = bool(engine.account_signed_in(slug, account))
        if (account != "home" and slug == "codex" and signed_in and store is not None):
            try:
                store.ensure_codex_fresh(_codex_quota_reader(
                    entry.get("binary_path"), key=key,
                    env_of=lambda _s=slug, _a=account: engine.launch_env(_s, _a)),
                    key=key)
            except Exception:
                logger.warning("accounts: codex read-through failed for %s", key,
                               exc_info=True)
        view = settings_routes._account_view(slug, account)
        rows.append({"id": account, "label": view.get("label"),
                     "email": view.get("email"),
                     "is_default": account == default, "signed_in": signed_in,
                     "avoided": signed_in and avoids_account(key),
                     "quota": snapshots.get(key)})
    if len(listed) > 1:
        default_key = quota_key(slug, default)
        entry = {**entry, "quota": snapshots[default_key]} if default_key in snapshots \
            else {k: v for k, v in entry.items() if k != "quota"}
        settings_routes.probe_accounts_in_background(slug, only_unknown=True)
    return {**entry, "accounts": rows}


@router.get("/agents/available")
async def available_agents():
    """Return setup status for all registered agents."""
    if _setup_engine is None:
        return []

    # The last sweep, however old: the pin menu reads this on every open and
    # must never scan. A login, locate or install patches or drops that sweep.
    statuses = await asyncio.to_thread(
        _setup_engine.check_all, allow_stale=True, refresh_if_stale=False)
    registry = getattr(_setup_engine, "_registry", None)
    result = []
    for s in statuses:
        manifest = registry.get(s.slug) if registry is not None else None
        entry = {
            "slug": s.slug,
            "name": s.name,
            # The manifest's ``beta``: the pin menu tags the name "Beta".
            "beta": bool(getattr(manifest, "beta", False) is True),
            "installed": s.installed,
            "binary_path": s.binary_path,
            "version": s.version,
            # Spec 116 D4: an installed CLI older than the manifest floor is
            # not ready; the picker reads ``update_needed`` to say "update".
            "ready": status_ready(s),
            # Why not (setup_types.not_ready): the pin menu's short label.
            "not_ready": not_ready(s),
            "update_needed": bool(getattr(s, "update_needed", False)),
            "min_version": getattr(s, "min_version", None),
            "dependencies_met": s.dependencies_met,
            "missing_dependencies": s.missing_dependencies,
            "credentials_configured": s.credentials_configured,
            "missing_credentials": s.missing_credentials,
            "setup_actions": [
                {"action": a.action, "label": a.label, "command": a.command, "blocking": a.blocking}
                for a in s.setup_actions
            ],
        }
        # Whether this agent can hand work to the others, as its last start
        # at the top of a conversation showed; absent while not known.
        can_dispatch = (_sub_agent_manager.seat_can_dispatch(s.slug)
                        if _sub_agent_manager is not None else None)
        if isinstance(can_dispatch, bool):
            entry["can_dispatch"] = can_dispatch
        result.append(entry)

    return _with_quota(result)


@router.get("/agents/{slug}/status")
async def agent_status(slug: str):
    """Return setup status for a single agent by slug.

    # internal: status-via-ws — Frontend uses GET /agents/available for bulk
    # checks and WS agent.status events for runtime status. This endpoint is
    # for CLI tooling and single-agent setup verification.
    """
    if _setup_engine is None:
        raise HTTPException(status_code=503, detail="Setup engine not available")
    try:
        # Off the loop: the check runs the CLI's version and sign-in probes
        # by subprocess (spec 171 A3).
        s = await asyncio.to_thread(_setup_engine.check_agent, slug)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {slug}")
    return {
        "slug": s.slug,
        "name": s.name,
        "installed": s.installed,
        "binary_path": s.binary_path,
        "version": s.version,
        "ready": status_ready(s),
        "not_ready": not_ready(s),
        "update_needed": bool(getattr(s, "update_needed", False)),
        "min_version": getattr(s, "min_version", None),
        "dependencies_met": s.dependencies_met,
        "missing_dependencies": s.missing_dependencies,
        "credentials_configured": s.credentials_configured,
        "missing_credentials": s.missing_credentials,
        "setup_actions": [
            {"action": a.action, "label": a.label, "command": a.command, "blocking": a.blocking}
            for a in s.setup_actions
        ],
    }


# ---- Provider Endpoints ----

@router.get("/providers")
async def list_providers():
    """Return the provider registry."""
    if _provider_registry is not None:
        return _provider_registry.all_providers()
    return {}


class TokenDanceSigninRequest(BaseModel):
    # Spec 082 §3.6: refresh an existing TokenDance card's key instead of
    # minting a new card. Omitted ⇒ a new card.
    card_id: str | None = None


@router.post("/providers/tokendance/signin")
async def tokendance_signin(req: TokenDanceSigninRequest | None = None):
    """One-click TokenDance key provisioning (Spec 47 Tier 2).

    Blocking: runs the PKCE loopback flow (system browser consent, up to
    ~300s), validates the minted key against their balance endpoint, and
    stores it on a credential card. The raw key never leaves the daemon — the
    response carries the masked card and the test result.

    Spec 082 §3.6: this used to overwrite the ONE global key slot, evicting
    whichever provider's key was in it. It now writes exactly one card and
    never touches another card's key, and it takes the default only when
    there is no default yet — or when the stored default has no key.

    That second case is the setup wizard's: it is on screen precisely because
    ``llm.api_key_set`` is false, and that flag is derived from the default
    card's key. A default whose key is gone (deleted from the Keychain, or a
    card whose credential never landed) is not "a default worth keeping": the
    minted key used to land on a card nobody used, the card verified green,
    ``api_key_set`` stayed false, and Next reported "that key was not saved"
    (observed 2026-09-06 after the user cleared their credentials to test
    the sign-in flow).
    """
    if _settings_store is None:
        raise HTTPException(status_code=501, detail="Settings store not available")
    from agent_os.providers_auth.tokendance import (
        TokenDanceProvisioningError,
        provision_api_key,
    )
    from agent_os.daemon_v2.settings_store import mask_key

    card_id = req.card_id if req is not None else None
    existing = _settings_store.resolve_card(card_id) if card_id else None
    if card_id and existing is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "card_not_found",
                    "message": "That credential card no longer exists."},
        )
    cancel = _begin_signin("tokendance")
    try:
        key = await provision_api_key(
            cancel=cancel, on_url=_remember_signin_url("tokendance", cancel))
    except TokenDanceProvisioningError as exc:
        if cancel.is_set():
            raise _signin_error("signin_cancelled", "The sign-in was cancelled.", 499)
        raise HTTPException(status_code=502, detail=str(exc))
    finally:
        _end_signin("tokendance", cancel)

    default_model = (
        (_provider_registry.get_provider_data("tokendance") or {}).get("default_model")
        if _provider_registry else None
    ) or ""
    stored_default = _settings_store.stored_default_card()
    default_usable = (
        stored_default is not None
        and bool(_settings_store.key_for(stored_default.id))
    )
    try:
        if existing is not None:
            card = _settings_store.update_card(existing.id, api_key=key)
            if not default_usable and (
                stored_default is None or stored_default.id != card.id
            ):
                _settings_store.set_default_card(card.id)
        else:
            card = _settings_store.create_card(
                provider="tokendance", model=default_model, api_key=key,
                make_default=not default_usable,
            )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"key was created but could not be stored: {exc}",
        )

    from agent_os import telemetry
    telemetry.emit("key_set", {"provider": "tokendance"})
    telemetry.latch("key_set")

    test = await _test_and_record(card.id)
    return {
        "card": _settings_store.masked_card(_settings_store.get_card(card.id)),
        "test": test,
        "default_card_id": _settings_store.effective_default_card_id(),
        # Legacy fields for an older SPA reading the pre-cards response shape.
        "api_key_set": True,
        "api_key_masked": mask_key(key),
    }


# ---- Sign-in cards (spec 1123: Sign in with ChatGPT) ----------------------

def _provider_data(provider: str) -> dict:
    return (_provider_registry.get_provider_data(provider) or {}) if _provider_registry else {}


def _is_signin_provider(provider: str | None) -> bool:
    """Registry ``auth: "oauth"``: the card's secret is a token set from a
    one-click sign-in, never a pasted key."""
    return bool(provider) and _provider_data(provider).get("auth") == "oauth"


async def _fresh_card_key(card) -> tuple[str, dict | None]:
    """``(key, None)`` for a card, or ``("", failed_test)``.

    An API-key card answers its stored key. A sign-in card answers an access
    token fresh from the card's broker (refreshed when near expiry); a sign-in
    that has ended answers the ``needs_signin`` verdict instead of a key.
    """
    from agent_os.agent.providers.types import LLMError

    if card is None:
        return "", {"ok": False, "status": None, "code": "card_not_found",
                    "message": "That credential card no longer exists."}
    if not _is_signin_provider(card.provider):
        return _settings_store.key_for(card.id), None
    tokens = getattr(_settings_store, "tokens", None)
    if tokens is None:
        return _settings_store.key_for(card.id), None
    try:
        return await tokens.access_token(card.id), None
    except LLMError as e:
        return "", {"ok": False, "status": e.status_code,
                    "code": getattr(e, "code", None) or "provider_unreachable",
                    "message": e.message}


def _signin_error(code: str, message: str, status: int) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


# The one-click sign-in waiting for its browser callback, per provider:
# ``{"cancel": asyncio.Event, "url": str | None}`` (cancel / reopen routes).
_PENDING_SIGNIN: dict[str, dict] = {}


def _begin_signin(provider: str) -> asyncio.Event:
    current = _PENDING_SIGNIN.get(provider)
    if current is not None and not current["cancel"].is_set():
        raise _signin_error("signin_in_progress",
                            "A sign-in is already waiting in the browser.", 409)
    cancel = asyncio.Event()
    _PENDING_SIGNIN[provider] = {"cancel": cancel, "url": None}
    return cancel


def _remember_signin_url(provider: str, cancel: asyncio.Event):
    def on_url(url: str) -> None:
        entry = _PENDING_SIGNIN.get(provider)
        if entry is not None and entry["cancel"] is cancel:
            entry["url"] = url
    return on_url


def _end_signin(provider: str, cancel: asyncio.Event) -> None:
    entry = _PENDING_SIGNIN.get(provider)
    if entry is not None and entry["cancel"] is cancel:
        _PENDING_SIGNIN.pop(provider, None)


@router.post("/providers/{provider}/signin/cancel")
async def signin_cancel(provider: str):
    """Stop a one-click sign-in (chatgpt | tokendance) waiting for the
    browser; the pending sign-in POST answers 499 ``signin_cancelled``."""
    entry = _PENDING_SIGNIN.get(provider)
    if entry is None or entry["cancel"].is_set():
        return {"cancelled": False}
    entry["cancel"].set()
    return {"cancelled": True}


@router.post("/providers/{provider}/signin/reopen")
async def signin_reopen(provider: str):
    """Open the system browser again on the SAME pending authorize URL
    (the user closed the tab). The URL carries no secret."""
    import webbrowser

    entry = _PENDING_SIGNIN.get(provider)
    if entry is None or entry["cancel"].is_set() or not entry.get("url"):
        return {"reopened": False}
    webbrowser.open(entry["url"])
    return {"reopened": True}


class ChatGPTSigninRequest(BaseModel):
    # Sign in again on an existing ChatGPT card (keeps its id, model and
    # every project that points at it). Omitted ⇒ a new card.
    card_id: str | None = None


def _pick_default_model(provider: str, live_ids: list[str]) -> str:
    """Registry ``default_model`` when live, else the first live
    ``suggested_models`` entry, else the first live id, else the registry's
    own pick (no list)."""
    data = _provider_data(provider)
    default = data.get("default_model") or ""
    suggested = list(data.get("suggested_models") or [])
    if live_ids:
        if default in live_ids:
            return default
        for mid in suggested:
            if mid in live_ids:
                return mid
        return live_ids[0]
    return default or (suggested[0] if suggested else "")


@router.post("/providers/chatgpt/signin")
async def chatgpt_signin(req: ChatGPTSigninRequest | None = None):
    """One-click Sign in with ChatGPT (official open-source route).

    Mirrors the TokenDance flow: blocking (system browser, up to 10 min),
    stores the verified token set on a credential card daemon-side, runs the
    connection test and returns the masked card. No token ever leaves the
    daemon. The ``chatgpt.tokens.use.direct`` permission is required: a
    sign-in without it stores nothing.
    """
    if _settings_store is None:
        raise HTTPException(status_code=501, detail="Settings store not available")
    from agent_os.providers_auth import chatgpt
    from agent_os.providers_auth.token_cards import dump_bundle

    card_id = req.card_id if req is not None else None
    existing = _settings_store.resolve_card(card_id) if card_id else None
    if card_id and existing is None:
        raise _signin_error("card_not_found", "That credential card no longer exists.", 404)
    if existing is not None and existing.provider != chatgpt.PROVIDER_KEY:
        raise _signin_error("card_key_managed",
                            "That card is not a ChatGPT card.", 400)
    old = _settings_store.token_bundle(existing.id) if existing is not None else None
    data_dir = getattr(_settings_store, "_data_dir", None) or os.path.join(
        os.path.expanduser("~"), "orbital")
    host_id = (old or {}).get("host_id") or chatgpt.load_or_create_host_id(data_dir)
    cancel = _begin_signin(chatgpt.PROVIDER_KEY)
    try:
        bundle = await chatgpt.sign_in(
            host_id=host_id, cancel=cancel,
            on_url=_remember_signin_url(chatgpt.PROVIDER_KEY, cancel),
            client_id=(old or {}).get("client_id") or None,
            id_token_hint=(old or {}).get("id_token") or None,
            expected_sub=(old or {}).get("sub") or None,
        )
    except chatgpt.ChatGPTAuthError as exc:
        raise _signin_error(exc.code, exc.message, exc.status)
    finally:
        _end_signin(chatgpt.PROVIDER_KEY, cancel)

    # The account's own model list decides the default model.
    try:
        entries = await _list_provider_models(
            chatgpt.PROVIDER_KEY, bundle["access_token"], chatgpt.API_BASE,
            "openai-responses")
    except _ModelListError:
        entries = []
    live_ids = [m["id"] for m in entries]

    secret = dump_bundle(bundle)
    stored_default = _settings_store.stored_default_card()
    default_usable = (stored_default is not None
                      and bool(_settings_store.key_for(stored_default.id)))
    try:
        if existing is not None:
            model = existing.model if (not live_ids or existing.model in live_ids) \
                else _pick_default_model(chatgpt.PROVIDER_KEY, live_ids)
            card = _settings_store.update_card(existing.id, api_key=secret, model=model)
            if not default_usable and (stored_default is None
                                       or stored_default.id != card.id):
                _settings_store.set_default_card(card.id)
        else:
            card = _settings_store.create_card(
                provider=chatgpt.PROVIDER_KEY,
                model=_pick_default_model(chatgpt.PROVIDER_KEY, live_ids),
                api_key=secret, make_default=not default_usable,
            )
    except (RuntimeError, ValueError) as exc:
        raise _signin_error("keychain_error",
                            f"Signed in, but the sign-in could not be stored: {exc}", 500)
    tokens = getattr(_settings_store, "tokens", None)
    if tokens is not None:
        tokens.forget(card.id)

    from agent_os import telemetry
    telemetry.emit("key_set", {"provider": chatgpt.PROVIDER_KEY})
    telemetry.latch("key_set")

    test = await _test_and_record(card.id)
    return {
        "card": _settings_store.masked_card(_settings_store.get_card(card.id)),
        "test": test,
        "default_card_id": _settings_store.effective_default_card_id(),
        "account": {"email": bundle.get("email") or ""},
    }


async def revoke_signin_card(card_id: str, store=None) -> tuple[bool | None, str | None]:
    """Revoke a sign-in card's token at its provider before the card goes.

    ``(None, None)`` for an API-key card; ``(True, None)`` when revoked;
    ``(False, reason)`` when revocation was not confirmed (the caller still
    removes the card — the docs say to tell the user, not to keep tokens).
    """
    store = store if store is not None else _settings_store
    bundle = store.token_bundle(card_id) if store is not None else None
    if bundle is None:
        return None, None
    if bundle.get("provider") == "chatgpt":
        from agent_os.providers_auth import chatgpt

        try:
            await chatgpt.revoke(bundle)
            return True, None
        except chatgpt.ChatGPTAuthError as exc:
            return False, exc.message
    return False, "This sign-in type cannot be revoked from Orbital."


_REGION_LABELS = {"global": "International", "china": "China"}


def _catalog_entry(pid: str, data: dict) -> dict:
    china = bool(data.get("china_base_url"))
    base_console = data.get("console_url") or None
    regions = []
    if china and data.get("base_url") and not data.get("china_only"):
        regions = [
            {"id": "global", "label": _REGION_LABELS["global"],
             "console_url": data.get("global_console_url") or base_console},
            {"id": "china", "label": _REGION_LABELS["china"],
             "console_url": data.get("china_console_url") or base_console},
        ]
    signin = data.get("signin") or None
    auth = data.get("auth")
    if auth == "oauth":
        auth_kind = "signin"
    elif pid == "custom":
        auth_kind = "none"
    else:
        auth_kind = "api_key"
    key_entry = data.get("key_entry")
    return {
        "id": pid,
        "display_name": data.get("display_name") or pid,
        "auth": auth_kind,
        "signin": signin,
        "key_entry": bool(key_entry) if key_entry is not None else auth_kind != "signin",
        "regions": regions,
        "default_region": "china" if data.get("china_only") else "global",
        "console_url": (regions[0]["console_url"] if regions
                        else data.get("global_console_url") or base_console),
        "supports_model_list": bool(data.get("supports_model_list")),
        "default_model": data.get("default_model")
                         or (list(data.get("suggested_models") or []) or [None])[0],
        "china_only": bool(data.get("china_only")),
        "custom_endpoint": pid == "custom",
    }


@router.get("/providers/catalog")
async def provider_catalog():
    """The connect screen's view of the registry (CONTRACT §1)."""
    providers = _provider_registry.all_providers() if _provider_registry else {}
    return {"providers": [_catalog_entry(pid, data or {})
                          for pid, data in providers.items()]}


class ProviderCheckRequest(BaseModel):
    provider: str = "custom"
    region: str = "global"
    api_key: str = ""
    base_url: str | None = None
    sdk: str | None = None
    model: str | None = None
    card_id: str | None = None


@router.post("/providers/check")
async def provider_check(req: ProviderCheckRequest):
    """Test provider + region + key; on pass, the live models and the model
    to preselect (CONTRACT §2). 200 for every provider verdict."""
    from agent_os.daemon_v2.settings_store import CredentialCard, resolve_card_endpoint

    if req.card_id:
        card = _settings_store.resolve_card(req.card_id) if _settings_store else None
        if card is None:
            raise _signin_error("card_not_found",
                                "That credential card no longer exists.", 404)
        provider = card.provider
        # Overrides for an edit form re-testing a saved card: another region
        # (the key stays daemon-side), or a replacement key just pasted.
        fields = req.model_fields_set
        if "region" in fields and req.region and provider != "custom":
            card = card.model_copy(update={"region": req.region})
        if (req.api_key or "").strip() and not _is_signin_provider(provider):
            api_key, failure = req.api_key, None
        else:
            api_key, failure = await _fresh_card_key(card)
        base_url, sdk = resolve_card_endpoint(card)
    else:
        if _is_signin_provider(req.provider):
            raise _signin_error(
                "signin_required",
                "ChatGPT connects through Sign in with ChatGPT, not a pasted key.", 400)
        failure = None
        provider = req.provider
        api_key = req.api_key or ""
        candidate = CredentialCard(
            id="", provider=provider, region=req.region or "global",
            base_url=(req.base_url or None) if provider == "custom" else None,
            sdk=(req.sdk or None) if provider == "custom" else None)
        base_url, sdk = resolve_card_endpoint(candidate)

    empty = {"models": [], "model_details": [], "default_model": None,
             "models_source": None}
    if failure is not None:
        return {**failure, **empty, "tested_model": None}

    entries: list[dict] = []
    source = None
    list_error: _ModelListError | None = None
    if _provider_data(provider).get("supports_model_list", provider == "custom"):
        try:
            entries = await _list_provider_models(provider, api_key, base_url, sdk)
            source = "live"
        except _ModelListError as e:
            list_error = e
    live_ids = [m["id"] for m in entries]
    model = (req.model or "").strip() or _pick_default_model(provider, live_ids)
    if not entries:
        suggested = [m for m in (_provider_data(provider).get("suggested_models") or [])]
        entries = [{"id": m, "display_name": None, "context_window": None}
                   for m in suggested]
        source = "suggested" if entries else None
    if not model:
        if list_error is not None and list_error.status in (401, 403):
            return {"ok": False, "status": list_error.status,
                    "code": "invalid_api_key", "message": "Invalid API key",
                    **empty, "tested_model": None}
        return {"ok": False, "status": None, "code": "missing_model",
                "message": "Orbital could not find a model to test this key with. "
                           "Type a model name.",
                **empty, "tested_model": None}

    result = await run_connection_test(provider, model, api_key, base_url, sdk or "")
    _remember_test(_test_fingerprint(provider, model, api_key, base_url, sdk or ""), result)
    if not result.get("ok"):
        return {**result, **empty, "tested_model": model}
    if model not in [m["id"] for m in entries]:
        entries = [{"id": model, "display_name": None, "context_window": None}] + entries
    return {**result, "models": [m["id"] for m in entries], "model_details": entries,
            "default_model": model, "tested_model": model, "models_source": source}


def _card_inputs(card, api_key: str) -> tuple:
    """``(provider, model, api_key, base_url, sdk)`` for a card's test."""
    from agent_os.daemon_v2.settings_store import resolve_card_endpoint

    base_url, sdk = resolve_card_endpoint(card)
    return (card.provider, card.model, api_key, base_url, sdk)


async def test_card_candidate(card, api_key: str) -> dict:
    """The connection test for a card as it WOULD be stored, before it is.

    Card create/update and the legacy key routes store a credential only when
    this passes (owner rule 2026-11-12). The verdict Test Connection just
    produced for these exact inputs is used instead of calling the provider a
    second time; no remembered verdict ⇒ a real test.
    """
    if card.id and _is_signin_provider(card.provider):
        api_key, failure = await _fresh_card_key(card)
        if failure is not None:
            return failure
    inputs = _card_inputs(card, api_key)
    result = _take_recent_test(_test_fingerprint(*inputs))
    if result is None:
        result = await run_connection_test(*inputs)
    return result


async def _test_and_record(card_id: str) -> dict:
    """Run the connection test for a STORED card and write its health.

    For a card that already exists: the per-card Test action, and one-click
    sign-in (whose minted key is stored before it is tested, so a provider
    outage produces a red card, never a lost one).
    """
    card = _settings_store.resolve_card(card_id)
    if card is None:
        return {"ok": False, "status": None, "code": "card_not_found",
                "message": "That credential card no longer exists."}
    key, failure = await _fresh_card_key(card)
    result = failure if failure is not None else await run_connection_test(
        *_card_inputs(card, key))
    if result["ok"]:
        _settings_store.record_card_health(card.id, verified=True)
    else:
        _settings_store.record_card_health(card.id, error={
            "status": result["status"], "code": result["code"],
            "message": result["message"],
            "at": datetime.now(timezone.utc).isoformat(),
        })
    return result


class FetchModelsRequest(BaseModel):
    # `provider` defaults to "custom" so a local OpenAI-compatible server
    # (LM Studio / llama.cpp / Ollama) can be queried with just a base_url —
    # the frontend omits `provider` for the Custom provider.
    provider: str = "custom"
    api_key: str | None = None
    base_url: str | None = None
    # The Custom provider exposes an SDK picker, and the registry's `custom`
    # entry always says "openai" — so the request must be able to carry the
    # protocol, or an Anthropic-format endpoint gets listed at the OpenAI path
    # with the OpenAI auth header. None = fall back to the registry entry.
    sdk: str | None = None
    # Spec 082: an alternative to provider/api_key/base_url/sdk — list the
    # models reachable with a saved card's credentials.
    card_id: str | None = None


_CHAT_PROTOCOL_PREFIXES = ("openai:chat-completions", "anthropic:messages")


def _chat_model_ids(data: dict) -> list[str]:
    """Extract chat-capable model IDs from a provider /models response.

    Multi-modal routers (TokenDance) list image/video/TTS models alongside
    chat models and tag every entry with ``supported_protocols``; entries
    whose protocols include no chat protocol are dropped so the model picker
    only offers models the chat path can actually call. Entries without the
    field (every other provider) are kept.
    """
    models = []
    for m in data.get("data", []):
        model_id = m.get("id", "")
        if not model_id:
            continue
        protos = m.get("supported_protocols")
        if isinstance(protos, list) and protos and not any(
            isinstance(p, str) and p.startswith(_CHAT_PROTOCOL_PREFIXES)
            for p in protos
        ):
            continue
        models.append(model_id)
    return models


@router.post("/providers/models")
async def fetch_models(req: FetchModelsRequest):
    """Proxy request to provider's /v1/models endpoint."""
    import httpx

    # Spec 082: with a card_id the provider/key/endpoint/sdk all come from
    # that card. Without one the raw form is unchanged, and an empty key still
    # falls back to the DEFAULT card's — the frontend clears the API-key field
    # once a key is persisted, so the post-save steady state sends no key at
    # all, and every key-gated provider (11 of 14 answer /models with 401/403
    # unauthenticated) would otherwise drop back to the static suggested list
    # right after the user saves.
    provider, _model, api_key, base_url, sdk = _card_test_inputs(
        req.card_id, provider=req.provider, model="",
        api_key=req.api_key or "", base_url=req.base_url, sdk=req.sdk or "",
    )
    if req.card_id and _is_signin_provider(provider):
        api_key, failure = await _fresh_card_key(_settings_store.resolve_card(req.card_id))
        if failure is not None:
            raise HTTPException(status_code=failure["status"] or 401,
                                detail=failure["message"])
    try:
        entries = await _list_provider_models(provider, api_key, base_url, sdk)
    except _ModelListError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
    return {"models": [m["id"] for m in entries], "details": entries}


class _ModelListError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


async def _list_provider_models(provider: str, api_key: str, base_url: str | None,
                                sdk: str | None) -> list[dict]:
    """The provider's live chat models as ``[{id, display_name, context_window}]``.

    Two list shapes: the OpenAI ``{"data": [{id}]}`` (every key provider;
    sorted by id, as before) and ``{"models": [{slug, visibility,
    context_window}]}`` (the Sign in with ChatGPT route; server order kept,
    ``visibility == "list"`` only, and its per-account context windows are
    recorded so the card's model limits follow the route, not the catalog).
    Raises ``_ModelListError(status, detail)``.
    """
    import httpx

    provider_info = _provider_registry.get_provider_data(provider) if _provider_registry else None
    if not base_url:
        base_url = provider_info["base_url"] if provider_info else None
    if not base_url:
        raise _ModelListError(400, "No base_url for provider")

    # Handle Anthropic (different models endpoint). Omit the auth header
    # entirely when there is no key — a keyless local server needs none, and an
    # empty `Bearer ` (trailing space) is an illegal HTTP header value that
    # httpx rejects.
    if not sdk:
        sdk = provider_info.get("sdk", "openai") if provider_info else "openai"

    if sdk == "anthropic":
        models_url = base_url.rstrip("/") + "/v1/models"
        headers = {"anthropic-version": "2023-06-01"}
        if api_key:
            headers["x-api-key"] = api_key
    else:
        models_url = base_url.rstrip("/") + "/models"
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

    # Fail fast. A blocked or slow /models endpoint holds the model picker in
    # its loading state for the whole timeout before falling back to the
    # suggested list, which reads as "the app is broken" long before it
    # resolves (api.mistral.ai: ~10s to a TLS failure from a CN network).
    async with httpx.AsyncClient(timeout=6) as client:
        try:
            resp = await client.get(models_url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            raise _ModelListError(e.response.status_code,
                                  f"Provider returned {e.response.status_code}")
        except Exception as e:
            # str(httpx.ReadTimeout()) is "" — the most likely failure here is
            # exactly the one that would report nothing at all.
            raise _ModelListError(502, str(e) or type(e).__name__)
    if isinstance(data, dict) and "data" not in data and isinstance(data.get("models"), list):
        from agent_os.config.provider_registry import note_live_context_window
        from agent_os.providers_auth.chatgpt import parse_model_list

        entries = parse_model_list(data)
        for m in entries:
            note_live_context_window(provider, m["id"], m.get("context_window"))
        return entries
    # Normalize: extract chat-capable model IDs
    return [{"id": mid, "display_name": None, "context_window": None}
            for mid in sorted(_chat_model_ids(data))]


_WIRE_PROTOCOL_NAMES = {
    "openai": "OpenAI chat/completions",
    "openai-responses": "OpenAI Responses",
    "anthropic": "Anthropic messages",
}


def _describe_protocol_mismatch(model: str, sdk: str | None) -> str:
    """Display text for an aggregator's ``ModelProtocolUnsupported`` 400.

    OpenCode Zen/Go serve each model over exactly one wire protocol and answer
    this when a request arrives on another. The raw envelope ("Model does not
    support this protocol.") names neither the protocol tried nor the fix, and
    reads like a dead key. Orbital speaks all three protocols these gateways
    use, so the cause is the catalog: it has no per-model endpoint entry for
    this model (how claude-haiku-5-5 on Go was reported, and what every model
    released after this build will hit until the catalog catches up).
    """
    wire = _WIRE_PROTOCOL_NAMES.get(sdk or "", sdk or "default")
    return (
        f"'{model}' is not served over the {wire} protocol on this provider. "
        "Orbital speaks OpenAI chat/completions, the OpenAI Responses API and "
        "Anthropic messages, but its model catalog has no endpoint entry for "
        "this model yet; a newer Orbital, or another model, will work."
    )


def _describe_auth_failure(raw: str | None) -> str:
    """Map a 401/403 to display text: the stable "Invalid API key" only when
    the provider says the credential was the problem."""
    message = raw or ""
    if any(p in message.lower() for p in AUTH_FAILURE_PHRASES):
        return "Invalid API key"
    return unwrap_provider_message(message)


class TestConnectionRequest(BaseModel):
    # Local OpenAI-compatible servers (LM Studio / llama.cpp / Ollama) are
    # reached via the "Custom" provider with no API key. The frontend omits
    # `provider` (sends undefined) and omits `api_key` when empty, so both must
    # default — otherwise FastAPI 422s with `type: missing` before the handler
    # (which already tolerates a custom provider + empty key) ever runs.
    provider: str = "custom"
    # Spec 082: with a ``card_id`` the model comes from the card, so the
    # Add-card form's raw shape is no longer the only way in.
    model: str = ""
    api_key: str = ""
    base_url: str | None = None
    sdk: str = "openai"
    card_id: str | None = None


def _resolve_test_endpoint(provider: str, model: str, base_url: str | None,
                           sdk: str | None) -> tuple:
    """``(provider_info, base_url, sdk)`` exactly as the connection test calls."""
    provider_info = (
        _provider_registry.get_provider_data(provider) if _provider_registry else None
    )
    if not base_url:
        base_url = provider_info["base_url"] if provider_info else None
    if not sdk:
        sdk = provider_info.get("sdk", "openai") if provider_info else "openai"

    # Per-model endpoint override wins over both: the frontend can only send
    # the PROVIDER-level sdk, so on a mixed-protocol aggregator (OpenCode
    # Zen/Go) Test Connection would otherwise fail on a model that works in a
    # real turn. Models without an override leave the user's choice intact —
    # that is every Custom / self-hosted endpoint.
    if _provider_registry is not None:
        _mi = _provider_registry.get_model_info(provider, model)
        sdk = _mi.sdk or sdk
        base_url = _mi.base_url or base_url
    return provider_info, base_url, sdk


# Test Connection verdicts, kept briefly so the card Save that follows records
# them instead of spending a second completion on the same inputs. Keyed by a
# hash of the effective inputs (the raw key is never held); single use.
_RECENT_TESTS: dict[str, tuple[float, dict]] = {}
_RECENT_TEST_TTL_S = 15 * 60


def _test_fingerprint(provider: str, model: str, api_key: str,
                      base_url: str | None, sdk: str | None) -> str:
    _, base_url, sdk = _resolve_test_endpoint(provider, model, base_url, sdk)
    raw = json.dumps([provider, (model or "").strip(), api_key or "", base_url, sdk])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _remember_test(fingerprint: str, result: dict) -> None:
    now = time.monotonic()
    for fp, (at, _) in list(_RECENT_TESTS.items()):
        if now - at > _RECENT_TEST_TTL_S:
            del _RECENT_TESTS[fp]
    _RECENT_TESTS[fingerprint] = (now, dict(result))


def _take_recent_test(fingerprint: str) -> dict | None:
    entry = _RECENT_TESTS.pop(fingerprint, None)
    if entry is None or time.monotonic() - entry[0] > _RECENT_TEST_TTL_S:
        return None
    return entry[1]


async def run_connection_test(provider: str, model: str, api_key: str,
                              base_url: str | None, sdk: str) -> dict:
    """Send one minimal completion and classify the outcome.

    THE connection test (spec 082 §3.2): the Add-card save, ``PUT
    /settings/cards/{id}``, ``POST /settings/cards/{id}/test``,
    ``/providers/test`` and TokenDance provisioning all run this, so a card's
    ``last_error`` and the Test Connection button can never disagree about
    what a provider said.

    Returns ``{ok, status, code, message}`` — never raises for a provider
    refusal. ``code`` is one of the stable card-health codes; ``message`` is
    the provider's own sentence (or ours for the auth case, where the
    providers' phrasings are an unusable mess).
    """
    from agent_os.agent.providers.openai_compat import LLMProvider
    from agent_os.agent.providers.types import LLMError, ContextOverflowError

    provider_info, base_url, sdk = _resolve_test_endpoint(provider, model, base_url, sdk)

    if not model:
        return {"ok": False, "status": None, "code": "missing_model",
                "message": "This card needs a model before it can be tested."}

    try:
        client = LLMProvider(
            model, api_key, base_url, sdk=sdk,
            extra_headers=provider_info.get("extra_headers") if provider_info else None,
            session_header=provider_info.get("session_header") if provider_info else None,
            session_scope=provider_info.get("session_scope") if provider_info else None,
            system_role=(provider_info or {}).get("system_role"),
            stream_only=bool((provider_info or {}).get("stream_only")),
        )
        await client.complete(messages=[{"role": "user", "content": "hi"}])
        return {"ok": True, "status": 200, "code": None,
                "message": f"Connected to {provider} using {model}"}
    except ContextOverflowError as e:
        return {"ok": False, "status": 400, "code": "provider_error",
                "message": str(e)}
    except LLMError as e:
        status = e.status_code
        if getattr(e, "code", None):
            # Named by the provider layer (sign-in ended, plan usage refused).
            return {"ok": False, "status": status, "code": e.code,
                    "message": e.message}
        if status in (401, 403):
            code = "invalid_api_key" if is_rejected_credential(status, e.message) else "provider_error"
            return {"ok": False, "status": status, "code": code,
                    "message": _describe_auth_failure(e.message)}
        if status == 402:
            return {"ok": False, "status": status, "code": "insufficient_credits",
                    "message": unwrap_provider_message(e.message)}
        if status == 404:
            return {"ok": False, "status": status, "code": "model_not_found",
                    "message": f"Model '{model}' not found on this provider"}
        if status == 429:
            return {"ok": False, "status": status, "code": "rate_limited",
                    "message": "Rate limited — key works but slow down"}
        if status is None:
            return {"ok": False, "status": None, "code": "provider_unreachable",
                    "message": e.message}
        if "ModelProtocolUnsupported" in (e.message or ""):
            return {"ok": False, "status": status, "code": "provider_error",
                    "message": _describe_protocol_mismatch(model, sdk)}
        # The provider's sentence, not the SDK envelope (1111 keyed B8).
        return {"ok": False, "status": status, "code": "provider_error",
                "message": unwrap_provider_message(e.message)}
    except Exception as e:  # noqa: BLE001 — an SDK constructor can raise anything
        return {"ok": False, "status": 500, "code": "provider_error",
                "message": str(e) or type(e).__name__}


def _card_test_inputs(card_id: str | None, *, provider: str, model: str,
                      api_key: str, base_url: str | None, sdk: str) -> tuple:
    """Resolve a ``(provider, model, api_key, base_url, sdk)`` tuple.

    With a ``card_id`` every field but ``model`` comes from the card (an
    explicit model still wins, so the Add-card form can probe another model on
    a card's credentials). On a Custom card an explicit ``base_url`` / ``sdk``
    wins too: that form edits the endpoint itself, and testing the stored one
    reported the old endpoint's verdict after a protocol switch. Without a
    card, the raw form is used exactly as before, with an empty key falling
    back to the DEFAULT card's.
    """
    from agent_os.daemon_v2.settings_store import resolve_card_endpoint

    if card_id and _settings_store is not None:
        card = _settings_store.resolve_card(card_id)
        if card is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "card_not_found",
                        "message": "That credential card no longer exists."},
            )
        card_base, card_sdk = resolve_card_endpoint(card)
        if card.provider == "custom":
            card_base = base_url or card_base
            card_sdk = sdk or card_sdk
        return (card.provider, model or card.model,
                _settings_store.key_for(card.id), card_base, card_sdk)
    if not (api_key or "").strip() and _credential_store is not None:
        api_key = _credential_store.get_api_key() or ""
    return provider, model, api_key, base_url, sdk


@router.post("/providers/test")
async def test_connection(req: TestConnectionRequest):
    """Test connection by sending a minimal completion request."""
    provider, model, api_key, base_url, sdk = _card_test_inputs(
        req.card_id, provider=req.provider, model=req.model,
        api_key=req.api_key, base_url=req.base_url,
        # The field's "openai" default is not a choice: on a card it must not
        # override the card's own protocol.
        sdk=req.sdk if not req.card_id or "sdk" in req.model_fields_set else "",
    )
    result = await run_connection_test(provider, model, api_key, base_url, sdk)
    _remember_test(_test_fingerprint(provider, model, api_key, base_url, sdk), result)
    if result["ok"]:
        return {"status": "ok", "message": result["message"]}
    raise HTTPException(status_code=result["status"] or 500,
                        detail=result["message"])


# ---- Trigger Endpoints ----

@router.get("/projects/{project_id}/triggers")
async def list_triggers(project_id: str):
    """Return all triggers for the project."""
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project.get("triggers", [])


def _validate_trigger_timezone(tz_name: str) -> None:
    """400 on an unknown IANA zone.

    The tick loop falls back to UTC with a log warning for an unknown zone
    (trigger_manager._is_due), which is the right runtime behaviour but a
    silent one — a form that accepts 'Asia/Shangai' would fire at the wrong
    hour forever. Reject it at the door instead.
    """
    from agent_os.daemon_v2.trigger_manager import validate_timezone

    error = validate_timezone(tz_name)
    if error:
        raise HTTPException(status_code=400, detail=error)


@router.post("/projects/{project_id}/triggers", status_code=201)
async def create_trigger(project_id: str, body: TriggerCreateRequest):
    """Create a trigger from the UI.

    Mirrors CreateTriggerTool's record shape exactly — the agent tool and this
    route must produce interchangeable records, since both feed the same store,
    scheduler and list surfaces.
    """
    from agent_os.daemon_v2.trigger_manager import (
        generate_trigger_id, trigger_agent, validate_trigger,
    )

    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    trigger = {
        "id": generate_trigger_id(),
        "name": body.name,
        "enabled": body.enabled,
        "type": body.type,
        "task": body.task,
        "last_triggered": None,
        "trigger_count": 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
        # Spec 079 — tail-additive; None keeps the management agent as runner.
        # Blank spellings collapse onto None so a stray "" can never be read
        # as a handle by the fire path.
        "agent": trigger_agent(body.agent),
    }
    if body.session_id:
        trigger["session_id"] = body.session_id
    if body.imported_from:
        trigger["imported_from"] = body.imported_from
    if body.type == "schedule":
        if body.schedule is None:
            raise HTTPException(
                status_code=400, detail="Schedule trigger requires schedule.cron"
            )
        _validate_trigger_timezone(body.schedule.timezone)
        trigger["schedule"] = {
            "cron": body.schedule.cron,
            # Fall back to the cron itself rather than an empty caption: the
            # strip and the list render `human` as the row label.
            "human": body.schedule.human or body.schedule.cron,
            "timezone": body.schedule.timezone,
        }
    else:
        trigger["watch_path"] = body.watch_path or ""
        trigger["patterns"] = body.patterns or []
        trigger["recursive"] = body.recursive
        trigger["debounce_seconds"] = body.debounce_seconds

    workspace = project.get("workspace", "")
    error = validate_trigger(trigger, workspace=workspace)
    if error:
        raise HTTPException(status_code=400, detail=error)

    triggers = project.get("triggers", [])
    triggers.append(trigger)
    _project_store.update_project(project_id, {"triggers": triggers})

    if _trigger_manager is not None:
        _trigger_manager.register_trigger(project_id, trigger)

    return trigger


@router.patch("/projects/{project_id}/triggers/{trigger_id}")
async def update_trigger(project_id: str, trigger_id: str, body: TriggerUpdateRequest):
    """Partially update a trigger — enable/disable and every editable field.

    Emits `trigger.updated`, never created/deleted: the record did not appear
    or go away, and treating a disable as a delete made the row vanish from
    every live list until the next refetch.

    The edit itself is ``trigger_manager.edit_trigger``, shared with the
    ``trigger`` tool's update.
    """
    from agent_os.daemon_v2.trigger_manager import TriggerEditError, edit_trigger

    try:
        return edit_trigger(_project_store, _trigger_manager, project_id, trigger_id,
                            body.model_dump(exclude_unset=True))
    except TriggerEditError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


@router.delete("/projects/{project_id}/triggers/{trigger_id}", status_code=204)
async def delete_trigger(project_id: str, trigger_id: str):
    """Delete a trigger permanently."""
    from starlette.responses import Response

    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    triggers = project.get("triggers", [])
    trigger = next((t for t in triggers if t.get("id") == trigger_id), None)
    if trigger is None:
        raise HTTPException(status_code=404, detail="Trigger not found")

    triggers = [t for t in triggers if t.get("id") != trigger_id]
    _project_store.update_project(project_id, {"triggers": triggers})

    if _trigger_manager is not None:
        _trigger_manager.unregister_trigger(trigger_id)

    return Response(status_code=204)


# ---- Skills CRUD Endpoints ----

@router.get("/projects/{project_id}/skills")
async def list_skills(project_id: str):
    """Return all skills found in the project workspace."""
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")
    loader = SkillLoader(workspace)
    return loader.scan()


@router.get("/projects/{project_id}/skill-catalog")
async def get_skill_catalog(project_id: str, worker: str | None = None):
    """Every skill this project can use, for the composer's ``/`` picker.

    Spec 132: the project's ``orbital/skills`` plus workspace-native and
    user-global CLI skills, deduped (``SkillCatalog``). Read-only on purpose:
    ``/skills`` above stays project-only because Settings deletes through it.

    Spec 166: ``worker`` (the composer's pin) folds in that worker's own
    commands, as it reported them (or a cold probe, where one is free of
    side effects); entries carry ``invoke``, the text a pick prefills.
    """
    from agent_os.daemon_v2 import worker_commands
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")
    entries = await asyncio.to_thread(SkillCatalog(workspace).scan)
    store = worker_commands.get_store()
    if not worker or store is None:
        return entries
    if worker in (project.get("disabled_sub_agents") or []):
        # A worker this project keeps off cannot be pinned here, so nothing
        # is folded in and, above all, no CLI is spawned for it.
        return entries
    probe_fn = getattr(_sub_agent_manager, "probe_worker_commands", None)
    probe = (lambda: probe_fn(worker, workspace)) if probe_fn else None
    commands = await store.commands_for(worker, workspace, probe)
    # Batch 1118: a listed command must run when picked. These the worker
    # reports but refuses in the headless mode Orbital drives it in.
    unrunnable = _HEADLESS_UNRUNNABLE.get(worker)
    if unrunnable:
        commands = [c for c in commands if c.get("name") not in unrunnable]
    return worker_commands.merge_catalog(entries, commands)


#: Commands a worker lists but answers "not available" to over the protocol
#: Orbital speaks (each one sent as the first message of a fresh session).
#: Claude Code 2.1.327 through the Agent SDK: "/fast … is not available in
#: the Agent SDK", "/focus isn't available here yet".
_HEADLESS_UNRUNNABLE: dict[str, frozenset[str]] = {
    "claude-code": frozenset({"fast", "focus"}),
}


@router.delete("/projects/{project_id}/skills/{skill_name}")
async def delete_skill(project_id: str, skill_name: str):
    """Delete a skill directory from the project workspace."""
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")
    from agent_os.agent.project_paths import ProjectPaths
    skills_base = os.path.realpath(ProjectPaths(workspace).skills_dir)
    skill_path = os.path.realpath(os.path.join(skills_base, skill_name))
    if not skill_path.startswith(skills_base + os.sep):
        raise HTTPException(status_code=400, detail="Invalid skill name")
    if not os.path.isdir(skill_path):
        raise HTTPException(status_code=404, detail=f"Skill not found: {skill_name}")
    if _agent_manager and _agent_manager.is_running(project_id):
        raise HTTPException(status_code=400, detail="Cannot delete skill while agent is running")
    shutil.rmtree(skill_path)
    return {"deleted": skill_name}


@router.post("/projects/{project_id}/skills", status_code=201)
async def upload_skill(project_id: str, file: UploadFile = File(...)):
    """Upload a skill as a .zip or .md file."""
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")

    filename = file.filename or ""
    content_bytes = await file.read()

    # Shared with the global skills upload (agent_os.agent.skills); the
    # project keeps its rules: heading form, ASCII folder names, a zip's own
    # folder name as-is, no size cap, never an overwrite.
    from agent_os.agent.skills import (
        SkillInstallError, install_skill_upload, sanitize_skill_dir_name,
        validate_skill_heading,
    )
    try:
        row = install_skill_upload(
            ProjectPaths(workspace).skills_dir, filename, content_bytes,
            validate=validate_skill_heading, sanitize=sanitize_skill_dir_name)
    except SkillInstallError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    row.pop("replaced", None)
    return row


# ---- Sub-Agent MEMORY.md Endpoints ----

# Hard cap on MEMORY.md size when the user edits via the UI. This prevents
# accidental UI-driven runaway growth. Soft warning at 2KB target.
_MEMORY_MAX_BYTES = 10 * 1024
_MEMORY_TARGET_BYTES = 2 * 1024


class SubAgentMemoryUpdate(BaseModel):
    content: str


def _resolve_available_sub_agents(project: dict) -> list[dict]:
    """Compute the available sub-agent list for a project.

    Returns a list of {slug, name} dicts for sub-agents that are
    installed AND not in disabled_sub_agents. Skips 'built-in' (the
    management agent itself, never a peer dispatch target).
    """
    disabled = set(project.get("disabled_sub_agents", []) or [])
    if _setup_engine is None:
        return []
    # Spec 136 A.1: the last sweep, however old (one background sweep
    # refreshes it). The project's denylist is applied here, never cached.
    statuses = _setup_engine.check_all(allow_stale=True)
    out: list[dict] = []
    for s in statuses:
        if s.slug == "built-in":
            continue
        if not s.installed:
            continue
        if s.slug in disabled:
            continue
        out.append({"slug": s.slug, "name": s.name})
    return out


def _memory_md_path_for(workspace: str, agent_slug: str) -> str:
    """Compute the on-disk path to a sub-agent's MEMORY.md."""
    return os.path.join(
        ProjectPaths(workspace).sub_agent_dir(agent_slug),
        "MEMORY.md",
    )


@router.get("/agents/{project_id}/sub-agents/status")
async def sub_agents_status(project_id: str, session_id: str | None = None):
    """Live sub-agent statuses for the badge (Piece 3 Part D).

    Status vocabulary: 'running' (turn open) | 'background-running' (turn
    done, tracked background work alive — SDK only) | 'idle'. Each entry
    carries the live background commands so the stop dialog can warn
    honestly. ``session_id`` defaults to the project's active-loop holder.
    """
    if _sub_agent_manager is None:
        raise HTTPException(status_code=503, detail="Sub-agent manager not available")
    sid = session_id or _agent_manager.current_holder_session_id(project_id)
    if sid is None:
        return {"session_id": None, "agents": []}
    # The user's view: a hidden memory record turn reads not-running.
    agents = _sub_agent_manager.list_active(project_id, session_id=sid, published=True)
    for a in agents:
        a["background_commands"] = _sub_agent_manager.background_commands(
            project_id, sid, a["handle"])
        a["background_uncarded"] = _sub_agent_manager.background_uncarded(
            project_id, sid, a["handle"])
    return {"session_id": sid, "agents": agents}


@router.post("/agents/{project_id}/sub-agents/{handle}/stop")
async def stop_sub_agent(project_id: str, handle: str,
                         session_id: str | None = None):
    """User stop button (Piece 3 Part D): cancel turn + kill agent + tracked
    children (confirmed), with an honest report of what was terminated and
    the raw-detach limitation. ``session_id`` defaults to the holder."""
    if _sub_agent_manager is None:
        raise HTTPException(status_code=503, detail="Sub-agent manager not available")
    # A native worker (``worker:<id>-<n>``, an Orbital worker's card) is
    # stoppable too (batch 1214 round 2); still no dots or slashes.
    # So is one agent a worker started itself (``claude-code:<task>``, spec 241).
    own_agent = (not handle.startswith("worker:")
                 and _OWN_AGENT_HANDLE_RE.match(handle))
    if not (_AGENT_SLUG_RE.match(handle) or _WORKER_HANDLE_RE.match(handle) or own_agent):
        raise HTTPException(status_code=400, detail="Invalid agent handle")
    sid = session_id or _agent_manager.current_holder_session_id(project_id)
    if sid is None:
        raise HTTPException(
            status_code=409,
            detail="No active session for this project — nothing to stop",
        )
    if own_agent:
        try:
            result = await _sub_agent_manager.stop_own_agent(
                project_id, handle, session_id=sid)
        except Exception as exc:
            logger.warning("stop of %s failed", handle, exc_info=True)
            raise HTTPException(
                status_code=502, detail="The agent could not be stopped") from exc
    else:
        result = await _sub_agent_manager.stop_for_user(
            project_id, handle, session_id=sid)
    result["session_id"] = sid
    return result


# Handles include both plain CLI slugs ("claude-code") and native fanout
# worker handles ("worker:<fanout_id>-<index>", native_worker.make_worker_handle)
# — colon is allowed for the latter. No dots/slashes: the handle is joined
# directly into a filesystem path (ProjectPaths.sub_agent_dir), so this also
# doubles as the path-traversal guard.
_TRANSCRIPT_HANDLE_RE = re.compile(r"^[A-Za-z0-9_:-]+$")


@router.get("/agents/{project_id}/sub-agents/{handle}/transcript")
async def sub_agent_transcript(project_id: str, handle: str,
                               session_id: str | None = None):
    """Read-only transcript playback for one sub-agent handle (spec 009
    Section 0.5, Task 4) — the SOLE data source for the frontend drill-in
    view (Task 5, already committed). Response shape is FROZEN; see
    web/src/types.ts's ``SubAgentTranscriptResult`` — do not change field
    names/types here without updating that contract in lockstep.

    ``kind`` is derived purely from the handle prefix: native fanout workers
    are minted as ``worker:<fanout_id>-<index>``; everything else is a CLI
    adapter slug. ``resumable`` mirrors ``kind == "cli"`` — workers are
    one-shot, anonymous sessions with no composer.

    ``session_id`` defaults to the project's active-loop holder (same
    no-sentinel resolution ``/sub-agents/status`` and the stop route use
    above). It only affects which live adapter's ``display_name`` is
    preferred — the on-disk transcript itself is keyed by (workspace,
    handle), not by session (BACKLOG 005 §4b), so omitting it still finds
    the transcript; it just falls back to the handle for ``display_name``.
    """
    if _sub_agent_manager is None:
        raise HTTPException(status_code=503, detail="Sub-agent manager not available")
    if not _TRANSCRIPT_HANDLE_RE.match(handle):
        raise HTTPException(status_code=400, detail="Invalid agent handle")

    sid = session_id or _agent_manager.current_holder_session_id(project_id)

    raw_entries = _sub_agent_manager.read_transcript_entries(project_id, handle, sid)
    if raw_entries is None:
        raise HTTPException(status_code=404, detail="No transcript found for this handle")

    # turn_complete rows are empty-content turn-boundary instrumentation
    # (ProcessManager._append_turn_boundary) — never rendered anywhere else
    # in the codebase (the /chat unfiltered merge drops them too); must not
    # leak into the drill-in playback. Nor a brief (not the agent's words).
    entries = [e for e in raw_entries
               if e.get("chunk_type") not in ("turn_complete", BRIEF_CHUNK)]

    kind = "worker" if handle.startswith("worker:") else "cli"

    # display_name: prefer the live adapter's name for this session; a
    # worker's label only exists in-memory (native_worker task label), so a
    # non-live handle gracefully falls back to the raw handle.
    display_name = handle
    if sid is not None:
        for a in _sub_agent_manager.list_active(project_id, session_id=sid):
            if a["handle"] == handle:
                display_name = a["display_name"]
                break

    # ADDITIVE field (D1, issues 2+3): the worker's real chat session id, so
    # the frontend drill-in can fetch /chat?session_id=<session_uuid> and
    # render chat-shaped instead of the flat entries view. Null for CLI
    # handles (they have no such session at all).
    #
    # Live path first: mid-batch, the fanout registry still owns the routing
    # entry. This is NOT sufficient alone — FanoutRegistry.resolve_group pops
    # every handle's routing entry once the group resolves (fanout.py), so a
    # completed fanout's handle is unknown to the registry within moments of
    # finishing. The disk fallback below is therefore MANDATORY, not
    # belt-and-braces: scan the project's sessions dir for the newest file
    # whose stem starts with the mint prefix native_worker.py uses
    # (``worker_{_sanitize_for_filename(handle)}_``) — the trailing
    # underscore makes the prefix collision-safe (handle "...-1" cannot match
    # a file minted for "...-10").
    session_uuid: str | None = None
    if kind == "worker":
        session_uuid = _sub_agent_manager.fanout_session_uuid_for_handle(
            project_id, handle, sid)
        if session_uuid is None:
            import glob as _glob

            from agent_os.daemon_v2.native_worker import _sanitize_for_filename

            project = _project_store.get_project(project_id) if _project_store else None
            workspace = (project or {}).get("workspace", "")
            if workspace:
                sessions_dir = ProjectPaths(workspace).sessions_dir
                prefix = f"worker_{_sanitize_for_filename(handle)}_"
                candidates = _glob.glob(os.path.join(sessions_dir, prefix + "*.jsonl"))
                if candidates:
                    newest = max(candidates, key=os.path.getmtime)
                    session_uuid = os.path.splitext(os.path.basename(newest))[0]

    return {
        "handle": handle,
        "display_name": display_name,
        "kind": kind,
        "resumable": kind == "cli",
        "entries": entries,
        "session_uuid": session_uuid,
    }


def _installed_sub_agents() -> list[dict]:
    """Compute the list of ALL installed (non-built-in) sub-agents.

    Mirrors the installed/built-in filter of ``_resolve_available_sub_agents``
    but WITHOUT subtracting the project's ``disabled_sub_agents`` denylist.
    The merged Project-Settings card shows a disabled-but-installed agent's
    card too (dimmed) and its memory body must stay reachable, so the memory
    listing is keyed on "installed" rather than "available". Real dispatch
    gating still goes through ``_resolve_available_sub_agents`` (unchanged).
    """
    if _setup_engine is None:
        return []
    # Spec 136 A.1: served stale, refreshed in the background.
    statuses = _setup_engine.check_all(allow_stale=True)
    out: list[dict] = []
    for s in statuses:
        if s.slug == "built-in":
            continue
        if not s.installed:
            continue
        out.append({"slug": s.slug, "name": s.name, "ready": status_ready(s)})
    return out


class MergeAgentNotesRequest(BaseModel):
    agent: str = ""             # the agent pinned to the chat, "" for none


def _topic_workspace(project_id: str) -> str:
    """The project's folder when its memory is kept in topic files, else ""."""
    from agent_os.agent import topics
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace") or ""
    return workspace if not project.get("is_scratch") and topics.active(workspace) else ""


async def _agent_notes(project_id: str, workspace: str, agent: str) -> dict:
    from agent_os.agent import topic_import, topic_rules, topic_tidy
    if not workspace:
        return {"active": False, "runs_on": None, "folders": [], "rules": [], "left_out": [], "unsorted": 0,
                "sorting": False, "sort_left": 0, "own_rules": None}
    folders, left_out, unsorted, sorting, sort_left, own_rules = await asyncio.to_thread(
        lambda: (topic_import.folders(workspace), topic_import.left_out(workspace),
                 topic_tidy.waiting_to_sort(workspace), topic_tidy.sorting(workspace),
                 topic_tidy.sort_left(workspace),
                 topic_rules.card(workspace, _agent_manager.user_file_paths())))
    keeper = _agent_manager.topic_keeper
    if not keeper.running(project_id):         # nobody is at it: it stopped before the end
        folders = [{**f, "state": "stopped"} if f["state"] == "merging" else f for f in folders]
        if own_rules["state"] == "cleaning":
            own_rules["state"] = "failed"
    return {"active": True,
            "runs_on": await keeper.merge_runs_on(project_id, agent),
            "folders": [{k: v for k, v in f.items() if k not in ("path", "unread")} for f in folders],
            "rules": [],                       # always empty; an older phone page requires the key
            "left_out": left_out, "unsorted": unsorted,
            "sorting": sorting and keeper.running(project_id),
            "sort_left": sort_left if keeper.sorting_old(project_id) else 0, "own_rules": own_rules}


@router.get("/projects/{project_id}/agent-notes")
async def list_agent_notes(project_id: str, agent: str = ""):
    """The notes other agents keep about this project on this computer, and
    how far merging them is. Looks at files only: no agent and no model.
    ``sort_left``: the project's own old notes still to sort, while that is
    what is being done; a merge goes on after them.
    ``runs_on``: who would merge, "" for Orbital's key, the pinned agent, or
    null when neither can."""
    return await _agent_notes(project_id, _topic_workspace(project_id), agent)


@router.post("/projects/{project_id}/agent-notes/merge")
async def merge_agent_notes(project_id: str, req: MergeAgentNotesRequest):
    """The user's click, and the only thing that starts a merge or goes on
    with one that stopped."""
    from agent_os.agent import topic_import
    workspace = _topic_workspace(project_id)
    if not workspace or await _agent_manager.topic_keeper.merge_runs_on(project_id, req.agent) is None:
        raise HTTPException(status_code=409, detail="No agent here can merge these notes")
    await asyncio.to_thread(topic_import.start, workspace)
    _agent_manager.topic_upkeep(project_id, None, req.agent)
    return await _agent_notes(project_id, workspace, req.agent)


@router.post("/projects/{project_id}/agent-notes/sort")
async def sort_old_notes(project_id: str, req: MergeAgentNotesRequest):
    """The user starts sorting the old notes after "not now"."""
    from agent_os.agent import topic_tidy, topics
    from agent_os.api.routes.workbench import close_answered_ask
    workspace = _topic_workspace(project_id)
    if not workspace or await _agent_manager.topic_keeper.merge_runs_on(project_id, req.agent) is None:
        raise HTTPException(status_code=409, detail="No agent here can sort these notes")
    ask = topics.read_state(workspace).get("ask") or {}
    await asyncio.to_thread(topic_tidy.sort_now, workspace)
    if ask.get("id"):
        close_answered_ask(_project_store.get_project(project_id), ask["id"], ask.get("yes", ""))
    _agent_manager.topic_upkeep(project_id, None, req.agent)
    return await _agent_notes(project_id, workspace, req.agent)


@router.post("/projects/{project_id}/agent-notes/clean-rules")
async def clean_up_rules(project_id: str, req: MergeAgentNotesRequest):
    """The user's click, and the only thing that starts a clean-up of the
    project's rules."""
    from agent_os.agent import topic_rules
    workspace = _topic_workspace(project_id)
    if not workspace or await _agent_manager.topic_keeper.merge_runs_on(project_id, req.agent) is None:
        raise HTTPException(status_code=409, detail="No agent here can clean up these rules")
    await asyncio.to_thread(topic_rules.start, workspace)
    _agent_manager.topic_upkeep(project_id, None, req.agent)
    return await _agent_notes(project_id, workspace, req.agent)


@router.post("/projects/{project_id}/agent-notes/clean-rules-seen")
async def clean_up_rules_seen(project_id: str, req: MergeAgentNotesRequest):
    """The user closed the hint or its result."""
    from agent_os.agent import topic_rules
    workspace = _topic_workspace(project_id)
    if workspace:
        await asyncio.to_thread(topic_rules.dismiss, workspace, _agent_manager.user_file_paths())
    return await _agent_notes(project_id, workspace, req.agent)


@router.post("/projects/{project_id}/agent-notes/left-out-seen")
async def agent_notes_left_out_seen(project_id: str, req: MergeAgentNotesRequest):
    """The user has seen which files a merge left out."""
    from agent_os.agent import topic_import
    workspace = _topic_workspace(project_id)
    if workspace:
        await asyncio.to_thread(topic_import.left_out_seen, workspace)
    return await _agent_notes(project_id, workspace, req.agent)


@router.get("/projects/{project_id}/sub-agent-memory")
async def list_sub_agent_memory(project_id: str):
    """Return MEMORY.md status for each INSTALLED sub-agent in this project.

    Each entry: {agent_slug, agent_name, exists, content, last_modified, size_bytes}.
    Lists ALL installed (non-built-in) sub-agents regardless of the project's
    disabled denylist — the merged Project-Settings card renders a card per
    installed agent (a disabled one is dimmed but still expandable to edit its
    memory). `exists: false` for sub-agents never dispatched (MEMORY.md not
    yet lazily created on disk).
    """
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")
    if not workspace:
        return []
    available = await asyncio.to_thread(_installed_sub_agents)
    out: list[dict] = []
    # In a project with topic pages every agent shares the project's memory;
    # there is no memory of its own to show or edit.
    from agent_os.agent import topics
    if not project.get("is_scratch") and await asyncio.to_thread(topics.active, workspace):
        return [{"agent_slug": e["slug"], "agent_name": e["name"], "ready": e.get("ready", True),
                 "shared": True, "exists": False, "content": "", "last_modified": None,
                 "size_bytes": 0} for e in available]
    for entry in available:
        slug = entry["slug"]
        name = entry["name"]
        # Spec 136 C.3: Project Settings builds its sub-agent cards from this
        # one reply (it no longer asks /settings/sub-agents too).
        ready = entry.get("ready", True)
        path = _memory_md_path_for(workspace, slug)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                stat = os.stat(path)
                out.append({
                    "agent_slug": slug,
                    "agent_name": name,
                    "ready": ready,
                    "exists": True,
                    "content": content,
                    "last_modified": stat.st_mtime,
                    "size_bytes": stat.st_size,
                })
            except OSError:
                out.append({
                    "agent_slug": slug,
                    "agent_name": name,
                    "ready": ready,
                    "exists": False,
                    "content": "",
                    "last_modified": None,
                    "size_bytes": 0,
                })
        else:
            out.append({
                "agent_slug": slug,
                "agent_name": name,
                "ready": ready,
                "exists": False,
                "content": "",
                "last_modified": None,
                "size_bytes": 0,
            })
    return out


_AGENT_SLUG_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
# ``native_worker.make_worker_handle``: ``worker:<id>-<index>``.
_WORKER_HANDLE_RE = re.compile(r"^worker:[A-Za-z0-9_]+-[0-9]+$")
# An agent a worker started itself: ``<worker's slug>:<its task id>``.
_OWN_AGENT_HANDLE_RE = re.compile(r"^[A-Za-z0-9_-]+:[A-Za-z0-9_-]+$")


@router.put("/projects/{project_id}/sub-agent-memory/{agent_slug}")
async def update_sub_agent_memory(
    project_id: str, agent_slug: str, body: SubAgentMemoryUpdate,
):
    """Write content to the sub-agent's MEMORY.md file.

    Creates the file (and the parent directory) if it doesn't exist.
    Validates content size: hard cap at 10KB, warning at 2KB.
    """
    if not _AGENT_SLUG_RE.match(agent_slug):
        raise HTTPException(status_code=400, detail="Invalid agent slug")

    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    workspace = project.get("workspace", "")
    if not workspace:
        raise HTTPException(status_code=400, detail="Project has no workspace")

    # Validate that this slug is among the available sub-agents for this
    # project. Disabled / unknown / not-installed sub-agents are rejected.
    available_slugs = {
        e["slug"] for e in await asyncio.to_thread(_resolve_available_sub_agents, project)
    }
    if agent_slug not in available_slugs:
        raise HTTPException(
            status_code=400,
            detail=f"Sub-agent {agent_slug!r} is not available for this project",
        )

    content_bytes = body.content.encode("utf-8")
    if len(content_bytes) > _MEMORY_MAX_BYTES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Content exceeds {_MEMORY_MAX_BYTES} byte limit "
                f"({len(content_bytes)} bytes)."
            ),
        )

    path = _memory_md_path_for(workspace, agent_slug)
    parent = os.path.dirname(path)
    try:
        # Per spec: PUT-creates-file path writes user content directly,
        # without the daemon's canonical header. The UI is overwriting
        # MEMORY.md from scratch.
        #
        # F4 / dispatch 2026-05-20 §5: route through SubAgentManager's
        # locked write helper when available so a UI overwrite cannot
        # interleave with a concurrent daemon-side ``ensure_memory_md``.
        # When ``_sub_agent_manager`` is None (e.g. in tests that don't
        # wire it) we fall back to the unguarded write — those code paths
        # were unprotected before this change too, so the fallback is not
        # a regression.
        if _sub_agent_manager is not None:
            await _sub_agent_manager.write_memory_md(
                workspace, project_id, agent_slug, body.content,
            )
        else:
            os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(body.content)
    except OSError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to write MEMORY.md: {e}",
        )

    stat = os.stat(path)
    response: dict = {
        "agent_slug": agent_slug,
        "exists": True,
        "size_bytes": stat.st_size,
        "last_modified": stat.st_mtime,
    }
    if len(content_bytes) > _MEMORY_TARGET_BYTES:
        response["warning"] = (
            f"Content size {len(content_bytes)} bytes exceeds the "
            f"{_MEMORY_TARGET_BYTES} byte target. Sub-agents read MEMORY.md "
            "every dispatch — keep it concise."
        )
    return response


# ---- Network utilities ----

#: Interface names that are tunnels / virtual switches, where flags do not say
#: so (Windows reports none): a phone on the Wi-Fi never reaches them.
_TUNNEL_NAME_PREFIXES = ("utun", "tun", "tap", "ppp", "ipsec", "wg", "gif", "stf", "awdl",
                         "llw", "anpi", "vmnet", "vboxnet", "docker", "veth", "virbr", "br-",
                         "zt", "tailscale", "bridge1")
_TUNNEL_NAME_WORDS = ("clash", "wintun", "vpn", "virtual", "vmware", "hyper-v", "vethernet",
                      "loopback", "tailscale", "zerotier", "wireguard", "sing-box", "singbox",
                      "v2ray", "mihomo")
#: 198.18.0.0/15: what Clash-style proxies hand their TUN interface (fake-ip).
_PROXY_TUN_NET = ipaddress.ip_network("198.18.0.0/15")


def _looks_like_tunnel(name: str) -> bool:
    low = name.lower()
    return low.startswith(_TUNNEL_NAME_PREFIXES) or any(w in low for w in _TUNNEL_NAME_WORDS)


def _default_route_interface() -> str | None:
    """The interface that carries the default route (macOS, Linux); None when
    unknown. A proxy's TUN mode routes 0/1 + 128/1 through its tunnel but
    leaves the default route on the Wi-Fi."""
    try:
        if sys.platform == "darwin":
            from agent_os.utils.subprocess_flags import win_no_window_flags
            out = subprocess.run(["route", "-n", "get", "default"], capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=2,
                                 check=False, creationflags=win_no_window_flags()).stdout
            for line in out.splitlines():
                key, _, value = line.strip().partition(":")
                if key == "interface" and value.strip():
                    return value.strip()
        elif sys.platform.startswith("linux"):
            best = None
            with open("/proc/net/route", encoding="utf-8") as f:
                for line in f.readlines()[1:]:
                    parts = line.split()
                    if len(parts) > 6 and parts[1] == "00000000":
                        metric = int(parts[6])
                        if best is None or metric < best[0]:
                            best = (metric, parts[0])
            return best[1] if best else None
    except Exception:
        logger.debug("default route lookup failed", exc_info=True)
    return None


def _udp_route_ip() -> str | None:
    """The address the system would send internet traffic from (no packet is
    sent). Through a proxy's TUN mode this is the tunnel's address."""
    import socket as _sock
    try:
        s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return None


def _lan_rank(ip: ipaddress.IPv4Address) -> int:
    if ip in ipaddress.ip_network("192.168.0.0/16"):
        return 0
    if ip in ipaddress.ip_network("172.16.0.0/12"):
        return 1
    if ip in ipaddress.ip_network("10.0.0.0/8"):
        return 2
    return 3 if ip.is_private else 4


def _get_lan_ip() -> str | None:
    """The address a phone on the same Wi-Fi opens: an address on the
    interface carrying the default route, never a point-to-point / tunnel
    interface (a proxy tool's TUN address is unreachable from the phone).
    Without a default-route answer (Windows), the interface the system sends
    from, then a private LAN address (192.168 / 172.16 before 10.x)."""
    import socket as _sock
    try:
        import psutil
        stats = psutil.net_if_stats()
        found: list[tuple[str, ipaddress.IPv4Address]] = []
        for name, entries in psutil.net_if_addrs().items():
            st = stats.get(name)
            if st is not None and not getattr(st, "isup", True):
                continue
            flags = str(getattr(st, "flags", "") or "")
            if "pointopoint" in flags or "loopback" in flags or _looks_like_tunnel(name):
                continue
            for entry in entries:
                if getattr(entry, "family", None) != _sock.AF_INET:
                    continue
                try:
                    ip = ipaddress.IPv4Address(entry.address)
                except ValueError:
                    continue
                if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip in _PROXY_TUN_NET:
                    continue
                found.append((name, ip))
    except Exception:
        logger.debug("interface listing failed; falling back", exc_info=True)
        found = []
    if found:
        route_iface = _default_route_interface()
        route_ip = _udp_route_ip()

        def rank(item):
            index, (name, ip) = item
            return (0 if name == route_iface else 1, 0 if str(ip) == route_ip else 1,
                    _lan_rank(ip), index)

        return str(min(enumerate(found), key=rank)[1][1])
    return _get_lan_ip_by_hostname()


def _get_lan_ip_by_hostname() -> str | None:
    """The pre-210 lookup, kept for when interfaces cannot be listed."""
    import socket as _sock
    candidates: list[str] = []
    try:
        for info in _sock.getaddrinfo(_sock.gethostname(), None, _sock.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                candidates.append(ip)
    except Exception:
        pass
    if not candidates:
        # Fallback: UDP connect trick
        try:
            s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            if ip and not ip.startswith("127."):
                return ip
        except Exception:
            pass
        return None
    # Prefer 192.168.x.x / 172.16-31.x.x over 10.x.x.x (often VPN)
    for ip in candidates:
        if ip.startswith("192.168.") or ip.startswith("172."):
            return ip
    return candidates[0]


@router.get("/network/lan-url")
async def get_lan_url():
    """Return the machine's LAN IP address for direct access."""
    # Off the loop: getaddrinfo(gethostname()) can block for tens of seconds
    # when the hostname does not resolve (a fresh VM froze ~34 s per call).
    ip = await asyncio.to_thread(_get_lan_ip)
    if not ip:
        return {"ip": None, "error": "No LAN network detected"}
    return {"ip": ip}
