# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Global settings endpoints."""

import asyncio
import contextlib
import copy
import hashlib
import inspect
import json
import logging
import os
import re
import subprocess
import threading
import time
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agent_os import telemetry
from agent_os.agent.transports.process_kill import kill_spawned_tree
from agent_os.telemetry.diagnostics import (
    classify_stderr,
    clean_version,
    error_class_of,
    install_kind_of,
)
from agent_os.agents import cli_updates
from agent_os.agents.handshake import HANDSHAKE_TIMEOUT_S
from agent_os.agents.setup_engine import agent_store_has, invalidate_with_cause, release_key
from agent_os.agents.setup_types import not_ready, status_ready
from agent_os.agents.installer import (
    InstallInProgress,
    InstallUnsupported,
    SubAgentInstaller,
)
from agent_os.utils.subprocess_flags import win_no_window_flags
from agent_os.utils.text_io import read_text_lenient, read_user_file

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

_settings_store = None
_credential_store = None
# Spec 082: DELETE /settings/cards/{id} re-points every project that
# referenced the card, so the settings routes need the project store too.
_project_store = None
_setup_engine = None
_sub_agent_config_store = None
_ws_manager = None
_installer: SubAgentInstaller | None = None
# The sub-agent manager: an update waits until it has no process of the agent.
_sub_agent_manager = None
_agent_updates: cli_updates.CliUpdates | None = None
# Login / update jobs keyed by job_id (spec 116 D2: the update job is the
# same runner with ``kind="update"``). Running entries plus the last
# ``LOGIN_JOB_HISTORY`` terminal ones (spec 113 A3): reason, return code,
# redacted output tail — what a user pastes into an issue, read back over
# ``GET /settings/sub-agents/login-jobs``. In-memory: a restart clears it,
# the daemon.log line written per terminal is the durable record.
_login_jobs: dict[str, dict] = {}
LOGIN_JOB_HISTORY = 20
# How many trailing output lines a terminal keeps (local log + job entry).
LOGIN_JOB_TAIL_LINES = 5

# Seconds of silence (no output line) before an in-flight login is killed.
# It is an IDLE timeout, not a wall-clock cap: the user is off in a browser
# doing an OAuth dance and the CLI stays quiet the whole time, so the budget
# has to be generous. What it actually stops is an abandoned flow leaking a
# subprocess for the daemon's lifetime.
LOGIN_IDLE_TIMEOUT_SECONDS = 300.0

# Wall-clock budget for an Update job. npm prints almost nothing while it
# downloads, and on a slow network a global reinstall took 3 min on the 1018
# bench (``claude update``'s own npm step gave up after 39 s and left the
# package half-removed), so the login idle timeout would kill it mid-install.
UPDATE_TIMEOUT_SECONDS = 15 * 60

# An update whose re-probe finds no runnable CLI afterwards (1018 bench item
# 5): the job reports this instead of its exit-code reason, so the card can
# say the CLI is gone and name the recovery command.
CLI_MISSING_AFTER_UPDATE = "cli_missing_after_update"

# OSC (Operating System Command) sequences, terminated by BEL or ST. The
# claude CLI prints its login URL as an OSC-8 terminal hyperlink
# (``ESC]8;;<url>ST<label>ESC]8;;ST``), so the raw line carries the URL twice
# wrapped in control bytes — unreadable if broadcast verbatim.
_OSC_SEQUENCE_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
# CSI sequences: colours, cursor moves, erase-line — the usual spinner kit.
_CSI_SEQUENCE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# Anything left over: stray ESC, BEL, backspace, DEL.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _strip_terminal_escapes(line: str) -> str:
    """Reduce a raw CLI output line to what a terminal would actually show.

    Drops OSC-8 hyperlink wrappers (leaving the visible label, which for the
    claude login URL *is* the URL, once instead of twice), CSI colour/cursor
    codes, and leftover control bytes. Carriage returns are in-place redraws,
    so only the last frame survives.
    """
    line = _OSC_SEQUENCE_RE.sub("", line)
    line = _CSI_SEQUENCE_RE.sub("", line)
    # Drop the LINE TERMINATOR before interpreting carriage returns as redraws.
    # On Windows the CLI's newline is CRLF, so `"waiting\r\n"` would otherwise
    # split to `"\n"` and reduce to "" — falsy, so the caller broadcast nothing
    # and EVERY login progress line vanished on Windows, taking the sign-in URL
    # fallback link with it. A terminator is not a redraw.
    line = line.rstrip("\r\n")
    if "\r" in line:
        line = line.split("\r")[-1]
    return _CONTROL_CHARS_RE.sub("", line).strip()


def configure(settings_store, credential_store=None, setup_engine=None,
              sub_agent_config_store=None, ws_manager=None, project_store=None,
              sub_agent_manager=None):
    global _settings_store, _credential_store, _setup_engine, _project_store
    global _sub_agent_config_store, _ws_manager, _installer, _sub_agent_manager
    global _agent_updates
    _settings_store = settings_store
    _credential_store = credential_store
    _project_store = project_store
    _setup_engine = setup_engine
    _sub_agent_config_store = sub_agent_config_store
    _ws_manager = ws_manager
    _sub_agent_manager = sub_agent_manager
    # The installer's job registry is per-daemon by design: a restart mid-run
    # leaves no completion marker, which is the "partial, re-run" signal the
    # next status read wants. Rebuilding it here keeps that lifetime tied to
    # the app it serves.
    _installer = SubAgentInstaller(setup_engine=setup_engine,
                                   ws_manager=ws_manager)
    _agent_updates = cli_updates.CliUpdates(
        engine=setup_engine, sub_agents=sub_agent_manager,
        broadcast=lambda event: _ws_manager is not None
        and _ws_manager.broadcast_global(event),
        run_job=_run_update_job, not_started=_update_not_started)
    # Batch 1122: the model lists ACP agents advertise in real sessions.
    _install_acp_model_lists(setup_engine)


class UpdateSettingsRequest(BaseModel):
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_sdk: str | None = None
    llm_provider: str | None = None
    llm_fallback_models: list[dict] | None = None
    user_preferences_content: str | None = None
    user_preferences_path: str | None = None
    # Spec 237: fill EMPTY preferences with this agent's own rules file.
    copy_rules_from: Literal["claude-code", "codex"] | None = None
    user_memory_content: str | None = None
    user_memory_path: str | None = None
    user_memory_enabled: bool | None = None
    scratch_workspace: str | None = None
    telemetry_enabled: bool | None = None
    # First-run wizard "Skip for now" (keyless mode). Omitted = untouched.
    setup_api_key_skipped: bool | None = None
    # Spec 138: global hidden sub-agents (replace). Omitted = untouched.
    sub_agents_hidden: list[str] | None = None


class SetApiKeyRequest(BaseModel):
    api_key: str


class CreateCardRequest(BaseModel):
    """The Add-card form (spec 082 §3.2) — the same fields it always sent."""
    name: str | None = None
    provider: str
    region: str = "global"
    base_url: str | None = None
    sdk: str | None = None
    api_key: str | None = None
    model: str


class UpdateCardRequest(BaseModel):
    """Every field optional; only PRESENT fields change.

    ``api_key`` present ⇒ replace the key. The card id never changes, so no
    project, fallback entry or session is touched by a re-key (D3).
    """
    name: str | None = None
    provider: str | None = None
    region: str | None = None
    base_url: str | None = None
    sdk: str | None = None
    api_key: str | None = None
    model: str | None = None


def _card_error(code: str, message: str, status: int = 400) -> HTTPException:
    """Card routes answer with a machine code, never a bare sentence."""
    return HTTPException(status_code=status,
                         detail={"code": code, "message": message})


def _card_or_404(card_id: str):
    card = _settings_store.resolve_card(card_id)
    if card is None:
        raise _card_error("card_not_found",
                          "That credential card no longer exists.", 404)
    return card


def _reject_read_only(card_id: str) -> None:
    from agent_os.daemon_v2.credential_store import ENV_CARD_ID

    if card_id == ENV_CARD_ID:
        raise _card_error(
            "card_read_only",
            "The AGENT_OS_API_KEY card is read-only. Unset the variable to "
            "manage credentials here.",
        )


def _validate_card_shape(provider: str, model: str, base_url: str | None) -> None:
    """Reject a card that could never run, before it is saved."""
    from agent_os.config.provider_registry import ProviderRegistry

    if not (model or "").strip():
        raise _card_error("missing_model", "Pick a model for this card.")
    if provider == "custom":
        if not (base_url or "").strip():
            raise _card_error("missing_base_url",
                              "A custom provider needs an endpoint URL.")
        return
    if not ProviderRegistry().get_provider_data(provider):
        raise _card_error("unknown_provider", f"Unknown provider '{provider}'.")


async def _test_and_record(card_id: str) -> dict:
    """Test a STORED card and write its health (the per-card Test action)."""
    from agent_os.api.routes.agents_v2 import _test_and_record as _impl

    return await _impl(card_id)


async def _test_candidate(candidate, api_key: str) -> dict:
    """The connection test for a card as it would be stored, before it is."""
    from agent_os.api.routes.agents_v2 import test_card_candidate

    return await test_card_candidate(candidate, api_key)


async def _store_only_if_passed(candidate, api_key: str) -> dict:
    """A credential is stored only when its connection test PASSES (owner
    rule 2026-11-12, replacing spec 082 D9's "a failed test still saves").

    Every failure kind refuses — a rejected key, an unavailable model, no
    balance, a rate limit, an unreachable endpoint — and nothing is written:
    no card on an add, the stored card untouched on an edit. The test's own
    verdict rides in the refusal so the form can draw it where it draws any
    verdict. Returns the passing test.
    """
    test = await _test_candidate(candidate, api_key)
    if not test.get("ok"):
        raise HTTPException(status_code=400, detail={
            "code": "connection_test_failed",
            "message": test.get("message") or "The connection test failed.",
            "test": test,
        })
    return test


def _candidate_card(base=None, **fields):
    """A card as it would stand after ``fields`` land on ``base`` — never
    stored, only tested."""
    from agent_os.daemon_v2.settings_store import CredentialCard

    def pick(name, default):
        return fields[name] if name in fields else getattr(base, name, default)

    return CredentialCard(
        id=getattr(base, "id", "") or "",
        provider=pick("provider", "custom") or "custom",
        region=pick("region", "global") or "global",
        base_url=pick("base_url", None) or None,
        sdk=pick("sdk", None) or None,
        model=pick("model", "") or "",
    )


def _is_signin_provider(provider: str | None) -> bool:
    from agent_os.config.provider_registry import ProviderRegistry

    return bool(provider) and (
        ProviderRegistry().get_provider_data(provider) or {}).get("auth") == "oauth"


_SIGNIN_REQUIRED = ("signin_required",
                    "ChatGPT connects through Sign in with ChatGPT, not a pasted key.")
_KEY_MANAGED = ("card_key_managed",
                "This card signs in with ChatGPT; it has no key to edit. "
                "Sign in again instead.")


def _test_target(card) -> tuple:
    """What a connection test of ``card`` would call, key aside."""
    from agent_os.daemon_v2.settings_store import resolve_card_endpoint

    return (card.provider, (card.model or "").strip(), *resolve_card_endpoint(card))


def _default_card_or_blank():
    """The stored default card, or the blank one ``ensure_default_card``
    would create for a legacy key write (built, not stored)."""
    from agent_os.daemon_v2.settings_store import region_for_base_url

    card = _settings_store.stored_default_card()
    if card is not None:
        return card
    llm = _settings_store.get().llm
    provider = llm.provider or "custom"
    region, base = region_for_base_url(provider, llm.base_url)
    return _candidate_card(provider=provider, model=llm.model or "",
                           region=region, base_url=base,
                           sdk=llm.sdk if provider == "custom" else None)


def _masked_sync(card_id: str) -> dict:
    return _settings_store.masked_card(_settings_store.get_card(card_id))


async def _masked(card_id: str) -> dict:
    """The card's wire shape, read off the event loop: masking reads the
    card's key, a Keychain call that can take seconds (spec 171 A1)."""
    return await asyncio.to_thread(_masked_sync, card_id)


@router.get("/settings/cards")
async def list_cards():
    """Every card, env card first then recency order (spec 082 §3.1)."""
    # Off the loop: one Keychain read per card (spec 171 A1).
    cards = await asyncio.to_thread(_settings_store.masked_cards)
    return {"credential_cards": cards,
            "default_card_id": _settings_store.effective_default_card_id()}


@router.post("/settings/cards", status_code=201)
async def create_card(req: CreateCardRequest):
    """Create a card — only when its connection test passes.

    The test runs FIRST, on the card as it would be stored; a failing one
    refuses with ``connection_test_failed`` and creates nothing. The form's
    own Test Connection on these inputs stands in for that test when there
    was one.
    """
    _validate_card_shape(req.provider, req.model, req.base_url)
    if _is_signin_provider(req.provider):
        raise _card_error(*_SIGNIN_REQUIRED)
    test = await _store_only_if_passed(
        _candidate_card(provider=req.provider, model=req.model,
                        region=req.region, base_url=req.base_url, sdk=req.sdk),
        req.api_key or "")
    try:
        card = _settings_store.create_card(
            provider=req.provider, model=req.model, name=(req.name or "").strip(),
            region=req.region or "global", base_url=req.base_url, sdk=req.sdk,
            api_key=req.api_key if req.api_key is not None else "",
        )
    except (RuntimeError, ValueError) as exc:
        raise _card_error("keychain_error", str(exc), 500)
    telemetry.emit("key_set", {"provider": req.provider})
    telemetry.latch("key_set")
    _settings_store.record_card_health(card.id, verified=True)
    # Pi borrows a card key for its configured model's provider.
    _refresh_agents_in_background(_model_provider_slugs())
    return {"card": await _masked(card.id), "test": test}


def _is_automatic_card_name(card) -> bool:
    """Whether ``card.name`` is one Orbital wrote: empty, the provider's name,
    or "<Provider> · <any model>". The last form also covers a card whose
    model was changed before the name followed it, so the next change repairs
    it."""
    from agent_os.daemon_v2.settings_store import provider_display_name

    name = (card.name or "").strip()
    display = provider_display_name(card.provider)
    return not name or name == display or name.startswith(f"{display} · ")


@router.put("/settings/cards/{card_id}")
async def update_card(card_id: str, req: UpdateCardRequest):
    """Patch a card. Re-tests only when the CREDENTIAL changed.

    A credential change is tested on the card as it would stand afterwards
    and stored only when that passes: a failing one refuses with
    ``connection_test_failed`` and the stored card is left exactly as it was.
    A rename is not a reason to spend a completion call — and on a
    rate-limited account it is not a reason to refuse or paint a working card
    red.
    """
    _reject_read_only(card_id)
    card = _card_or_404(card_id)
    fields = {k: v for k, v in req.model_dump().items()
              if k in req.model_fields_set}
    if "name" in fields and not (fields["name"] or "").strip():
        fields.pop("name")
    # A sign-in card's secret is a token set only a sign-in can replace; and
    # no card can be turned into (or out of) a sign-in card by an edit.
    if _is_signin_provider(card.provider):
        if fields.get("api_key") is not None or (
                "provider" in fields and fields["provider"] != card.provider):
            raise _card_error(*_KEY_MANAGED)
    elif "provider" in fields and _is_signin_provider(fields["provider"]):
        raise _card_error(*_SIGNIN_REQUIRED)
    provider = fields.get("provider", card.provider)
    model = fields.get("model", card.model)
    base_url = fields.get("base_url", card.base_url)
    if "model" in fields or "provider" in fields or "base_url" in fields:
        _validate_card_shape(provider, model, base_url)
    # A credential change is a new key, or an endpoint/model that resolves
    # differently. The form sends provider/region/model/sdk with every save,
    # so their mere presence is not a change: comparing presence re-tested
    # (and would now refuse) a plain rename of a card whose key has since
    # stopped working.
    candidate = _candidate_card(card, **{
        k: v for k, v in fields.items()
        if k in ("provider", "region", "base_url", "sdk", "model")})
    new_key = fields.get("api_key")
    retest = (new_key is not None
              or _test_target(candidate) != _test_target(_candidate_card(card)))
    test = None
    if retest:
        test = await _store_only_if_passed(
            candidate,
            new_key if new_key is not None else _settings_store.key_for(card_id))
    # The automatic name ("<Provider> · <model>") follows the model: the model
    # picker in a project shows the card's name, so a name left on the old
    # model reads as "the change did not apply". A name the user typed is kept.
    if "name" not in fields and (provider != card.provider or model != card.model) \
            and _is_automatic_card_name(card):
        from agent_os.daemon_v2.settings_store import default_card_name
        fields["name"] = default_card_name(provider, model)
    try:
        _settings_store.update_card(card_id, **fields)
    except (RuntimeError, ValueError) as exc:
        raise _card_error("keychain_error", str(exc), 500)
    if retest:
        _settings_store.record_card_health(card_id, verified=True)
        _refresh_agents_in_background(_model_provider_slugs())
    return {"card": await _masked(card_id), "test": test}


@router.delete("/settings/cards/{card_id}")
async def delete_card(card_id: str):
    """Delete a card, re-pointing everything that referenced it.

    The default card cannot be deleted while other cards exist (D5): every
    project on ``card_id=null`` follows it, so removing it would silently
    move the whole install onto nothing. The last card can go (1111 D2): the
    install is then keyless, exactly as after the wizard's Skip.
    """
    _reject_read_only(card_id)
    card = _card_or_404(card_id)
    # 1111 D2: the last card may go. The install then runs keyless (the
    # wizard's own Skip state, set below); every project on it follows.
    others = [c for c in _settings_store.stored_cards() if c.id != card_id]
    if card_id == _settings_store.effective_default_card_id() and others:
        raise _card_error(
            "card_is_default",
            "This is the default card. Make another card the default first.",
        )
    # Sign-out (spec 1123): a sign-in card's token is revoked at the provider
    # first; the card and its secret go either way, and the answer says
    # whether OpenAI confirmed the revocation.
    revoked, revoke_error = None, None
    if hasattr(_settings_store, "token_bundle"):
        from agent_os.api.routes.agents_v2 import revoke_signin_card

        revoked, revoke_error = await revoke_signin_card(card_id, _settings_store)
    reassigned = []
    if _project_store is not None:
        for project in _project_store.list_projects():
            pid = project.get("project_id")
            updates: dict = {}
            if project.get("card_id") == card_id:
                updates["card_id"] = None
                updates["migration_note"] = f"card_deleted:{card.name}"
                reassigned.append({"project_id": pid,
                                   "name": project.get("name", "")})
            refs = project.get("llm_fallback_models") or []
            if any(isinstance(r, dict) and r.get("card_id") == card_id for r in refs):
                updates["llm_fallback_models"] = [
                    r for r in refs
                    if not (isinstance(r, dict) and r.get("card_id") == card_id)
                ]
            if updates:
                _project_store.update_project(pid, updates)

    def drop_fallbacks(current) -> bool:
        kept = [fb for fb in (current.llm.fallback_models or [])
                if fb.card_id != card_id]
        if len(kept) == len(current.llm.fallback_models or []):
            return False
        current.llm.fallback_models = kept
        return True

    def mark_skipped(current) -> None:
        current.setup_api_key_skipped = True

    with _settings_write():
        _settings_store.mutate(drop_fallbacks)
        _settings_store.delete_card(card_id)
        if _settings_store.default_card() is None:
            # No key left: the keyless mode the wizard's Skip leaves, so the
            # first-run gate (no key and not skipped) never shows the wizard
            # again.
            _settings_store.mutate(mark_skipped)
    tokens = getattr(_settings_store, "tokens", None) if revoked is not None else None
    if tokens is not None:
        tokens.forget(card_id)
    _refresh_agents_in_background(_model_provider_slugs())
    return {"id": card_id, "deleted": True, "reassigned_projects": reassigned,
            "revoked": revoked, "revoke_error": revoke_error}


@router.put("/settings/cards/{card_id}/default")
async def set_default_card(card_id: str):
    """Make a card the global default.

    While ``AGENT_OS_API_KEY`` is set the choice is still recorded, but the
    env card stays effective — the response says so with ``applied: false``
    rather than pretending the switch took.
    """
    from agent_os.daemon_v2.credential_store import ENV_CARD_ID

    _card_or_404(card_id)
    if card_id != ENV_CARD_ID:
        with _settings_write():
            _settings_store.set_default_card(card_id)
    effective = _settings_store.effective_default_card_id()
    return {"default_card_id": effective, "applied": effective == card_id}


@router.post("/settings/cards/{card_id}/test")
async def test_card(card_id: str):
    """Re-test a saved card and write its health. 200 even when it fails."""
    _card_or_404(card_id)
    test = await _test_and_record(card_id)
    return {"card": await _masked(card_id), "test": test}


@router.get("/settings")
async def get_settings():
    # Off the loop: one Keychain read per card. hang.log caught this read
    # holding the loop (spec 171 A1).
    return await asyncio.to_thread(_settings_store.get_masked)


def _apply_legacy_llm_fields(req: UpdateSettingsRequest) -> None:
    """Apply the pre-cards ``llm_*`` fields to the DEFAULT card (§3.8 shim).

    One release only, for the first-run wizard and any older SPA that reaches
    a newer daemon. New clients use the card routes. The default card is
    created if there is none, so the wizard's "PUT /settings then PUT
    /settings/api-key" order still ends with one complete card.
    """
    touched = [req.llm_provider, req.llm_model, req.llm_base_url,
               req.llm_sdk, req.llm_api_key]
    if all(v is None for v in touched):
        return
    card = _settings_store.ensure_default_card()
    fields = _legacy_card_fields(req, card)
    try:
        _settings_store.update_card(card.id, **fields)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if "api_key" in fields:
        # Stored only because it passed (``_legacy_key_gate``).
        _settings_store.record_card_health(card.id, verified=True)


def _legacy_card_fields(req: UpdateSettingsRequest, card) -> dict:
    """The default-card fields a legacy ``PUT /settings`` writes onto
    ``card``. Pure: the key gate tests the same result before it is stored."""
    from agent_os.daemon_v2.settings_store import (
        default_card_name, region_for_base_url,
    )

    fields: dict = {}
    provider = req.llm_provider if req.llm_provider is not None else card.provider
    if req.llm_provider is not None:
        fields["provider"] = req.llm_provider
    if req.llm_model is not None:
        fields["model"] = req.llm_model
    if req.llm_base_url is not None:
        region, kept = region_for_base_url(provider, req.llm_base_url)
        fields["region"] = region
        fields["base_url"] = kept
    if req.llm_sdk is not None and provider == "custom":
        fields["sdk"] = req.llm_sdk
    if req.llm_api_key is not None:
        # Pre-cards parity: ``ApiKeyStore.set_api_key`` returned
        # ``{"source": "environment"}`` WITHOUT writing whenever
        # AGENT_OS_API_KEY was set — the variable is the key the daemon will
        # actually use, so persisting another one is unobservable, and on a
        # machine with no usable keyring (CI, a headless box, the null
        # backend) the attempt raises and turns this whole PUT into a 500.
        # The card routes stay strict; this is the legacy endpoint keeping
        # its legacy contract.
        from agent_os.daemon_v2.credential_store import _ENV_VAR

        if os.environ.get(_ENV_VAR):
            logger.info(
                "PUT /settings: %s is set, so the submitted key is not "
                "persisted; the environment key remains in effect", _ENV_VAR,
            )
        else:
            fields["api_key"] = req.llm_api_key
    # Keep the auto-generated name tracking provider/model; a user-chosen name
    # is never overwritten.
    if ("provider" in fields or "model" in fields) and (
            not card.name
            or card.name == default_card_name(card.provider, card.model)):
        fields["name"] = default_card_name(
            fields.get("provider", card.provider),
            fields.get("model", card.model),
        )
    return fields


async def _legacy_key_gate(req: UpdateSettingsRequest) -> None:
    """The legacy ``llm_api_key`` write obeys the card rule: the default card
    as it would stand afterwards must pass its test, or nothing in this PUT
    is stored. Nothing to test when the key would not be persisted (the
    ``AGENT_OS_API_KEY`` case)."""
    if req.llm_api_key is None:
        return
    from agent_os.daemon_v2.credential_store import _ENV_VAR

    if os.environ.get(_ENV_VAR):
        return
    base = _default_card_or_blank()
    fields = _legacy_card_fields(req, base)
    key = fields.pop("api_key", "")
    await _store_only_if_passed(_candidate_card(base, **fields), key)


@contextlib.contextmanager
def _settings_write():
    """A settings write that the store refused because settings.json exists
    but cannot be read answers 500 with a clear reason; the file is kept."""
    from agent_os.daemon_v2.settings_store import SettingsUnreadableError

    try:
        yield
    except SettingsUnreadableError as exc:
        raise HTTPException(status_code=500, detail={
            "code": "settings_unreadable", "message": str(exc)})


@router.put("/settings")
async def update_settings(req: UpdateSettingsRequest):
    await _legacy_key_gate(req)
    refused: list[OSError] = []
    with _settings_write():
        _apply_legacy_llm_fields(req)
        _settings_store.mutate(lambda current: _apply_settings_fields(req, current, refused))

    # Most keys arrive here, not through PUT /settings/api-key — this is the
    # write the provider dropdown uses — and this path emitted nothing, so
    # `key_set` under-counted. Emitted after the update so a request that sets
    # provider and key together reports the provider the key belongs to.
    if req.llm_api_key is not None:
        card = _settings_store.default_card()
        telemetry.emit("key_set",
                       {"provider": card.provider if card else "custom"})
        telemetry.latch("key_set")
    if req.setup_api_key_skipped:
        # Spec 138: the wizard's "Skip for now" on the Orbital-agent key step.
        telemetry.latch("key_skipped")

    if refused:
        raise refused[0]  # everything else in the request is stored
    return await asyncio.to_thread(_settings_store.get_masked)


def _replace_user_file(path: str, content: str, refused: list[OSError]) -> None:
    """Write a user-owned file whole, unless it exists and cannot be read:
    the user was not shown its text, so the save must not replace it. Line
    endings are written as they are in ``content``, on Windows too."""
    try:
        read_user_file(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(content)
    except OSError as exc:
        refused.append(exc)


def _apply_settings_fields(req: UpdateSettingsRequest, current,
                           refused: list[OSError]) -> None:
    """The plain-settings half of ``PUT /settings``, applied to ``current``
    inside the store's read-modify-write (``SettingsStore.mutate``). A user
    file that could not be saved adds its error to ``refused``."""
    if req.llm_fallback_models is not None:
        from agent_os.daemon_v2.settings_store import FallbackModelConfig
        current.llm.fallback_models = [
            FallbackModelConfig(**fb) for fb in req.llm_fallback_models
            if isinstance(fb, dict) and fb.get("card_id")
        ]
    if req.scratch_workspace is not None:
        current.scratch_workspace = req.scratch_workspace
    if req.user_preferences_path is not None:
        current.user_preferences_path = req.user_preferences_path
    if req.user_memory_path is not None:
        current.user_memory_path = req.user_memory_path
    if req.user_memory_enabled is not None:
        current.user_memory_enabled = req.user_memory_enabled
    if req.telemetry_enabled is not None:
        current.telemetry_enabled = req.telemetry_enabled
    if req.setup_api_key_skipped is not None:
        current.setup_api_key_skipped = req.setup_api_key_skipped
    if req.sub_agents_hidden is not None:
        current.sub_agents_hidden = sorted(
            {h.strip() for h in req.sub_agents_hidden if isinstance(h, str) and h.strip()})

    # Write user preferences content to file
    from agent_os.daemon_v2.settings_store import (
        read_rules_file, resolve_preferences_path,
    )
    prefs_path = resolve_preferences_path(current)
    preferences = req.user_preferences_content
    if req.copy_rules_from and not (read_text_lenient(prefs_path) or "").strip():
        preferences = read_rules_file(req.copy_rules_from)[1] or None
    if preferences is not None:
        current.user_preferences_path = prefs_path
        _replace_user_file(prefs_path, preferences, refused)

    # Write user memory content to file (spec 073). Full overwrite — the
    # Settings textarea IS the edit/prune surface. This is a SEPARATE file
    # from user_preferences.md precisely so the prefs overwrite above can
    # never clobber agent-filed facts (D2).
    if req.user_memory_content is not None:
        memory_path = current.user_memory_path
        if not memory_path:
            memory_path = os.path.join(os.path.expanduser("~"), "orbital", "user_memory.md")
            current.user_memory_path = memory_path
        _replace_user_file(memory_path, req.user_memory_content, refused)


class UiLanguageRequest(BaseModel):
    ui_language: str | None = None
    ui_languages: list[str] | None = None


@router.put("/settings/ui-language")
async def set_ui_language(req: UiLanguageRequest):
    """The app reports its interface language and the device's preferred
    languages, on load and on every language change. Onboarding prompts hand
    them to the agent (``onboarding.user_language``). Junk tags are dropped;
    the file is written only on a change."""
    from agent_os.onboarding.user_language import clean_tag, clean_tags

    ui = clean_tag(req.ui_language) if req.ui_language is not None else None
    langs = clean_tags(req.ui_languages) if req.ui_languages is not None else None

    def apply(current) -> bool:
        changed = False
        if ui is not None and ui != current.ui_language:
            current.ui_language = ui
            changed = True
        if langs is not None and langs != current.ui_languages:
            current.ui_languages = langs
            changed = True
        return changed

    # Read, change and write as ONE locked step, off the loop. Every page
    # load sends this, so several devices loading together race here — the
    # 2026-11-16 settings wipe.
    with _settings_write():
        current = await asyncio.to_thread(_settings_store.mutate, apply)
    # Spec 216: a changed interface language goes into today's telemetry
    # (a repeat report of the same language records nothing).
    await asyncio.to_thread(telemetry.record_environment)
    return {"ui_language": current.ui_language, "ui_languages": current.ui_languages}


@router.put("/settings/api-key")
async def set_api_key(req: SetApiKeyRequest):
    """Set the DEFAULT card's key (§3.8 shim, one release).

    A card is created first when there is none, so the wizard can paste a key
    before it has picked a provider and model.
    """
    if _credential_store is None:
        raise HTTPException(status_code=501, detail="Credential store not available")
    from agent_os.daemon_v2.credential_store import _ENV_VAR

    stored = None
    if not os.environ.get(_ENV_VAR):
        # Same rule as a card: the default card with this key must pass its
        # test before the key is stored (a default with no model cannot).
        stored = _default_card_or_blank()
        await _store_only_if_passed(stored, req.api_key)
    try:
        result = _credential_store.set_api_key(req.api_key)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    card = _settings_store.default_card()
    if stored is not None and result.get("card_id"):
        _settings_store.record_card_health(result["card_id"], verified=True)
    telemetry.emit("key_set",
                   {"provider": card.provider if card else "custom"})
    telemetry.latch("key_set")
    return {**result, "card_id": result.get("card_id",
                                            card.id if card else None)}


@router.delete("/settings/api-key")
async def delete_api_key():
    """Remove the DEFAULT card's key (§3.8 shim). The card itself stays."""
    if _credential_store is None:
        raise HTTPException(status_code=501, detail="Credential store not available")
    return _credential_store.delete_api_key()


@router.get("/update-status")
async def get_update_status():
    """Current vs latest released version (notify-only update check). The
    frontend pill renders from the WS announce; this endpoint covers page
    loads that happen after the announce and the manual re-check button."""
    from agent_os import update_check
    from agent_os.api.routes.update import install_snapshot

    checker = update_check.get_checker()
    if checker is None:
        from agent_os.version import get_version

        return {"current": get_version(), "update_available": False,
                "latest": None, "url": None, "installer": None,
                "install": install_snapshot()}
    await checker.run_check()
    # ``install``: the in-app upgrade's state (agent_os/updater.py). Additive;
    # older frontends ignore it.
    return {**checker.status, "install": install_snapshot()}


@router.get("/settings/telemetry-payload")
async def get_telemetry_payload():
    """The verbatim telemetry pings for the settings viewer (spec 046 §6):
    exactly what was last transmitted and exactly what the next send would
    transmit. This transparency surface is the load-bearing trust feature
    behind the default-on consent model."""
    sender = telemetry.get_sender()
    if sender is None:
        return {"last_sent": None, "next_pending": None}
    return {
        "last_sent": sender.last_sent_payload(),
        "next_pending": sender.next_pending_payload(),
    }


@router.post("/settings/telemetry/flush")
async def flush_telemetry():
    """Send today's ping (and any rebuilt past days) now, bounded (spec 111
    A2). The desktop app calls this on its way out, before ``os._exit``, so a
    short session is counted instead of waiting for a next launch that may be
    days away. Same guards as the periodic sender: the dev daemon, CI and
    temp data dirs report ``skipped``. Never raises; never blocks past 3 s."""
    sender = telemetry.get_sender()
    if sender is None:
        return {"status": "skipped"}
    return {"status": await sender.flush_now(timeout=3.0)}


@router.get("/settings/api-key/status")
async def get_api_key_status():
    """Whether the DEFAULT card carries a key (§3.8 shim)."""
    card = _settings_store.default_card() if _settings_store else None
    if _credential_store is None:
        return {"configured": False, "source": "none",
                "card_id": card.id if card else None}
    source = _credential_store.get_source()
    return {"configured": source != "none", "source": source,
            "card_id": card.id if card else None}


# ---------------------------------------------------------------------------
# Sub-agent settings (daemon-level, global)
#
# Single write surface for managing sub-agents at the daemon level: install
# status, auth status, model/effort/permission-mode overrides, and login
# trigger. For agents that ship a credential store of their own, tokens stay
# there (``~/.claude/``, ``~/.codex/``, etc.) and never enter Orbital's
# storage. Agents with no such store (dsh) are the documented exception:
# their API key is held in a dedicated keychain service via
# ``SubAgentCredentialStore`` and written through the ``/credential`` routes
# below. Either way the raw key never appears in a response.
# ---------------------------------------------------------------------------


def _registry_manifest(slug: str):
    """The manifest for ``slug`` from the setup engine's registry, or None.

    The non-raising counterpart to ``_sub_agent_manifest``, for the status
    path — one unregistered agent must not fail the whole listing.
    """
    if _setup_engine is None:
        return None
    registry = getattr(_setup_engine, "_registry", None)
    if registry is None:
        return None
    return registry.get(slug)


def _supports_login(slug: str) -> bool:
    """Whether this sub-agent exposes an interactive login (OAuth) flow.

    True when the agent's manifest declares a credential with a non-empty
    ``setup_command`` (e.g. ``claude login`` / ``codex login``). Agents that
    only accept an API key — and therefore have no login subcommand — return
    False so the frontend can hide a Login button that would otherwise 400.
    """
    manifest = _registry_manifest(slug)
    if manifest is None:
        return False
    return any(c.setup_command for c in manifest.setup.credentials)


def _install_entry(manifest, *, installed: bool) -> dict:
    """The ``install`` block of a status entry: what the card can offer.

    ``supported`` is whether Orbital can install this agent on THIS platform —
    false for every bring-your-own agent, and for a declared one on a platform
    its manifest left out. ``state`` is derived from the completion marker, the
    live job registry, and the binary probe, never from WS state, so a client
    that reloads mid-install still lands on the right screen.
    """
    if manifest is None or _installer is None:
        return {"supported": False, "platforms": [],
                "state": "installed" if installed else "not_installed"}
    return _installer.entry_for(manifest, installed=installed)


def _desktop_app_entry(manifest) -> dict | None:
    """``{"label", "download_url"}`` for the first desktop app the manifest
    declares for this OS, or None."""
    if manifest is None:
        return None
    import platform

    from agent_os.agents.desktop_apps import download_url_for
    from agent_os.daemon_v2.models import detect_os

    current_os = detect_os()
    for app in manifest.setup.desktop_apps:
        if current_os in app.platforms:
            return {"label": app.label,
                    "download_url": download_url_for(app, current_os,
                                                     platform.machine())}
    return None


def _companion_app_entry(s) -> dict | None:
    """``{"label", "app_path", "app_version"}`` when the vendor's desktop app
    is installed but the agent's CLI is not (``setup.companion_apps``), else
    None. The app has no CLI inside, so it never makes the agent installed."""
    if s.installed or _setup_engine is None:
        return None
    lookup = getattr(_setup_engine, "companion_app", None)
    if lookup is None:
        return None
    try:
        return lookup(s.slug)
    except Exception:
        logger.warning("companion app lookup failed for %s", s.slug, exc_info=True)
        return None


def _credential_configured(cred, missing: list[str]) -> bool:
    """Whether one declared credential currently resolves to a value.

    Required credentials were already resolved by ``check_all`` — including
    the ``oauth_cli`` ones, whose probe spawns the agent's CLI — so their
    answer comes off ``missing_credentials``. Optional ones are never probed
    there (``check_credentials`` skips them outright), which means reading
    them off that list would report every unset optional credential as
    configured. Resolve those the way the spawn env does, minus the
    subprocess: the sub-agent store, then the environment.

    A required credential the agent can also do without (``agent_store``
    with ``satisfied_by``: dsh signed in to its DeepSeek account) is not
    "missing" while it is unset, so it is resolved the same direct way: the
    field says whether THIS key is held, not whether the agent is ready.
    """
    if cred.required and not (getattr(cred, "agent_store", None) or {}).get("satisfied_by"):
        return cred.key not in missing
    if getattr(cred, "agent_store", None) and agent_store_has(cred.agent_store):
        return True
    if cred.type == "oauth_cli":
        # Never spawn a CLI to answer a status read; only the required
        # oauth credentials are worth that cost, and check_all pays it.
        return False
    store = getattr(_setup_engine, "_credential_store", None)
    if store is not None and store.get(cred.key):
        return True
    return bool(os.environ.get(cred.env_var or cred.key))


def _declared_credentials(manifest, missing: list[str]) -> list[dict]:
    """Every credential the manifest declares, with its current state.

    ``missing_credentials`` alone cannot drive a credential form: it holds
    required-and-missing keys only, so an optional field never appears and a
    satisfied one vanishes, taking its rotate/remove affordance with it.
    """
    if manifest is None:
        return []
    return [
        {
            "key": c.key,
            "label": c.label,
            "type": c.type,
            "required": c.required,
            # True for the OAuth agents, whose key arrives through their own
            # CLI login rather than a form Orbital renders.
            "has_setup_command": bool(c.setup_command),
            "configured": _credential_configured(c, missing),
            # The agent's own app holds this key (DSH Desktop): the card
            # names it instead of offering a field whose value the agent
            # would ignore. None when Orbital's copy or the env is in charge.
            "stored_by": (c.agent_store.get("label") or manifest.name)
            if getattr(c, "agent_store", None) and agent_store_has(c.agent_store)
            else None,
        }
        for c in manifest.setup.credentials
    ]


def _build_sub_agent_status_entry(s) -> dict:
    """Convert an AgentSetupStatus into the wire shape this page expects."""
    config = {}
    schema = {}
    if _sub_agent_config_store is not None:
        try:
            config = _sub_agent_config_store.get(s.slug)
            schema = _sub_agent_config_store.schema_for(s.slug)
        except Exception:
            logger.warning("Failed to read sub-agent config for %s",
                           s.slug, exc_info=True)
    manifest = _registry_manifest(s.slug)
    # Spec 116 D4: an installed CLI older than the manifest's floor is not
    # ready, and the card/picker say "update" rather than "login".
    update_needed = bool(getattr(s, "update_needed", False))
    return {
        "slug": s.slug,
        "name": s.name,
        "installed": s.installed,
        "binary_path": s.binary_path,
        "version": s.version,
        # Spec 116 D4 floor, the ACP handshake verdict, an expired sign-in
        # and a vendor-refused turn all count here.
        "ready": status_ready(s),
        # Why not, when not: {"reason", "detail"} (setup_types.not_ready) —
        # the UI's short label and, behind hover, the vendor's own words.
        "not_ready": not_ready(s),
        "update_needed": update_needed,
        "min_version": getattr(s, "min_version", None),
        # A dispatch failed with an authentication error while the probe
        # still says signed in (1018 bench item 9): the card shows Login and
        # "Sign-in expired". Part of ``ready`` since 2026-11-25 (a message
        # would fail); never a dispatch gate, so a pinned send still runs and
        # a good turn clears it.
        "auth_expired": bool(getattr(s, "auth_expired", False)),
        # The locate card: the launcher the user pasted, and whether that
        # file has since disappeared (then ``installed`` is false and the
        # card names the missing file instead of offering the prompt).
        "override_path": getattr(s, "override_path", None),
        "override_missing": bool(getattr(s, "override_missing", False)),
        "supports_update": bool(manifest is not None
                                and manifest.setup.update_command),
        # The manifest's ``beta``: the UI tags the name "Beta".
        "beta": bool(getattr(manifest, "beta", False) is True),
        "dependencies_met": s.dependencies_met,
        "missing_dependencies": s.missing_dependencies,
        "credentials_configured": s.credentials_configured,
        "missing_credentials": s.missing_credentials,
        # configured | missing | unknown for an agent whose credential follows
        # its configured model's provider (Pi); None for everyone else.
        "credential_state": getattr(s, "credential_state", None),
        "credentials": _declared_credentials(manifest, s.missing_credentials),
        "supports_login": _supports_login(s.slug),
        # False hides the card's Logout: the agent has no logout command.
        "supports_logout": _logout_subcommand(manifest) is not None,
        "install": _install_entry(manifest, installed=s.installed),
        # Which copy Orbital drives — {"kind": "desktop_app", "label",
        # "app_path", "app_version"} for the CLI inside a vendor app,
        # "override" for the user's pick, "path"/"auto_detect" otherwise.
        "source": getattr(s, "source", None),
        # ACP agents: {"state": ok|failed|unknown, "detail"} — "failed" is a
        # found-but-cannot-be-driven agent, and the detail is its own words.
        "handshake": getattr(s, "handshake", None),
        # The vendor desktop app that ships this agent, with the download
        # link for this OS/arch — what "Install" points at when Orbital
        # cannot install the agent itself.
        "desktop_app": _desktop_app_entry(manifest),
        # The vendor's desktop app is installed but holds no CLI Orbital can
        # drive (Kimi Code, MiniMax Code): the card says the app was found
        # and leads with the CLI install. None once the CLI is found.
        "companion_app": _companion_app_entry(s),
        # False means the agent's turns are silent until the final answer, so
        # the UI can say that instead of showing activity it cannot back up.
        "emits_tool_activity": (
            manifest.capabilities.emits_tool_activity
            if manifest is not None else True
        ),
        "setup_actions": [
            {"action": a.action, "label": a.label, "command": a.command,
             "blocking": a.blocking}
            for a in s.setup_actions
        ],
        "config": config,
        "param_schema": schema,
        # The agent's own permission modes for the composer pill
        # (2026-12-09): {"modes": [{id, name, hint?, risky?}], "default"},
        # None for an agent without modes Orbital can name (Pi) or whose
        # list it has not seen yet (an ACP agent before its first session).
        "permission_modes": _permission_modes_entry(s, manifest),
        # Spec 212: the agent's accounts (``home`` first; one element until
        # an account is added) and whether 添加账号 is offered.
        **({"accounts": _account_rows(s.slug, s),
            "can_add_account": _can_add_account(s.slug, s)}
           if _account_spec(s.slug) is not None else {}),
    }


def _permission_modes_entry(s, manifest) -> dict | None:
    if manifest is None:
        return None
    try:
        from agent_os.agents import acp_model_lists
        from agent_os.agents.permission_modes import pill_entry
        user_default = (_sub_agent_config_store.get_mode(s.slug)
                        if _sub_agent_config_store is not None
                        and hasattr(_sub_agent_config_store, "get_mode") else None)
        remembered = acp_model_lists.lookup(s.slug, getattr(s, "binary_path", None))
        return pill_entry(manifest, user_default=user_default, remembered=remembered)
    except Exception:  # noqa: BLE001 — display data
        logger.debug("permission modes entry failed for %s", s.slug, exc_info=True)
        return None


async def _detected_binary(slug: str) -> str | None:
    """The binary the last sweep found. A probe needs it on Windows, where an
    npm-installed CLI is only a ``.cmd`` and its bare name cannot be spawned."""
    if _setup_engine is None:
        return None
    statuses = await asyncio.to_thread(
        _setup_engine.check_all, allow_stale=True, refresh_if_stale=False)
    return next((s.binary_path for s in statuses if s.slug == slug), None)


async def _codex_live_models(binary: str | None = None, *,
                             env: dict | None = None) -> list[str] | None:
    """Indirection over the cached codex model/list probe (monkeypatch seam
    for route tests). None means "list unavailable" — callers degrade to the
    static schema (free-text model entry). ``env`` (spec 212): an added
    account's ``launch_env``; its list is cached per (binary, folder)."""
    from agent_os.agent.transports.codex_models import get_codex_models_cached
    binary = binary or await _detected_binary("codex") or "codex"
    if env is None:
        return await get_codex_models_cached(binary)
    return await get_codex_models_cached(binary, env=env, folder=env.get("CODEX_HOME"))


async def _claude_live_models(binary: str | None = None, *,
                              env: dict | None = None) -> list[dict] | None:
    """Indirection over the cached claude-code model-list probe (monkeypatch
    seam for route tests): ``[{"value", "label"}]``. None means "list
    unavailable" — callers keep the static whitelist. ``env`` as above."""
    from agent_os.agent.transports.claude_models import get_claude_models_cached
    binary = binary or await _detected_binary("claude-code") or "claude"
    if env is None:
        return await get_claude_models_cached(binary)
    return await get_claude_models_cached(binary, env=env,
                                          folder=env.get("CLAUDE_CONFIG_DIR"))


async def _pi_live_models(binary: str | None = None) -> list[dict] | None:
    """Indirection over the cached pi model-list probe (monkeypatch seam for
    route tests): ``[{"value": "provider/id", "label"}]`` of the models a
    dispatch can run, or None (free-text model entry)."""
    from agent_os.agent.transports.pi_models import get_pi_models_cached, probe_inputs
    if _setup_engine is None:
        return None
    inputs = await asyncio.to_thread(probe_inputs, _setup_engine, "pi")
    if inputs is None:
        return None
    return await get_pi_models_cached(inputs)


async def _augment_pi_live_models(entries: list[dict]) -> list[dict]:
    """Pi's model dropdown is pi's own ``get_available_models`` answer in the
    environment a dispatch gets. No answer keeps the free-text field; a
    saved value the list does not offer stays visible."""
    for entry in entries:
        if entry.get("slug") != "pi" or not entry.get("installed"):
            continue
        model_schema = (entry.get("param_schema") or {}).get("model")
        if model_schema is None:
            continue
        models = await _pi_live_models(entry.get("binary_path"))
        if not models:
            continue
        allowed = [m["value"] for m in models]
        labels = {m["value"]: m["label"] for m in models}
        saved = (entry.get("config") or {}).get("model")
        if saved and saved not in allowed:
            allowed.append(saved)
            labels[saved] = saved
        model_schema["allowed"] = allowed
        model_schema["labels"] = labels
    return entries


async def _augment_claude_live_models(entries: list[dict]) -> list[dict]:
    """Replace the claude-code model whitelist with the CLI's LIVE account
    list (initialize → models[]), so a new model generation shows up without
    a code change. A saved value the live list no longer offers is appended,
    so the dropdown still shows what is actually configured. Probe failure
    leaves the static whitelist."""
    for entry in entries:
        if entry.get("slug") != "claude-code":
            continue
        model_schema = (entry.get("param_schema") or {}).get("model")
        if model_schema is None:
            continue
        models = await _claude_live_models(entry.get("binary_path"))
        if models:
            allowed = [m["value"] for m in models]
            saved = (entry.get("config") or {}).get("model")
            if saved and saved not in allowed:
                allowed.append(saved)
            model_schema["allowed"] = allowed
            # Additive: the CLI's display names ("Opus 5.5") for the dropdown;
            # older frontends ignore it and show the raw values. A saved value
            # the live list dropped gets a derived name: no raw ids anywhere.
            from agent_os.daemon_v2.sub_agent_config_store import claude_model_label
            labels = {m["value"]: m["label"] for m in models}
            for value in allowed:
                labels.setdefault(value, claude_model_label(value))
            model_schema["labels"] = labels
    return entries


# Spec 136 C: how long a Settings read waits for the live model lists. A
# cached list answers within a loop tick or two; a cold probe (a CLI start,
# 0.3-3 s) keeps running after the reply and announces its list with
# ``sub_agents.updated`` when it lands.
LIVE_MODEL_WAIT_S = 0.15
SUB_AGENTS_UPDATED = "sub_agents.updated"
# The last late model answer announced per augmenter: a refetch that misses
# the budget again with the same answer must not announce again (the page
# refetches on the event — announcing every time would loop).
_late_model_digests: dict[str, str] = {}
_late_model_tasks: set[asyncio.Task] = set()
# The last live schemas each augmenter produced, per agent slug. A read that
# misses the budget serves these instead of the static list, so a menu opened
# after the probe cache expired shows "Opus 5.5", not `opus`, while the probe
# runs again (Windows smoke 2026-11-03, decision 4). Keyed by the binary the
# list came from as well: after the copy Orbital drives changes (a newer
# desktop app, the locate card), the old copy's list is never served.
_last_live_schemas: dict[str, dict[tuple[str, str], dict]] = {}


def _live_key(entry: dict) -> tuple[str, str]:
    return (entry.get("slug", ""), entry.get("binary_path") or "")


def _model_schemas(entries: list[dict]) -> str:
    payload = json.dumps([(e.get("slug"), e.get("param_schema")) for e in entries],
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _broadcast_sub_agents_updated(reason: str) -> None:
    if _ws_manager is not None:
        _ws_manager.broadcast_global({"type": SUB_AGENTS_UPDATED, "reason": reason})


async def _augment_live_models(entries: list[dict], *,
                               wait: float = LIVE_MODEL_WAIT_S) -> list[dict]:
    """Every live model list at once (they used to run one after another),
    each against its own copy of the entries. Those that answer within
    ``wait`` are merged into this reply; the rest finish in the background
    and announce themselves when their list changes what the page shows."""
    augmenters = (("codex", _augment_codex_live_models),
                  ("claude-code", _augment_claude_live_models),
                  ("pi", _augment_pi_live_models),
                  ("acp", _augment_acp_live_models),
                  ("acp-seen", _augment_acp_seen_models))
    original = copy.deepcopy(entries)
    jobs = []
    held = getattr(_setup_engine, "status_held", None)
    for name, augment in augmenters:
        if callable(held) and held(name) is True:
            # Being updated (spec 232): its CLI is not started for a list.
            _serve_last_live(name, entries)
            continue
        mine = copy.deepcopy(original)
        jobs.append((name, mine, _model_schemas(mine),
                     asyncio.ensure_future(augment(mine))))
    await asyncio.wait([task for *_rest, task in jobs], timeout=wait)
    for name, mine, before, task in jobs:
        if not task.done():
            _serve_last_live(name, entries)
            _finish_late(name, mine, original, before, task)
            continue
        if task.cancelled() or task.exception() is not None:
            if not task.cancelled():
                logger.warning("live model list failed (%s)", name,
                               exc_info=task.exception())
            continue
        # Each augmenter changes its own agents' schemas only.
        _merge_live(name, entries, original, mine)
        _late_model_digests[name] = _model_schemas(mine)
    return entries


def _merge_live(name: str, entries: list[dict], original: list[dict],
                mine: list[dict]) -> None:
    """Copy the schemas augmenter ``name`` changed into ``entries`` and
    remember them for a later read that misses the budget."""
    for entry, untouched, augmented in zip(entries, original, mine):
        if augmented.get("param_schema") != untouched.get("param_schema"):
            entry["param_schema"] = augmented.get("param_schema")
            _last_live_schemas.setdefault(name, {})[_live_key(entry)] = (
                copy.deepcopy(augmented.get("param_schema")))


def _serve_last_live(name: str, entries: list[dict]) -> None:
    """While augmenter ``name`` is still probing, serve the schemas it
    produced last time. A model saved since then stays listed."""
    for entry in entries:
        remembered = _last_live_schemas.get(name, {}).get(_live_key(entry))
        if remembered is None:
            continue
        schema = copy.deepcopy(remembered)
        for param, param_schema in schema.items():
            allowed = param_schema.get("allowed") if isinstance(param_schema, dict) else None
            saved = (entry.get("config") or {}).get(param)
            if isinstance(allowed, list) and saved and saved not in allowed:
                allowed.append(saved)
                labels = param_schema.get("labels")
                if isinstance(labels, dict) and entry.get("slug") == "claude-code":
                    from agent_os.daemon_v2.sub_agent_config_store import claude_model_label
                    labels.setdefault(saved, claude_model_label(saved))
                elif isinstance(labels, dict):
                    labels.setdefault(saved, saved)
        entry["param_schema"] = schema


def _finish_late(name: str, mine: list[dict], original: list[dict], before: str,
                 task: asyncio.Task) -> None:
    _late_model_tasks.add(task)

    def _done(t: asyncio.Task) -> None:
        _late_model_tasks.discard(t)
        if t.cancelled() or t.exception() is not None:
            return
        after = _model_schemas(mine)
        if after == before:
            return
        # Remember only the agents this augmenter changed.
        for untouched, augmented in zip(original, mine):
            if augmented.get("param_schema") != untouched.get("param_schema"):
                _last_live_schemas.setdefault(name, {})[_live_key(augmented)] = (
                    copy.deepcopy(augmented.get("param_schema")))
        if _late_model_digests.get(name) == after:
            return
        _late_model_digests[name] = after
        _broadcast_sub_agents_updated("models")

    task.add_done_callback(_done)


def start_sub_agent_status_updates(engine, ws_manager, *, warm_after: float = 0.0) -> None:
    """Spec 136 A.2/A.3, at daemon start (on the event loop): a sweep that
    changes the agents' status is announced to every client as
    ``sub_agents.updated``, and the first sweep starts in the background, so
    the first Settings open finds a result.

    ``warm_after`` holds that sweep back so it does not compete with the boot
    the window is waiting on; a Settings read before then sweeps on its own,
    and the held-back sweep is then skipped."""
    loop = asyncio.get_running_loop()

    def _on_change(_results) -> None:
        # From the sweeping thread; broadcast_global is loop-only.
        loop.call_soon_threadsafe(ws_manager.broadcast_global,
                                  {"type": SUB_AGENTS_UPDATED, "reason": "status"})

    # Spec 232: look for newer versions once that first sweep is in.
    loop.call_later(warm_after, _look_for_updates)
    set_listener = getattr(engine, "set_status_listener", None)
    if callable(set_listener):
        set_listener(_on_change)
    warm = getattr(engine, "warm", None)
    if not callable(warm):
        return
    if warm_after <= 0:
        warm()
        return

    def _warm_unless_swept() -> None:
        if getattr(engine, "_check_all_cache", None) is None:
            warm()

    loop.call_later(warm_after, _warm_unless_swept)


def _refresh_agent_sync(slug: str):
    """Spec 136 A.5: re-probe the one agent a change touched into the
    cached sweep (an engine without it drops the sweep, as before)."""
    refresh = getattr(_setup_engine, "refresh_agent", None)
    if callable(refresh):
        try:
            return refresh(slug)
        except Exception:  # noqa: BLE001 — fall back to dropping the sweep
            logger.warning("re-probe of %s failed; dropping the sweep", slug,
                           exc_info=True)
    if _setup_engine is not None and hasattr(_setup_engine, "invalidate_cache"):
        _setup_engine.invalidate_cache()
    return None


async def _refresh_agent(slug: str) -> None:
    await asyncio.to_thread(_refresh_agent_sync, slug)


def _model_provider_slugs() -> list[str]:
    """Agents whose credential follows the configured model's provider (Pi):
    a saved card or model setting changes their state without a probe of
    their own."""
    registry = getattr(_setup_engine, "_registry", None)
    if registry is None:
        return []
    return [m.slug for m in registry.list_all()
            if any(c.type == "model_provider" for c in m.setup.credentials)]


def _refresh_agents_in_background(slugs: list[str]) -> None:
    """Re-probe ``slugs`` on a daemon thread; the result reaches open
    Settings screens through ``sub_agents.updated``. For saves whose reply
    must not wait on another agent's probe (cards, model settings)."""
    if not slugs or not callable(getattr(_setup_engine, "refresh_agent", None)):
        return

    def _run() -> None:
        for slug in slugs:
            _refresh_agent_sync(slug)

    threading.Thread(target=_run, name="sub-agent-reprobe", daemon=True).start()


def _is_acp_agent(slug: str) -> bool:
    manifest = _registry_manifest(slug)
    return bool(manifest is not None
                and getattr(manifest.runtime, "transport", "") == "acp-sdk")


def _offers_live_acp_models(slug: str) -> bool:
    """An ACP agent configured through a rendered file (dsh): its model
    setting is ``provider/model`` and its own ``session/new`` lists them.
    The only ACP agent Orbital starts just to read its list: the probe runs
    against a scratch store, so no session lands in the user's."""
    manifest = _registry_manifest(slug)
    return bool(manifest is not None
                and getattr(manifest.runtime, "transport", "") == "acp-sdk"
                and manifest.runtime.config_template)


async def _acp_live_options(slug: str) -> dict | None:
    """Indirection over the cached live probe (monkeypatch seam for route
    tests): ``{"models": [{"value": "provider/model", "label"}],
    "efforts": [{"value", "label"}]}`` or None. dsh only."""
    from agent_os.agents.acp_models import live_options
    if _setup_engine is None:
        return None
    return await asyncio.to_thread(live_options, _setup_engine, slug)


def _apply_acp_options(entry: dict, live: dict) -> None:
    """Model: what the agent offers. Effort: what it offers for the model it
    runs. A saved value no longer offered stays visible either way."""
    schema = entry.get("param_schema") or {}
    for param, choices in (("model", live.get("models")), ("effort", live.get("efforts"))):
        param_schema = schema.get(param)
        if param_schema is None or not choices:
            continue
        allowed = [c["value"] for c in choices]
        saved = (entry.get("config") or {}).get(param)
        if saved and saved not in allowed:
            allowed.append(saved)
        param_schema["allowed"] = allowed
        param_schema["labels"] = {c["value"]: c["label"] for c in choices}


async def _augment_acp_live_models(entries: list[dict]) -> list[dict]:
    """dsh's model dropdown is dsh's own list: the providers that work in
    the user's setup (DSH Desktop's, mirrored into the spawn), grouped by
    provider. Probe failure, or an agent not installed, keeps the static
    fallback. A saved value the list no longer offers stays visible."""
    for entry in entries:
        if not entry.get("installed") or not _offers_live_acp_models(entry.get("slug", "")):
            continue
        live = await _acp_live_options(entry["slug"])
        if live:
            _apply_acp_options(entry, live)
    return entries


async def _augment_acp_seen_models(entries: list[dict]) -> list[dict]:
    """Every other ACP agent (Cursor, Kimi Code, MiniMax Code, …): the list
    its last real session advertised (``acp_model_lists``). Never a process,
    never a session; nothing seen yet keeps the free-text field."""
    from agent_os.agents import acp_model_lists
    for entry in entries:
        slug = entry.get("slug", "")
        if (not entry.get("installed") or not _is_acp_agent(slug)
                or _offers_live_acp_models(slug)):
            continue
        seen = acp_model_lists.lookup(slug, entry.get("binary_path"))
        if seen:
            _apply_acp_options(entry, seen)
    return entries


def _acp_slug_for_binary(binary: str) -> str | None:
    """The acp-sdk agent whose resolved binary is ``binary`` (the transport
    knows only what it started). Cached paths only: never a version check."""
    from agent_os.agents.acp_model_lists import binary_key
    engine = _setup_engine
    registry = getattr(engine, "_registry", None)
    resolved = getattr(engine, "_resolved_paths", None)
    if registry is None or not isinstance(resolved, dict):
        return None
    target = binary_key(binary)
    for manifest in registry.list_all():
        if getattr(manifest.runtime, "transport", "") != "acp-sdk":
            continue
        path = resolved.get(manifest.slug)
        if isinstance(path, str) and path and binary_key(path) == target:
            return manifest.slug
    return None


def _install_acp_model_lists(setup_engine) -> None:
    from agent_os.agents import acp_model_lists
    data_dir = getattr(setup_engine, "data_dir", None)
    if not isinstance(data_dir, str) or not data_dir:
        acp_model_lists.install(None)
        return
    acp_model_lists.install(acp_model_lists.ACPModelListStore(
        os.path.join(data_dir, acp_model_lists.FILE_NAME),
        resolve_slug=_acp_slug_for_binary))


async def _augment_codex_live_models(entries: list[dict]) -> list[dict]:
    """Replace the codex entry's free-text model schema with the account's
    LIVE model list when available (TASK-live-model-config).

    Codex model IDs are gated per account+client — a free-text override the
    gate rejects (e.g. `gpt-5.6` from Codex desktop) 400s on every dispatch.
    The live list turns the settings field into a dropdown of models that
    actually work; probe failure leaves the static schema untouched.
    """
    for entry in entries:
        if entry.get("slug") != "codex":
            continue
        model_schema = (entry.get("param_schema") or {}).get("model")
        if model_schema is None:
            continue
        models = await _codex_live_models(entry.get("binary_path"))
        if models:
            model_schema["allowed"] = models
    return entries


@router.get("/settings/sub-agents")
async def list_sub_agent_settings(check: bool = False):
    """List all sub-agents with install status, auth status, and current config.

    Response is one entry per registered agent. Built-in agents are excluded
    because they have no installable binary and no daemon-level config.

    ``?check=1`` is the Settings agents page opening (spec 200 §5.3): the
    cached list is still returned at once, and one background sweep runs
    whose changes arrive as ``sub_agents.updated``. Every other reader of
    this route (the composer, Workbench, that page's own refetch after the
    push) leaves the flag off and starts nothing.
    """
    if _setup_engine is None:
        return []
    # Spec 136 A.1: the last sweep at once, however old. Built in the same
    # thread: the entries read the keychain for optional credentials.
    entries = await asyncio.to_thread(
        _status_entries, True, cause="settings" if check else None)
    if check:
        _look_for_updates()
        # Spec 212: the card opening probes every account of an agent that
        # has several, in the background (changes: agent.accounts_updated).
        for entry in entries:
            if len(entry.get("accounts") or []) > 1:
                probe_accounts_in_background(entry["slug"])
    return await _augment_live_models(entries)


def _status_entries(allow_stale: bool, handshake_wait: float | None = None, *,
                    cause: str | None = None) -> list[dict]:
    check_all = _setup_engine.check_all
    params = inspect.signature(check_all).parameters
    kwargs = {}
    if allow_stale:
        kwargs["allow_stale"] = True
    if handshake_wait is not None and "handshake_wait" in params:
        kwargs["handshake_wait"] = handshake_wait
    if cause is not None and "cause" in params:
        kwargs["cause"] = cause
    return [_build_sub_agent_status_entry(s)
            for s in check_all(**kwargs) if s.slug != "built-in"]


class SubAgentConfigRequest(BaseModel):
    # All fields optional; pass empty string to clear that param. Only
    # parameters listed in the sub-agent's schema are accepted; anything
    # else returns 400.
    model: str | None = None
    effort: str | None = None
    permission_mode: str | None = None
    approval_mode: str | None = None


def _request_to_params(req: SubAgentConfigRequest) -> dict[str, str]:
    """Build a {param_name: value} dict from the request fields.

    Field names map 1:1 to parameter names in the schema, except snake_case
    is converted to kebab-case (Python keyword-friendly). None values are
    skipped; empty strings clear the param.
    """
    raw = {
        "model": req.model,
        "effort": req.effort,
        "permission-mode": req.permission_mode,
        "approval-mode": req.approval_mode,
    }
    return {k: v for k, v in raw.items() if v is not None}


@router.put("/settings/sub-agents/{slug}/config")
async def put_sub_agent_config(slug: str, req: SubAgentConfigRequest):
    """Persist sub-agent CLI parameter overrides.

    Validates against the per-slug stable-parameter schema. On success,
    returns the cleaned config that was persisted.
    """
    if _sub_agent_config_store is None:
        raise HTTPException(status_code=503, detail="Sub-agent config store not available")
    from agent_os.daemon_v2.sub_agent_config_store import SubAgentConfigError
    params = _request_to_params(req)
    # Codex models are gated per account+client: a value the gate rejects
    # saves fine as free text and then 400s on EVERY dispatch (invisibly, if
    # the management turn is mid-flight). Fail at save time instead, with
    # the valid ids in the message. Probe unavailable → free-text fallback;
    # clearing (empty string) never consults the probe.
    codex_model = (params.get("model") or "").strip() if slug == "codex" else ""
    if codex_model:
        live = await _codex_live_models()
        if live is not None and codex_model not in live:
            raise HTTPException(status_code=400, detail=(
                f"invalid value for codex.model: '{codex_model}'. This "
                f"account's codex CLI accepts: {live}"))
    # claude-code: the account's live model list widens the static whitelist
    # (a new generation is valid before this code learns its ids). Probe
    # unavailable → the static whitelist alone still validates.
    extra_allowed = None
    claude_model = (params.get("model") or "").strip() if slug == "claude-code" else ""
    if claude_model:
        live_claude = await _claude_live_models()
        if live_claude:
            extra_allowed = {"model": [m["value"] for m in live_claude]}
    # dsh: its own live list (providers set up in DSH Desktop) widens the
    # static DeepSeek fallback, the same way.
    acp_model = (params.get("model") or "").strip() if _offers_live_acp_models(slug) else ""
    if acp_model:
        live_acp = await _acp_live_options(slug)
        if live_acp and live_acp.get("models"):
            extra_allowed = {"model": [c["value"] for c in live_acp["models"]]}
    try:
        cleaned = _sub_agent_config_store.set(slug, params,
                                              extra_allowed=extra_allowed)
    except SubAgentConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # Pi's credential state follows its configured model's provider.
    _refresh_agents_in_background([s for s in _model_provider_slugs() if s == slug])
    return {"slug": slug, "config": cleaned}


class LocateRequest(BaseModel):
    # What the agent answered to the locate prompt, or a bare path.
    answer: str = ""


def _locate_manifest(slug: str):
    if _setup_engine is None:
        raise HTTPException(status_code=503, detail="Setup engine not available")
    manifest = _registry_manifest(slug)
    if manifest is None or manifest.runtime.adapter == "built_in":
        raise HTTPException(status_code=404, detail=f"Unknown agent: {slug}")
    return manifest


def _app_launcher(slug: str, path: str) -> str | None:
    """The agent CLI inside a picked desktop app (``/Applications/DeepSeek
    Harness.app`` → its ``runtime/cli/bin/dsh``), per the manifest's
    ``desktop_apps`` layout; None for anything else."""
    from agent_os.agents.desktop_apps import launcher_inside
    from agent_os.daemon_v2.models import detect_os

    manifest = _registry_manifest(slug)
    if manifest is None or not manifest.setup.desktop_apps:
        return None
    return launcher_inside(manifest.setup.desktop_apps, detect_os(), path)


def _locate_test(slug: str, answer: str) -> dict:
    """Parse the pasted answer and run the agent's version check with it.
    Every failure is ``{"ok": False, "error": <text for the card>}``."""
    from agent_os.agents.locate_answer import LocateAnswerError, parse_locate_answer
    try:
        parsed = parse_locate_answer(answer)
    except LocateAnswerError as exc:
        return {"ok": False, "error": str(exc)}
    binary = _app_launcher(slug, parsed.command) or parsed.command
    result = _setup_engine.test_override(
        slug, binary, path_prepend=list(parsed.path_prepend))
    result.update({
        "binary": binary,
        "target": parsed.target,
        "path_prepend": list(parsed.path_prepend),
        "env_names": list(parsed.env_names),
    })
    return result


def _fresh_sub_agent_entry(slug: str) -> dict:
    """The listing entry for ``slug`` after a detection change — re-probed
    into the cached sweep, so the list the card refetches agrees."""
    _setup_engine.invalidate_resolved_path(slug)
    status = _refresh_agent_sync(slug)
    if status is None:
        status = _setup_engine.check_agent(slug)
    return _build_sub_agent_status_entry(status)


@router.get("/settings/sub-agents/{slug}/locate-prompt")
async def get_sub_agent_locate_prompt(slug: str):
    """The text the locate card copies: a prompt the user pastes into the
    agent so it reports its own executable, PATH needs and env names."""
    from agent_os.agents.locate_answer import locate_prompt
    manifest = _locate_manifest(slug)
    return {"slug": slug, "prompt": locate_prompt(manifest.name)}


@router.post("/settings/sub-agents/{slug}/locate/test")
async def test_sub_agent_locate(slug: str, req: LocateRequest):
    """Parse the pasted answer and run the version check against it. 200
    either way: the card shows ``version_output`` or ``error`` verbatim."""
    _locate_manifest(slug)
    return await asyncio.to_thread(_locate_test, slug, req.answer)


@router.put("/settings/sub-agents/{slug}/locate")
async def put_sub_agent_locate(slug: str, req: LocateRequest):
    """Save the pasted location. The check is re-run on the exact inputs
    first (the card-save rule): a failing check is a 400, nothing is stored."""
    manifest = _locate_manifest(slug)
    if _sub_agent_config_store is None:
        raise HTTPException(status_code=503, detail="Sub-agent config store not available")
    from agent_os.daemon_v2.sub_agent_config_store import (
        SubAgentConfigError, SubAgentConfigStore,
    )
    result = await asyncio.to_thread(_locate_test, slug, req.answer)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error") or "Test failed")
    try:
        _sub_agent_config_store.set_override(
            slug, binary=result["binary"], path_prepend=result["path_prepend"],
            env={name: "" for name in result["env_names"]},
            # An agent whose own Windows launcher is an npm .cmd (dsh) may be
            # pointed at a hand-installed .cmd too; Test already accepted it.
            allow_shim=SubAgentConfigStore.manifest_launches_via_shim(manifest))
    except SubAgentConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return await asyncio.to_thread(_fresh_sub_agent_entry, slug)


@router.delete("/settings/sub-agents/{slug}/locate")
async def delete_sub_agent_locate(slug: str):
    """Forget the user-chosen location; detection runs on its own again."""
    _locate_manifest(slug)
    if _sub_agent_config_store is None:
        raise HTTPException(status_code=503, detail="Sub-agent config store not available")
    _sub_agent_config_store.clear_override(slug)
    return await asyncio.to_thread(_fresh_sub_agent_entry, slug)


def _forget_quota(slug: str, account: str = "home") -> None:
    """Spec 099: drop the account's persisted subscription quota after a
    sign-in change — the snapshot belongs to the old sign-in. Spec 212: per
    account (only that account's key is cleared)."""
    from agent_os.daemon_v2.agent_accounts import quota_key
    from agent_os.daemon_v2.quota_store import get_quota_store
    store = get_quota_store()
    if store is not None:
        store.clear(quota_key(slug, account))


@router.post("/settings/sub-agents/focus-check")
async def focus_check_sub_agents():
    """The app window came back from being away (1202): ask for an agent
    check. The engine starts at most one background sweep per
    ``FOCUS_RECHECK_MIN_INTERVAL_SECONDS`` however many windows ask; what it
    changes arrives as ``sub_agents.updated``. Answers at once."""
    if _agent_updates is not None:
        _agent_updates.look_on_focus()
    check = getattr(_setup_engine, "check_on_focus", None)
    if not callable(check):
        return {"started": False}
    return {"started": bool(check())}


@router.post("/settings/sub-agents/refresh")
async def refresh_sub_agent_status():
    """Invalidate the SetupEngine cache and return fresh status."""
    if _setup_engine is None:
        return []
    # Spec 115 D2: PATH was a launch-time snapshot, so a CLI installed into a
    # directory that was not on PATH then stayed invisible until relaunch.
    # Re-run the shell PATH capture first. One or two shell spawns per manual
    # Refresh — a user click, not a hot path. Imported here so tests can
    # patch the source module.
    from agent_os.platform.shell_path import merge_shell_path_into_environ
    await asyncio.to_thread(merge_shell_path_into_environ)
    if hasattr(_setup_engine, "invalidate_cache"):
        _setup_engine.invalidate_cache()
    # Spec 115 §7: resolve_binary caches hits for the daemon lifetime, so a
    # binary that moved (claude-code's self-update) kept its dead path across
    # Refresh. Forget every slug's hit; the probe below re-resolves.
    registry = getattr(_setup_engine, "_registry", None)
    if registry is not None and hasattr(_setup_engine, "invalidate_resolved_path"):
        for manifest in registry.list_all():
            _setup_engine.invalidate_resolved_path(manifest.slug)
    # A verdict is kept until the binary changes; Refresh asks again anyway
    # (a key or a network problem fixed since the last ask).
    if hasattr(_setup_engine, "forget_handshakes"):
        _setup_engine.forget_handshakes()
    # A refused turn (a region refusal) is invisible to every probe; the
    # user pressing Check again is the signal something changed (a VPN).
    # The next turn re-learns it if not.
    if hasattr(_setup_engine, "forget_refusals"):
        _setup_engine.forget_refusals()
    # Likewise a sign-in seen to have expired: the user may have signed in
    # from a terminal, which no probe of most agents can see.
    if hasattr(_setup_engine, "forget_auth_failures"):
        _setup_engine.forget_auth_failures()
    # Spec 136 B.3: version answers are cached by binary identity; a CLI
    # rewritten in place with the same mtime and size is caught here.
    if hasattr(_setup_engine, "forget_versions"):
        _setup_engine.forget_versions()
    # User-triggered refresh wants CURRENT state — drop the codex model/list
    # cache too so a just-fixed install / new model generation shows up.
    from agent_os.agent.transports.codex_models import clear_codex_models_cache
    from agent_os.agent.transports.claude_models import clear_claude_models_cache
    clear_codex_models_cache()
    clear_claude_models_cache()
    from agent_os.agents.acp_models import clear_acp_models_cache
    clear_acp_models_cache()
    from agent_os.agent.transports.pi_models import clear_pi_models_cache
    clear_pi_models_cache()
    # The user asked for current state: a fresh sweep, waiting for the
    # handshakes (they run in parallel, so this costs the slowest one)
    # instead of reporting them pending the way the routine sweep does.
    entries = await asyncio.to_thread(_status_entries, False, HANDSHAKE_TIMEOUT_S,
                                      cause="refresh")
    _look_for_updates()
    return await _augment_live_models(entries)


def _npm_update_command(manifest, binary: str | None) -> str | None:
    """``npm install -g <package>@latest`` for an npm layout
    ``cli_updates.install_of`` does not know (pnpm, ``~/.claude/local``), or
    None (native / unknown install, no ``npm_package``, npm not found).

    1018 bench item 5: ``claude update`` on an npm install gave up after 39 s
    with the package half-removed. npm run directly, under
    ``UPDATE_TIMEOUT_SECONDS``, finishes the reinstall instead. The npm path
    is quoted for the shell the job runs through (``C:\\Program Files\\...``).
    """
    package = getattr(manifest.setup, "npm_package", None)
    if not package or install_kind_of(binary) != "npm":
        return None
    npm = cli_updates.find_npm(binary)
    if not npm:
        return None
    return cli_updates.shell_line([npm, "install", "-g", f"{package}@latest"])


def _manual_update_command(slug: str) -> str | None:
    """The command a user can run by hand when the in-app update left them
    without the CLI, or None when the manifest names no npm package."""
    manifest = _registry_manifest(slug)
    package = getattr(getattr(manifest, "setup", None), "npm_package", None)
    return f"npm install -g {package}@latest" if package else None


def _resolve_setup_command(slug: str, action: str) -> str | None:
    """Find the manifest's command string for a setup action.

    ``action`` is one of "login", "logout", "update". Looks up the matching
    credential on the agent's manifest and returns ``setup_command`` (login)
    or ``logout_command`` (not currently in manifest schema; falls back to
    deriving from binary name for known agents). "update" (spec 116 D2) is
    the manifest's ``setup.update_command`` — the CLI's own updater — with
    the same binary substitution as login.

    Returns None if the agent has no such action.
    """
    if _setup_engine is None:
        return None
    registry = getattr(_setup_engine, "_registry", None)
    if registry is None:
        return None
    manifest = registry.get(slug)
    if manifest is None:
        return None
    binary = _setup_engine.resolve_binary(manifest)
    if action == "update":
        setup = manifest.setup
        install = cli_updates.install_of(binary, setup.npm_package)
        known = _agent_updates.command_for(
            manifest, binary, install, cli_updates.release_channel(slug)) \
            if _agent_updates is not None else None
        if known:
            return known
        cmd = setup.update_command
        if not cmd:
            return None
        npm_cmd = _npm_update_command(manifest, binary)
        if npm_cmd:
            return npm_cmd
        if binary and manifest.runtime.command:
            return _setup_engine._substitute_binary(
                cmd, manifest.runtime.command, binary)
        return cmd
    if action == "login":
        # Use the manifest credential's setup_command if defined.
        for cred in manifest.setup.credentials:
            if cred.setup_command:
                cmd = cred.setup_command
                # Substitute the resolved binary path for the bare command
                if binary and manifest.runtime.command:
                    return _setup_engine._substitute_binary(
                        cmd, manifest.runtime.command, binary
                    )
                return cmd
        return None
    if action == "logout":
        subcommand = _logout_subcommand(manifest)
        if not binary or subcommand is None:
            return None
        return f"{binary} {subcommand}"
    return None


# Manifests carry no logout command, so this table is the one place that says
# which CLIs ship a non-interactive logout subcommand. The logout route runs
# it, and ``supports_logout`` on the status entry reads it, so the card never
# offers a Logout the route would refuse. Antigravity is absent: `agy` has no
# logout subcommand (its logout is an ACP method only).
_LOGOUT_SUBCOMMANDS = {
    "claude": "auth logout",
    "codex": "logout",
    "agent": "logout",
    "cursor-agent": "logout",
    "mcode": "logout",
}


def _logout_subcommand(manifest) -> str | None:
    command = getattr(getattr(manifest, "runtime", None), "command", None)
    return _LOGOUT_SUBCOMMANDS.get(command) if command else None


def _setup_input_prompt(slug: str) -> str | None:
    """The manifest's ``setup_input_prompt`` for ``slug``'s login (spec 193):
    the text of the line on which the CLI waits for a pasted value, or None
    when its login needs no input (every agent but Antigravity today)."""
    manifest = _registry_manifest(slug)
    for cred in getattr(getattr(manifest, "setup", None), "credentials", None) or []:
        prompt = getattr(cred, "setup_command", "") and getattr(
            cred, "setup_input_prompt", "")
        if isinstance(prompt, str) and prompt.strip():
            return prompt.strip()
    return None


def _redact_secrets(text: str, secrets: list[str] | None) -> str:
    """Replace every value pasted into a login (spec 193) with a marker, so a
    CLI that echoes the code never puts it in progress, the log or the job
    view."""
    for secret in secrets or []:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


class _PromptAwareLineReader:
    """Lines from a login's stdout, plus a trailing partial line once it
    holds the input prompt (spec 193): ``agy acp --login`` ends its prompt
    with "press Enter:" and no newline, so ``readline`` would wait on it
    until the idle timeout."""

    def __init__(self, stream, prompt: str) -> None:
        self._stream = stream
        self._prompt = prompt.lower()
        self._buf = b""

    async def next(self, timeout: float) -> bytes:
        """The next line (terminator kept), or b"" at end of output. Raises
        ``asyncio.TimeoutError`` after ``timeout`` seconds without output."""
        while True:
            newline = self._buf.find(b"\n")
            if newline >= 0:
                line, self._buf = self._buf[:newline + 1], self._buf[newline + 1:]
                return line
            if self._buf and self._prompt in self._buf.decode(
                    "utf-8", errors="replace").lower():
                line, self._buf = self._buf, b""
                return line
            chunk = await asyncio.wait_for(self._stream.read(4096), timeout=timeout)
            if not chunk:
                line, self._buf = self._buf, b""
                return line
            self._buf += chunk


async def _credentials_now_configured(slug: str) -> bool:
    """Re-run the manifest's credential ``check_command`` for ``slug``.

    A login process exiting 0 is necessary but not sufficient: the invalid
    ``claude login`` form parsed as a prompt and exited 0 having authenticated
    nothing (bug #64). Only the CLI's own auth-status command can settle it,
    and it is the same probe the sub-agent list renders from, so agreeing with
    it is what stops the row flipping back to signed-out a second later.

    Returns False when the answer can't be established — the caller treats
    that as *unconfirmed*, never as a failure.
    """
    if _setup_engine is None:
        return False
    registry = getattr(_setup_engine, "_registry", None)
    manifest = registry.get(slug) if registry is not None else None
    if manifest is None:
        return False
    try:
        binary = await asyncio.to_thread(_setup_engine.resolve_binary, manifest)
        configured, _missing = await asyncio.to_thread(
            _setup_engine.check_credentials, manifest, binary
        )
    except Exception:
        logger.exception("post-login credential re-check failed for %s", slug)
        return False
    return bool(configured)


_URL_QUERY_RE = re.compile(r"(https?://[^\s?#\"'<>]+)\?[^\s\"'<>]*")


def _redact_urls(text: str) -> str:
    """Drop the query string of every http(s) URL (spec 113 A3).

    ``claude auth login`` / ``codex login`` print OAuth URLs whose query
    carries ``code`` / ``state`` tokens; the local log may hold text, never a
    credential, so the URL keeps its path and loses everything after ``?``.
    """
    return _URL_QUERY_RE.sub(r"\1?…", text)


def _cli_diagnostics(slug: str) -> dict:
    """``{cli_version, install_kind}`` for ``slug`` without spawning anything
    (spec 113): the last status sweep's version, and the install kind judged
    from the resolved binary path. Both degrade to unknown/None."""
    version = None
    binary = None
    user_override = False
    if _setup_engine is not None:
        cached = getattr(_setup_engine, "cached_status", None)
        status = cached(slug) if callable(cached) else None
        if status is not None:
            version = getattr(status, "version", None)
            binary = getattr(status, "binary_path", None)
            user_override = bool(getattr(status, "override_path", None)) and binary is not None
        if binary is None:
            get_path = getattr(_setup_engine, "get_resolved_path", None)
            binary = get_path(slug) if callable(get_path) else None
    return {"cli_version": clean_version(version),
            "install_kind": install_kind_of(binary, user_override=user_override)}


def _prune_login_jobs() -> None:
    """Keep every running job plus the newest ``LOGIN_JOB_HISTORY`` finished
    ones (insertion order == start order)."""
    finished = [jid for jid, job in _login_jobs.items() if job.get("status") != "running"]
    for jid in finished[:-LOGIN_JOB_HISTORY] if len(finished) > LOGIN_JOB_HISTORY else []:
        _login_jobs.pop(jid, None)


def _login_job_view(job_id: str, job: dict) -> dict:
    """The read-only shape of one job entry (``GET .../login-jobs``): no
    command string (it carries the binary path) and no pid."""
    return {
        "job_id": job_id,
        "slug": job.get("slug"),
        "kind": job.get("kind", "login"),
        "status": job.get("status"),
        "reason": job.get("reason"),
        "return_code": job.get("return_code"),
        "timed_out": bool(job.get("timed_out")),
        "verified": job.get("verified"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "duration_ms": job.get("duration_ms"),
        "tail": list(job.get("tail") or []),
    }


async def _run_login_job(slug: str, job_id: str, command: str,
                         kind: str = "login",
                         input_prompt: str | None = None,
                         env: dict | None = None,
                         account: dict | None = None,
                         target: str | None = None) -> None:
    """Background task: run the CLI login (or update) command, broadcast progress.

    Captures stdout+stderr line by line and emits sanitised ``login.progress``
    events over WebSocket. Final ``login.complete`` or ``login.failed`` carries
    the return code; ``login.complete`` also carries ``verified``, the result
    of re-running the manifest's credential check afterwards. An unverified
    completion is deliberately NOT a failure — a slow keychain write must not
    turn a real login into a reported error — but it is reported honestly so
    the UI can say "signed in, but couldn't confirm".

    ``kind`` (spec 116 D2): ``"update"`` runs the manifest's
    ``update_command`` through this same runner. Every event carries
    ``kind`` so the card can tell the two apart; the post-run verification
    differs (D3): an update is verified when the RE-PROBED version is at or
    above the floor, and at or above ``target`` when the job names the
    version it installs (spec 232) — never by the exit code, since a
    pre-2.1.288 npm updater reports success with only the stub installed.

    Spec 113 A1/A3: every terminal emits its reason (``spawn_error`` /
    ``timeout`` / ``nonzero_exit``; ``unverified`` is its own event for a
    login and a failure for an update) with structured diagnostics, writes
    ONE daemon.log line (reason, return code, the last few output lines with
    URL queries redacted), and the job entry keeps the same for the
    login-jobs read route.

    Tokens from this flow never enter Orbital's storage — the CLI writes them
    to its own location. (Agents with no credential store of their own don't
    come through here at all; they use the ``/credential`` routes.)

    ``input_prompt`` (spec 193, the manifest's ``setup_input_prompt``): the
    CLI reads a pasted value from stdin (``agy acp --login`` wants the
    authorization code its browser page shows). Only then is stdin a pipe;
    the first output line containing the prompt emits
    ``login.input_needed`` and the ``.../input`` route writes the user's
    line to it. Every pasted value is redacted from progress, the tail and
    the log. Orbital never opens the sign-in URL itself.

    ``env`` (spec 212 §7.3): the account's ``launch_env``; None inherits the
    daemon's env (agents without an accounts section, as before).
    ``account`` (spec 212 §7.6): ``{"id", "row"}`` when the job signs in one
    account — ``row`` is the not-yet-listed row of an 添加账号, None for a
    sign-in again (``home`` included). Every event then carries
    ``account_id``; an exit 0 lists a new row (``unverified`` until the CLI
    confirms it) and ``login.complete`` carries the row as ``account``.
    """
    started = time.monotonic()
    tagged = {"account_id": account["id"]} if account else {}
    job = _login_jobs.setdefault(job_id, {"slug": slug, "status": "running"})
    job["kind"] = kind
    job.setdefault("started_at", _now_iso())
    tail: list[str] = []
    # Snapshot the CLI version / install kind NOW: the terminal paths below
    # invalidate the status cache before they report, so reading it then
    # would yield nothing. An update's terminal refreshes this from the
    # re-probed status (the version that matters is the one after).
    diagnostics = _cli_diagnostics(slug)
    telemetry.emit(f"{kind}_attempted", {"agent": slug})

    def _finish(status: str, *, reason: str | None, return_code: int | None,
                timed_out: bool = False, verified: bool | None = None,
                exc: BaseException | None = None) -> None:
        duration_ms = int((time.monotonic() - started) * 1000)
        job.update({
            "status": status, "reason": reason, "return_code": return_code,
            "timed_out": timed_out, "verified": verified,
            "finished_at": _now_iso(), "duration_ms": duration_ms,
            "tail": list(tail),
        })
        # The pipe and the pasted values live only as long as the process.
        job.pop("stdin", None)
        job.pop("secrets", None)
        job.pop("awaiting_input", None)
        _prune_login_jobs()
        logger.warning(
            "%s job %s for %s ended: status=%s reason=%s return_code=%s "
            "timed_out=%s verified=%s duration_ms=%d; last output: %r",
            kind, job_id, slug, status, reason, return_code, timed_out,
            verified, duration_ms, tail,
        )
        if reason is None:
            return
        # Telemetry (spec 113): enums + numbers only. ``unverified`` is a
        # separate, non-failure event for a login; an update that leaves the
        # CLI below the floor is a failure (116 D3).
        fields = {
            "agent": slug, "reason": reason, "exit_code": return_code,
            "duration_ms": duration_ms, "error_class": error_class_of(exc),
            # Output first; failing that the exception text; failing that
            # the reason itself (a silent timeout still reads as "timeout").
            "stderr_category": classify_stderr(
                "\n".join(tail) or (str(exc) if exc else "") or reason),
            **diagnostics,
        }
        if kind == "login" and reason == "unverified":
            telemetry.emit("login_unverified", fields)
        else:
            telemetry.emit(f"{kind}_failed", fields)

    is_update = kind == "update"
    # An update runs against a wall-clock budget (npm is silent while it
    # downloads); a login against an idle timeout (the user is in a browser).
    deadline = started + UPDATE_TIMEOUT_SECONDS if is_update else None

    if is_update and hasattr(_setup_engine, "hold_status"):
        _setup_engine.hold_status(slug)

    def _drop_cached_detection() -> None:
        # Re-check status now that the auth state / the install may have
        # changed. This has to come before the re-check below so the list the
        # UI refetches and the verdict we broadcast read the same fresh state.
        if hasattr(_setup_engine, "release_status"):
            _setup_engine.release_status(slug)
            # By file time and size, and npm gives every version's files the
            # same time: an updated launcher can look unchanged.
            _setup_engine.forget_versions()
            from agent_os.agent.transports.claude_models import clear_claude_models_cache
            from agent_os.agent.transports.codex_models import clear_codex_models_cache
            clear_claude_models_cache()
            clear_codex_models_cache()
        elif _setup_engine is not None and hasattr(_setup_engine, "invalidate_cache"):
            invalidate_with_cause(_setup_engine, "install")
        if is_update and _setup_engine is not None \
                and hasattr(_setup_engine, "invalidate_resolved_path"):
            # The updater may have moved the binary (npm → native migration
            # into ~/.local/bin) or removed it; the next probe must find the
            # new one, or none (116 D3, 1018 bench item 5).
            _setup_engine.invalidate_resolved_path(slug)

    async def _reprobe_update():
        """Every update terminal re-probes the CLI (1018 bench item 5: a
        failed npm step can take the CLI with it). Returns
        ``(verified, cli_missing)``; a probe that could not run is neither."""
        nonlocal diagnostics
        _drop_cached_detection()
        verified, after = await _update_now_sufficient(slug, target)
        if after is None:
            return False, False
        diagnostics = {
            "cli_version": clean_version(getattr(after, "version", None)),
            "install_kind": install_kind_of(
                getattr(after, "binary_path", None),
                user_override=bool(getattr(after, "override_path", None))
                and getattr(after, "binary_path", None) is not None),
        }
        missing = not (getattr(after, "installed", False) and getattr(after, "version", None))
        return verified, missing

    def _fail(reason: str, *, return_code: int | None, timed_out: bool = False,
              exc: BaseException | None = None, cli_missing: bool = False,
              **extra) -> None:
        if cli_missing:
            reason = CLI_MISSING_AFTER_UPDATE
        _finish("failed", reason=reason, return_code=return_code,
                timed_out=timed_out, verified=False if is_update else None, exc=exc)
        manual = _manual_update_command(slug) if cli_missing else None
        job["manual_command"] = manual
        if _ws_manager is None:
            return
        event = {
            "type": "login.failed",
            "job_id": job_id,
            "slug": slug,
            "kind": kind,
            "reason": reason,
            **tagged,
            **extra,
        }
        if return_code is not None:
            event["return_code"] = return_code
        if timed_out:
            event["timed_out"] = True
        if is_update:
            event["verified"] = False
        if cli_missing:
            if manual:
                event["manual_command"] = manual
        _ws_manager.broadcast_global(event)

    wants_input = bool(input_prompt) and not is_update
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            creationflags=win_no_window_flags(),
            # Only a login that declares a prompt gets a stdin to read; every
            # other job keeps the stdin it always had.
            **({"stdin": asyncio.subprocess.PIPE} if wants_input else {}),
            **({"env": env} if env is not None else {}),
        )
    except OSError as exc:
        tail.append(_redact_urls(str(exc)))
        missing = (await _reprobe_update())[1] if is_update else False
        _fail("spawn_error", return_code=None, exc=exc, cli_missing=missing,
              error=str(exc))
        return

    job["pid"] = proc.pid
    assert proc.stdout is not None
    reader = None
    if wants_input:
        job["stdin"] = proc.stdin
        job["secrets"] = []
        reader = _PromptAwareLineReader(proc.stdout, input_prompt)
    timed_out = False
    while True:
        if deadline is not None:
            wait = deadline - time.monotonic()
            if wait <= 0:
                timed_out = True
                break
        else:
            wait = LOGIN_IDLE_TIMEOUT_SECONDS
        try:
            if reader is not None:
                raw = await reader.next(wait)
            else:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=wait)
        except asyncio.TimeoutError:
            # Login: idle too long, the user walked away mid-OAuth. Update:
            # past its budget. Kill it rather than hold the subprocess for
            # the daemon's lifetime.
            timed_out = True
            break
        if not raw:
            break
        line = _strip_terminal_escapes(raw.decode("utf-8", errors="replace"))
        line = _redact_secrets(line, job.get("secrets"))
        if line:
            tail.append(_redact_urls(line))
            del tail[:-LOGIN_JOB_TAIL_LINES]
        if _ws_manager is not None and line:
            _ws_manager.broadcast_global({
                "type": "login.progress",
                "job_id": job_id,
                "slug": slug,
                "kind": kind,
                "line": line,
                **tagged,
            })
        if (wants_input and line and not job.get("awaiting_input")
                and input_prompt.lower() in line.lower()):
            # The CLI now waits on stdin: the card shows one field for it.
            job["awaiting_input"] = True
            if _ws_manager is not None:
                _ws_manager.broadcast_global({
                    "type": "login.input_needed",
                    "job_id": job_id,
                    "slug": slug,
                    "kind": kind,
                    **tagged,
                })

    if timed_out:
        # The command runs through the shell, so the CLI is the shell's
        # child: proc.kill() alone ended only cmd.exe on Windows and left
        # `claude auth login` running (and holding the pipe open, so this
        # wait blocked until it exited on its own).
        await kill_spawned_tree(proc, label=f"{slug} {kind}")
        if is_update:
            missing = (await _reprobe_update())[1]
            error = f"update timed out after {int(UPDATE_TIMEOUT_SECONDS)}s"
        else:
            missing = False
            error = (f"{kind} timed out after "
                     f"{int(LOGIN_IDLE_TIMEOUT_SECONDS)}s with no activity")
        _fail("timeout", return_code=None, timed_out=True,
              exc=asyncio.TimeoutError(), cli_missing=missing, error=error)
        return

    rc = await proc.wait()
    job["return_code"] = rc

    if is_update:
        verified, missing = await _reprobe_update()
        if missing:
            _fail("nonzero_exit" if rc != 0 else "unverified", return_code=rc,
                  cli_missing=True)
            return
    elif _setup_engine is not None:
        # Spec 136 A.5: this agent's sign-in changed; re-probe it alone into
        # the cached sweep before the terminal event makes the UI refetch.
        await _refresh_agent(slug)

    if rc != 0:
        _fail("nonzero_exit", return_code=rc)
        if account:
            # 添加账号 that did not finish: no row, the folder stays unlisted.
            _broadcast_accounts_updated(slug)
        return

    account_view = None
    if not is_update and account and account["id"] != "home":
        verified, account_view = await _finish_account_sign_in(slug, account)
    elif not is_update:
        _forget_quota(slug)
        verified = await _credentials_now_configured(slug)
        if verified:
            _clear_auth_failure(slug)
        if account:
            _forget_home_identity(slug)
            account_view = _account_view(slug, "home")
    _finish("complete" if verified else "unverified",
            reason=None if verified else "unverified", return_code=rc,
            verified=verified)

    if _ws_manager is not None:
        _ws_manager.broadcast_global({
            "type": "login.complete",
            "job_id": job_id,
            "slug": slug,
            "kind": kind,
            "return_code": rc,
            "verified": verified,
            **tagged,
            **({"account": account_view} if account else {}),
        })
    if account or (kind == "login" and _account_spec(slug) is not None):
        # The home row changes too when today's Login route signs in.
        if not account:
            _forget_home_identity(slug)
        _broadcast_accounts_updated(slug)


def _clear_auth_failure(slug: str) -> None:
    """Drop the engine's expired-sign-in and refused-turn records for
    ``slug`` (a confirmed login or a logout: the account may have changed);
    a no-op on engines without them."""
    for name in ("clear_auth_failure", "clear_refusal"):
        clear = getattr(_setup_engine, name, None)
        if callable(clear):
            clear(slug)


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


async def _update_now_sufficient(slug: str, target: str | None = None):
    """Spec 116 D3: after ``<cli> update`` exits, re-probe the version and
    compare it with the manifest floor. Exit 0 is necessary, not sufficient
    — a 2.1.288-era npm updater reports success with only the stub in place
    (then ``--version`` fails and the agent reads as not installed). With a
    ``target``, a version still below it is a failure too.

    Returns ``(verified, status)``; ``status`` is None when no probe ran.
    """
    if _setup_engine is None or not hasattr(_setup_engine, "check_agent"):
        return False, None
    try:
        # The real engine re-checks this agent into the cached sweep, so the
        # other agents' entries stay.
        check = getattr(_setup_engine, "refresh_agent", _setup_engine.check_agent)
        status = await asyncio.to_thread(check, slug)
    except Exception:
        logger.exception("post-update version re-check failed for %s", slug)
        return False, None
    reached = target is None or (release_key(status.version) or ()) >= release_key(target)
    return bool(status.installed and status.version and reached
                and not getattr(status, "update_needed", False)), status


@router.post("/settings/sub-agents/{slug}/login")
async def trigger_sub_agent_login(slug: str):
    """Trigger the CLI's own login subprocess.

    Returns immediately with a ``job_id``; progress streams over WebSocket
    via ``login.progress`` / ``login.complete`` / ``login.failed`` events.

    Orbital does NOT capture or store the credentials this flow produces — the
    CLI writes them to its own location (``~/.claude/``, ``~/.codex/``, etc.).
    Agents that ship no such store use ``/credential`` instead, which holds the
    key in a dedicated keychain service.
    """
    # Off the loop: resolving the CLI path can probe it by subprocess
    # (spec 171 A3).
    command = await asyncio.to_thread(_resolve_setup_command, slug, "login")
    if not command:
        raise HTTPException(
            status_code=400,
            detail=(
                f"sub-agent '{slug}' does not expose a login subcommand "
                f"(set the API key via env or its own settings file)"
            ),
        )
    input_prompt = _setup_input_prompt(slug)
    # Spec 212 §7.3: the normal login signs in with the spawn's env.
    env = await asyncio.to_thread(_home_launch_env, slug)
    job_id = uuid4().hex[:12]
    _login_jobs[job_id] = {"slug": slug, "status": "running", "command": command,
                           "kind": "login", "started_at": _now_iso()}
    asyncio.create_task(_run_login_job(
        slug, job_id, command,
        **({"input_prompt": input_prompt} if input_prompt else {}),
        **({"env": env} if env is not None else {})))
    return {"job_id": job_id, "slug": slug, "status": "running"}


class LoginInputRequest(BaseModel):
    # The pasted value (an authorization code, or the URL the browser landed
    # on). A secret: never logged, never echoed back.
    value: str


@router.post("/settings/sub-agents/{slug}/login-jobs/{job_id}/input")
async def submit_login_input(slug: str, job_id: str, req: LoginInputRequest):
    """Write the user's pasted value to a running login's stdin (spec 193).

    Only a login whose manifest declares ``setup_input_prompt`` has a stdin
    to write to. The job then ends exactly as any login does (exit code,
    credential re-check, ``login.complete`` / ``login.failed``).
    """
    job = _login_jobs.get(job_id)
    if job is None or job.get("slug") != slug:
        raise HTTPException(status_code=404, detail="no such login job")
    stdin = job.get("stdin")
    if job.get("status") != "running" or stdin is None:
        raise HTTPException(status_code=409,
                            detail="this login is not waiting for input")
    value = (req.value or "").strip()
    if not value or "\n" in value or "\r" in value:
        raise HTTPException(status_code=400, detail="paste a single line")
    # Redact before writing: a CLI that echoes the line must never print it.
    job.setdefault("secrets", []).append(value)
    try:
        stdin.write((value + "\n").encode("utf-8"))
        await stdin.drain()
    except (BrokenPipeError, ConnectionResetError, RuntimeError, OSError):
        raise HTTPException(status_code=409,
                            detail="this login is not waiting for input")
    job["awaiting_input"] = False
    return {"job_id": job_id, "slug": slug, "status": "sent"}


async def _run_update_job(job: cli_updates.Job) -> dict:
    """Run one job of the update list through the login-job runner; answers
    with its entry (status, reason, output tail)."""
    entry = _login_jobs[job.job_id] = {
        "slug": job.slug, "status": "running", "command": job.command,
        "kind": "update", "started_at": _now_iso()}
    await _run_login_job(job.slug, job.job_id, job.command, kind="update",
                         target=job.target)
    return entry


def _update_not_started(job: cli_updates.Job) -> None:
    """A waiting update failed before it could run (its worker could not be
    stopped): the event that ends the Settings page's wait."""
    if _ws_manager is not None:
        _ws_manager.broadcast_global({
            "type": "login.failed", "job_id": job.job_id, "slug": job.slug,
            "kind": "update", "reason": job.reason, "verified": False})


def agent_updates() -> cli_updates.CliUpdates | None:
    """The update jobs of this daemon (spec 232), None until ``configure``."""
    return _agent_updates


def _look_for_updates() -> None:
    if _agent_updates is not None:
        _agent_updates.look()


class AgentUpdatesRequest(BaseModel):
    slugs: list[str]


@router.get("/settings/agent-updates")
async def list_agent_updates():
    """The update card's rows: newer versions of the agents the user works
    with, and the updates waiting, running or just ended. Read from memory;
    starts nothing."""
    return _agent_updates.rows() if _agent_updates is not None else []


@router.post("/settings/agent-updates/start")
async def start_agent_updates(req: AgentUpdatesRequest):
    """Update (or retry) these agents. Each waits until Orbital has no
    process of it; changes arrive as ``agent_updates.changed``."""
    if _agent_updates is None:
        return []
    _agent_updates.start(req.slugs)
    return _agent_updates.rows()


@router.post("/settings/agent-updates/dismiss")
async def dismiss_agent_updates():
    """The user closed a finished or failed run: forget its rows."""
    if _agent_updates is None:
        return []
    _agent_updates.dismiss()
    return _agent_updates.rows()


@router.post("/settings/sub-agents/{slug}/update")
async def trigger_sub_agent_update(slug: str):
    """Update one agent from its Settings card (spec 116 D2), through the
    same job list as the update card (spec 232).

    Answers at once with ``{job_id, slug, status}``: ``waiting`` while the
    agent is in use, else ``running``. Progress streams over WebSocket as
    ``login.progress`` / ``login.complete`` / ``login.failed`` with
    ``kind: "update"``; ``login.complete.verified`` is whether the re-probed
    version is the wanted one (the manifest floor when none was offered).
    400 when Orbital has no update command for this install.
    """
    # Off the loop: resolving the CLI path can probe it by subprocess
    # (spec 171 A3).
    command = await asyncio.to_thread(_resolve_setup_command, slug, "update")
    if not command or _agent_updates is None:
        raise HTTPException(
            status_code=400,
            detail=f"sub-agent '{slug}' does not expose an update command",
        )
    manifest = _registry_manifest(slug)
    job = _agent_updates.start_from_settings(
        slug, getattr(manifest, "name", None) or slug, command)
    return {"job_id": job.job_id, "slug": slug, "status": job.state}


@router.get("/settings/sub-agents/login-jobs")
async def list_login_jobs():
    """The login/update jobs this daemon has run (spec 113 A3): the running
    ones plus the last 20 finished, newest last, each with its reason,
    return code and redacted output tail. Read-only; for the "view the last
    login log" affordance and for pasting into an issue."""
    return [_login_job_view(jid, job) for jid, job in _login_jobs.items()]


@router.post("/settings/sub-agents/{slug}/install", status_code=202)
async def install_sub_agent(slug: str):
    """Install an Orbital-managed sub-agent into the daemon's data dir.

    Returns immediately with a ``job_id``; the npm run takes 30–90 s and
    streams over WebSocket as ``sub_agent_install_progress``, ending in
    ``sub_agent_install_done`` or ``sub_agent_install_failed``. A client that
    misses those events reads the same lifecycle off ``install.state`` in
    ``GET /settings/sub-agents``.

    400 when the agent is not Orbital-installable at all, or not on this
    platform; 409 when a job for the same slug is already in flight.
    """
    manifest = _sub_agent_manifest(slug)
    if _installer is None:
        raise HTTPException(status_code=503,
                            detail="Sub-agent installer not available")
    try:
        job_id = _installer.start(slug, manifest)
    except InstallInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except InstallUnsupported as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"job_id": job_id, "slug": slug, "state": "installing"}


@router.post("/settings/sub-agents/{slug}/logout")
async def trigger_sub_agent_logout(slug: str):
    """Trigger the CLI's own logout subprocess.

    Synchronous: returns the CLI's exit code and any stderr text. The CLI
    is responsible for clearing its own stored credentials. Spec 212: this
    is the normal login's sign-out (``home``), run with
    ``launch_env(slug, "home")`` for an agent with an accounts section; the
    ``home`` row stays (reading signed out), the default does not move, and
    workers are not touched — exactly as before.
    """
    # Off the loop: resolving the CLI path can probe it by subprocess
    # (spec 171 A3).
    command = await asyncio.to_thread(_resolve_setup_command, slug, "logout")
    if not command:
        raise HTTPException(
            status_code=400,
            detail=f"sub-agent '{slug}' does not expose a logout subcommand",
        )
    env = await asyncio.to_thread(_home_launch_env, slug)
    result = await _run_logout_command(command, env)

    _forget_quota(slug)
    if result.returncode == 0:
        _clear_auth_failure(slug)
    if _setup_engine is not None:
        await _refresh_agent(slug)
    if _account_spec(slug) is not None:
        _forget_home_identity(slug)
        _broadcast_accounts_updated(slug)

    return {
        "slug": slug,
        "return_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


async def _run_logout_command(command: str, env: dict | None):
    try:
        return await asyncio.to_thread(
            subprocess.run,
            command,
            shell=True,
            capture_output=True,
            text=True,
            # CLIs emit UTF-8; the Windows ANSI default crashes the decode
            # on non-ASCII output (see test_subprocess_encoding).
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=win_no_window_flags(),
            **({"env": env} if env is not None else {}),
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="logout timed out")


# ---------------------------------------------------------------------------
# Spec 212: several accounts under one agent (Claude Code, Codex)
# ---------------------------------------------------------------------------

ACCOUNTS_UPDATED = "agent.accounts_updated"
# The normal login's display identity, read without a token (Codex needs a
# short-lived app-server, so it is kept); dropped on its sign-in or out.
_home_identities: dict[str, dict] = {}
# Background probes of added accounts, one per slug at a time.
_account_probe_tasks: dict[str, asyncio.Task] = {}
# An account probed this recently is not probed again by a card/pill open.
ACCOUNT_PROBE_FRESH_S = 5.0


def _accounts_store():
    return getattr(_setup_engine, "accounts_store", None) if _setup_engine else None


def _account_spec(slug: str):
    if _setup_engine is None or _accounts_store() is None:
        return None
    spec_of = getattr(_setup_engine, "account_spec", None)
    spec = spec_of(slug) if callable(spec_of) else None
    from agent_os.agents.manifest import ManifestAccounts
    return spec if isinstance(spec, ManifestAccounts) else None


def _broadcast_accounts_updated(slug: str) -> None:
    if _ws_manager is not None:
        _ws_manager.broadcast_global({"type": ACCOUNTS_UPDATED, "agent": slug})


def _home_launch_env(slug: str) -> dict | None:
    """``launch_env(slug, "home")`` for an agent with an accounts section;
    None (inherit, as before) for every other agent."""
    if _account_spec(slug) is None:
        return None
    try:
        return _setup_engine.launch_env(slug, "home")
    except Exception:  # noqa: BLE001 — fall back to today's inherited env
        logger.warning("accounts: could not build %s's env", slug, exc_info=True)
        return None


def _forget_home_identity(slug: str) -> None:
    _home_identities.pop(slug, None)


def _home_identity(slug: str) -> dict:
    spec = _account_spec(slug)
    if spec is not None and spec.identity == "claude-config":
        from agent_os.daemon_v2.agent_accounts import claude_identity
        stdout_of = getattr(_setup_engine, "home_status_stdout", None)
        return claude_identity(stdout_of(slug) if callable(stdout_of) else None, None)
    return dict(_home_identities.get(slug) or {})


def _cached_status(slug: str):
    cached = getattr(_setup_engine, "cached_status", None) if _setup_engine else None
    return cached(slug) if callable(cached) else None


def _account_view(slug: str, account: str, status=None) -> dict:
    """One account as the Settings card reads it: ``{id, label, email,
    plan, signed_in, unverified, auth_expired, is_default}``. ``signed_in``
    is the CLI's own verdict (None = not probed yet), ``auth_expired`` a
    turn failed on it since."""
    store = _accounts_store()
    default = _setup_engine.default_account(slug) if _setup_engine else "home"
    if account == "home":
        status = status if status is not None else _cached_status(slug)
        ident = _home_identity(slug)
        signed_in = (bool(getattr(status, "credentials_configured", False))
                     if status is not None and getattr(status, "installed", False)
                     else (False if status is not None else None))
        return {"id": "home", "label": ident.get("label"), "email": ident.get("email"),
                "plan": ident.get("plan"), "signed_in": signed_in, "unverified": False,
                "auth_expired": bool(getattr(status, "auth_expired", False)),
                "is_default": default == "home"}
    row = (store.row(slug, account) if store is not None else None) or {}
    verdict = _setup_engine.account_verdict(slug, account)
    return {"id": account, "label": row.get("label"),
            "email": row.get("email"), "plan": row.get("plan"),
            "signed_in": verdict, "unverified": bool(row.get("unverified")),
            "auth_expired": bool(verdict and _setup_engine.account_expired(slug, account)),
            "is_default": default == account}


def _account_rows(slug: str, status) -> list[dict]:
    return [_account_view(slug, a, status if a == "home" else None)
            for a in _setup_engine.listed_accounts(slug)]


def _can_add_account(slug: str, status) -> bool:
    """添加账号 only once the normal login is signed in: the first sign-in is
    today's Login button, so the normal home exists before anything links
    to it."""
    return bool(_account_spec(slug) is not None and status is not None
                and getattr(status, "installed", False)
                and getattr(status, "credentials_configured", False) is True)


def _probe_accounts_sync(slug: str, *, only_unknown: bool) -> bool:
    """Probe ``slug``'s added accounts (each with its own env); True when a
    verdict or a row changed."""
    store = _accounts_store()
    engine = _setup_engine
    if store is None or engine is None:
        return False
    before = (json.dumps(store.added(slug), sort_keys=True),
              [engine.account_verdict(slug, r["id"]) for r in store.added(slug)])
    for row in store.added(slug):
        acct = row["id"]
        if only_unknown and engine.account_verdict(slug, acct) is not None:
            continue
        if engine.account_probed_recently(slug, acct, ACCOUNT_PROBE_FRESH_S):
            continue
        engine.probe_account(slug, acct)
    after = (json.dumps(store.added(slug), sort_keys=True),
             [engine.account_verdict(slug, r["id"]) for r in store.added(slug)])
    if after != before:
        patch = getattr(engine, "patch_account_facts", None)
        if callable(patch):
            patch(slug)
        return True
    return False


async def _read_home_identity(slug: str) -> bool:
    """Codex: the normal login's email through ``account/read`` (Claude's
    rides its status probe). True when it changed."""
    spec = _account_spec(slug)
    if spec is None or spec.identity != "codex-app-server" or slug in _home_identities:
        return False
    status = _cached_status(slug)
    if status is None or getattr(status, "credentials_configured", False) is not True:
        return False
    from agent_os.agent.transports.codex_transport import fetch_codex_account
    from agent_os.daemon_v2.agent_accounts import codex_identity
    env = await asyncio.to_thread(_home_launch_env, slug)
    ident = codex_identity(await fetch_codex_account(
        getattr(status, "binary_path", None) or "codex", env=env))
    _home_identities[slug] = ident
    return bool(ident.get("email"))


def probe_accounts_in_background(slug: str, *, only_unknown: bool = False) -> None:
    """Spec 212 §7.6: every account is probed when the Settings card or
    the pill opens. Runs off the request; a change arrives as
    ``agent.accounts_updated``. One in flight per agent."""
    if _account_spec(slug) is None:
        return
    task = _account_probe_tasks.get(slug)
    if task is not None and not task.done():
        return

    async def run():
        changed = await asyncio.to_thread(_probe_accounts_sync, slug,
                                          only_unknown=only_unknown)
        if not only_unknown:
            changed = await _read_home_identity(slug) or changed
        if changed:
            _broadcast_accounts_updated(slug)

    try:
        _account_probe_tasks[slug] = asyncio.get_running_loop().create_task(run())
    except RuntimeError:
        pass


def _provision_new_folder(spec, normal_home: str, folder: str) -> dict:
    """Provisioning moment (1): folder, links and first copies, before the
    sign-in starts (nothing of the account runs yet)."""
    from agent_os.daemon_v2.agent_accounts import provision
    os.makedirs(folder, exist_ok=False)
    return provision(spec, normal_home, folder, {}, refresh=True)


async def _finish_account_sign_in(slug: str, account: dict) -> tuple[bool, dict]:
    """An added account's sign-in exited 0: a new row is listed (unverified
    until the CLI confirms it; no identity matching of any kind), a sign-in
    again keeps its row and id. Then that account alone is probed."""
    store = _accounts_store()
    engine = _setup_engine
    acct = account["id"]
    if account.get("row") is not None:
        row = dict(account["row"])
        row["unverified"] = True
        await asyncio.to_thread(store.add, slug, row)
    engine.forget_account(slug, acct)
    _forget_quota(slug, acct)
    verdict = await asyncio.to_thread(engine.probe_account, slug, acct)
    patch = getattr(engine, "patch_account_facts", None)
    if callable(patch):
        await asyncio.to_thread(patch, slug)
    return verdict is True, _account_view(slug, acct)


def _account_or_404(slug: str, account_id: str) -> None:
    if _account_spec(slug) is None:
        raise HTTPException(status_code=400,
                            detail=f"sub-agent '{slug}' does not support several accounts")
    if account_id != "home" and _accounts_store().row(slug, account_id) is None:
        raise HTTPException(status_code=404, detail="no such account")


def _start_login_job(slug: str, command: str, env: dict | None, account: dict) -> str:
    input_prompt = _setup_input_prompt(slug)
    job_id = uuid4().hex[:12]
    _login_jobs[job_id] = {"slug": slug, "status": "running", "command": command,
                           "kind": "login", "started_at": _now_iso(),
                           "account_id": account["id"]}
    asyncio.create_task(_run_login_job(
        slug, job_id, command, env=env, account=account,
        **({"input_prompt": input_prompt} if input_prompt else {})))
    return job_id


@router.post("/settings/sub-agents/{slug}/accounts")
async def add_sub_agent_account(slug: str):
    """添加账号: a new folder (links + first settings copies), then today's
    login job in it with ``launch_env`` for that folder. The row exists in
    memory only until the job ends; exit 0 lists it."""
    spec = _account_spec(slug)
    if spec is None:
        raise HTTPException(status_code=400,
                            detail=f"sub-agent '{slug}' does not support several accounts")
    status = _cached_status(slug)
    if status is None:
        status = await asyncio.to_thread(_setup_engine.check_agent, slug)
    if not _can_add_account(slug, status):
        raise HTTPException(status_code=409,
                            detail="sign in with the normal login first")
    command = await asyncio.to_thread(_resolve_setup_command, slug, "login")
    if not command:
        raise HTTPException(status_code=400,
                            detail=f"sub-agent '{slug}' does not expose a login subcommand")
    store = _accounts_store()
    from agent_os.daemon_v2.agent_accounts import build_launch_env
    account_id = store.new_id(slug)
    folder = store.folder_for(slug, account_id)
    normal_home = await asyncio.to_thread(_setup_engine.normal_home, slug)
    copies = await asyncio.to_thread(_provision_new_folder, spec, normal_home, folder)
    row = {"id": account_id, "folder": folder, "email": None, "label": None,
           "plan": None, "org": None, "added_at": _now_iso_z(), "copies": copies}
    agent_env = await asyncio.to_thread(_setup_engine.agent_env, slug)
    env = build_launch_env(os.environ, agent_env, spec.home_env, folder)
    job_id = _start_login_job(slug, command, env, {"id": account_id, "row": row})
    return {"job_id": job_id, "account_id": account_id, "status": "running"}


@router.post("/settings/sub-agents/{slug}/accounts/{account_id}/login")
async def sign_in_account_again(slug: str, account_id: str):
    """登录 on a row that reads 需要登录: the same login job in THAT row's
    own folder (never a new one), whoever signs in; the row keeps its id.
    ``home`` is today's Login in the normal home."""
    _account_or_404(slug, account_id)
    command = await asyncio.to_thread(_resolve_setup_command, slug, "login")
    if not command:
        raise HTTPException(status_code=400,
                            detail=f"sub-agent '{slug}' does not expose a login subcommand")
    env = await asyncio.to_thread(_setup_engine.launch_env, slug, account_id)
    job_id = _start_login_job(slug, command, env, {"id": account_id, "row": None})
    return {"job_id": job_id, "account_id": account_id, "status": "running"}


@router.post("/settings/sub-agents/{slug}/accounts/{account_id}/default")
async def set_default_account(slug: str, account_id: str):
    _account_or_404(slug, account_id)
    await asyncio.to_thread(_accounts_store().set_default, slug, account_id)
    patch = getattr(_setup_engine, "patch_account_facts", None)
    if callable(patch):
        await asyncio.to_thread(patch, slug)
    _broadcast_accounts_updated(slug)
    return {"default": account_id}


@router.post("/settings/sub-agents/{slug}/accounts/{account_id}/logout")
async def sign_out_account(slug: str, account_id: str):
    """退出登录 on one account: the vendor's own logout with that account's
    env (Codex also revokes that folder's token at OpenAI). Exit 0 drops an
    added row (the next listed account becomes the default if it was);
    its folder stays where it is, and workers on it are not touched (their
    next message rebuilds on the session's new account). ``home`` is
    exactly today's ``/logout``."""
    _account_or_404(slug, account_id)
    if account_id == "home":
        return await trigger_sub_agent_logout(slug)
    command = await asyncio.to_thread(_resolve_setup_command, slug, "logout")
    if not command:
        raise HTTPException(status_code=400,
                            detail=f"sub-agent '{slug}' does not expose a logout subcommand")
    env = await asyncio.to_thread(_setup_engine.launch_env, slug, account_id)
    result = await _run_logout_command(command, env)
    _forget_quota(slug, account_id)
    if result.returncode == 0:
        await asyncio.to_thread(_accounts_store().remove, slug, account_id)
        _setup_engine.forget_account(slug, account_id)
    patch = getattr(_setup_engine, "patch_account_facts", None)
    if callable(patch):
        await asyncio.to_thread(patch, slug)
    _broadcast_accounts_updated(slug)
    return {
        "slug": slug,
        "return_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _now_iso_z() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SubAgentCredentialRequest(BaseModel):
    # Exactly one of ``value`` / ``use_llm_provider_key`` must be supplied.
    key: str
    value: str | None = None
    use_llm_provider_key: bool = False


def _mask_secret(value: str) -> str:
    """first4...last4 — the only form a stored key may take in a response."""
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}...{value[-4:]}"


def _sub_agent_manifest(slug: str):
    """Return the manifest for ``slug`` or raise the matching HTTPException."""
    if _setup_engine is None:
        raise HTTPException(status_code=503, detail="Setup engine not available")
    registry = getattr(_setup_engine, "_registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Agent registry not available")
    manifest = registry.get(slug)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {slug}")
    return manifest


def _validate_credential_key(manifest, key: str) -> None:
    """Reject keys the agent's manifest doesn't declare."""
    declared = [c.key for c in manifest.setup.credentials]
    if key not in declared:
        raise HTTPException(status_code=400, detail=(
            f"unknown credential '{key}' for sub-agent '{manifest.slug}'. "
            f"Declared credentials: {declared}"))


def _sub_agent_credential_store():
    """The dedicated keychain store SetupEngine resolves credentials from."""
    store = getattr(_setup_engine, "_credential_store", None)
    if store is None:
        raise HTTPException(
            status_code=503, detail="Sub-agent credential store not available")
    return store


@router.post("/settings/sub-agents/{slug}/credential")
async def set_sub_agent_credential(slug: str, req: SubAgentCredentialRequest):
    """Store one manifest-declared credential for a sub-agent.

    For agents that ship no credential store of their own. The value lands in
    a dedicated OS keychain service and is injected into the spawn env by
    SetupEngine. The response carries a mask only — never the raw key.

    ``use_llm_provider_key: true`` copies the global LLM key server-side
    instead of taking one in the body, so the client never has to hold key
    text it already can't read back.
    """
    manifest = _sub_agent_manifest(slug)
    _validate_credential_key(manifest, req.key)
    store = _sub_agent_credential_store()

    supplied = (req.value or "").strip()
    if bool(supplied) == req.use_llm_provider_key:
        raise HTTPException(status_code=400, detail=(
            "supply exactly one of 'value' (non-empty) or "
            "'use_llm_provider_key: true'"))

    if req.use_llm_provider_key:
        # Spec 082: "the global LLM key" is now the DEFAULT CARD's key, and
        # the provider that owns it is the card's — settings.llm.provider is a
        # derived, one-release compatibility field that migration drops, so
        # reading it here would report "custom" for every migrated install and
        # refuse a copy that should succeed.
        card = _settings_store.default_card() if _settings_store else None
        provider = card.provider if card is not None else "custom"
        if provider != "deepseek":
            raise HTTPException(status_code=409, detail=(
                f"the global LLM key belongs to provider '{provider}', not "
                f"deepseek — paste the key for '{slug}' directly instead"))
        supplied = (_settings_store.key_for(card.id) or "").strip()
        if not supplied:
            raise HTTPException(status_code=409,
                                detail="no global LLM API key is configured")

    try:
        store.set(req.key, supplied)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    await _refresh_agent(slug)
    _forget_quota(slug)

    return {"slug": slug, "key": req.key, "set": True,
            "masked": _mask_secret(supplied)}


@router.delete("/settings/sub-agents/{slug}/credential/{key}")
async def delete_sub_agent_credential(slug: str, key: str):
    """Remove a stored sub-agent credential from the keychain."""
    manifest = _sub_agent_manifest(slug)
    _validate_credential_key(manifest, key)
    _sub_agent_credential_store().delete(key)

    await _refresh_agent(slug)
    _forget_quota(slug)

    return {"slug": slug, "key": key, "set": False}


class SetSubAgentApiKeyRequest(BaseModel):
    api_key: str


@router.post("/settings/sub-agents/{slug}/api-key")
async def set_sub_agent_api_key(slug: str, req: SetSubAgentApiKeyRequest):
    """Hand an API key to the CLI's own ingestion command.

    For agents whose login flow is API-key based (e.g. ``codex login --with-api-key``),
    this endpoint pipes the key on stdin to the CLI so it lands in the CLI's
    expected location (e.g. ``~/.codex/auth.json``). Orbital never persists
    the key in its own storage.
    """
    if not req.api_key.strip():
        raise HTTPException(status_code=400, detail="api_key must be non-empty")

    if _setup_engine is None:
        raise HTTPException(status_code=503, detail="Setup engine not available")
    registry = getattr(_setup_engine, "_registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Agent registry not available")
    manifest = registry.get(slug)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {slug}")
    # Off the loop: a cache miss probes the CLI by subprocess (spec 171 A3).
    binary = await asyncio.to_thread(_setup_engine.resolve_binary, manifest)
    if not binary:
        raise HTTPException(status_code=400,
                            detail=f"sub-agent '{slug}' is not installed")

    # Hard-coded mapping for the known set of API-key login flows. Adding a
    # new one is a one-line addition here; we resist adding it as a manifest
    # field until there are more than two entries.
    if slug == "codex":
        argv = [binary, "login", "--with-api-key"]
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                f"sub-agent '{slug}' does not support API-key login via "
                f"this endpoint"
            ),
        )

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=win_no_window_flags(),
        )
        out, err = await asyncio.wait_for(
            proc.communicate(input=req.api_key.encode("utf-8")),
            timeout=30,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="api-key ingestion timed out")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    if _setup_engine is not None:
        await _refresh_agent(slug)
    _forget_quota(slug)

    # The third way a key gets set, and the only one that emitted nothing.
    # Gated on the CLI accepting it: a rejected key never landed anywhere, so
    # counting it would inflate `key_set` with failures. ``provider`` is the
    # agent slug here — this key belongs to the sub-agent CLI, not to the
    # global LLM provider.
    if proc.returncode == 0:
        telemetry.emit("key_set", {"provider": slug})
        telemetry.latch("key_set")

    return {
        "slug": slug,
        "return_code": proc.returncode,
        "stdout": out.decode("utf-8", errors="replace"),
        "stderr": err.decode("utf-8", errors="replace"),
    }
