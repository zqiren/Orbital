# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Settings -> Phone: "Reach this Mac from anywhere" (spec 211).

- ``GET /phone/anywhere``: the switch's state (this computer and paired phones).
- ``POST /phone/anywhere {"enabled": bool}`` (this computer only).
- ``POST /phone/anywhere/grant`` (this computer only): the one-time grant for
  the anywhere QR, ``https://<host>/#pair=<grant>``.
- ``POST /phone/anywhere/move`` (a phone paired on Wi-Fi): a one-time grant
  that moves this phone to the anywhere address with one tap; redeeming it
  there ends the Wi-Fi pairing (one phone, one pairing).

The full contract the web UI codes against is in the run folder's
``API-CONTRACT.md``; the logic lives in ``agent_os.relay.anywhere``.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from agent_os.api import paired_phones

router = APIRouter(prefix="/api/v2")

_manager = None


def configure(manager) -> None:
    global _manager
    _manager = manager


def _unavailable() -> dict:
    return {"available": False, "enabled": False, "state": "off", "reason": "not_configured",
            "detail": None, "host": None, "address": None, "relay_connected": False,
            "certificate": None, "renew_error": None, "unknown_certificate": None}


def _snapshot() -> dict:
    return _manager.snapshot() if _manager is not None else _unavailable()


def _require_computer(request: Request) -> None:
    if not paired_phones.caller_of(request).is_computer:
        raise HTTPException(status_code=403, detail={"code": "computer_only"})


def _require_on() -> None:
    if _manager is None or _manager.state != "on" or not _manager.host:
        raise HTTPException(status_code=409, detail={"code": "anywhere_off"})


def _store() -> paired_phones.PhoneStore:
    store = paired_phones.get_store()
    if store is None:
        raise HTTPException(status_code=503, detail={"code": "pairing_unavailable"})
    return store


@router.get("/phone/anywhere")
async def anywhere_state():
    return _snapshot()


class SwitchRequest(BaseModel):
    enabled: bool


@router.post("/phone/anywhere")
async def anywhere_switch(req: SwitchRequest, request: Request):
    _require_computer(request)
    if _manager is None or not _manager.available:
        raise HTTPException(status_code=409, detail={"code": "not_configured"})
    return await _manager.set_enabled(req.enabled)


@router.post("/phone/anywhere/grant")
async def anywhere_grant(request: Request):
    _require_computer(request)
    _require_on()
    grant = _store().issue_grant(kind=paired_phones.KIND_ANYWHERE)
    return {"grant": grant, "expires_in": int(paired_phones.GRANT_TTL),
            "url": f"{_manager.address}/#pair={grant}"}


@router.post("/phone/anywhere/move")
async def anywhere_move(request: Request):
    caller = paired_phones.caller_of(request)
    if caller.kind != "phone":
        raise HTTPException(status_code=403, detail={"code": "phone_only"})
    if caller.relayed:
        raise HTTPException(status_code=409, detail={"code": "already_anywhere"})
    _require_on()
    grant = _store().issue_grant(person=caller.person or paired_phones.OWNER_PERSON,
                                 role=caller.role or paired_phones.ROLE_OWNER,
                                 scope=caller.scope or paired_phones.SCOPE_MACHINE,
                                 kind=paired_phones.KIND_ANYWHERE, replaces=caller.phone_id)
    return {"url": f"{_manager.address}/#pair={grant}", "expires_in": int(paired_phones.GRANT_TTL)}
