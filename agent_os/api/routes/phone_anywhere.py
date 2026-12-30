# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Settings -> Phone: phone access from any network (spec 211, spec 240).

- ``GET /phone/anywhere``: the state (this computer and paired phones).
- ``POST /phone/anywhere/grant`` (this computer only): the one-time grant for
  the any-network QR, ``https://<host>/#pair=<grant>``. Asking is what turns
  access on: the call waits until a phone could really use the code (on, and
  the tunnel to the relay connected) and answers with it, or with
  ``409 {"code": "anywhere_failed", "reason": ...}``.
- ``POST /phone/anywhere/move`` (a phone paired on Wi-Fi): a one-time grant
  that moves this phone to the any-network address with one tap; redeeming it
  there ends the Wi-Fi pairing (one phone, one pairing). Never turns access
  on: refused unless it is on and the tunnel is connected.

There is no switch route: access follows paired phones, outstanding codes and People.
The logic lives in ``agent_os.relay.anywhere``.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from agent_os.api import paired_phones
from agent_os.relay.anywhere import AnywhereFailed

router = APIRouter(prefix="/api/v2")

_manager = None


def configure(manager) -> None:
    global _manager
    _manager = manager


async def phones_changed() -> None:
    """A phone was paired or removed: have the manager check the rule."""
    if _manager is not None:
        await _manager.check()


def _unavailable() -> dict:
    return {"available": False, "enabled": False, "state": "off", "reason": "not_configured",
            "detail": None, "host": None, "address": None, "relay_connected": False,
            "certificate": None, "renew_error": None, "unknown_certificate": None}


def _snapshot() -> dict:
    return _manager.snapshot() if _manager is not None else _unavailable()


def _require_computer(request: Request) -> None:
    if not paired_phones.caller_of(request).is_computer:
        raise HTTPException(status_code=403, detail={"code": "computer_only"})


def _failed(reason: str) -> HTTPException:
    return HTTPException(status_code=409, detail={"code": "anywhere_failed", "reason": reason})


def _store() -> paired_phones.PhoneStore:
    store = paired_phones.get_store()
    if store is None:
        raise HTTPException(status_code=503, detail={"code": "pairing_unavailable"})
    return store


@router.get("/phone/anywhere")
async def anywhere_state():
    return _snapshot()


@router.post("/phone/anywhere/grant")
async def anywhere_grant(request: Request):
    _require_computer(request)
    if _manager is None or not _manager.available:
        raise _failed("not_configured")
    store = _store()
    try:
        grant = await _manager.serve_code(
            lambda: store.issue_grant(kind=paired_phones.KIND_ANYWHERE))
    except AnywhereFailed as exc:
        raise _failed(exc.reason)
    return {"grant": grant, "expires_in": int(paired_phones.GRANT_TTL),
            "url": f"{_manager.address}/#pair={grant}"}


@router.post("/phone/anywhere/move")
async def anywhere_move(request: Request):
    caller = paired_phones.caller_of(request)
    if caller.kind != "phone":
        raise HTTPException(status_code=403, detail={"code": "phone_only"})
    if caller.relayed:
        raise HTTPException(status_code=409, detail={"code": "already_anywhere"})
    store = _store()
    if store.get(caller.phone_id) is None:
        # Removed after the guard let this request in: a code naming it would
        # pair it back as a new phone.
        raise HTTPException(status_code=401, detail={"code": "not_paired"})
    if _manager is None or _manager.state != "on" or not _manager.host:
        raise HTTPException(status_code=409, detail={"code": "anywhere_off"})
    if not _manager.relay_connected:
        raise _failed("relay_unreachable")
    grant = store.issue_grant(person=caller.person or paired_phones.OWNER_PERSON,
                              role=caller.role or paired_phones.ROLE_OWNER,
                              scope=caller.scope or paired_phones.SCOPE_MACHINE,
                              kind=paired_phones.KIND_ANYWHERE, replaces=caller.phone_id)
    await _manager.check()       # the code keeps access on until it is used or expires
    return {"url": f"{_manager.address}/#pair={grant}", "expires_in": int(paired_phones.GRANT_TTL)}
