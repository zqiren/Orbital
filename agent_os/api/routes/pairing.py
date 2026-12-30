# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phone pairing (spec 210): the computer decides who is paired.

- ``POST /pairing/wifi-grant`` (this computer only): a one-time grant for the
  Wi-Fi QR, in memory, good for 5 minutes. The QR is
  ``<page protocol>//<ip>:<page port>/#pair=<grant>``; the fragment never
  reaches a server log.
- ``POST /pairing/redeem`` (anyone): uses the grant up and sets the phone's
  cookie (``HttpOnly; SameSite=Strict; Path=/``, 400 days, renewed on use,
  ``Secure`` only on the https anywhere address). A used, expired or unknown
  grant is a 410; a grant for the other address (Wi-Fi vs anywhere, spec 211)
  is a 409 ``grant_wrong_address`` and is not used up.
- ``GET /pairing/me``: who the guard says is calling (``computer`` | ``phone``,
  and for a phone ``via``: ``wifi`` | ``anywhere``).
- ``GET /pairing/devices``: name, last used, open connections; never a secret.
- ``DELETE /pairing/devices/{id}`` (this computer only): forgets the phone,
  closes its open sockets at once and discards every outstanding grant.

After a pairing and after a removal the any-network rule is checked again
(spec 240): removing the last any-network phone ends the relay connection.

Who may call what is decided in ``agent_os.api.paired_phones.permits``; the
routes repeat the computer-only check so they stay closed when mounted
without the guard.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent_os.api import paired_phones
from agent_os.api.routes import phone_anywhere

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

_ws_manager = None


def configure(_unused=None, ws_manager=None):
    """Called by the app factory: the WebSocket manager (``pairing.changed``
    tells an open Phone page). The first argument was the old relay client;
    the old relay's pairing code is gone (spec 211)."""
    global _ws_manager
    _ws_manager = ws_manager


def _store() -> paired_phones.PhoneStore:
    store = paired_phones.get_store()
    if store is None:
        raise HTTPException(status_code=503, detail={"code": "pairing_unavailable"})
    return store


def _require_computer(request: Request) -> None:
    if not paired_phones.caller_of(request).is_computer:
        raise HTTPException(status_code=403, detail={"code": "computer_only"})


def _changed() -> None:
    if _ws_manager is not None:
        try:
            _ws_manager.broadcast_global({"type": "pairing.changed"})
        except Exception:
            logger.debug("pairing.changed broadcast failed", exc_info=True)


def _name_from_user_agent(ua: str) -> str:
    for marker, name in (("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
                         ("Macintosh", "Mac"), ("Windows", "Windows"), ("Linux", "Linux")):
        if marker in ua:
            return name
    return ""


@router.post("/pairing/wifi-grant")
async def wifi_grant(request: Request):
    """A one-time grant for the Wi-Fi QR, and the address the phone opens."""
    _require_computer(request)
    from agent_os.api.routes.agents_v2 import _get_lan_ip
    ip = await asyncio.to_thread(_get_lan_ip)
    grant = _store().issue_grant()
    return {"grant": grant, "expires_in": int(paired_phones.GRANT_TTL), "ip": ip}


class RedeemRequest(BaseModel):
    grant: str


@router.post("/pairing/redeem")
async def redeem(req: RedeemRequest, request: Request):
    store = _store()
    caller = paired_phones.caller_of(request)
    try:
        record = store.take_grant(
            req.grant, paired_phones.KIND_ANYWHERE if caller.relayed else paired_phones.KIND_WIFI)
    except paired_phones.WrongAddress:
        raise HTTPException(status_code=409, detail={"code": "grant_wrong_address"})
    if record is None:
        raise HTTPException(status_code=410, detail={"code": "grant_used_or_expired"})
    secure = request.url.scheme == "https"
    if caller.kind == "phone":
        # Already paired on this browser: keep the one pairing, re-send its cookie.
        phone = store.get(caller.phone_id) or {}
        resp = JSONResponse({"phone_id": caller.phone_id, "name": phone.get("name", "")})
        resp.headers.append("set-cookie", paired_phones.cookie_header(caller.cookie, secure))
        return resp
    if caller.is_computer:
        # The computer opened its own QR: it needs no pairing.
        return {"phone_id": None, "name": ""}
    name = _name_from_user_agent(request.headers.get("user-agent", ""))
    phone_id, value = store.add_phone(record, name)
    logger.info("Paired a phone (%s): %s (%s)", record.get("kind", "wifi"), phone_id, name or "unnamed")
    try:
        await phone_anywhere.phones_changed()
    finally:
        _changed()       # the phone is paired whatever the rule check did
    resp = JSONResponse({"phone_id": phone_id, "name": name})
    resp.headers.append("set-cookie", paired_phones.cookie_header(value, secure))
    return resp


@router.get("/pairing/me")
async def me(request: Request):
    caller = paired_phones.caller_of(request)
    if caller.kind == "phone":
        store = paired_phones.get_store()
        phone = (store.get(caller.phone_id) if store is not None else None) or {}
        return {"caller": "phone", "phone_id": caller.phone_id, "name": phone.get("name", ""),
                "via": "anywhere" if caller.relayed else "wifi"}
    if caller.is_computer:
        return {"caller": "computer"}
    raise HTTPException(status_code=401, detail={"code": "not_paired"})


@router.get("/pairing/devices")
async def list_paired_devices():
    """Paired phones: name, last used, open connections. Never a secret."""
    return _store().list_public()


@router.delete("/pairing/devices/{phone_id}")
async def revoke_paired_device(phone_id: str, request: Request):
    """Remove a phone: it is refused from its next request, and its open
    chat stream and live browser view close now."""
    _require_computer(request)
    record, closed = _store().remove(phone_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Device not found")
    logger.info("Removed paired phone %s (%d open connection(s) closed)", phone_id, closed)
    try:
        await phone_anywhere.phones_changed()
    finally:
        _changed()       # the phone is removed whatever the rule check did
    return {"status": "revoked", "closed_connections": closed}
