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
  never ``Secure`` on plain http). A used, expired or unknown grant is a 410.
- ``GET /pairing/me``: who the guard says is calling (``computer`` | ``phone``).
- ``GET /pairing/devices``: name, last used, open connections; never a secret.
- ``DELETE /pairing/devices/{id}`` (this computer only): forgets the phone and
  closes its open sockets at once.
- ``POST /pairing/start`` (this computer only): the relay's pairing code, as
  before.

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

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

_relay_client = None
_ws_manager = None


def configure(relay_client, ws_manager=None):
    """Called by the app factory: the RelayClient (may be None) and the
    WebSocket manager (``pairing.changed`` tells an open Phone page)."""
    global _relay_client, _ws_manager
    _relay_client = relay_client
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


def add_paired_device(phone_id: str):
    """Record a phone paired through the relay (RelayClient, pairing.complete)."""
    store = paired_phones.get_store()
    if store is not None:
        store.add_relay_phone(phone_id)
        _changed()


def _name_from_user_agent(ua: str) -> str:
    for marker, name in (("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
                         ("Macintosh", "Mac"), ("Windows", "Windows"), ("Linux", "Linux")):
        if marker in ua:
            return name
    return ""


@router.post("/pairing/start")
async def start_pairing(request: Request):
    """Initiate relay pairing: sends pairing.create through relay, returns code."""
    _require_computer(request)
    if _relay_client is None:
        raise HTTPException(status_code=503, detail="Relay not configured")

    try:
        result = await _relay_client.send_pairing_create(timeout=30.0)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    code = result.get("code")
    if not code:
        raise HTTPException(status_code=502, detail="No pairing code received")

    return {"code": code, "relay_url": _relay_client.relay_url}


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
    record = store.take_grant(req.grant)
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
    logger.info("Paired a phone on Wi-Fi: %s (%s)", phone_id, name or "unnamed")
    _changed()
    resp = JSONResponse({"phone_id": phone_id, "name": name})
    resp.headers.append("set-cookie", paired_phones.cookie_header(value, secure))
    return resp


@router.get("/pairing/me")
async def me(request: Request):
    caller = paired_phones.caller_of(request)
    if caller.kind == "phone":
        store = paired_phones.get_store()
        phone = (store.get(caller.phone_id) if store is not None else None) or {}
        return {"caller": "phone", "phone_id": caller.phone_id, "name": phone.get("name", "")}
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
    _changed()

    if _relay_client is not None and record.get("kind") == "relay":
        try:
            await _relay_client.send_pairing_revoke(phone_id)
        except Exception:
            pass  # best-effort; local state already updated

    return {"status": "revoked", "closed_connections": closed}
