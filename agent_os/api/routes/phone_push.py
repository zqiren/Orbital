# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phone notifications (spec 211): a paired phone hands the Mac its push
subscription; the Mac sends to it directly (``agent_os.phone_push``).

- ``GET /api/v2/phone-push``: the Mac's VAPID public key, and whether the
  calling phone is subscribed.
- ``PUT /api/v2/phone-push/subscription`` (a paired phone only): the browser's
  ``PushSubscription.toJSON()``; stored under the phone's paired-device id.
- ``DELETE /api/v2/phone-push/subscription`` (a paired phone only).

Anyone unpaired never reaches these (the spec 210 guard answers 401). Remove
on the Mac ends the subscription with the pairing.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from agent_os.api import paired_phones
from agent_os.phone_push import webpush

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

_push = None


def configure(phone_push) -> None:
    global _push
    _push = phone_push


def _sender():
    if _push is None:
        raise HTTPException(status_code=503, detail={"code": "push_unavailable"})
    return _push


def _phone_id(request: Request) -> str:
    caller = paired_phones.caller_of(request)
    if caller.kind != "phone" or not caller.phone_id:
        raise HTTPException(status_code=403, detail={"code": "phone_only"})
    return caller.phone_id


class _Keys(BaseModel):
    p256dh: str
    auth: str


class SubscriptionBody(BaseModel):
    endpoint: str
    keys: _Keys


@router.get("/phone-push")
async def push_state(request: Request):
    push = _sender()
    caller = paired_phones.caller_of(request)
    subscribed = bool(caller.kind == "phone" and caller.phone_id
                      and push.subscriptions.get(caller.phone_id))
    return {"vapid_key": push.vapid.public_key_b64u, "subscribed": subscribed}


@router.put("/phone-push/subscription")
async def subscribe(body: SubscriptionBody, request: Request):
    push = _sender()
    phone_id = _phone_id(request)
    if not push.endpoint_allowed(body.endpoint):
        raise HTTPException(status_code=400, detail={"code": "endpoint_not_allowed"})
    try:
        p256dh = webpush.b64u_decode(body.keys.p256dh)
        auth = webpush.b64u_decode(body.keys.auth)
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail={"code": "bad_keys"})
    if len(p256dh) != 65 or p256dh[0] != 4 or len(auth) != 16:
        raise HTTPException(status_code=400, detail={"code": "bad_keys"})
    push.subscriptions.put(phone_id, body.model_dump())
    logger.info("phone_push: %s subscribed", phone_id)
    return {"subscribed": True}


@router.delete("/phone-push/subscription")
async def unsubscribe(request: Request):
    push = _sender()
    phone_id = _phone_id(request)
    push.subscriptions.remove(phone_id)
    return {"subscribed": False}
