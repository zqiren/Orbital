# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Mac buzzes its paired phones itself (spec 211).

Hooked to the WebSocket manager's broadcast pipeline (the same event source
the relay client's push path used). For an event :class:`EventChoice` picks,
each paired phone with a subscription gets one web push: encrypted to the
phone's keys, signed with the Mac's VAPID key, POSTed straight to the phone
vendor's push service. Nobody in between can read it, so it carries the
project name and the existing title.

Skipped for a phone that has the app on screen right now (it sees the event
there): an event-stream socket that answered a recent ping and whose page has
not said it is hidden (``PhoneStore.watching``). A bare open socket is not
enough: a just-locked iPhone's suspended page keeps its socket open until
TCP breaks, and it must still be buzzed. A phone removed on the Mac gets
nothing, and its subscription is deleted then. A push service answering 404
or 410 means the phone dropped the subscription; it is deleted too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from agent_os.phone_push import webpush
from agent_os.phone_push.choice import EventChoice

logger = logging.getLogger(__name__)

#: How long a push service keeps an undelivered message (phone off).
TTL_SECONDS = 24 * 3600
_POST_TIMEOUT = 15.0


async def _httpx_post(url: str, headers: dict, body: bytes) -> int:
    import httpx
    async with httpx.AsyncClient(timeout=_POST_TIMEOUT, trust_env=False) as client:
        resp = await client.post(url, headers=headers, content=body)
        return resp.status_code


class PhonePush:
    def __init__(self, subscriptions, vapid, *, phones, projects=None, post=None,
                 allow_loopback_http: bool | None = None):
        """``phones``: a callable returning the paired-phone store (spec 210),
        read at send time so Remove is seen at once."""
        self.subscriptions = subscriptions
        self.vapid = vapid
        self._phones = phones
        self._projects = projects
        self._choice = EventChoice(projects)
        self._post = post or _httpx_post
        if allow_loopback_http is None:
            allow_loopback_http = os.environ.get("AGENT_OS_PUSH_ALLOW_LOOPBACK_HTTP") == "1"
        self.allow_loopback_http = allow_loopback_http

    def endpoint_allowed(self, url: str) -> bool:
        return webpush.endpoint_allowed(url, allow_loopback_http=self.allow_loopback_http)

    async def on_event(self, project_id: str, payload: dict) -> None:
        """Broadcast hook. Never raises."""
        try:
            chosen = self._choice.choose(project_id, payload)
            if chosen is None:
                return
            subs = self.subscriptions.all()
            if not subs:
                return
            message = self._message(project_id, payload, chosen)
            phones = self._phones()
            sends = []
            for phone_id, sub in subs.items():
                if phones is None or phones.get(phone_id) is None:
                    self.subscriptions.remove(phone_id)
                    logger.info("phone_push: %s was removed; dropped its subscription", phone_id)
                    continue
                if phones.watching(phone_id):
                    continue
                sends.append(self._send(phone_id, sub, message, chosen.get("urgency", "normal")))
            if sends:
                await asyncio.gather(*sends)
        except Exception:
            logger.warning("phone_push: event hook failed", exc_info=True)

    def _message(self, project_id: str, payload: dict, chosen: dict) -> bytes:
        name = ""
        if self._projects is not None:
            try:
                name = (self._projects.get_project(project_id) or {}).get("name") or ""
            except Exception:
                name = ""
        title = f"{name} · {chosen['title']}" if name else chosen["title"]
        data = {"project_id": project_id}
        if payload.get("session_id"):
            data["session_id"] = payload["session_id"]
        body = json.dumps({"title": title, "body": chosen.get("body") or "", "data": data},
                          ensure_ascii=False).encode("utf-8")
        if len(body) > 3000:
            body = json.dumps({"title": title[:200], "body": (chosen.get("body") or "")[:200],
                               "data": data}, ensure_ascii=False).encode("utf-8")
        return body

    async def _send(self, phone_id: str, sub: dict, message: bytes, urgency: str) -> None:
        endpoint = sub.get("endpoint", "")
        if not self.endpoint_allowed(endpoint):
            logger.warning("phone_push: %s has an endpoint off the push services; dropped", phone_id)
            self.subscriptions.remove(phone_id)
            return
        try:
            keys = sub.get("keys") or {}
            body = webpush.encrypt(message, webpush.b64u_decode(keys["p256dh"]),
                                   webpush.b64u_decode(keys["auth"]))
            headers = {
                "Authorization": self.vapid.authorization(endpoint),
                "Content-Encoding": "aes128gcm",
                "Content-Type": "application/octet-stream",
                "TTL": str(TTL_SECONDS),
                "Urgency": "high" if urgency == "high" else "normal",
            }
            status = await self._post(endpoint, headers, body)
        except Exception as exc:
            logger.warning("phone_push: send to %s failed: %s", phone_id, type(exc).__name__)
            return
        if status in (404, 410):
            self.subscriptions.remove(phone_id)
            logger.info("phone_push: %s's subscription is gone (%d); dropped", phone_id, status)
        elif status >= 400:
            logger.warning("phone_push: push service answered %d for %s", status, phone_id)
