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

The hook only decides and queues: the broadcast pipeline waits for it, so a
slow push service must not hold up the live events behind it. Each phone has
its own queue, sent one at a time in event order, because a newer
notification of a project replaces the older one on the phone (``tag`` in
``web/public/sw.js``). Whether the phone is watching is asked again just
before each send, since the user may have opened the app while it waited.
At shutdown :meth:`PhonePush.close` drops what is still queued.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import deque

from agent_os.phone_push import webpush
from agent_os.phone_push.choice import EventChoice, message_for

logger = logging.getLogger(__name__)

#: How long a push service keeps an undelivered message (phone off).
TTL_SECONDS = 24 * 3600
_POST_TIMEOUT = 15.0
#: Messages waiting for one phone; past this the oldest is dropped.
MAX_QUEUED = 50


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
        #: phone_id -> (message, urgency) not sent yet, oldest first.
        self._queued: dict[str, deque[tuple[bytes, str]]] = {}
        #: phone_id -> the task sending its queue (the reference keeps it alive).
        self._senders: dict[str, asyncio.Task] = {}
        self._closed = False

    def endpoint_allowed(self, url: str) -> bool:
        return webpush.endpoint_allowed(url, allow_loopback_http=self.allow_loopback_http)

    async def on_event(self, project_id: str, payload: dict) -> None:
        """Broadcast hook. Never raises, never waits for the network."""
        if self._closed:
            return
        try:
            chosen = self._choice.choose(project_id, payload)
            if chosen is None:
                return
            subs = self.subscriptions.all()
            if not subs:
                return
            message = self._message(project_id, payload, chosen)
            phones = self._phones()
            for phone_id in subs:
                if phones is None or phones.get(phone_id) is None:
                    self.subscriptions.remove(phone_id)
                    logger.info("phone_push: %s was removed; dropped its subscription", phone_id)
                    continue
                if phones.watching(phone_id):
                    continue
                self._enqueue(phone_id, message, chosen.get("urgency", "normal"))
        except Exception:
            logger.warning("phone_push: event hook failed", exc_info=True)

    async def close(self) -> None:
        """Shutdown: take no more events and end the sends, without waiting
        for the queued ones to be delivered."""
        self._closed = True
        tasks = list(self._senders.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # A task cancelled before its first step never ran its own cleanup.
        self._queued.clear()
        self._senders.clear()

    def _enqueue(self, phone_id: str, message: bytes, urgency: str) -> None:
        queue = self._queued.setdefault(phone_id, deque())
        if len(queue) >= MAX_QUEUED:
            queue.popleft()
            logger.warning("phone_push: %d messages waiting for %s; dropped the oldest",
                           MAX_QUEUED, phone_id)
        queue.append((message, urgency))
        task = self._senders.get(phone_id)
        if task is None or task.done():
            self._senders[phone_id] = asyncio.create_task(self._send_queued(phone_id, queue))

    async def _send_queued(self, phone_id: str, queue: deque) -> None:
        """Send one phone's messages in order until none is left."""
        try:
            while queue:
                message, urgency = queue.popleft()
                try:
                    # Read now, not when queued: the phone may have been
                    # removed or opened, or its subscription dropped or
                    # renewed, while this waited.
                    phones = self._phones()
                    sub = self.subscriptions.get(phone_id)
                    if sub is None or phones is None or phones.get(phone_id) is None:
                        continue
                    if phones.watching(phone_id):
                        continue
                    await self._send(phone_id, sub, message, urgency)
                except Exception:
                    logger.warning("phone_push: send to %s failed", phone_id, exc_info=True)
        finally:
            # No await since the queue was seen empty, so nothing was added.
            # On a cancel, what still waits is dropped with the queue.
            self._queued.pop(phone_id, None)
            self._senders.pop(phone_id, None)

    def _message(self, project_id: str, payload: dict, chosen: dict) -> bytes:
        message = message_for(self._projects, project_id, payload, chosen)
        body = json.dumps(message, ensure_ascii=False).encode("utf-8")
        if len(body) > 3000:
            body = json.dumps({**message, "title": message["title"][:200],
                               "body": message["body"][:200]},
                              ensure_ascii=False).encode("utf-8")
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
