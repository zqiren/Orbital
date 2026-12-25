# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Delivery to another person's machine: a queue per person on disk
(``<data>/people_outbox/``), sent in order, retried with backoff until their
machine answers. A message carries its id, so a repeat is harmless."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import suppress

from agent_os.utils.atomic_write import atomic_write_text

logger = logging.getLogger(__name__)

FOLDER = "people_outbox"
BACKOFF_S = (2, 5, 15, 30, 60, 120, 300)
KEEP_S = 14 * 24 * 3600
#: Answers that say this very message will never be taken (as opposed to
#: "not now" or "I do not know you", which are retried).
REFUSED = frozenset({400, 404, 409, 413, 422})


class Outbox:
    def __init__(self, data_dir, post, *, sleep=asyncio.sleep):
        self.folder = os.path.join(str(data_dir), FOLDER)
        self._post = post                      # async (contact_id, path, body, to) -> status
        self._sleep = sleep
        self._tasks: dict[str, asyncio.Task] = {}
        self._wake: dict[str, asyncio.Event] = {}
        self._waiters: dict[str, asyncio.Future] = {}
        self._seq = 0
        self._stopped = False

    def _files(self, contact_id: str | None = None) -> list[str]:
        try:
            names = sorted(n for n in os.listdir(self.folder) if n.endswith(".json"))
        except FileNotFoundError:
            return []
        if contact_id is not None:
            names = [n for n in names if n.split(".")[1] == contact_id]
        return names

    def add(self, contact_id: str, path: str, body: dict, *, to: dict | None = None,
            latest: str = "") -> asyncio.Future:
        """Queue one message. The future answers True when it was taken.
        ``to`` is the address of someone who is no longer a contact here (the
        word that I removed them): it must outlive the contact's own row.
        ``latest`` names a kind of which only the newest matters: one still
        waiting is dropped."""
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        end = f".{latest}.json" if latest else ".json"
        for old in self._files(contact_id) if latest else []:
            if old.endswith(end):
                self._done(old, False)
        self._seq += 1
        name = f"{time.time_ns():020d}-{self._seq:04d}.{contact_id}{end}"
        atomic_write_text(os.path.join(self.folder, name), json.dumps(
            {"contact_id": contact_id, "path": path, "body": body, "at": time.time(),
             **({"to": to} if to else {})},
            ensure_ascii=False), encoding="utf-8")
        future = asyncio.get_running_loop().create_future()
        self._waiters[name] = future
        self.kick(contact_id)
        return future

    def start(self) -> None:
        for contact_id in {n.split(".")[1] for n in self._files()}:
            self.kick(contact_id)

    def kick(self, contact_id: str) -> None:
        self._wake.setdefault(contact_id, asyncio.Event()).set()
        task = self._tasks.get(contact_id)
        if not self._stopped and (task is None or task.done()):
            self._tasks[contact_id] = asyncio.create_task(self._run(contact_id))

    def drop(self, contact_id: str) -> None:
        for name in self._files(contact_id):
            self._done(name, False)

    async def stop(self) -> None:
        self._stopped = True
        tasks = [t for t in self._tasks.values() if not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _done(self, name: str, ok: bool) -> None:
        with suppress(OSError):
            os.remove(os.path.join(self.folder, name))
        waiter = self._waiters.pop(name, None)
        if waiter is not None and not waiter.done():
            waiter.set_result(ok)

    async def _run(self, contact_id: str) -> None:
        tries = 0
        while not self._stopped:
            names = self._files(contact_id)
            if not names:
                return
            name = names[0]
            try:
                with open(os.path.join(self.folder, name), encoding="utf-8") as f:
                    item = json.load(f)
            except (OSError, ValueError):
                logger.warning("people outbox: %s unreadable; dropped", name)
                self._done(name, False)
                continue
            wake = self._wake.setdefault(contact_id, asyncio.Event())
            wake.clear()
            try:
                status = await self._post(contact_id, item["path"], item["body"], item.get("to"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — offline is the normal case
                status = 0
                logger.info("people outbox: %s not reachable (%s)", contact_id, type(exc).__name__)
            if 200 <= status < 300:
                self._done(name, True)
                tries = 0
                continue
            # To someone I removed, "I do not know you" means they removed me too.
            if status in REFUSED or (item.get("to") and status in (401, 403)) or time.time() - item.get("at", 0) > KEEP_S:
                logger.warning("people outbox: message to %s dropped (status %s)", contact_id, status)
                self._done(name, False)
                continue
            delay = BACKOFF_S[min(tries, len(BACKOFF_S) - 1)]
            tries += 1
            sleeper = asyncio.ensure_future(self._sleep(delay))
            waker = asyncio.ensure_future(wake.wait())
            try:
                await asyncio.wait({sleeper, waker}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                sleeper.cancel()
                waker.cancel()
