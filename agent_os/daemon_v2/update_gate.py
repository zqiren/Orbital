# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""What keeps an agent's CLI from being replaced while Orbital uses it (spec 232).

``SubAgentManager`` owns one gate. It answers one question, "may this agent
be updated now?", from four facts, all read without an ``await``:

* ``uses``: starts of the agent on the way or running outside a worker slot
  (a send, a memory record on a fork, a one-off question, a command probe).
  Counted before the first suspension, until the process is shut down;
* ``teardowns``: stops still in progress;
* ``undead``: processes a stop could not confirm dead. Kept apart from the
  worker slots, because ``list_active`` clears a slot as soon as its transport
  reads dead;
* the worker slots and takeover rebuilds, which the manager adds itself.

While an agent is ``updating``, and in a conversation whose held messages are
being released, a send joins the prompt queue instead of starting anything.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import contextmanager
from typing import Callable

import psutil

#: (project_id, session_id, handle), the prompt queues' key.
Key = tuple[str, str, str]


def process_alive(proc) -> bool:
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return True     # cannot tell: not confirmed dead


class UpdateGate:
    def __init__(self) -> None:
        self.uses: Counter[str] = Counter()
        self.updating: set[str] = set()
        self.releasing: set[Key] = set()
        self.teardowns: dict[Key, set[asyncio.Task]] = {}
        self.undead: dict[Key, list] = {}
        #: Called (on the loop, not from inside the caller) when something
        #: that kept an agent busy has ended.
        self.on_free: Callable[[], None] | None = None

    @contextmanager
    def use(self, handle: str):
        self.uses[handle] += 1
        try:
            yield
        finally:
            self.uses[handle] -= 1
            if not self.uses[handle]:
                del self.uses[handle]
                self.freed()

    def freed(self) -> None:
        if self.on_free is not None:
            asyncio.get_running_loop().call_soon(self.on_free)

    def holds(self, key: Key) -> bool:
        """Whether a message for this worker waits instead of being sent."""
        return key[2] in self.updating or key in self.releasing

    def track_teardown(self, key: Key, task: asyncio.Task) -> None:
        self.teardowns.setdefault(key, set()).add(task)

        def _ended(done: asyncio.Task) -> None:
            tasks = self.teardowns.get(key, set())
            tasks.discard(done)
            if not tasks:
                self.teardowns.pop(key, None)
            self.freed()
        task.add_done_callback(_ended)

    def stopping(self, handle: str) -> bool:
        return any(key[2] == handle for key in self.teardowns)

    def stuck(self, handle: str) -> list[Key]:
        """The workers of ``handle`` whose stop ended unconfirmed and whose
        processes still live. Forgets the ones that have died since; the
        manager releases their slots (``_settle_undead``)."""
        return [key for key, procs in self.undead.items()
                if key[2] == handle and key not in self.teardowns
                and any(process_alive(p) for p in procs)]
