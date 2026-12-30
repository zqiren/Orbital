# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""``<data>/people.json`` (contacts, open invites) and
``<data>/people_requests.json`` (requests). New files only: an older build
never reads them. Written whole and atomically; a file that cannot be parsed
is kept beside as ``.unreadable`` and never overwritten with nothing."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from contextlib import suppress
from datetime import datetime, timezone

from agent_os.people import wire
from agent_os.utils.atomic_write import atomic_write_text

logger = logging.getLogger(__name__)

CONTACTS_FILE = "people.json"
REQUESTS_FILE = "people_requests.json"

CONNECTED, INCOMING, OUTGOING = "connected", "incoming", "outgoing"
#: They removed me. The row stays until I remove it or we connect again.
DISCONNECTED = "disconnected"

DEFAULT_SWITCHES = {"answer_without_me": True, "start_without_me": False,
                    "deliver_without_me": False, "send_without_confirm": False}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        raise ValueError("not an object")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.error("people: %s could not be read; starting empty, the file is kept", path,
                     exc_info=True)
        with suppress(OSError):
            os.replace(path, f"{path}.unreadable-{int(time.time())}")
        return {}


def _save(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    with suppress(OSError):
        os.chmod(path, 0o600)


class PeopleStore:
    def __init__(self, data_dir):
        self.data_dir = str(data_dir)
        self._contacts_path = os.path.join(self.data_dir, CONTACTS_FILE)
        self._requests_path = os.path.join(self.data_dir, REQUESTS_FILE)
        people = _load(self._contacts_path)
        self.my_name: str = people.get("my_name") or ""     # "" = the computer account's
        self.my_does: str = people.get("my_does") or ""     # my own line: what I do
        self.contacts: dict[str, dict] = {c["id"]: c for c in people.get("contacts") or []}
        self.invites: dict[str, dict] = {i["id"]: i for i in people.get("invites") or []}
        self.requests: dict[str, dict] = {
            r["id"]: r for r in _load(self._requests_path).get("requests") or []}
        # Read from worker threads (session list, tool guard): replaced whole.
        self._by_session: dict[str, str] = {}
        self._index()

    def any_connected(self) -> bool:
        return any(c["state"] == CONNECTED for c in list(self.contacts.values()))

    def connected(self) -> list[dict]:
        return [c for c in self.contacts.values() if c["state"] == CONNECTED]

    # who needs to reach this computer (the any-network rule, relay/anywhere.py)

    def invite_wait(self) -> float | None:
        """Seconds until the first open invite expires; None: none is open.
        An invite for one person is used up by whoever took it."""
        now = time.time()
        return min((i["exp"] - now for i in self.invites.values()
                    if i["exp"] > now and (i["team"] or not i["used_by"])), default=None)

    def wants_reach(self) -> bool:
        """A person whose computer calls this one (one still to accept me or
        be accepted too: the answer comes here), or an open invite."""
        return (any(c["state"] != DISCONNECTED for c in self.contacts.values())
                or self.invite_wait() is not None)

    # contacts and invites

    def put_contact(self, card: dict, state: str) -> dict:
        """Add or update from a card; what the user set locally is kept."""
        cur = self.contacts.get(card["id"])
        if cur is None:
            cur = {"id": card["id"], "name": card["name"], "key": card["key"],
                   "state": state, "added_at": now_iso(), "projects": [],
                   "fixed_project": None, "switches": dict(DEFAULT_SWITCHES),
                   "record_file": self._record_name(card["name"], card["id"])}
            self.contacts[card["id"]] = cur
        cur["state"] = state
        if card.get("url"):
            cur["url"] = card["url"]
        if card.get("does") is not None:        # theirs to say, never mine to edit
            cur["does"] = card["does"]
        self.save_contacts()
        return cur

    def _record_name(self, name: str, ident: str) -> str:
        base = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", name).strip(" .")[:60] or ident[:8]
        taken = {c.get("record_file", "").casefold() for c in self.contacts.values()}
        return base if base.casefold() not in taken else f"{base} {ident[:6]}"

    def save_contacts(self) -> None:
        now = time.time()
        self.invites = {k: v for k, v in self.invites.items() if v["exp"] > now}
        _save(self._contacts_path, {"v": 1, "my_name": self.my_name, "my_does": self.my_does,
                                    "contacts": list(self.contacts.values()),
                                    "invites": list(self.invites.values())})

    # requests

    def _index(self) -> None:
        self._by_session = {r["session_id"]: r["id"] for r in self.requests.values()
                            if r.get("session_id")}

    def save_requests(self) -> None:
        self._index()
        _save(self._requests_path, {"v": 1, "requests": list(self.requests.values())})

    def request_of_session(self, session_id) -> dict | None:
        rid = self._by_session.get(session_id) if isinstance(session_id, str) else None
        return self.requests.get(rid) if rid else None


def record_filename(contact: dict) -> str:
    return (contact.get("record_file") or wire.clean_name(contact.get("name")) or "person") + ".md"
