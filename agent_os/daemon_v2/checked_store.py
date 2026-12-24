# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Which reply the user has checked, per session (spec 154 §5.1).

One user, two devices (the phone over the relay and the desktop) talk to the
same daemon and must agree on what is "waiting on you", so the checked state
lives here, not on a device:

    {data_dir}/checked.json = {project_id: {session_key: reply_at}}

``session_key`` is the list row's ``session_uuid`` (else its ``session_id``),
the key spec 108's per-device map used; ``reply_at`` is the row's
``last_reply_at`` the user has checked (a daemon-clock ISO string, so device
clocks never enter the comparison).

Rules:
  * A write keeps the later of the stored and the new time, so two devices
    checking at once can never move it backwards.
  * Entries older than the window are dropped on write; a project's key stays
    (possibly ``{}``) so it never re-seeds.
  * A project with no entry is seeded once from its current session list:
    every existing reply counts as checked, so an upgrade or an imported
    project opens on asks and running work, not history. A session that is
    live at that moment is skipped: its reply is the one being produced.
  * A corrupt or unreadable file reads as absent (every project re-seeds, so
    nothing floods) and is replaced on the next write.

Marked unread (#207): the user can put the dot back on a session. That is a
flag, not a rewind of the checked time, so it also works on a session with
no reply yet or one older than the window:

    {data_dir}/checked.json = {project_id: {...}, "marked_unread": {project_id: [session_key, ...]}}

  * A marked session reads as unchecked until the user checks it again
    (``mark``, with or without a reply time, clears the flag).
  * Flags are never pruned by the window, and marking never seeds a project.
  * The key appears only while something is marked, so a file with no marks
    is exactly the old shape. ``marked_unread`` can never be a project id
    (ids are ``proj_…``). A v0.26.0 daemon reads it as a project whose
    entries are not strings, keeps ``{}`` and so drops the flags; every
    project's checked times load as before.

Reading (spec 228): where the user stopped in a reply they opened and left
before its end. Opening a session clears nothing any more; the mark clears
when the end of the reply has been on screen (``mark``), so this is the
state in between:

    "reading": {project_id: {session_key: {"reply_at", "stop_at", "block"}}}

``reply_at`` is the newest reply when the user left, ``stop_at`` the reply
they stopped in, ``block`` the paragraph of it at the top of their view.

  * ``mark`` removes the entry, and so does marking the session unread again.
  * A write for a reply that is already checked is ignored, so a late write
    from one device never undoes the other (a session marked unread by hand
    is the exception: it is unread although its reply is checked).
  * An entry is dropped once its ``reply_at`` leaves the window.
  * Downgrade: a v0.29.0 daemon reads ``reading`` as a project with no valid
    entries and keeps ``{}``. The stop positions are lost; every checked time
    and marked-unread flag survives, so those sessions show a full dot.

Moved sessions: a move to another project keeps the session's key, so its
checked time, flag and reading position move with it (``carry``).

App state, not a project asset: it is not under the user's ``orbital/``. A
v0.20.0 daemon never reads this file (downgrade-safe); its own per-device
localStorage map is left in place by the new client.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

CHECKED_FILENAME = "checked.json"
# The top-level key of the marked-unread flags (#207); never a project id.
MARKED_KEY = "marked_unread"
# The top-level key of the reading positions (spec 228); never a project id.
READING_KEY = "reading"
WINDOW_DAYS = 14
# A session in one of these states is producing its reply now; the seed
# leaves it unchecked (a run's end-of-run record step keeps it ``running``
# after the reply row lands, so a first read then would swallow that reply).
_LIVE_STATUSES = frozenset({"running", "waiting", "queued"})


def _is_live(row: dict) -> bool:
    return row.get("status") in _LIVE_STATUSES or bool(row.get("worker_running"))


def _parse(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _valid_reading(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    reply_at, stop_at, block = (value.get(k) for k in ("reply_at", "stop_at", "block"))
    if _parse(reply_at) is None or _parse(stop_at) is None:
        return None
    if not isinstance(block, int) or isinstance(block, bool) or block < 0:
        return None
    return {"reply_at": reply_at, "stop_at": stop_at, "block": block}


def session_key(row: dict) -> str | None:
    """The store key of a session-list row (spec 108's ``seenKey``)."""
    key = row.get("session_uuid") or row.get("session_id")
    return key if isinstance(key, str) and key else None


class CheckedStore:
    def __init__(self, path: str, *, window_days: int = WINDOW_DAYS,
                 now_fn: Callable[[], datetime] | None = None):
        self.path = path
        self.window = timedelta(days=window_days)
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, str]] | None = None  # lazy-loaded mirror
        self._marked: dict[str, set[str]] = {}  # loaded with ``_data``
        self._reading: dict[str, dict[str, dict]] = {}  # loaded with ``_data``

    @classmethod
    def in_dir(cls, data_dir: str, **kw) -> "CheckedStore":
        return cls(os.path.join(data_dir, CHECKED_FILENAME), **kw)

    # -- disk -------------------------------------------------------------

    def _load(self) -> dict[str, dict[str, str]]:
        if self._data is not None:
            return self._data
        data: dict[str, dict[str, str]] = {}
        marked: dict[str, set[str]] = {}
        reading: dict[str, dict[str, dict]] = {}
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if not isinstance(raw, dict):
                raise ValueError("not an object")
            for pid, entries in raw.items():
                if pid == MARKED_KEY:
                    if isinstance(entries, dict):
                        for mpid, keys in entries.items():
                            if isinstance(mpid, str) and isinstance(keys, list):
                                found = {k for k in keys if isinstance(k, str) and k}
                                if found:
                                    marked[mpid] = found
                    continue
                if pid == READING_KEY:
                    if isinstance(entries, dict):
                        for rpid, items in entries.items():
                            if isinstance(items, dict):
                                kept = {k: v for k, v in (
                                    (k, _valid_reading(v)) for k, v in items.items()) if v}
                                if kept:
                                    reading[rpid] = kept
                    continue
                if isinstance(pid, str) and isinstance(entries, dict):
                    data[pid] = {k: v for k, v in entries.items()
                                 if isinstance(k, str) and isinstance(v, str)}
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logger.warning("checked store %s unreadable; every project re-seeds",
                           self.path, exc_info=True)
            data = {}
            marked = {}
            reading = {}
        self._data = data
        self._marked = marked
        self._reading = reading
        return data

    def _save(self, data: dict[str, dict[str, str]]) -> None:
        tmp = self.path + ".tmp"
        out: dict = dict(data)
        marked = {pid: sorted(keys) for pid, keys in self._marked.items() if keys}
        if marked:
            out[MARKED_KEY] = marked
        self._reading = {
            pid: kept for pid, kept in (
                (pid, {k: v for k, v in items.items() if self._in_window(v["reply_at"])})
                for pid, items in self._reading.items()) if kept}
        if self._reading:
            out[READING_KEY] = self._reading
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, sort_keys=True)
            os.replace(tmp, self.path)
        except OSError:
            # The mirror still answers for this daemon lifetime.
            logger.warning("could not write checked store %s", self.path, exc_info=True)

    def _in_window(self, reply_at: str) -> bool:
        at = _parse(reply_at)
        return at is not None and at >= self._now() - self.window

    def _pruned(self, entries: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in entries.items() if self._in_window(v)}

    # -- API ----------------------------------------------------------------

    def project(self, project_id: str) -> dict[str, str] | None:
        """A copy of the project's checked map, or None when never seeded."""
        with self._lock:
            entries = self._load().get(project_id)
            return dict(entries) if entries is not None else None

    def seed_if_absent(self, project_id: str, rows: Iterable[dict]) -> dict[str, str]:
        """Seed the project once from its session rows (every reply checked);
        returns its map. A project already present is left alone."""
        with self._lock:
            data = self._load()
            existing = data.get(project_id)
            if existing is not None:
                return dict(existing)
            seeded: dict[str, str] = {}
            for row in rows:
                if _is_live(row):
                    continue
                key = session_key(row)
                reply_at = row.get("last_reply_at")
                if key and isinstance(reply_at, str) and self._in_window(reply_at):
                    seeded[key] = reply_at
            data[project_id] = seeded
            self._save(data)
            return dict(seeded)

    def marked(self, project_id: str) -> set[str]:
        """The session keys the user marked unread in this project (#207)."""
        with self._lock:
            self._load()
            return set(self._marked.get(project_id, ()))

    def _drop_reading(self, project_id: str, key: str) -> bool:
        return self._reading.get(project_id, {}).pop(key, None) is not None

    def readings(self, project_id: str) -> dict[str, dict]:
        """Where the user stopped, per session key (inside the window)."""
        with self._lock:
            self._load()
            return {k: dict(v) for k, v in self._reading.get(project_id, {}).items()
                    if self._in_window(v["reply_at"])}

    def set_reading(self, project_id: str, key: str, reply_at: str,
                    stop_at: str, block: int) -> bool:
        """The user left this session before the end of its newest reply.
        Never seeds the project. Returns whether anything stored changed."""
        entry = _valid_reading({"reply_at": reply_at, "stop_at": stop_at, "block": block})
        if entry is None:
            raise ValueError("a reading needs two ISO-8601 times and a block index")
        with self._lock:
            data = self._load()
            checked = _parse((data.get(project_id) or {}).get(key))
            if (checked is not None and checked >= _parse(reply_at)
                    and key not in self._marked.get(project_id, ())):
                return False
            if not self._in_window(reply_at):
                return False
            items = self._reading.setdefault(project_id, {})
            if items.get(key) == entry:
                return False
            items[key] = entry
            self._save(data)
            return True

    def mark_unread(self, project_id: str, key: str) -> bool:
        """Put the unread dot back on this session (#207): a flag, kept until
        the next check. Never seeds the project. Returns whether it changed."""
        with self._lock:
            data = self._load()
            keys = self._marked.setdefault(project_id, set())
            dropped = self._drop_reading(project_id, key)
            if key in keys and not dropped:
                return False
            keys.add(key)
            self._save(data)
            return True

    def mark(self, project_id: str, key: str, reply_at: str | None) -> bool:
        """Record that the user checked this session: ``reply_at`` (when
        given; the later time is kept); any marked-unread flag and any reading
        position clear.
        Returns whether anything stored changed."""
        if reply_at is not None and _parse(reply_at) is None:
            raise ValueError("reply_at must be an ISO-8601 time")
        with self._lock:
            data = self._load()
            keys = self._marked.get(project_id)
            unmarked = bool(keys) and key in keys
            if unmarked:
                keys.discard(key)
                if not keys:
                    del self._marked[project_id]
            cleared = self._drop_reading(project_id, key) or unmarked
            if reply_at is None:
                if cleared:
                    self._save(data)
                return cleared
            entries = self._pruned(data.get(project_id) or {})
            prev = entries.get(key)
            prev_at = _parse(prev)
            changed = prev_at is None or _parse(reply_at) > prev_at
            if changed:
                entries[key] = reply_at
            data[project_id] = entries
            self._save(data)
            return changed or cleared

    def carry(self, from_project: str, to_project: str, key: str) -> None:
        """A session moved to another project (its key does not change): its
        checked time, marked-unread flag and reading position move with it.
        The destination may hold a time from an earlier stay; the later one is
        kept, as in ``mark``. Never seeds the destination (an unseeded one
        takes no reading either: seeding will mark the reply checked)."""
        with self._lock:
            data = self._load()
            checked = data.get(from_project, {}).pop(key, None)
            entries = data.get(to_project)
            if checked is not None and entries is not None:
                prev_at = _parse(entries.get(key))
                if prev_at is None or _parse(checked) > prev_at:
                    entries[key] = checked
            source = self._marked.get(from_project, set())
            if key in source:
                source.discard(key)
                self._marked.setdefault(to_project, set()).add(key)
            else:
                self._marked.get(to_project, set()).discard(key)
            reading = self._reading.get(from_project, {}).pop(key, None)
            self._reading.get(to_project, {}).pop(key, None)
            if reading is not None and entries is not None:
                self._reading.setdefault(to_project, {})[key] = reading
            self._save(data)

    def annotate(self, project_id: str, rows: list[dict]) -> list[dict]:
        """Add ``checked_reply_at``, ``marked_unread`` and ``reading`` to each row
        (seeding the project first when it has no entry). One dict lookup
        per row; mutates and returns ``rows``."""
        entries = self.seed_if_absent(project_id, rows)
        marked = self.marked(project_id)
        readings = self.readings(project_id)
        for row in rows:
            key = session_key(row)
            row["checked_reply_at"] = entries.get(key) if key else None
            row["marked_unread"] = bool(key) and key in marked
            row["reading"] = readings.get(key) if key else None
        return rows
