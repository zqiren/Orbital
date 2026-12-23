# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""People (spec 226): two people's agents carry requests between them.

``service.PeopleService`` owns contacts, invites, requests and the outbox.
The daemon installs one here; the few places outside this package that ask
about people (the caller check, the session list, the tool lists, the
before-Start lock) go through the functions below, which all answer "nothing"
when no service is installed or no person is connected, so a daemon without
contacts behaves exactly as before.
"""

from __future__ import annotations

_installed = None


def install(service) -> None:
    global _installed
    _installed = service


def current():
    return _installed


def connected() -> bool:
    """At least one person is connected: the one condition for the tool."""
    svc = _installed
    return svc is not None and svc.store.any_connected()


def mark_for_session(session_id) -> dict | None:
    """``{request_id, contact_id, contact_name}`` of a request's session."""
    svc = _installed
    return svc.mark_for_session(session_id) if svc is not None else None


def is_read_only(session_id) -> bool:
    """The before-Start lock: this session's agent may read, never change
    anything (thread-safe read, asked on every tool call and every spawn)."""
    svc = _installed
    return svc is not None and svc.is_read_only(session_id)
