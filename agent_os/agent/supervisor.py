# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Supervisor mode (the composer's "Delegate only"): a session whose agent
hands the work to its own native sub-agents.

Prompt only. While the session's toggle is on, the inject route adds one
block to the end of the user's message as the model receives it; the tools
and the system prompt never change, so the cached prefix stays as it is. The
block is part of the message once sent and is never rendered again: turning
the toggle off changes the next message, not the earlier ones.

The state lives on the ``session_start`` meta (``Session.supervisor``), as
``{"on": bool, "told": [seat, ...]}``. ``told`` names the seats whose last
word from Orbital was "on" (``orbital``, or a worker's slug): the first
message to such a seat after the toggle goes off carries the off line, since
the on line speaks for the whole session and stays in the model's context.
"""

from __future__ import annotations

import re

OPEN = "<orbital_supervisor>"
CLOSE = "</orbital_supervisor>"

#: The management agent's name in ``told`` (reserved: no worker has it).
MANAGER_SEAT = "orbital"
#: One text for every seat. An agent's own sub-agents come first (2026-12-27);
#: Orbital's tools are named only as the fallback, because a text that names
#: them as the way makes Claude Code use them instead of its own sub-agents.
#: `dispatch` is a pinned worker's tool, the other two Orbital's own agent's.
ON_TEXT = (
    "Delegate only is on for this session. Do not do the work yourself and do not "
    "edit files yourself. Split the task and give each part to one of your own "
    "built-in sub-agents, running independent parts in parallel. Then check what "
    "comes back and report. Read only what you need to split and check. Each brief "
    "must stand on its own: the goal, the files to read, and what done means. Your "
    "sub-agents share this folder, so no two may change the same file. Use Orbital's "
    "tools (`dispatch`, `fanout` or `agent_message`) only if you have no sub-agents "
    "of your own, or the user asks for another agent. If you have neither, say so "
    "and do the work yourself."
)
OFF_TEXT = "Delegate only is off for this session. You may do the work yourself again."

_BLOCK_RE = re.compile(r"\s*<orbital_supervisor>.*?</orbital_supervisor>", re.DOTALL)


def seat_of(target: str | None) -> str:
    return target or MANAGER_SEAT


def on_block() -> str:
    return f"\n\n{OPEN}{ON_TEXT}{CLOSE}"


def off_block() -> str:
    return f"\n\n{OPEN}{OFF_TEXT}{CLOSE}"


def strip_supervisor(text: str) -> str:
    """``text`` without the block: what the user wrote. For everything that
    shows, quotes or searches a user message, and for the conversation a
    worker is given (the block speaks to the seat, never to its workers)."""
    if not isinstance(text, str) or OPEN not in text:
        return text
    return _BLOCK_RE.sub("", text)


def read_state(value) -> dict:
    """The stored state, tolerant of anything a log may hold."""
    if not isinstance(value, dict):
        return {"on": False, "told": []}
    told = value.get("told")
    return {"on": value.get("on") is True,
            "told": [s for s in told if isinstance(s, str)] if isinstance(told, list) else []}


def step(state: dict, *, on: bool, seat: str) -> tuple[str, list[str]]:
    """``(block, told)`` for one message to ``seat``: the on line while
    on, the off line once after it, else nothing."""
    told = list(state["told"])
    if on:
        return on_block(), told if seat in told else [*told, seat]
    if seat in told:
        return off_block(), [s for s in told if s != seat]
    return "", told
