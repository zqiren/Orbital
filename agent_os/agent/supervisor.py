# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Supervisor mode: a session whose agent hands the work to workers.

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
_MANAGER_TOOLS = "`agent_message` or `fanout`"
_WORKER_TOOLS = "the `dispatch` tool of the `orbital` MCP server"

ON_TEXT = (
    "Supervisor mode is on for this session. Do not do the work yourself and do "
    "not edit files yourself. Read only what you need to split the task, hand each "
    "piece to a worker with {tools}, check what comes back, and report. Each brief "
    "must stand on its own: the goal, the files to read, what is already ruled out, "
    "and what done means. Workers share this folder, so give each one a file scope "
    "that does not overlap another's. Choose the worker and model that fit each "
    "piece's difficulty. A follow-up goes to a new worker with a full brief, not "
    "another round with the same one."
)
OFF_TEXT = "Supervisor mode is off for this session. You may do the work yourself again."

_BLOCK_RE = re.compile(r"\s*<orbital_supervisor>.*?</orbital_supervisor>", re.DOTALL)


def seat_of(target: str | None) -> str:
    return target or MANAGER_SEAT


def on_block(seat: str) -> str:
    tools = _MANAGER_TOOLS if seat == MANAGER_SEAT else _WORKER_TOOLS
    return f"\n\n{OPEN}{ON_TEXT.format(tools=tools)}{CLOSE}"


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


def step(state: dict, *, active: bool, seat: str) -> tuple[str, list[str]]:
    """``(block, told)`` for one message to ``seat``: the on line while
    active, the off line once after it, else nothing."""
    told = list(state["told"])
    if active:
        return on_block(seat), told if seat in told else [*told, seat]
    if seat in told:
        return off_block(), [s for s in told if s != seat]
    return "", told
