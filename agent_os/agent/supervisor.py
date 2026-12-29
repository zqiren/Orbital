# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Supervisor mode (the composer's "Delegate only"): a session whose agent
hands the work to its own native sub-agents, or to Orbital's workers when it
has none.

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
_RULES = (
    "Then check what comes back and report. Read only what you need to split and "
    "check. Each brief must stand on its own: the goal, the files to read, and what "
    "done means. No two parts may change the same file. "
)
#: One text for every CLI agent. Its own sub-agents come first, and `dispatch` is
#: named only after "if you have no such tool": a text that names it as the way
#: makes Claude Code use it instead of its own sub-agents. Without any, the parts
#: go to Orbital's workers (`orbital` on the `dispatch` list, 2026-12-27). "A
#: sub-agent you start with your own built-in tool", because Pi, which has none,
#: read "your own sub-agents" as the other agents on that list (live 2026-12-27).
ON_TEXT = (
    "Delegate only is on for this session. Do not do the work yourself and do not "
    "edit files yourself. Split the task and give each part to a sub-agent you start "
    "with your own built-in tool, independent parts in parallel. " + _RULES +
    "Only if you have no such tool, make one `dispatch` call per part with agent "
    "`orbital`, all in one turn. Use another agent on that list only if `orbital` is "
    "not on it; if there is none, say so and do the work yourself."
)
#: Orbital's own agent: its system prompt calls the CLI agents its sub-agents, so
#: with the text above it sends every part to one of them (live 2026-12-27).
MANAGER_ON_TEXT = (
    "Delegate only is on for this session. Do not do the work yourself and do not "
    "edit files yourself. Split the task and give all the parts to Orbital's workers "
    "in one `fanout` call, not to other agents with `agent_message`. " + _RULES +
    "Only if there is a single part, or `fanout` fails, use another agent; if there "
    "is none, say so and do the work yourself."
)
OFF_TEXT = "Delegate only is off for this session. You may do the work yourself again."

_BLOCK_RE = re.compile(r"\s*<orbital_supervisor>.*?</orbital_supervisor>", re.DOTALL)


def seat_of(target: str | None) -> str:
    return target or MANAGER_SEAT


def on_block(seat: str) -> str:
    text = MANAGER_ON_TEXT if seat == MANAGER_SEAT else ON_TEXT
    return f"\n\n{OPEN}{text}{CLOSE}"


def off_block() -> str:
    return f"\n\n{OPEN}{OFF_TEXT}{CLOSE}"


def strip_supervisor(text: str) -> str:
    """``text`` without the block: what the user wrote. For everything that
    shows, quotes or searches a user message, and for the conversation a
    worker is given (the block speaks to the seat, never to its workers)."""
    if not isinstance(text, str) or OPEN not in text:
        return text
    return _BLOCK_RE.sub("", text)


def says_on(texts) -> bool:
    """Whether the last line in ``texts`` (user messages as the model received
    them, oldest first) is the on line."""
    blocks = [b for t in texts if isinstance(t, str) for b in _BLOCK_RE.findall(t)]
    return bool(blocks) and OFF_TEXT not in blocks[-1]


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
        return on_block(seat), told if seat in told else [*told, seat]
    if seat in told:
        return off_block(), [s for s in told if s != seat]
    return "", told
