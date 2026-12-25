# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""``send_to_person``: the one tool, the same for every agent.

Offered only while a person is connected. Orbital's own agent gets it in its
registry, a worker at the top of its session through the daemon's ``/mcp``
door. The description never changes and never names anyone, so it costs the
same bytes in every request."""

from __future__ import annotations

import json
import logging

from agent_os.agent.tools.base import Tool, ToolResult
from agent_os import people

logger = logging.getLogger(__name__)

NAME = "send_to_person"

DESCRIPTION = (
    "Send a request to another person who uses Orbital, or write inside a request that is "
    "already open. Use it when the user wants to give a named person work or ask them something. "
    "If they name no one, give `to` a word for the kind of work to see who does it. "
    "First read what this project's files say about it. Their agent answers yours; the user "
    "confirms what leaves before a new request is sent. To "
    "start one, give `to`, `title`, `message` and `notes_for_my_side`. Inside a request, choose "
    "`kind`. After sending inside a request, end your turn."
)

PARAMETERS = {
    "type": "object",
    "properties": {
        "to": {"type": "string", "description": "The person's name. Starts a new request."},
        "request": {"type": "string",
                    "description": "An open request's id. Not needed in the request's own chat."},
        "message": {"type": "string",
                    "description": "The text the other side gets. Write it so it can be understood "
                                   "without this chat, with no paths or working rules of this computer."},
        "files": {"type": "array", "items": {"type": "string"},
                  "description": "Project files to send as copies (10 MB in all)."},
        "kind": {"type": "string", "enum": ["message", "answer", "outcome", "stuck", "result"],
                 "description": "message: ask, reply, argue. answer: fully answers what they "
                                "asked, with no work to start; ends the request. What commits my "
                                "person is an outcome or stuck, never an answer. outcome: propose the whole outcome, or "
                                "agree by sending theirs back word for word. stuck: only a person can "
                                "settle `points`. result: the finished work."},
        "due": {"type": "string", "description": "When the result is due, ISO date-time."},
        "points": {"type": "array", "description": "With stuck.", "items": {
            "type": "object", "properties": {
                "who": {"type": "string", "enum": ["me", "them"],
                        "description": "me: my person. them: their person."},
                "text": {"type": "string"}}, "required": ["who", "text"]}},
        "ask_my_person": {"type": "boolean",
                          "description": "With outcome: it differs from what my person said, or "
                                         "commits them to something new."},
        "title": {"type": "string", "description": "New request: one line."},
        "notes_for_my_side": {"type": "string",
                              "description": "New request, never sent: what is needed to argue it well "
                                             "for the user: reasons, limits, what is fixed, what can move."},
    },
    "required": ["message"],
}

#: First-turn line for a worker (Codex does not show MCP tools until asked).
WORKER_NOTE = (f"To give work to, or ask something of, another person the user names, use the "
               f"`{NAME}` tool of the `orbital` MCP server.")

READ_ONLY_TEXT = ("Error: this chat may only read until the user presses Start on the request. "
                  "Settle the request with `send_to_person`.")

#: What a read-only chat's agent may still call (Orbital's own agent).
_READING = frozenset({"read", "glob", "grep", "list_sessions", "read_session", "calendar_read", NAME})
#: And through ``/mcp``.
MCP_READING = frozenset({"list_sessions", "read_session", NAME})


def revise_text(feedback: str) -> str:
    """What the agent reads when the user wants a new request changed first."""
    return (f"Error: not sent. The user wants this changed first: {feedback}\n"
            f"Revise it and call `{NAME}` again.")


def needs_approval(project_id: str, session_id: str | None, args: dict) -> bool:
    """A new request to a person whose switch is off. A call that would be
    refused anyway is not worth a card."""
    from agent_os.people.service import ToolError
    svc = people.current()
    if svc is None:
        return False
    try:
        return svc.plan(project_id, session_id, args).needs_approval
    except ToolError:
        return False


def read_only_guard(session_id: str):
    """The loop's tool guard for Orbital's own agent: read on every call, so
    Start opens the session at once."""
    def guard(tc: dict) -> str | None:
        if tc.get("name") not in _READING and people.is_read_only(session_id):
            return READ_ONLY_TEXT
        return None
    return guard


async def run(project_id: str, session_id: str | None, args: dict, *, agent: str | None = None,
              approve=None) -> str:
    """One call. ``approve(card) -> bool | None`` asks the user where the
    caller has not already done so (workers); where they want it changed
    first, their words come back in ``card["feedback"]``."""
    from agent_os.people.service import PeopleError, ToolError
    svc = people.current()
    if svc is None or not people.connected():
        return "Error: no person is connected. Tell the user to connect them on the People page."
    try:
        plan = svc.plan(project_id, session_id, args)
        if plan.needs_approval and approve is not None:
            card = plan.card()
            ok = await approve(card)
            if ok is False and card.get("feedback"):
                return revise_text(card["feedback"])
            if not ok:
                return ("Error: not sent. " + ("The call ended before the user answered."
                        if ok is None else "The user declined. Do not send it again unless they ask."))
            plan = svc.plan(project_id, session_id, args)     # things may have moved
        return json.dumps(await svc.execute(plan, project_id, session_id, agent), ensure_ascii=False)
    except ToolError as e:
        return str(e)
    except (PeopleError, OSError) as e:
        logger.warning("send_to_person failed", exc_info=True)
        return f"Error: not sent ({e})."


class SendToPersonTool(Tool):
    """Orbital's own agent's copy; the interceptor asks the user first."""

    is_async = True
    name = NAME
    description = DESCRIPTION
    parameters = PARAMETERS

    def __init__(self, project_id: str, session_id: str):
        self._project_id, self._session_id = project_id, session_id

    async def execute(self, **arguments) -> ToolResult:
        return ToolResult(content=await run(self._project_id, self._session_id, arguments,
                                            agent="orbital"))
