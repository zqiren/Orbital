# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Every sentence Orbital writes to an agent about a request. Nothing here is
in a system prompt; each text is the message of one turn. What the other side
wrote is always quoted through ``sources/framing`` as outside material."""

from __future__ import annotations

import re

from agent_os.sources import framing

TOOL = "send_to_person"
_TOOL_WORDS = f"`{TOOL}` tool (Codex and Claude Code: of the `orbital` MCP server)"


#: The header's words for what came from the other side.
KIND_WORDS = {"request": "New request", "message": "Message", "outcome": "Proposed outcome",
              "agreed": "Agreed outcome", "stuck": "A person must settle this",
              "answer": "Answer", "result": "Delivered result"}


_STARTED = "pressed Start. You can change this project now."
#: How a row about a request is known by its text alone: a row for Orbital's
#: own agent has no ``_meta``. The header stands on a line of its own above
#: the quoted item; the words under Start quote nothing.
_REQUEST_ROW = re.compile(r"^\[Task source: Person(?: · [^\n]*)?\]$|\A[^\n]+ " + re.escape(_STARTED),
                          re.MULTILINE)


def is_request_row(row: dict) -> bool:
    """A ``user`` row the user did not write: what a person or their agent
    said, or Orbital's own words about a request."""
    meta, content = row.get("_meta"), row.get("content")
    if isinstance(meta, dict) and ("person_message" in meta or "person_request_seed" in meta):
        return True
    return isinstance(content, str) and _REQUEST_ROW.search(content) is not None


def _how(me: str, them: str) -> str:
    return (
        f"How this works:\n"
        f"- First list this project's files and read every one that could bear on this (plans, "
        f"schedules, standards, notes), not only the `orbital/` folder.\n"
        f"- You talk to {them}'s agent, not to {them}. Only text sent with the {_TOOL_WORDS} "
        f"reaches it; what you write in this chat stays here. After sending, end your turn: the "
        f"answer arrives as your next message.\n"
        f"- Answer from what this project records, without asking {me}. Argue from recorded "
        f"reasons (dates, current work, standards), and ask only for what the request cannot do "
        f"without and only their side knows. Short messages, everything in one.\n"
        f"- When nothing is left to settle, send kind `outcome`: one complete text both people can "
        f"read, written as what is agreed (not as a proposal), what matters most first, each person by name (never \"I\" or \"you\"), with `due` "
        f"when a delivery date was settled. If they sent an outcome you agree with, send kind "
        f"`outcome` with exactly their text and due; that closes the matter.\n"
        f"- An outcome is not a promise yet: the people still say yes or no to it. So do not tell "
        f"the other side that something waits for {me}; propose the outcome the records support.\n"
        f"- Set `ask_my_person` when the outcome differs from what {me} said or commits {me} to "
        f"something new that no record here covers; not for details inside what was asked.\n"
        f"- Money, an approval, or a choice between people's own plans that no record settles is "
        f"not yours to answer or to leave out: send kind `stuck` with those points and who must "
        f"settle each. Only when the outcome cannot be written without them; as few points as "
        f"possible, one short question each.\n")


def receive_rules(me: str, them: str) -> str:
    return (
        f"{them}'s agent sent this request to {me}. You act for {me}: settle it with {them}'s "
        f"agent, then {me} sees the outcome and decides whether to start.\n\n"
        + _how(me, them) +
        f"- A plain question that this project answers, with no work to start: send the whole answer "
        f"with kind `answer`, and the request is finished. Files that belong to it go in `files`; "
        f"{me} delivers those. Whatever commits {me} (work, a date, money, a promise) is never an "
        f"`answer`: it goes through `outcome` or `stuck`.\n"
        f"- The outcome leads with what {me} is committing to.\n"
        f"- Until {me} presses Start you can read this project but not change it. Do not begin the "
        f"work. You will be told when {me} has pressed Start.\n\n"
        f"Now read the project, work out what the request needs and what is missing, and write to "
        f"{them}'s agent.")


def seed(me: str, r: dict, message: str, files: list[str], notes: str) -> str:
    """The first row of the sender's own request session."""
    them = r["contact_name"]
    lines = [f"{them}: {framing.clean_title(r['title'])}", "",
             f"{me} asked {them} for this, and you settle the details with {them}'s agent for {me}.",
             "", f"What was sent to {them}:", message.strip()]
    if files:
        lines.append("Files sent: " + ", ".join(files))
    if notes.strip():
        lines += ["", f"What {me}'s side knows (not sent):", notes.strip()]
    lines += ["", _how(me, them) + "- You can read this project here but not change it. The work "
              f"is {them}'s; the finished result goes to the chat the request came from."]
    return "\n".join(lines)


def incoming(r: dict, m: dict, instruction: str) -> str:
    them = r["contact_name"]
    body = m["text"]
    if m["kind"] in ("outcome", "agreed") and m.get("due"):
        body += f"\n\nDue: {m['due']}"
    if m.get("points"):
        body += "\n\nPoints to settle:\n" + "\n".join(
            f"- ({'your side' if p['who'] == 'me' else them}) {p['text']}" for p in m["points"])
    return framing.task_text(
        title=f"{them}: {r['title']}", source_name=them, label=None, kind=m["kind"], url=None,
        instruction=instruction, type_word="Person", kind_words=KIND_WORDS[m["kind"]],
        parts=[{"sender": f"{them}'s agent" if m["by"] == "agent" else them,
                "title": r["title"], "body": body}])


def reply_note(me: str, them: str, kind: str) -> str:
    if kind == "outcome":
        return (f"{them}'s agent proposes this outcome. If you agree, send kind `outcome` with "
                f"exactly this text and due, and `ask_my_person` true if it differs from what {me} "
                f"said or commits {me} to something new. If not, say why from what this project "
                f"records.")
    return (f"{them}'s agent answered. Go on settling the request with `{TOOL}`, as described at "
            f"the start of this chat. Leave to a person what only a person can decide.")


def stuck_note(me: str, them: str) -> str:
    return (f"This waits for a person. Send nothing until {me} or {them} has decided; {me} can "
            f"answer here.")


def held_note(me: str) -> str:
    return f"{me} wants to see messages from this person first. Do nothing until {me} says so."


def go(them: str) -> str:
    return (f"Go on: answer the message from {them}'s agent above with `{TOOL}`, as described at "
            f"the start of this chat.")


def go_on_working() -> str:
    return (f"The work stopped before a result was sent. Go on, and send it with `{TOOL}`, kind "
            f"`result`, when it is finished.")


def started(me: str, them: str, outcome: str) -> str:
    return (
        f"{me} {_STARTED} Do the work that was agreed:\n\n"
        f"{outcome.strip()}\n\n"
        f"When it is finished, send it with `{TOOL}`, kind `result`: say what was done, and put "
        f"finished files in `files`. {me} looks at it before it goes to {them}. If something is "
        f"missing meanwhile, ask {them}'s agent with kind `message`.")


def agreed_post(me: str, them: str) -> str:
    return (f"The two agents settled {me}'s request to {them}; this is the agreed outcome. Nothing "
            f"needs doing now. Tell {me} in one or two sentences what was agreed, first what "
            f"differs from what {me} asked.")


def answer_post(me: str, them: str) -> str:
    return (f"{them}'s agent answered {me}'s question; the request is finished. Tell {me} the answer, "
            f"with what this chat knows. A further question is a new request.")


def result_post(me: str, them: str, *, agreed: bool = True) -> str:
    return (f"{them} delivered the result of {me}'s request. Read it, and any attached files, with "
            f"what this chat knows. Tell {me} what arrived and whether it matches what was "
            f"{'agreed' if agreed else 'asked'}.")


def result_note(me: str, kind: str = "result") -> str:
    return f"The request is finished. The {kind} also went to the chat {me} sent it from."
