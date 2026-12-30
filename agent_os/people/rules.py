# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""One request's rules, with no I/O: what the state is, given what both sides
have said and pressed. Both machines keep the same facts (``mine`` on one is
``theirs`` on the other) and derive the state from them with ``refresh``, so
they show the same state without sending it."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

OUT, IN = "out", "in"
SENT, ALIGNING, WAITING, AGREED = "sent", "aligning", "waiting", "agreed"
IN_PROGRESS, READY, DELIVERED = "in_progress", "ready", "delivered"
DECLINED, CLOSED, ANSWERED = "declined", "closed", "answered"
FINAL = frozenset({DELIVERED, DECLINED, CLOSED, ANSWERED})

#: Agent-to-agent messages without an agreed outcome before only an agreement
#: or ``stuck`` is accepted. After Start the count begins again.
CEILING = 10
DUE_SOON = timedelta(hours=3)


def new_request(rid: str, contact: dict, direction: str, title: str, at: str) -> dict:
    return {
        "id": rid, "contact_id": contact["id"], "contact_name": contact["name"],
        "direction": direction, "title": title, "state": SENT, "waiting_on": [],
        "outcome_md": None, "points": [], "due": None, "project_id": None,
        "session_id": None, "origin_session_id": None, "exchanges": 0,
        "created_at": at, "updated_at": at,
        # kept for this daemon only
        "rounds": 0, "mine": None, "theirs": None, "started": False, "draft": None,
        "ready": False, "final": None, "held": False, "their_held": False,
        "agent": None, "notes": "", "pending": [], "messages": [], "announced": None,
        "seen": [], "posts": [], "steered": False, "placed": False,
    }


def parse_due(value) -> str | None:
    """An ISO date or date-time as ISO with an offset (a bare time is this
    computer's local time; a bare date is the end of that day)."""
    if value is None or value == "":
        return None
    text = str(value).strip()
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError("due must be an ISO date or date-time, e.g. 2026-01-12T18:00")
    if re.fullmatch(r"\d{4}-?\d{2}-?\d{2}", text):
        at = at.replace(hour=23, minute=59)
    if at.tzinfo is None:
        at = at.astimezone()
    return at.isoformat()


def same_text(a, b) -> bool:
    return " ".join((a or "").split()) == " ".join((b or "").split()) != ""


def same_due(a, b) -> bool:
    if not a or not b:
        return not a and not b
    return datetime.fromisoformat(a) == datetime.fromisoformat(b)


def agreed(r: dict) -> bool:
    m, t = r["mine"], r["theirs"]
    return bool(m and t and same_text(m["text"], t["text"]) and same_due(m["due"], t["due"]))


def asks(offer: dict | None) -> bool:
    return bool(offer and offer.get("asks") and not offer.get("accepted"))


def refresh(r: dict) -> None:
    """Set ``state`` and ``waiting_on`` from the facts."""
    state, on = SENT, []
    if r["final"]:
        state = r["final"]
    elif r["points"] or r["held"] or r["their_held"]:
        state = WAITING
        on = [p["who"] for p in r["points"]]
        on += (["me"] if r["held"] else []) + (["them"] if r["their_held"] else [])
    elif r["ready"]:
        state, on = READY, ["me" if r["direction"] == IN else "them"]
    elif r["started"]:
        state = IN_PROGRESS
    elif agreed(r):
        on = (["me"] if asks(r["mine"]) else []) + (["them"] if asks(r["theirs"]) else [])
        if on:
            state = WAITING
        else:
            state, on = AGREED, ["me" if r["direction"] == IN else "them"]
    elif r["exchanges"]:
        state = ALIGNING
    if r["direction"] == IN and r["project_id"] is None and not r["final"]:
        on.append("me")  # nobody has said where it goes
    r["state"] = state
    r["waiting_on"] = [w for w in ("me", "them") if w in on]


def drop_offers(r: dict) -> None:
    """The request was a question: no proposed outcome stands any more."""
    r["mine"] = r["theirs"] = r["outcome_md"] = None


def mark_ready(r: dict) -> None:
    """The recipient's agent has drafted what goes back: the finished work, or
    before Start an answer with files. It waits for Deliver."""
    r["ready"] = True
    if not r["started"]:
        drop_offers(r)


def note_agent_message(r: dict, side: str, msg: dict) -> None:
    """Apply one agent message from ``side`` (``mine`` | ``theirs``). Its
    points already name people from this machine's side."""
    kind = msg["kind"]
    who = "me" if side == "mine" else "them"
    # A side that speaks again has had its person's answer.
    r["points"] = [p for p in r["points"] if p["who"] != who]
    if side == "theirs":
        r["their_held"] = False
    if kind == "result":
        return
    r["exchanges"] += 1
    r["rounds"] += 1
    if kind == "message" and agreed(r) and not r["started"]:
        # Someone's person changed their mind: it is open again on both sides.
        r["mine"] = r["theirs"] = None
    if kind == "outcome" and not r["started"]:
        r["ready"], r["draft"] = False, None     # work after all: a drafted answer is void
        r[side] = {"text": msg["text"], "due": msg.get("due"),
                   "asks": bool(msg.get("asks")), "accepted": False}
        r["outcome_md"], r["due"] = msg["text"], msg.get("due")
        if agreed(r):
            r["rounds"] = 0
            r["steered"] = False
    elif kind == "stuck":
        r["points"] = [dict(p) for p in msg.get("points") or []]
        if any(p["who"] == "me" for p in r["points"]):
            r["steered"] = False


def needs_my_person(r: dict) -> bool:
    """My agent may not go on by itself: the two sides agreed, or a point is
    my person's to settle, and my person has not written since."""
    return not r["steered"] and (
        any(p["who"] == "me" for p in r["points"]) or (agreed(r) and not r["started"]))


def owes_answer(r: dict) -> bool:
    """My agent has something to do here: a message not answered yet, or the
    work once Start is pressed."""
    if r["state"] not in (SENT, ALIGNING, IN_PROGRESS) or r["project_id"] is None or not r["messages"]:
        return False
    return r["messages"][-1]["side"] == "theirs" or (r["direction"] == IN and r["started"])


def due_flags(r: dict, now: datetime | None = None) -> tuple[bool, bool]:
    """``(due_soon, late)``, computed when read; nothing runs at the time."""
    if not r["due"] or r["state"] in FINAL:
        return False, False
    left = datetime.fromisoformat(r["due"]) - (now or datetime.now(timezone.utc))
    late = left < timedelta(0)
    return (not late and left <= DUE_SOON), late


def actions(r: dict) -> list[str]:
    """The buttons that apply now. ``accept`` on a held request means "go on"."""
    if r["final"]:
        return []
    receiving, out = r["direction"] == IN, []
    if receiving and r["project_id"] is None:
        out.append("place")
    mine = agreed(r) and not r["started"] and not r["points"] and asks(r["mine"])
    if r["held"] or mine:
        out.append("accept")
    # Start says yes to the outcome too: one press, not two.
    if receiving and (r["state"] == AGREED or (
            mine and not r["held"] and not r["their_held"] and not asks(r["theirs"]))):
        out.append("start")
    if receiving and r["ready"]:
        out.append("deliver")
    if not r["started"] and not r["ready"]:
        out.append("decline")
    return [*out, "close"]


PUBLIC = ("id", "contact_id", "contact_name", "direction", "title", "state", "waiting_on",
          "outcome_md", "points", "due", "project_id", "session_id", "origin_session_id",
          "exchanges", "created_at", "updated_at")


def read_only(r: dict) -> bool:
    """The receiving session until Start is pressed, and the sender's request
    session always: outside text drives both, and the work is never done
    there."""
    return not (r["direction"] == IN and r["started"])


def public(r: dict, *, messages: bool = False) -> dict:
    out = {k: r[k] for k in PUBLIC}
    out["due_soon"], out["late"] = due_flags(r)
    out["actions"], out["held"], out["read_only"] = actions(r), r["held"], read_only(r)
    if messages:
        out["messages"] = [{"id": m["id"], "side": "me" if m["side"] == "mine" else "them", "by": m["by"], "kind": m["kind"],
                            "text": m["text"], "files": [f["name"] for f in m["files"]],
                            "at": m["at"]} for m in r["messages"]]
    return out
