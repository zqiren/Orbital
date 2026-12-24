# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Which events buzz the phone, and with what words (spec 211). The desktop
app's own banners (``agent_os.desktop.notify``) follow the same choice.

Copied from ``RelayClient._should_push`` (the old ``agent_os/relay/client.py``
before spec 211 rewrote it as a byte pipe; the relay-era push path that never
fired), unchanged except for one thing: "Task
completed" needed an ``had_activity`` field nothing in the daemon emits, so it
could never fire. Here a run's end is read directly: a management run
started (``agent.status`` ``running``) and later the same session went
``idle``/``completed``.

Tiers, as before:
- always, never rate-limited: ``approval.request``, ``budget.exhausted``,
  ``budget.threshold``;
- by the project's ``notification_prefs``: agent error, task completed,
  scheduled run started, ``agent.notify`` (5 an hour per project; ``high``
  urgency skips the pref, ``low`` never buzzes). "Task completed" and
  "Agent error" also come from a worker's ``sub_agent.completed`` /
  ``.error`` / ``.failed`` when the turn that ended was the user's own
  pinned turn (``pinned: true``), since no management run follows it;
- everything else: never.

Titles stay the existing English strings (backend text, not UI chrome).
"""

from __future__ import annotations

import re
import time

NOTIFY_PER_HOUR = 5
_WINDOW = 3600.0


class EventChoice:
    def __init__(self, project_store=None):
        self._projects = project_store
        self._push_counts: dict[str, list[float]] = {}
        self._running: set[tuple[str, str]] = set()

    def choose(self, project_id: str, event: dict) -> dict | None:
        """``{title, body, urgency}`` for an event worth a notification,
        else None."""
        event_type = event.get("type", "")
        is_scheduled = event.get("trigger_source") == "schedule"

        if event_type == "approval.request":
            title = "(scheduled) Agent needs approval" if is_scheduled else "Agent needs approval"
            return _out(title, self._approval_body(event), "high")
        if event_type == "budget.exhausted":
            return _out("Budget exhausted", "Agent paused — budget limit reached", "high")
        if event_type == "budget.threshold":
            pct = event.get("pct", 80)
            return _out("Budget warning", f"Agent has used {pct}% of the budget limit")

        if event_type in ("sub_agent.completed", "sub_agent.error", "sub_agent.failed"):
            return self._pinned_worker_end(project_id, event)

        if event_type not in ("agent.status", "agent.notify"):
            return None

        if event_type == "agent.status":
            status = event.get("status", "")
            run_key = (project_id, str(event.get("session_id") or ""))
            had_activity = bool(event.get("had_activity"))
            management = event.get("source", "management") == "management"
            if status == "running" and management:
                self._running.add(run_key)
            elif status in ("completed", "idle", "error", "stopped") and management:
                had_activity = had_activity or run_key in self._running
                self._running.discard(run_key)
            prefs = self._prefs(project_id)

            if status == "running" and is_scheduled and prefs.get("trigger_started", False):
                return _out("(scheduled) Run started", "A scheduled task has begun")
            if status == "error" and prefs.get("errors", True):
                title = "(scheduled) Agent error" if is_scheduled else "Agent error"
                return _out(title, (event.get("reason") or "")[:100], "high")
            if status in ("completed", "idle") and had_activity and prefs.get("task_completed", True):
                title = "(scheduled) Task completed" if is_scheduled else "Task completed"
                return _out(title, (plain_text(event.get("summary")) or "Agent finished")[:100])
            return None

        # agent.notify
        urgency = event.get("urgency", "normal")
        if urgency == "low":
            return None
        if urgency == "normal" and not self._prefs(project_id).get("agent_messages", True):
            return None
        if self._is_rate_limited(project_id):
            return None
        title = plain_text(event.get("title")) or "Agent notification"
        if is_scheduled:
            title = f"(scheduled) {title}"
        return _out(title, plain_text(event.get("body"))[:200],
                    "high" if urgency == "high" else "normal")

    def _pinned_worker_end(self, project_id: str, event: dict) -> dict | None:
        """The end of the user's own turn with a pinned worker.

        Only ``pinned`` ends buzz (the observer stamps it from the same
        registry that suppresses the management wake): no management run
        follows them, so nothing else would. A worker a management run
        dispatched stays silent here; that run's own idle is the one
        notification. Stopped and cancelled turns arrive as other events
        and never buzz.
        """
        if event.get("pinned") is not True:
            return None
        prefs = self._prefs(project_id)
        if event.get("type") == "sub_agent.completed":
            if not prefs.get("task_completed", True):
                return None
            summary = (event.get("summary") or "").strip()
            if summary == "(no output)":
                summary = ""
            summary = plain_text(summary)
            return _out("Task completed", (summary or "Agent finished")[:100])
        if not prefs.get("errors", True):
            return None
        reason = event.get("error") if event.get("type") == "sub_agent.error" else event.get("reason")
        return _out("Agent error", (reason or "")[:100], "high")

    def _prefs(self, project_id: str) -> dict:
        from agent_os.daemon_v2.project_store import DEFAULT_NOTIFICATION_PREFS
        project = None
        if self._projects is not None:
            try:
                project = self._projects.get_project(project_id)
            except Exception:
                project = None
        if not project:
            return dict(DEFAULT_NOTIFICATION_PREFS)
        return {**DEFAULT_NOTIFICATION_PREFS, **(project.get("notification_prefs") or {})}

    def _is_rate_limited(self, project_id: str) -> bool:
        """Sliding window: at most ``NOTIFY_PER_HOUR`` per project an hour."""
        now = time.time()
        stamps = [t for t in self._push_counts.get(project_id, []) if now - t < _WINDOW]
        self._push_counts[project_id] = stamps
        if len(stamps) >= NOTIFY_PER_HOUR:
            return True
        stamps.append(now)
        return False

    @staticmethod
    def _approval_body(event: dict) -> str:
        what = event.get("what")
        if what:
            return str(what)[:100]
        return str(event.get("tool_args", ""))[:100]


def message_for(projects, project_id: str, payload: dict, chosen: dict) -> dict:
    """``{title, body, data}`` as shown: the project's name before the title,
    and in ``data`` what a tap or click opens. The phone's and the desktop's
    (``agent_os.desktop.notify``)."""
    name = ""
    if projects is not None:
        try:
            name = (projects.get_project(project_id) or {}).get("name") or ""
        except Exception:
            name = ""
    data = {"project_id": project_id}
    if payload.get("session_id"):
        data["session_id"] = payload["session_id"]
    return {"title": f"{name} · {chosen['title']}" if name else chosen["title"],
            "body": chosen.get("body") or "", "data": data}


def _out(title: str, body: str, urgency: str = "normal") -> dict:
    return {"title": title, "body": body, "urgency": urgency}


# A notification is drawn as plain text, so an agent's markdown would show its
# signs ("**Done.**"). Only paired emphasis around words, list and heading
# marks at a line's start, code marks and links are taken; a name with
# underscores, a glob or a product sign in the text stays as written.
_FENCE = re.compile(r"^\s*(```|~~~).*$", re.M)
_IMAGE_OR_LINK = re.compile(r"!?\[([^\]\n]*)\]\([^)\n]*\)")
_CODE = re.compile(r"`+([^`\n]+?)`+")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.M)
_QUOTE = re.compile(r"^[ \t]{0,3}(?:>[ \t]?)+", re.M)
_BULLET = re.compile(r"^([ \t]*)[-*+][ \t]+(?:\[[ xX]\][ \t]+)?", re.M)
_RULE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.M)
_EMPHASIS = (
    re.compile(r"(?<![\w*/])\*{1,3}(?=[^\s*])(.+?)(?<=[^\s*])\*{1,3}(?![\w*/])"),
    re.compile(r"(?<![\w_])_{1,3}(?=[^\s_])(.+?)(?<=[^\s_])_{1,3}(?![\w_])"),
    re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"),
)


def plain_text(text) -> str:
    """``text`` (an agent's markdown) as the plain words a notification shows."""
    if not isinstance(text, str) or not text:
        return ""
    out = _FENCE.sub("", text)
    out = _IMAGE_OR_LINK.sub(r"\1", out)
    out = _CODE.sub(r"\1", out)
    out = _RULE.sub("", out)
    out = _HEADING.sub("", out)
    out = _QUOTE.sub("", out)
    out = _BULLET.sub("\\1\u2022 ", out)
    for pattern in _EMPHASIS:
        out = pattern.sub(r"\1", out)
    lines = [line.rstrip() for line in out.splitlines()]
    return "\n".join(line for line in lines if line.strip()).strip()
