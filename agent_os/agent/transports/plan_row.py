# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A worker's plan, as one row in its activity.

ACP plan updates, Cursor's ``update_todos``, Codex's ``turn/plan/updated``
and Claude Code's TodoWrite all describe the same thing: a list of steps
with a status each. They ride the surface the worker's activity already has,
a tool row: named Plan, its detail the progress and the current step, its
result the checklist. Every update carries the whole list (ACP and Codex
replace the plan each time), sent under one tool_call_id per turn so the row
is rewritten in place rather than repeated.

    entries = [{"content": str, "status": "pending" | "in_progress" | "completed"}]
"""

from __future__ import annotations

from typing import Any

from agent_os.agent.transports.base import TransportEvent

PLAN_ROW_NAME = "Plan"
_MARKS = {"completed": "✓", "in_progress": "▸", "pending": "○"}


def plan_status(value: Any) -> str:
    """Any agent's step status in the three the row knows."""
    text = str(value or "").lower().replace("-", "_")
    if text in ("completed", "complete", "done"):
        return "completed"
    if text in ("in_progress", "inprogress", "active", "running"):
        return "in_progress"
    return "pending"


def checklist(entries: list[dict]) -> str:
    return "\n".join(f"{_MARKS[plan_status(e.get('status'))]} {e.get('content', '')}"
                     for e in entries)


def plan_row_event(entries: list[dict], row_id: str) -> TransportEvent:
    done = sum(1 for e in entries if plan_status(e.get("status")) == "completed")
    current = next((e for e in entries if plan_status(e.get("status")) == "in_progress"), None)
    current = current or next(
        (e for e in entries if plan_status(e.get("status")) == "pending"), None)
    description = f"{done}/{len(entries)}"
    if current is not None:
        description += f" · {current.get('content', '')}"
    return TransportEvent("tool_result", {
        "tool_call_id": row_id,
        "tool_name": PLAN_ROW_NAME,
        "status": "completed",
        "tool_input": {"description": description},
        "content": checklist(entries),
        "is_error": False,
        # Spec 222 §5.2: the list itself, for the session row's progress.
        # Transport metadata only: the worker transcript keeps the display
        # slice (worker_display_meta), which does not copy it.
        "plan_entries": [{"content": str(e.get("content", "")),
                          "status": plan_status(e.get("status"))} for e in entries],
    }, "")
