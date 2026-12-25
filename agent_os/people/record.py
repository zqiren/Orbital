# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""``orbital/people/<name>.md``: what was said with one person in a project.
Plain text the user can read and any agent can grep. Every line of what was
said is quoted (``> ``), so it can never look like Orbital's own headings."""

from __future__ import annotations

import os

from agent_os.agent.project_paths import ProjectPaths
from agent_os.people.store import record_filename

FOLDER = "people"


def folder(workspace: str) -> str:
    return os.path.join(ProjectPaths(workspace).orbital_dir, FOLDER)


def files_folder(workspace: str, request_id: str) -> str:
    return os.path.join(folder(workspace), "files", request_id)


def append(workspace: str, contact: dict, r: dict, *, head: str, text: str,
           files: list[str] = (), due: str | None = None, at: str = "", apart: bool = False) -> None:
    """One entry. ``apart`` marks an accepted outcome or a delivered result."""
    os.makedirs(folder(workspace), exist_ok=True)
    path = os.path.join(folder(workspace), record_filename(contact))
    new = not os.path.exists(path)
    lines = [f"# {contact['name']}", ""] if new else []
    lines += [f"{'##' if apart else '###'} {at[:16].replace('T', ' ')} · {head}",
              f"Request: {r['title']} ({r['id']})", ""]
    lines += ["> " + line for line in (text or "").splitlines()] or ["> "]
    if due:
        lines += ["", f"Due: {due}"]
    if files:
        lines += ["", "Files: " + ", ".join(files)]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
