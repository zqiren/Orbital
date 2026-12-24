# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The projects the user already made in their agents (2026-12-23).

Two agents keep a project list of their own, with the names and the order the
user gave: Codex and Claude Cowork. First run imports those projects; every
other folder is only known from conversations (``import_scanner``).

* Codex: ``state_5.sqlite`` in the Codex home, tables ``projects`` and
  ``project_roots``; an install without them (or with none in them) is read
  from ``.codex-global-state.json`` (``local-projects``, ``project-order``).
* Claude Cowork (macOS): ``spaces.json`` per account under the Claude app's
  ``local-agent-mode-sessions``. Its place on Windows is not verified, so
  nothing is read there.

These are private formats of other products, so every read may fail: a
missing, locked, corrupt or changed file yields nothing and never raises, and
that agent's folders then come from its conversations. Only names, paths and
positions are read. Nothing is written, a side file included: SQLite opened
``mode=ro`` still creates ``-wal`` / ``-shm`` next to a WAL database nobody
has open, see :func:`open_sqlite_readonly`.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

from agent_os.onboarding.history_paths import (
    HistoryEnv, codex_dir as _codex_dir, folder_state, history_home,
)

logger = logging.getLogger(__name__)

AGENT_CODEX = "codex"
AGENT_CLAUDE_COWORK = "claude-cowork"

# The first run never waits long for another app's lock.
_LOCK_WAIT_S = 1.0


@dataclass
class NativeProject:
    """One folder of one project in an agent's own list. ``agents``: every
    agent that has this folder as a project, the one it is listed under
    first."""

    name: str
    path: str
    agents: list[str] = field(default_factory=list)


def native_projects(home: str | None = None, *, codex_dir: str | None = None,
                    env: HistoryEnv | None = None) -> list[NativeProject]:
    """The live native projects, in the user's order, one per folder. Never
    raises. Dead folders, containers (home, Desktop, ...) and temp folders are
    left out, but not one Orbital may not look at (``folder_state``): the
    agent's list vouches for it. A folder inside a git repo is NOT folded onto
    the repo (the user's project is that folder)."""
    from agent_os.onboarding.import_scanner import path_key

    out: dict[str, NativeProject] = {}
    try:
        base = home or history_home()
        env = env or HistoryEnv.for_home(base)
        found = [(AGENT_CODEX, p) for p in _codex(codex_dir or _codex_dir(home))]
        found += [(AGENT_CLAUDE_COWORK, p) for p in _cowork(base)]
        for agent, (name, path) in found:
            path = os.path.normpath(path)
            real = os.path.realpath(path)
            if folder_state(path) == "missing" or any(
                    env.is_container(p) or env.is_temp(p) for p in (path, real)):
                continue
            key = path_key(path)
            had = out.get(key)
            if had is None:
                out[key] = NativeProject(name=name, path=path, agents=[agent])
                continue
            if agent not in had.agents:
                had.agents.append(agent)
            # Two projects on one folder: the name the user typed, not the
            # one the app took from the folder.
            if had.name == _folder_name(had.path):
                had.name = name
    except Exception:
        logger.exception("native projects: could not read the agents' project lists")
    return list(out.values())


def native_names(home: str | None = None) -> dict[str, str]:
    """``path_key`` -> the name the user gave the project in their agent."""
    from agent_os.onboarding.import_scanner import path_key
    return {path_key(p.path): p.name for p in native_projects(home)}


def _folder_name(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


def _named(name, roots) -> list[tuple[str, str]]:
    """One project's folders as ``(name, path)``: the first carries the
    project's name, the others their folder's."""
    from agent_os.onboarding.import_scanner import strip_extended_prefix

    typed = " ".join(name.split()) if isinstance(name, str) else ""
    out = []
    for i, root in enumerate(roots):
        path = strip_extended_prefix(root) if isinstance(root, str) else ""
        if not path or not os.path.isabs(path):
            continue
        out.append((typed if i == 0 and typed else _folder_name(path), path))
    return out


def _quietly(what: str, read) -> list[tuple[str, str]]:
    """``read()``, or nothing when the file is not what we know."""
    try:
        return read()
    except Exception as e:
        logger.info("native projects: %s not read (%s)", what, e.__class__.__name__)
        return []


# --------------------------------------------------------------------------
# Codex
# --------------------------------------------------------------------------


def open_sqlite_readonly(path: str) -> sqlite3.Connection:
    """Open another program's database without leaving a trace. With no
    ``-wal`` beside it the main file is complete and nobody has it open:
    ``immutable`` reads it without locks or side files. With one, a program
    has it open (or left it): ``mode=ro`` reads through the WAL."""
    uri = Path(os.path.abspath(path)).as_uri() + "?mode=ro"
    if not os.path.exists(path + "-wal"):
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True, timeout=_LOCK_WAIT_S)


def _codex(codex_dir: str) -> list[tuple[str, str]]:
    return (_quietly("Codex projects table", lambda: _codex_table(codex_dir))
            or _quietly("Codex project list", lambda: _codex_state(codex_dir)))


def _codex_table(codex_dir: str) -> list[tuple[str, str]]:
    index = os.path.join(codex_dir, "state_5.sqlite")
    if not os.path.isfile(index):
        return []
    con = open_sqlite_readonly(index)
    try:
        rows = con.execute(
            "SELECT p.id, p.name, r.path FROM projects p"
            " JOIN project_roots r ON r.project_id = p.id"
            " ORDER BY p.position, p.id, r.position").fetchall()
    finally:
        con.close()
    projects: dict = {}
    for pid, name, path in rows:
        projects.setdefault(pid, (name, []))[1].append(path)
    return [row for name, roots in projects.values() for row in _named(name, roots)]


def _codex_state(codex_dir: str) -> list[tuple[str, str]]:
    path = os.path.join(codex_dir, ".codex-global-state.json")
    if not os.path.isfile(path):
        return []
    data = _json(path)
    projects = data.get("local-projects") or {}
    order = [i for i in data.get("project-order") or [] if isinstance(i, str) and i in projects]
    out = []
    for pid in dict.fromkeys([*order, *projects]):
        project = projects[pid]
        if isinstance(project, dict) and isinstance(project.get("rootPaths"), list):
            out += _named(project.get("name"), project["rootPaths"])
    return out


# --------------------------------------------------------------------------
# Claude Cowork
# --------------------------------------------------------------------------


def _cowork(home: str) -> list[tuple[str, str]]:
    if sys.platform != "darwin":
        return []
    root = os.path.join(home, "Library", "Application Support", "Claude",
                        "local-agent-mode-sessions")
    files = glob.glob(os.path.join(glob.escape(root), "*", "*", "spaces.json"))
    return [row for path in sorted(files)
            for row in _quietly("Claude Cowork project list", lambda p=path: _cowork_spaces(p))]


def _cowork_spaces(path: str) -> list[tuple[str, str]]:
    out = []
    for space in _json(path).get("spaces") or []:
        if isinstance(space, dict) and isinstance(space.get("folders"), list):
            out += _named(space.get("name"), [f.get("path") if isinstance(f, dict) else None
                                              for f in space["folders"]])
    return out


def _json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("not an object")
    return data
