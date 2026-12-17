# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Spec 224 Part B: the "files changed" line of the end-of-turn record
message, for the pinned agent's ``[Orbital memory]`` message and the
built-in manager's ``[MEMORY]`` row alike.

Where the files come from (B1): the version-history log (``agent_os/
history``), every change credited to the session between the window's
start and its end, unioned with the turn's file-writing tool calls (today's
list) so nothing named before is lost. The log sees what shell commands and
dispatched workers wrote; the tool list covers what the log cannot (a
git-ignored or oversized file an edit tool wrote, a session in its own
worktree, which the watcher never credits). When the log has no answer
(history unavailable, the folder not watched yet, an error, the bound) the
line is built from the tool list alone, exactly as before.

What the line says (B2): up to ``MAX_NAMED`` files by name with created /
modified / deleted; past that one count with at most ``MAX_FOLDERS``
folders, largest first. Hidden paths (a segment starting with ``.``) and
anything under ``orbital/`` are never named or counted.
"""
from __future__ import annotations

import asyncio
import logging
import posixpath
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

MAX_NAMED = 10
MAX_FOLDERS = 8
# The log read runs off the event loop; past this the line is the tool list
# (the same bound as the INDEX checks beside it).
RECORD_FILES_TIMEOUT_S = 5.0
# The watcher settles a path QUIET_SECONDS (2 s) after its last event; a
# change made just before the turn ended is waited for this long at most.
PENDING_WAIT_S = 3.5
PENDING_POLL_S = 0.25

_HEADS = {
    "turn": ("Files this turn changed: ",
             "Files changed in the project during this turn "
             "(another session was also running): "),
    "run": ("Files this run changed: ",
            "Files changed in the project during this run "
            "(another session was also running): "),
    "since": ("Files changed since the last record: ",
              "Files changed in the project since the last record "
              "(another session was also running): "),
}


def _key(path: str) -> str:
    """Comparison form of a workspace-relative path (``./a`` == ``a``)."""
    p = path.strip().replace("\\", "/")
    if not p.startswith("/"):
        p = posixpath.normpath(p)
    return p


@dataclass
class RecordFiles:
    """The changed files of a record window: ``entries`` are ``(path,
    kind)`` with kind ``created`` / ``modified`` / ``deleted`` or None when
    unknown (from the tool list); ``ambiguous`` = a change in the window was
    credited to another session as well; ``source`` = ``history`` | ``tools``."""
    entries: list = field(default_factory=list)
    ambiguous: bool = False
    source: str = "tools"

    @classmethod
    def from_tools(cls, tool_files) -> "RecordFiles":
        out: list = []
        keys: set = set()
        for p in tool_files or ():
            if isinstance(p, str) and p.strip() and _key(p) not in keys:
                keys.add(_key(p))
                out.append((p, None))
        return cls(entries=out)

    @property
    def paths(self) -> list[str]:
        return [p for p, _k in self.entries]

    @property
    def created(self) -> list[str]:
        return [p for p, k in self.entries if k == "created"]


def _shown(path: str) -> bool:
    parts = [s for s in _key(path).split("/") if s not in ("", ".")]
    if not parts or parts[0] == "orbital":
        return False
    return not any(s.startswith(".") for s in parts)


def _count(n: int) -> str:
    return f"{n:,}"


def _rollup(paths: list[str]) -> str:
    """``N files in K folders: a/ 3, b/ 2, and M more folders``. Top-level
    folders; while every file sits in one folder, one level further down."""
    split = [[s for s in _key(p).split("/") if s not in ("", ".")] for p in paths]
    depth = 0
    while True:
        heads = {tuple(parts[:depth + 1]) for parts in split if len(parts) > depth + 1}
        flat = any(len(parts) <= depth + 1 for parts in split)
        if len(heads) == 1 and not flat:
            depth += 1
            continue
        break
    counts: dict[str, int] = {}
    for parts in split:
        if len(parts) > depth + 1:
            label = "/".join(parts[:depth + 1]) + "/"
        else:
            label = "/".join(parts[:depth]) + "/" if depth else "./"
        counts[label] = counts.get(label, 0) + 1
    total = _count(len(paths))
    if len(counts) == 1:
        label = next(iter(counts))
        return f"{total} files at the top level" if label == "./" else f"{total} files in {label}"
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    shown = ", ".join(f"{label} {_count(n)}" for label, n in ranked[:MAX_FOLDERS])
    rest = len(ranked) - MAX_FOLDERS
    tail = f", and {rest} more folder{'s' if rest != 1 else ''}" if rest > 0 else ""
    return f"{total} files in {len(ranked)} folders: {shown}{tail}"


def render_files(files: RecordFiles | None) -> str | None:
    """The list part of the line, or None when nothing is shown."""
    if files is None:
        return None
    entries = [(p, k) for p, k in files.entries if _shown(p)]
    if not entries:
        return None
    if len(entries) <= MAX_NAMED:
        return ", ".join(f"{p} ({k})" if k else p for p, k in entries)
    return _rollup([p for p, _k in entries])


def files_line(files: RecordFiles | None, scope: str) -> str | None:
    """The whole sentence for ``scope`` (``turn`` | ``run`` | ``since``), or
    None when no file is shown."""
    listed = render_files(files)
    if listed is None:
        return None
    plain, shared = _HEADS[scope]
    return (shared if files.ambiguous else plain) + listed


# ---------------------------------------------------------------------------
# Collecting
# ---------------------------------------------------------------------------

def _active_history():
    try:
        from agent_os.history.service import active
        return active()
    except Exception:  # noqa: BLE001
        return None


def collect(workspace: str, session_id: str | None, since: float | None,
            until: float | None, tool_files, *, history=None,
            no_active: bool = False) -> RecordFiles:
    """The window's changed files (sync; run it off the event loop).
    ``history`` defaults to the daemon's ``FileHistory`` (``no_active``:
    do not fall back to it — tests). Never raises."""
    tools = RecordFiles.from_tools(tool_files)
    if not workspace or not session_id or since is None:
        return tools
    svc = history if history is not None or no_active else _active_history()
    if svc is None:
        return tools
    try:
        found = svc.session_changes(workspace, session_id, since, until)
    except Exception:  # noqa: BLE001 — the tool list is the floor
        logger.warning("record files: the history read failed; using the tool list",
                       exc_info=True)
        return tools
    if not isinstance(found, dict):
        return tools
    entries = [(p, k) for p, k in found.get("entries") or ()
               if isinstance(p, str) and _key(p).split("/", 1)[0] != "orbital"]
    keys = {_key(p) for p, _k in entries}
    for p, k in tools.entries:
        if _key(p) not in keys:
            keys.add(_key(p))
            entries.append((p, k))
    return RecordFiles(entries=entries, ambiguous=bool(found.get("ambiguous")),
                       source="history")


async def collect_async(workspace: str, session_id: str | None, since: float | None,
                        until: float | None, tool_files, *, history=None) -> RecordFiles:
    """``collect`` off the event loop: first a short wait for changes the
    watcher is still settling, then the read, bounded by
    ``RECORD_FILES_TIMEOUT_S``. On a timeout or any failure: the tool list."""
    tool_files = list(tool_files or [])
    if not workspace or not session_id or since is None:
        return RecordFiles.from_tools(tool_files)
    svc = history if history is not None else _active_history()
    if svc is None:
        return RecordFiles.from_tools(tool_files)
    try:
        deadline = time.monotonic() + PENDING_WAIT_S
        while time.monotonic() < deadline and svc.has_pending(workspace, session_id, until):
            await asyncio.sleep(PENDING_POLL_S)
        return await asyncio.wait_for(
            asyncio.to_thread(collect, workspace, session_id, since, until, tool_files,
                              history=svc),
            timeout=RECORD_FILES_TIMEOUT_S)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — includes the timeout
        logger.warning("record files: the history read did not finish; using the tool list",
                       exc_info=True)
        return RecordFiles.from_tools(tool_files)


def iso_epoch(value) -> float | None:
    """A row timestamp (ISO or epoch) as epoch seconds, or None."""
    from agent_os.history.store import iso_to_epoch
    try:
        return iso_to_epoch(value)
    except Exception:  # noqa: BLE001
        return None


__all__ = [
    "MAX_NAMED", "MAX_FOLDERS", "RecordFiles", "collect", "collect_async",
    "files_line", "render_files", "iso_epoch",
]
