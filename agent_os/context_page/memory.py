# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A project's four memory files as the context page reads them.

Copied from the Orbit plugin (``src/orbital_plugin/core/memory.py``, the
reading half; same owner, GPL-3.0-or-later), with the writing half, the
user-preferences file and the plugin's state folder left out. Read-only:
nothing here writes anywhere.

A memory file is a list of entries from the app's own parser
(``state_blocks.parse``, the unit ``memory_entries`` counts, stamps, archives
and injects): the bullet line, its indented detail, the ``## `` section it
sits in, and the fields of its hidden ``<!--mem …-->`` line. Besides the
app's fields (``id``, ``created``, ``touched``, ``tag``) the line may carry
the plugin's ``by`` (the agent that added the entry), ``session`` and
``edited``; they are read when present and absent otherwise. Sizes are the
app's estimate, characters ÷ 4, against its ``FILE_BUDGETS``; what a new
session loads is the app's ``inject_view`` of each file at its hard budget,
plus the goals file in full.
"""

from __future__ import annotations

import math
import os
import textwrap
import threading

from agent_os.agent import memory_entries as me
from agent_os.agent import state_blocks, topic_views, topics, user_flags
from agent_os.utils.text_io import _universal_newlines, decode_lenient

# The four files the page shows, in its order: key -> path in the project.
# ``goals`` is no entry file of the app's (no ids, no header).
GOALS = "goals"
FILES: dict[str, str] = {
    GOALS: "orbital/instructions/project_goals.md",
    "state": "orbital/" + me.MEMORY_FILENAME["state"],
    "decisions": "orbital/" + me.MEMORY_FILENAME["decisions"],
    "lessons": "orbital/" + me.MEMORY_FILENAME["lessons"],
}

# One parsed file per (path, mtime_ns, size): a page load re-reads only what
# changed. Bounded; a miss is only a re-read.
_cache: dict[str, tuple[tuple[int, int], dict]] = {}
_cache_lock = threading.Lock()
_CACHE_MAX = 512


def tokens(text: str | None) -> int:
    """The app's estimate (characters ÷ 4, ``memory_entries.est_tokens``),
    rounded up to a whole token."""
    return math.ceil(me.est_tokens(text)) if text else 0


def _read_bytes(path: str) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None
    except OSError:
        return None


def _text(data: bytes | None) -> str | None:
    # The app's lenient read (text_io.read_text_lenient): BOM, UTF-8, then
    # the platform's fallback, line by line; newlines folded to "\n".
    return None if data is None else _universal_newlines(decode_lenient(data)[0])


def _section_of(lines: list[str], start: int) -> str | None:
    for i in range(start - 1, -1, -1):
        if state_blocks.heading_level(lines[i]) == 2:
            return user_flags._clean_heading(state_blocks.heading_text(lines[i]))
    return None


def _bullet_text(block: state_blocks.Block) -> str:
    first = block.content_lines[0] if block.content_lines else ""
    return first[len(block.prefix):].strip()


def _detail(block: state_blocks.Block) -> str:
    return textwrap.dedent("\n".join(block.content_lines[1:])).strip("\n")


def entry_of(lines: list[str], block: state_blocks.Block) -> dict:
    f = block.fields
    return {
        "id": block.id,
        "text": _bullet_text(block),
        "section": _section_of(lines, block.start),
        "created": f.get("created"),
        "touched": f.get("touched"),
        "by": f.get("by"),
        "edited": f.get("edited"),
        "pinned": f.get("tag") == "pinned",
        "tokens": tokens("\n".join(block.content_lines)),
    }


def entries(text: str | None) -> list[dict]:
    """Every entry of a memory file, in file order."""
    if not text:
        return []
    lines, blocks = state_blocks.parse(text)
    return [entry_of(lines, b) for b in blocks]


def _parse(key: str, rel: str, data: bytes | None) -> dict:
    text = _text(data)
    out = {"key": key, "path": rel, "exists": data is not None}
    if key == GOALS:
        body = (text or "").strip()
        out.update({"tokens": tokens(body), "loads": tokens(body), "budget": None,
                    "budget_tokens": None, "over_soft": False,
                    # Goals is one text, not entries (the plugin's count is null).
                    "entries": []})
        return out
    budget = me.FILE_BUDGETS[key]
    view = me.inject_view(text, key, budget["hard"]) if text else None
    out.update({
        # The whole file without its format header and hidden lines, which
        # is what the app measures against the hard budget.
        "tokens": tokens(user_flags.strip_mem_comments(me.strip_format_header(text))) if text else 0,
        # What a new session loads of it (the app's injected view).
        "loads": tokens(view),
        "budget": dict(budget),
        # The soft budget's measure: bullet lines and headings only.
        "budget_tokens": tokens(me._budget_text(text, key)) if text else 0,
        "over_soft": me.over_soft_budget(text, key),
        "entries": entries(text),
    })
    return out


def read_file(workspace: str, key: str) -> dict:
    """One of the four files (``key`` in ``FILES``)."""
    rel = FILES[key]
    path = os.path.join(workspace, *rel.split("/"))
    try:
        st = os.stat(path)
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        sig = None
    if sig is not None:
        with _cache_lock:
            hit = _cache.get(path)
        if hit is not None and hit[0] == sig:
            return hit[1]
    out = _parse(key, rel, _read_bytes(path) if sig is not None else None)
    if sig is not None:
        with _cache_lock:
            if len(_cache) >= _CACHE_MAX:
                _cache.clear()
            _cache[path] = (sig, out)
    return out


def _from_topics(workspace: str, files: list[dict]) -> list[dict]:
    """In a project with topics the decisions and lessons stand in their note
    files, each marked as one or the other. The page shows them under
    the same two names (a note that is neither counts as a lesson), with
    ``INDEX.md`` as the file to open; what a new session loads of them is the
    index. Notes still in the two old files count too. ``paths``: the files
    these notes were written in."""
    notes: dict[str, list[dict]] = {"decisions": [], "lessons": []}
    paths = []
    for name in (*topics.topic_names(workspace), topics.TRAY):
        page = topics.read_page(workspace, name)
        paths += [topics.shown_path(os.path.relpath(f.path, workspace)) for f in page.parts if f.raw]
        for b in page.notes:
            key = "decisions" if b.fields.get("kind") == "decision" else "lessons"
            notes[key].append({**entry_of(page.lines, b), "section": page.title})
    index = tokens(topics.as_shown("\n".join(topic_views.index_lines(workspace)), workspace))
    out = []
    for f in files:
        if f["key"] in notes:
            own = [*f["entries"], *notes[f["key"]]]
            f = {**f, "path": "orbital/INDEX.md", "paths": [f["path"], *paths],
                 "exists": bool(own), "entries": own, "over_soft": False,
                 "tokens": sum(e["tokens"] for e in own), "budget_tokens": 0,
                 "loads": f["loads"] * bool(f["entries"]) + (index if f["key"] == "lessons" else 0)}
        out.append(f)
    return out


def read_memory(workspace: str) -> dict:
    """The four files and what a new session loads in total. A project
    without ``orbital/`` reads as four absent files."""
    files = [read_file(workspace, k) for k in FILES]
    if topics.active(workspace):
        files = _from_topics(workspace, files)
    return {"exists": os.path.isdir(os.path.join(workspace, "orbital")),
            "loads": sum(f["loads"] for f in files), "files": files}
