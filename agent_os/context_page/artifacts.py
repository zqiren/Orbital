# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""What a project's agents made, for the context page.

**What counts** is the Orbit plugin's rule (``src/orbital_plugin/core/
artifacts.py`` ``is_artifact``, copied; same owner, GPL-3.0-or-later): a file
a session made or edited for a person to read — Markdown, HTML and
documents (PDF, slides, sheets, word-processor files) — never the agents'
own notes (anything under ``orbital/`` or an agent's own folder, and the
instruction files written for agents). Code, images, data and logs are the
work itself, not what was made.

**Who made it** comes from what the app already records:

* Orbital's own sessions: the file history (``orbital/history/
  versions.jsonl``, spec 065), whose versions carry the session and agents
  that wrote them (exact for Orbital's write tools, the sessions running at
  the time for everything else). A version credited to more than one
  session (``ambiguous``) or to nobody is not counted.
* A session imported from another agent's history: the files its own write
  tools created or edited, as the app's history reader found them
  (``HistorySession.edits`` / ``creates``).

The plugin's second way (files a session's *commands* made, found by its
search index) is not ported. Read-only: the history file is parsed here, the
history store is never opened (its load may rebuild an index).
"""

from __future__ import annotations

import json
import os
import threading

PAGES = (".md", ".markdown", ".html", ".htm")
# PDF, slides, sheets, word-processor files. Not .csv (data).
DOCUMENTS = (".pdf", ".pptx", ".ppt", ".key", ".xlsx", ".xls", ".numbers",
             ".docx", ".doc", ".pages")
EXTENSIONS = PAGES + DOCUMENTS
# The instruction files written for agents, and the agents' own folders
# (the plugin's shared ones plus each of its adapters' ``instruction_file``
# and ``own_folders``).
INSTRUCTION_FILES = frozenset({"agents.md", "skill.md", "claude.md", "gemini.md"})
OWN_FOLDERS = frozenset({"orbital", ".agents", ".claude", ".codex", ".dsh", ".minimax",
                         ".cursor", ".gemini", ".pi", ".kimi", ".codebuddy", ".qwen"})
# Versions that are a write (a baseline is the first snapshot of a file that
# was already there; a delete or restore is not making it).
WRITE_KINDS = frozenset({"create", "modify"})


def is_artifact(rel: str) -> bool:
    """Whether a file (workspace-relative, any separator) counts."""
    if not isinstance(rel, str) or not rel:
        return False
    name = os.path.basename(rel).lower()
    if not name.endswith(EXTENSIONS) or name in INSTRUCTION_FILES:
        return False
    parts = rel.replace("\\", "/").split("/")[:-1]
    return not any(p.lower() in OWN_FOLDERS for p in parts)


# --------------------------------------------------------------------------
# The file history's versions, parsed incrementally (append-only file)
# --------------------------------------------------------------------------


class _Versions:
    __slots__ = ("ino", "offset", "rows")

    def __init__(self):
        self.ino = None
        self.offset = 0
        self.rows: list[dict] = []


_versions: dict[str, _Versions] = {}
_lock = threading.Lock()


def versions_path(workspace: str) -> str:
    return os.path.join(workspace, "orbital", "history", "versions.jsonl")


def read_versions(workspace: str) -> list[dict]:
    """The write versions of the history store: ``{path, ts, kind, sessions:
    [{session_id, agents}], user, orbital}`` (lean rows). The store's prune
    rewrites the file; a smaller or replaced file is read again."""
    path = versions_path(workspace)
    with _lock:
        state = _versions.get(path)
        try:
            st = os.stat(path)
        except OSError:
            _versions.pop(path, None)
            return []
        if state is None or state.ino != st.st_ino or st.st_size < state.offset:
            state = _Versions()
            state.ino = st.st_ino
            _versions[path] = state
        if st.st_size > state.offset:
            try:
                with open(path, "rb") as fh:
                    fh.seek(state.offset)
                    chunk = fh.read(st.st_size - state.offset)
            except OSError:
                return list(state.rows)
            end = chunk.rfind(b"\n")
            if end >= 0:
                for raw in chunk[:end].splitlines():
                    row = _lean(raw)
                    if row is not None:
                        state.rows.append(row)
                state.offset += end + 1
        return list(state.rows)


def _lean(raw: bytes) -> dict | None:
    try:
        rec = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(rec, dict):
        return None
    kind = rec.get("kind")
    rel = rec.get("path")
    if not isinstance(rel, str) or not rel:
        return None
    # A created file without history (spec 196 D3) is a creation too.
    if kind == "seen":
        kind = "create"
    if kind not in WRITE_KINDS:
        return None
    attrib = rec.get("attrib") if isinstance(rec.get("attrib"), dict) else {}
    akind = attrib.get("kind")
    sessions = []
    raw_sessions = attrib.get("sessions") if isinstance(attrib.get("sessions"), list) else []
    if akind in ("tool", "running") and not attrib.get("ambiguous") and len(raw_sessions) == 1:
        s = raw_sessions[0] if isinstance(raw_sessions[0], dict) else {}
        sid = s.get("session_id")
        agents = [a for a in (s.get("agents") or []) if isinstance(a, str) and a]
        if isinstance(sid, str) and sid:
            sessions.append({"session_id": sid, "agents": agents or ["orbital"]})
    ts = rec.get("ts")
    return {"path": rel.replace("\\", "/"), "ts": ts if isinstance(ts, str) else None,
            "kind": kind, "sessions": sessions,
            "user": akind == "user", "orbital": akind == "orbital"}


def memory_writers(rows: list[dict], rel: str) -> dict:
    """Who wrote a memory file, from its history: ``{"agents": [...],
    "you": bool, "last": iso or None}``."""
    agents: list[str] = []
    you = False
    last = None
    for r in rows:
        if r["path"] != rel:
            continue
        if r["ts"] and (last is None or r["ts"] > last):
            last = r["ts"]
        if r["user"]:
            you = True
        elif r["orbital"]:
            if "orbital" not in agents:
                agents.append("orbital")
        for s in r["sessions"]:
            for a in s["agents"]:
                if a not in agents:
                    agents.append(a)
    return {"agents": agents, "you": you, "last": last}
