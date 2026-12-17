# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The documents agents wrote, across projects, for the Artifacts page
(spec 225 §5.3).

**What counts**: ``artifacts.is_reader_document`` (pages, documents and the
images the preview can show; never code, data or video; never under a
hidden folder, an agent's own folder or a dependency/build folder).

**Which session**: the file history (``orbital/history/versions.jsonl``,
spec 065) credits each write to the sessions live at the time. Only a write
credited to exactly one session counts (the project page's rule,
``artifacts._lean``): ``tool`` (Orbital's own write tools: **exact**) or
``running`` (the file watcher, while that one session was running:
**inferred**). A file is one item keyed by its path; its session and time are
those of its latest credited write, so a file edited again by a later session
moves to that session and to the top. Binary files (images, most PDFs) have
no history after they are created (``history.service``: one ``seen`` line),
so a rewrite of one does not move it.

**Capture folders**: a folder holding more than ``CAPTURE_IMAGES`` images an
agent wrote is a capture (a film rig's frames, a recorder's stills): its
images are not listed (its documents still are). On the owner's machine
(2026-12-17) this takes ``orbital-marketing`` from 42,551 listed images to
2,655, all of them in folders a person made (screenshot sets, film stills).

**The index**: per project, built the way ``artifacts.read_versions`` reads
the file (offset + inode; read again from zero when the file shrinks or is
replaced: the store's prune rewrites it), but folded as it reads and keeping
only reader documents. A line whose path is plainly not one is skipped
before it is parsed. Read-only: the history store is never opened.

**At list time** each item returned is checked on disk (one ``stat``); a file
no longer there is dropped from the index (a later write brings it back).
"""

from __future__ import annotations

import json
import os
import threading
from typing import Callable

from agent_os.context_page import artifacts as art

# More images than this in one folder: a capture, not documents (see above).
CAPTURE_IMAGES = 200
SESSION_PAGE = 60
_BLOCK = 1 << 20
MAX_SESSION_PAGE = 200

_KINDS = {
    ".md": "md", ".markdown": "md", ".html": "html", ".htm": "html", ".pdf": "pdf",
    ".xlsx": "sheet", ".xls": "sheet", ".numbers": "sheet",
    ".pptx": "deck", ".ppt": "deck", ".key": "deck",
    ".docx": "doc", ".doc": "doc", ".pages": "doc",
}
_PATH_KEY = b'"path":'


def kind_of(rel: str) -> str:
    """``md | html | pdf | sheet | deck | doc | image``."""
    low = rel.lower()
    dot = low.rfind(".")
    return _KINDS.get(low[dot:], "image") if dot >= 0 else "image"


def _is_image(rel: str) -> bool:
    return rel.lower().endswith(art.READER_IMAGES)


def _folder(rel: str) -> str:
    i = rel.rfind("/")
    return rel[:i] if i >= 0 else ""


class Item:
    __slots__ = ("session_id", "agents", "at", "first_at", "exact")

    def __init__(self, session_id: str, agents: tuple, at: str, exact: bool):
        self.session_id = session_id
        self.agents = agents
        self.at = at
        self.first_at = at
        self.exact = exact


class _Index:
    __slots__ = ("ino", "offset", "items", "folder_images", "captures")

    def __init__(self, ino):
        self.ino = ino
        self.offset = 0
        self.items: dict[str, Item] = {}
        # folder -> how many images in it are (or were) in ``items``
        self.folder_images: dict[str, int] = {}
        self.captures: set[str] = set()


_indexes: dict[str, _Index] = {}
_lock = threading.Lock()


def _plain_path(raw: bytes) -> str | None:
    """A history line's path read without parsing the line, when it holds no
    escape (most lines); None when it must be parsed to be known."""
    i = raw.find(_PATH_KEY)
    if i < 0:
        return None
    j = raw.find(b'"', i + len(_PATH_KEY))
    if j < 0:
        return None
    k = raw.find(b'"', j + 1)
    if k < 0:
        return None
    path = raw[j + 1:k]
    if b"\\" in path:
        return None
    try:
        return path.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _skip_unparsed(idx: "_Index", raw: bytes) -> bool:
    """Whether a line is plainly of no use, told without parsing it: its
    path is not a reader document's, or is an image in a capture folder (a
    film rig's frames: tens of thousands of lines)."""
    path = _plain_path(raw)
    if path is None:
        return False
    if not path.lower().endswith(art.READER_EXTENSIONS):
        return True
    return bool(idx.captures) and _is_image(path) and _folder(path) in idx.captures


def _fold(idx: _Index, raw: bytes) -> None:
    if _skip_unparsed(idx, raw):
        return
    try:
        rec = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return
    if not isinstance(rec, dict):
        return
    kind = rec.get("kind")
    if kind == "seen":
        kind = "create"
    if kind not in art.WRITE_KINDS:
        return
    attrib = rec.get("attrib") if isinstance(rec.get("attrib"), dict) else {}
    akind = attrib.get("kind")
    sessions = attrib.get("sessions") if isinstance(attrib.get("sessions"), list) else []
    if akind not in ("tool", "running") or attrib.get("ambiguous") or len(sessions) != 1:
        return
    s = sessions[0] if isinstance(sessions[0], dict) else {}
    sid = s.get("session_id")
    ts = rec.get("ts")
    if not isinstance(sid, str) or not sid or not isinstance(ts, str):
        return
    rel = art.confined(rec.get("path"))
    if rel is None or not art.is_reader_document(rel):
        return
    image = _is_image(rel)
    folder = _folder(rel) if image else None
    if image and folder in idx.captures:
        return
    item = idx.items.get(rel)
    if item is None:
        agents = tuple(a for a in (s.get("agents") or []) if isinstance(a, str) and a) or ("orbital",)
        idx.items[rel] = Item(sid, agents, ts, akind == "tool")
        if image:
            n = idx.folder_images.get(folder, 0) + 1
            idx.folder_images[folder] = n
            if n > CAPTURE_IMAGES:
                _capture(idx, folder)
        return
    if ts < item.first_at:
        item.first_at = ts
    if ts >= item.at:
        item.at = ts
        item.session_id = sid
        item.agents = tuple(a for a in (s.get("agents") or []) if isinstance(a, str) and a) or ("orbital",)
        item.exact = akind == "tool"


def _capture(idx: _Index, folder: str) -> None:
    idx.captures.add(folder)
    idx.folder_images.pop(folder, None)
    gone = [p for p in idx.items if _is_image(p) and _folder(p) == folder]
    for p in gone:
        del idx.items[p]


def project_items(workspace: str) -> dict[str, Item]:
    """The project's reader documents, ``{rel path: Item}`` (a snapshot)."""
    path = art.versions_path(workspace)
    with _lock:
        idx = _indexes.get(path)
        try:
            st = os.stat(path)
        except OSError:
            _indexes.pop(path, None)
            return {}
        if idx is None or idx.ino != st.st_ino or st.st_size < idx.offset:
            idx = _Index(st.st_ino)
            _indexes[path] = idx
        if st.st_size > idx.offset:
            # In blocks, so a cold read of a large history (tens of MB) never
            # holds the whole file and its lines at once.
            try:
                with open(path, "rb") as fh:
                    fh.seek(idx.offset)
                    left = st.st_size - idx.offset
                    carry = b""
                    while left > 0:
                        block = fh.read(min(_BLOCK, left))
                        if not block:
                            break
                        left -= len(block)
                        chunk = carry + block
                        end = chunk.rfind(b"\n")
                        if end < 0:
                            carry = chunk
                            continue
                        for raw in chunk[:end].split(b"\n"):
                            if raw:
                                _fold(idx, raw)
                        idx.offset += end + 1
                        carry = chunk[end + 1:]
            except OSError:
                pass
        return dict(idx.items)


def _forget_item(workspace: str, rel: str) -> None:
    with _lock:
        idx = _indexes.get(art.versions_path(workspace))
        if idx is not None:
            idx.items.pop(rel, None)


def index_stats() -> dict:
    """Entries and lines' bytes read, for measuring (not served)."""
    with _lock:
        return {"projects": len(_indexes),
                "items": sum(len(i.items) for i in _indexes.values()),
                "captures": sum(len(i.captures) for i in _indexes.values()),
                "bytes_read": sum(i.offset for i in _indexes.values())}


def reset() -> None:
    with _lock:
        _indexes.clear()


# --------------------------------------------------------------------------
# The listing
# --------------------------------------------------------------------------


def _session_meta(entries: list[dict]) -> tuple[dict, dict]:
    """(alias -> entry for the sessions a person sees, alias -> entry for the
    others: automation runs' and the memory session's)."""
    from agent_os.context_page.page import is_listed
    listed: dict[str, dict] = {}
    other: dict[str, dict] = {}
    for e in entries or []:
        if not isinstance(e, dict) or not isinstance(e.get("session_id"), str):
            continue
        target = listed if (is_listed(e) or e.get("trigger_type")) and e.get("origin") != "memory" else other
        for key in (e["session_id"], e.get("session_uuid")):
            if isinstance(key, str) and key:
                target.setdefault(key, e)
    return listed, other


def _file_info(workspace: str, rel: str) -> tuple[int, str] | None:
    """(size, mtime ISO) of the file, or None when it is not there."""
    try:
        st = os.stat(os.path.join(workspace, *rel.split("/")))
    except OSError:
        return None
    import stat as _stat
    if not _stat.S_ISREG(st.st_mode):
        return None
    return st.st_size, art._iso(st.st_mtime)


def _item_out(rel: str, it: Item, info: tuple[int, str]) -> dict:
    return {"path": rel, "name": rel.rsplit("/", 1)[-1], "kind": kind_of(rel), "at": it.at,
            "attrib": "exact" if it.exact else "inferred", "size": info[0], "mtime": info[1]}


def _take(workspace: str, rows: list[tuple[str, Item]], start: int, count: int) -> tuple[list[dict], int]:
    """Up to ``count`` items from ``rows[start:]`` that are still on disk;
    a missing one is dropped from the index. Returns (items, how many rows
    were dropped)."""
    out: list[dict] = []
    dropped = 0
    i = start
    while i < len(rows) and len(out) < count:
        rel, it = rows[i]
        info = _file_info(workspace, rel)
        if info is None:
            _forget_item(workspace, rel)
            dropped += 1
        else:
            out.append(_item_out(rel, it, info))
        i += 1
    return out, dropped


def list_artifacts(projects: list[dict], sessions_of: Callable[[str], list[dict]], *,
                   q: str = "", project_id: str | None = None, session: str | None = None,
                   limit_sessions: int = 30, per_session: int = 8, cursor: str | None = None,
                   limit: int = SESSION_PAGE) -> dict:
    """The Artifacts page's answer (spec 225 §5.3.3).

    ``projects``: the projects in scope (the caller applies the privacy
    toggle). ``sessions_of(project_id)``: that project's session list (only
    asked for projects that have documents). ``session`` = ``<project id>/
    <session id>``: that one session's items in full, ``limit`` at a time
    from ``cursor``. Otherwise sessions newest first, ``limit_sessions`` at a
    time from ``cursor``, each with its first ``per_session`` items and its
    ``total``. ``q`` matches file, session and project names, any case."""
    needle = (q or "").strip().casefold()
    want_pid = want_sid = None
    if session:
        want_pid, _, want_sid = session.partition("/")
        if not want_sid:
            return {"sessions": [], "next_cursor": None}
    try:
        offset = max(0, int(cursor)) if cursor else 0
    except ValueError:
        offset = 0

    groups: dict[tuple[str, str], dict] = {}
    for project in projects:
        pid = project.get("project_id")
        workspace = project.get("workspace")
        if not isinstance(pid, str) or not isinstance(workspace, str) or not workspace:
            continue
        if project_id and pid != project_id:
            continue
        if want_pid and pid != want_pid:
            continue
        items = project_items(workspace)
        if not items:
            continue
        try:
            entries = sessions_of(pid)
        except Exception:
            entries = []
        listed, other = _session_meta(entries)
        pname = project.get("name") or pid
        scratch = bool(project.get("is_scratch"))
        for rel, it in items.items():
            entry = listed.get(it.session_id)
            sid = entry["session_id"] if entry else (other.get(it.session_id) or {}).get("session_id", it.session_id)
            if want_sid and sid != want_sid and it.session_id != want_sid:
                continue
            key = (pid, sid)
            g = groups.get(key)
            if g is None:
                g = groups[key] = {
                    "project_id": pid, "project_name": pname, "scratch": scratch, "workspace": workspace,
                    "session_id": sid, "entry": entry, "rows": [], "at": "",
                }
            g["rows"].append((rel, it))
            if it.at > g["at"]:
                g["at"] = it.at

    out_groups = []
    for g in groups.values():
        entry = g["entry"]
        name = entry.get("name") if entry else None
        name = name if isinstance(name, str) and name.strip() else None
        rows = g["rows"]
        if needle:
            whole = (name and needle in name.casefold()) or needle in str(g["project_name"]).casefold()
            if not whole:
                rows = [r for r in rows if needle in r[0].rsplit("/", 1)[-1].casefold()]
            if not rows:
                continue
        rows.sort(key=lambda r: (r[1].at, r[0]), reverse=True)
        g["rows"] = rows
        g["name"] = name
        g["at"] = rows[0][1].at
        out_groups.append(g)
    out_groups.sort(key=lambda g: (g["at"], g["project_id"], g["session_id"]), reverse=True)

    def head(g: dict) -> dict:
        from agent_os.context_page.page import session_agent
        entry = g["entry"]
        return {
            "project_id": g["project_id"], "project_name": g["project_name"], "scratch": g["scratch"],
            "session_id": g["session_id"],
            "session_uuid": entry.get("session_uuid") if entry else None,
            "name": g["name"], "agent": session_agent(entry) if entry else None,
            "listed": entry is not None, "at": g["at"], "total": len(g["rows"]),
        }

    if want_sid:
        if not out_groups:
            return {"sessions": [], "next_cursor": None}
        g = out_groups[0]
        size = max(1, min(int(limit or SESSION_PAGE), MAX_SESSION_PAGE))
        items, dropped = _take(g["workspace"], g["rows"], offset, size)
        end = offset + len(items) + dropped
        body = head(g)
        body["total"] = len(g["rows"]) - dropped
        body["items"] = items
        return {"sessions": [body], "next_cursor": str(end) if end < len(g["rows"]) else None}

    size = max(1, min(int(limit_sessions or 30), 100))
    per = max(1, min(int(per_session or 8), 24))
    page: list[dict] = []
    i = offset
    while i < len(out_groups) and len(page) < size:
        g = out_groups[i]
        i += 1
        items, dropped = _take(g["workspace"], g["rows"], 0, per)
        if not items:
            continue
        body = head(g)
        body["total"] = len(g["rows"]) - dropped
        body["items"] = items
        page.append(body)
    return {"sessions": page, "next_cursor": str(i) if i < len(out_groups) else None}
