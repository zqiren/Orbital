# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""What a project's agents made, for the context page.

**What counts** (2026-12-03, ``is_drawn``): every document an agent is
recorded writing, exactly as the documents-only rule listed it, and the code,
markup, config, data and scripts it wrote: code an agent wrote is the
project's context as much as its pages. Never the agents' own notes
(anything under ``orbital/`` or an agent's own folder, and the instruction
files written for agents), nor a path that leaves the folder; and of what is
not a document, never media, fonts, binaries or logs (``NOT_DRAWN``: the
by-products that swamped real projects' pictures) nor what is obviously not
work (anything under ``SKIP_FOLDERS`` or a hidden folder, and hidden files).

**Documents** are the Orbit plugin's rule (``src/orbital_plugin/core/
artifacts.py`` ``is_artifact``, copied; same owner, GPL-3.0-or-later): a file
made for a person to read — Markdown, HTML and documents (PDF, slides,
sheets, word-processor files) and finished video (the app's addition; the
plugin's rule has no video). Each listed file says whether it is one (the
page lists them first). A file no agent is recorded writing is listed only
when it is a document (``found_files``).

**Who made it** comes from what the app already records:

* Orbital's own sessions: the file history (``orbital/history/
  versions.jsonl``, spec 065), whose versions carry the session and agents
  that wrote them (exact for Orbital's write tools, the sessions running at
  the time for everything else). A version credited to more than one
  session (``ambiguous``) or to nobody is not counted.
* A session imported from another agent's history: the files its own write
  tools created or edited, as the app's history reader found them
  (``HistorySession.edits`` / ``creates``), and the files its *commands*
  made (a shell redirect, a script, a build writing a PDF:
  ``HistorySession.made``), found once by the history scanner's own pass
  (``onboarding/commands_made.py``, the plugin's ``made_by_commands`` rule
  ported), never on a page load. The page credits such a file only when no
  other session claims it (``page._native_written``).

Read-only: the history file is parsed here, the history store is never
opened (its load may rebuild an index).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone

PAGES = (".md", ".markdown", ".html", ".htm")
# PDF, slides, sheets, word-processor files. Not .csv (data).
DOCUMENTS = (".pdf", ".pptx", ".ppt", ".key", ".xlsx", ".xls", ".numbers",
             ".docx", ".doc", ".pages")
# Finished video (a video project's outputs). Not images (a design or site
# folder holds tens of thousands).
VIDEOS = (".mp4", ".mov", ".webm", ".m4v")
EXTENSIONS = PAGES + DOCUMENTS + VIDEOS
# What an agent wrote that is NOT a document and is still not listed
# (2026-12-03): images, audio, fonts, archives and binaries, and logs. A
# film rig captures tens of thousands of frames while a session runs (the
# file history credits every one to it: 33,818 files to one session on
# Orbital-marketing, 4,362 of the 5,000 listed), a prototype keeps hundreds
# of screenshots, a probe its logs: on real projects they set the picture
# far more than the code did. They are by-products of the work, not the work
# a person would recognise. Code, markup (``.svg`` included: an agent writes
# it as text), config, data (``.json``, ``.csv``, ``.txt``, ``.yaml``,
# ``.jsonl``, ...) and scripts stay listed. Never applied to a document
# (``is_artifact``): finished video stays one, and the sets are disjoint
# from ``EXTENSIONS``.
IMAGES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
          ".avif", ".ico", ".icns", ".psd", ".raw", ".dng", ".cr2", ".nef", ".arw")
AUDIO = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".aif", ".aiff",
         ".wma", ".caf", ".mid", ".midi")
FONTS = (".ttf", ".otf", ".ttc", ".woff", ".woff2", ".eot")
# Archives, installers, compiled code, databases, pickled data and model
# weights: nothing a person reads as the work.
BINARIES = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".zst",
            ".dmg", ".pkg", ".iso", ".msi", ".deb", ".rpm", ".apk", ".ipa", ".exe",
            ".dll", ".so", ".dylib", ".o", ".a", ".lib", ".bin", ".wasm", ".node",
            ".pyc", ".pyo", ".class", ".jar", ".whl",
            ".db", ".sqlite", ".sqlite3", ".db-journal", ".db-wal", ".db-shm",
            ".sqlite-journal", ".sqlite-wal", ".sqlite-shm",
            ".pkl", ".pickle", ".npy", ".npz", ".pt", ".pth", ".onnx", ".safetensors", ".ckpt", ".h5")
# A process's output captured to a file (``.out`` / ``.err``: its stdout and
# stderr).
LOGS = (".log", ".out", ".err")
NOT_DRAWN = IMAGES + AUDIO + FONTS + BINARIES + LOGS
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
    """Whether a file (workspace-relative, any separator) is a document: what
    the folder's own files are listed by, and an agent's file's ``document``
    mark."""
    if not isinstance(rel, str) or not rel:
        return False
    name = os.path.basename(rel).lower()
    if not name.endswith(EXTENSIONS) or name in INSTRUCTION_FILES:
        return False
    parts = rel.replace("\\", "/").split("/")[:-1]
    return not any(p.lower() in OWN_FOLDERS for p in parts)


# Spec 225: the images the reader can show (``files_v2.IMAGE_EXTENSIONS``).
READER_IMAGES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
READER_EXTENSIONS = PAGES + DOCUMENTS + READER_IMAGES


def is_reader_document(rel) -> bool:
    """Whether a file belongs on the Artifacts page (spec 225 §5.3.1): a page
    or a document as ``is_artifact`` takes it, or an image the preview can
    show; never video, data or code. A path inside the folder only, never an
    instruction file, and none of its folders hidden, one of the agents' own
    (``OWN_FOLDERS``: ``.claude/worktrees`` included) or one of
    ``SKIP_FOLDERS``; the file itself not hidden."""
    rel = confined(rel)
    if rel is None:
        return False
    parts = rel.split("/")
    name = parts[-1]
    low = name.lower()
    if not low.endswith(READER_EXTENSIONS) or low in INSTRUCTION_FILES or name.startswith("."):
        return False
    for p in parts[:-1]:
        if p.startswith(".") or p.lower() in OWN_FOLDERS or p in SKIP_FOLDERS:
            return False
    return True


def is_drawn(rel) -> bool:
    """Whether a file an agent is recorded writing is listed (and counted).

    A path inside the folder (``confined``) only. A **document** is listed
    exactly when the documents-only rule (v0.26.0) listed it:
    ``is_artifact``, nothing more (a ``docs/build/`` page, a hidden
    ``.notes.md`` and a page under ``node_modules`` included: that rule
    never looked at folders an agent wrote into, and what it drew must not
    disappear). **Anything else**: not an instruction file, not of a format
    in ``NOT_DRAWN`` (media, fonts, binaries, logs), under none of the
    agents' own folders (``OWN_FOLDERS``), none of ``SKIP_FOLDERS`` and no
    hidden folder, and not itself hidden (the folder walk's own rule: what
    Finder hides stays hidden here too)."""
    rel = confined(rel)
    if rel is None:
        return False
    if is_artifact(rel):
        return True
    parts = rel.split("/")
    name = parts[-1].lower()
    if name in INSTRUCTION_FILES or name.endswith(NOT_DRAWN):
        return False
    for p in parts[:-1]:
        if p.startswith(".") or p.lower() in OWN_FOLDERS or p in SKIP_FOLDERS:
            return False
    return not parts[-1].startswith(".")


def confined(rel) -> str | None:
    """A recorded path as one inside the project folder (``/`` between its
    parts, no ``.`` or empty part), or None when it is not one: not a
    string, empty, absolute (a leading ``/`` or ``\\``, a UNC or device
    path), carrying a drive (``C:/x``, ``C:x``, in any part: joining one to
    the folder would leave it), a ``..`` part, or a NUL. Lexical only: what
    is recorded is never trusted to stay inside, so it is checked before
    anything lists it or asks the disk whether it exists."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        return None
    norm = rel.replace("\\", "/")
    if norm.startswith("/"):
        return None
    parts = []
    for p in norm.split("/"):
        if p in ("", "."):
            continue
        if p == ".." or (len(p) >= 2 and p[1] == ":"):
            return None
        parts.append(p)
    return "/".join(parts) or None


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
    # A path that leaves the folder is not the project's: dropped here,
    # before anything lists it or asks the disk about it.
    rel = confined(rec.get("path"))
    if rel is None:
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
    return {"path": rel, "ts": ts if isinstance(ts, str) else None,
            "kind": kind, "sessions": sessions,
            "user": akind == "user", "orbital": akind == "orbital"}


def memory_writers(rows: list[dict], rels: list[str]) -> dict:
    """Who wrote the memory files ``rels``, from their history: ``{"agents": [...],
    "you": bool, "last": iso or None}``."""
    agents: list[str] = []
    you = False
    last = None
    for r in rows:
        if r["path"] not in rels:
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


# --------------------------------------------------------------------------
# The folder's own files: what is there, whoever made it
# --------------------------------------------------------------------------

# Folders never walked, besides hidden ones and the agents' own: dependencies,
# build output, caches. A folder holding ``pyvenv.cfg`` is a virtualenv.
SKIP_FOLDERS = frozenset({"node_modules", "bower_components", "venv", "env", "__pycache__", "site-packages",
                          "build", "dist", "out", "target", "coverage", "vendor"})


# Windows: FILE_ATTRIBUTE_REPARSE_POINT, and the bit of a reparse tag that
# says the entry names another path (IsReparseTagNameSurrogate).
_REPARSE_POINT = 0x400
_NAME_SURROGATE = 0x20000000


class _Dir:
    __slots__ = ("mtime", "files", "dirs")

    def __init__(self, mtime: int, files: dict[str, str], dirs: list[str]):
        self.mtime = mtime
        self.files = files      # name -> mtime (ISO, UTC)
        self.dirs = dirs


_found: dict[str, dict[str, _Dir]] = {}
_found_lock = threading.Lock()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def found_files(workspace: str) -> dict[str, str]:
    """``{rel: mtime ISO}``: every file in the folder the artifact rule takes,
    whoever made it. Hidden folders, the agents' own (``OWN_FOLDERS``),
    ``SKIP_FOLDERS`` and virtualenvs are not walked. Links are not followed:
    a symlink, and on Windows a junction or any other directory that stands
    for another one (``_is_link``), is neither walked nor listed, so the walk
    cannot leave the folder or go round a link back into it. Cached per
    folder by its modification time: a later call only
    stats each folder and lists again the ones whose entries changed (a file
    edited in place keeps the time it was first seen with)."""
    root = os.path.normpath(workspace)
    with _found_lock:
        cache = _found.setdefault(root, {})
        seen: set[str] = set()
        out: dict[str, str] = {}
        stack = [""]
        while stack:
            rel = stack.pop()
            path = os.path.join(root, *rel.split("/")) if rel else root
            try:
                mtime = os.stat(path, follow_symlinks=False).st_mtime_ns
            except OSError:
                continue
            seen.add(rel)
            d = cache.get(rel)
            if d is None or d.mtime != mtime:
                d = _list(path, rel, mtime, d)
                cache[rel] = d
            for name, at in d.files.items():
                out[rel + "/" + name if rel else name] = at
            stack.extend(rel + "/" + n if rel else n for n in d.dirs)
        for gone in set(cache) - seen:
            del cache[gone]
        return out


def _is_link(e: os.DirEntry) -> bool:
    """Whether a folder entry stands for another place: a symlink, or on
    Windows a junction / mount point. ``is_dir(follow_symlinks=False)`` calls
    a junction a plain directory, and making one needs no privilege.

    Told by the reparse tag's name-surrogate bit (symlinks, junctions and the
    other tags that name another path), not by the reparse-point attribute
    alone: a OneDrive folder is a reparse point too and is an ordinary folder
    of the project. Raises ``OSError`` when the entry cannot be read."""
    if e.is_symlink():
        return True
    if os.name != "nt":
        return False                    # no junctions; skip the extra lstat
    is_junction = getattr(e, "is_junction", None)       # Python 3.12+
    if is_junction is not None and is_junction():
        return True
    st = e.stat(follow_symlinks=False)
    if not getattr(st, "st_file_attributes", 0) & _REPARSE_POINT:
        return False
    return bool(getattr(st, "st_reparse_tag", 0) & _NAME_SURROGATE)


def _list(path: str, rel: str, mtime: int, old: "_Dir | None") -> _Dir:
    files: dict[str, str] = {}
    dirs: list[str] = []
    try:
        with os.scandir(path) as it:
            entries = list(it)
    except OSError:
        return _Dir(mtime, {}, [])
    if any(e.name == "pyvenv.cfg" for e in entries) and rel:
        return _Dir(mtime, {}, [])
    for e in entries:
        name = e.name
        if name.startswith("."):
            continue
        try:
            if _is_link(e):
                continue
            if e.is_dir(follow_symlinks=False):
                if name.lower() not in OWN_FOLDERS and name not in SKIP_FOLDERS:
                    dirs.append(name)
            elif e.is_file(follow_symlinks=False):
                r = rel + "/" + name if rel else name
                if is_artifact(r):
                    known = old.files.get(name) if old else None
                    files[name] = known or _iso(e.stat(follow_symlinks=False).st_mtime)
        except OSError:
            continue
    return _Dir(mtime, files, dirs)
