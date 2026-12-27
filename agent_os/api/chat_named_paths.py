# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Paths outside the project that a chat session names (2026-12-16).

A path in an agent's reply that points outside the project folder
(``~/orbital-wt/run/x.html``, ``/tmp/suite.log``) opens read-only in the
preview panel. The files API is also reachable from a paired phone, so the
daemon serves such a path ONLY when the chat session itself named it: the
agent's own rows in the session JSONL, the rows its dispatched workers
wrote for that session (stamped with the session's dispatch ids) in their
transcripts, and the reply of a turn a worker started by itself, which has no
dispatch and reaches the session as a daemon row. The client sends the
session id; this module reads the transcript, never the client's word.

What counts as named:

- an absolute or ``~`` path written anywhere in those rows (a whitespace /
  quote / bracket delimited token, a whole backticked span, or a markdown
  link's target), compared after ``~`` expansion and ``normpath``; when the
  spellings differ, ``realpath`` of both sides;
- a file under a named FOLDER only when its relative part is itself named as
  a backticked span or link target (``shots/1-row.png`` beside
  ``~/run/1209-nav/``): an exact join, never anything else under the folder,
  and its real path must stay inside the folder's real path.

User rows, tool results and every other system row never name anything: links
are only drawn in agent replies.

Reading is incremental: each file is parsed once and then only its appended
bytes, so a batch check during a streaming reply costs a few ``stat`` calls.
"""

from __future__ import annotations

import json
import ntpath
import os
import re
import threading
from collections import OrderedDict
from urllib.parse import unquote

from agent_os.agent.project_paths import SESSION_STEM_RE, ProjectPaths

# ---------------------------------------------------------------------------
# Spelling
# ---------------------------------------------------------------------------

#: A trailing ``:line`` / ``:line:col`` reference (``x.py:12``).
_LINE_SUFFIX_RE = re.compile(r":\d+(?::\d+)?$")
#: Punctuation that ends a sentence rather than a path.
_TRAILING_PUNCT = ".,;:!?。，；：！？、)]}>»」』\"'"
#: Characters that delimit a bare token in prose.
_TOKEN_SPLIT_RE = re.compile(r"[\s`'\"<>()\[\]{}|*“”‘’「」『』，；。]+")
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_LINK_ANGLE_RE = re.compile(r"\]\(\s*<([^>\n]+)>")
_LINK_PLAIN_RE = re.compile(r"\]\(\s*([^)\s<][^)\s]*)")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _host_mod():
    # The host's own path module (ntpath on Windows, posixpath elsewhere),
    # the same one behind the ``os.path.realpath`` / ``isdir`` /
    # ``expanduser`` calls below. Not ``sys.platform``: tests patch that
    # globally (``files_v2.sys.platform = "darwin"`` for the reveal route),
    # which on a Windows runner turned every real ``C:\…`` path into "not
    # absolute" here while ``os.path`` stayed ntpath.
    return os.path


def is_network_or_device(path: str, mod=None) -> bool:
    """``\\\\host\\share`` and ``\\\\?\\…`` spellings (Windows only)."""
    mod = mod or _host_mod()
    if mod is not ntpath:
        return False
    return path.replace("/", "\\").startswith("\\\\")


def _is_home_spelling(path: str) -> bool:
    return path == "~" or path.startswith("~/") or path.startswith("~\\")


def looks_absolute(path: str) -> bool:
    """An absolute or ``~`` spelling on either OS (``/x``, ``~/x``, ``C:\\x``)."""
    return path.startswith("/") or _is_home_spelling(path) or bool(_DRIVE_RE.match(path))


def expand(path: str, *, mod=None, home: str | None = None) -> str | None:
    """``path`` with a leading ``~`` expanded (on the daemon, never the
    browser), normalized; ``None`` when it is not absolute on this OS or is a
    UNC / device path. Keeps the user's case (the serving spelling)."""
    mod = mod or _host_mod()
    p = path.strip()
    if not p:
        return None
    if _is_home_spelling(p):
        base = home if home is not None else os.path.expanduser("~")
        if not base or base == "~":
            return None
        p = base + p[1:]
    if is_network_or_device(p, mod):
        return None
    if not mod.isabs(p):
        return None
    if mod is ntpath and not ntpath.splitdrive(p)[0]:
        return None  # ``\x`` is drive-relative on Windows, not a real location
    return mod.normpath(p)


def _key(path: str, mod) -> str:
    """The comparison form of an expanded path (case-folded on Windows)."""
    return mod.normcase(path)


def _clean(raw: str) -> str:
    s = raw.strip().rstrip(_TRAILING_PUNCT)
    s = _LINE_SUFFIX_RE.sub("", s)
    return s.rstrip(_TRAILING_PUNCT).strip()


def _relative_form(raw: str) -> str | None:
    """A backticked span or link target as a relative name to join onto a
    named folder: forward slashes, no ``./``, no trailing ``/``, no ``..``."""
    s = _clean(raw).replace("\\", "/")
    if not s or looks_absolute(s) or "://" in s:
        return None
    while s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    parts = [p for p in s.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return None
    return "/".join(parts)


def extract(text: str) -> tuple[set[str], set[str]]:
    """``(absolute spellings, relative names)`` a piece of agent text names.

    Absolute: every bare token that starts like a path, every whole
    backticked span and every link target that does (a span may hold spaces).
    Relative: whole backticked spans and link targets only."""
    absolute: set[str] = set()
    relative: set[str] = set()
    if not text or not isinstance(text, str):
        return absolute, relative
    spans = _CODE_SPAN_RE.findall(text)
    hrefs = _LINK_ANGLE_RE.findall(text) + _LINK_PLAIN_RE.findall(text)
    hrefs += [unquote(h) for h in hrefs if "%" in h]
    for raw in spans + hrefs:
        cleaned = _clean(raw)
        if looks_absolute(cleaned):
            absolute.add(cleaned)
        else:
            rel = _relative_form(raw)
            if rel:
                relative.add(rel)
    for token in _TOKEN_SPLIT_RE.split(text):
        cleaned = _clean(token)
        if cleaned and looks_absolute(cleaned):
            absolute.add(cleaned)
    return absolute, relative


# ---------------------------------------------------------------------------
# The named set
# ---------------------------------------------------------------------------


class NamedPaths:
    """What one chat session names, and the one question asked of it."""

    def __init__(self, absolute: set[str], relative: set[str], *, mod=None,
                 home: str | None = None, realpath=None):
        self._mod = mod or _host_mod()
        self._realpath = realpath or os.path.realpath
        self._abs: dict[str, str] = {}
        for raw in absolute:
            full = expand(raw, mod=self._mod, home=home)
            if full is not None:
                self._abs.setdefault(_key(full, self._mod), full)
        self._rel = set(relative)
        if self._mod is ntpath:
            self._rel = {r.lower() for r in self._rel}
        self._home = home
        self._real: set[str] | None = None

    def __len__(self) -> int:
        return len(self._abs)

    def _real_keys(self) -> set[str]:
        if self._real is None:
            out = set()
            for full in self._abs.values():
                try:
                    out.add(_key(self._realpath(full), self._mod))
                except (OSError, ValueError):
                    continue
            self._real = out
        return self._real

    def _inside(self, child: str, parent: str) -> bool:
        try:
            rc = _key(self._realpath(child), self._mod)
            rp = _key(self._realpath(parent), self._mod)
        except (OSError, ValueError):
            return False
        sep = self._mod.sep
        return rc.startswith(rp.rstrip(sep) + sep)

    def allows(self, path: str) -> str | None:
        """The expanded path to serve when the session names ``path``, else
        ``None``. Never touches the disk for a lexical hit; a relative join
        checks real-path containment; a miss compares real paths."""
        mod = self._mod
        full = expand(path, mod=mod, home=self._home)
        if full is None:
            return None
        key = _key(full, mod)
        if key in self._abs:
            return full
        # A file beside a named folder: the folder is named, and so is the
        # exact relative name joined onto it.
        parent = key
        while True:
            up = mod.dirname(parent)
            if up == parent:
                break
            parent = up
            folder = self._abs.get(parent)
            if folder is None:
                continue
            rel = key[len(parent):].lstrip(mod.sep).replace("\\", "/")
            if rel in self._rel and self._inside(full, folder) and os.path.isdir(folder):
                return full
        try:
            real = _key(self._realpath(full), mod)
        except (OSError, ValueError):
            return None
        return full if real in self._real_keys() else None


# ---------------------------------------------------------------------------
# Reading a session (incremental, cached)
# ---------------------------------------------------------------------------


class _FileState:
    __slots__ = ("ino", "offset", "tail")

    def __init__(self):
        self.ino = None
        self.offset = 0
        self.tail = b""


class _SessionFile(_FileState):
    __slots__ = ("absolute", "relative", "dispatches")

    def __init__(self):
        super().__init__()
        self.absolute: set[str] = set()
        self.relative: set[str] = set()
        #: (transcript path, dispatch id) pairs this session's markers name.
        self.dispatches: set[tuple[str, str]] = set()


class _TranscriptFile(_FileState):
    __slots__ = ("by_dispatch",)

    def __init__(self):
        super().__init__()
        self.by_dispatch: dict[str, tuple[set[str], set[str]]] = {}


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _dispatch_refs(meta) -> list[tuple[str, str]]:
    """``(transcript_path, dispatch_id)`` from a marker's ``_meta``: top level
    or in a list of dicts (the shapes ``_rewrite_transcript_paths`` walks)."""
    out = []
    if not isinstance(meta, dict):
        return out
    tp, did = meta.get("transcript_path"), meta.get("dispatch_id")
    if isinstance(tp, str) and isinstance(did, str) and tp and did:
        out.append((tp, did))
    for value in meta.values():
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    tp, did = item.get("transcript_path"), item.get("dispatch_id")
                    if isinstance(tp, str) and isinstance(did, str) and tp and did:
                        out.append((tp, did))
    return out


def _continued_reply(row: dict) -> str | None:
    """The worker's reply in the row the daemon writes when a turn the worker
    started by itself ends (``LifecycleObserver.on_continued``), else None.

    Only ``_meta.reply``: ``content`` wraps it in the daemon's own words. Only
    ``cause: success``: after an error it may be the transport's error text.
    A dispatched turn's row (``completed``) is not read here: its transcript
    rows are stamped."""
    meta = row.get("_meta")
    if (row.get("role") != "system" or row.get("source") != "daemon"
            or not isinstance(meta, dict)
            or meta.get("event") != "sub_agent_terminal"
            or meta.get("kind") != "continued" or meta.get("cause") != "success"):
        return None
    return meta.get("reply")


def _new_lines(path: str, state: _FileState) -> list[dict] | None:
    """Rows appended to ``path`` since ``state`` last read it (all of them on
    a first read, a shrink or a replaced file). ``None`` when unreadable."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if state.ino != st.st_ino or st.st_size < state.offset:
        state.ino = st.st_ino
        state.offset = 0
        state.tail = b""
        reset = True  # the caller drops what it held for this file
    else:
        reset = False
    if st.st_size == state.offset and not reset:
        return []
    try:
        with open(path, "rb") as f:
            f.seek(state.offset)
            data = f.read(st.st_size - state.offset)
    except OSError:
        return None
    state.offset += len(data)
    data = state.tail + data
    lines = data.split(b"\n")
    state.tail = lines.pop()  # an unfinished last line waits for its newline
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", "replace"))
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows if not reset else [{"__reset__": True}] + rows


class NamedPathCache:
    """Per-file incremental readers plus a per-session union, behind a lock
    (the batch check runs in worker threads)."""

    MAX_FILES = 256

    def __init__(self):
        self._lock = threading.Lock()
        self._files: OrderedDict[str, _FileState] = OrderedDict()
        self._uuid: dict[tuple[str, str], str] = {}
        self._unions: dict[str, tuple[tuple, NamedPaths]] = {}

    def _state(self, path: str, cls):
        state = self._files.get(path)
        if not isinstance(state, cls):
            state = cls()
            self._files[path] = state
        self._files.move_to_end(path)
        while len(self._files) > self.MAX_FILES:
            self._files.popitem(last=False)
        return state

    def _read_session(self, path: str) -> _SessionFile | None:
        state = self._state(path, _SessionFile)
        rows = _new_lines(path, state)
        if rows is None:
            return None
        for row in rows:
            if row.get("__reset__"):
                state.absolute, state.relative, state.dispatches = set(), set(), set()
                continue
            for ref in _dispatch_refs(row.get("_meta")):
                state.dispatches.add(ref)
            if row.get("role") == "assistant":
                said = {k: v for k, v in row.items() if k != "_meta"}
            else:
                said = _continued_reply(row)
            for text in _strings(said):
                a, r = extract(text)
                state.absolute |= a
                state.relative |= r
        return state

    def _read_transcript(self, path: str) -> _TranscriptFile | None:
        state = self._state(path, _TranscriptFile)
        rows = _new_lines(path, state)
        if rows is None:
            return None
        for row in rows:
            if row.get("__reset__"):
                state.by_dispatch = {}
                continue
            did = row.get("dispatch_id")
            if not isinstance(did, str) or not did:
                continue  # an unstamped row belongs to no session for sure
            content = row.get("content")
            if not isinstance(content, str):
                continue
            a, r = extract(content)
            if a or r:
                held = state.by_dispatch.setdefault(did, (set(), set()))
                held[0].update(a)
                held[1].update(r)
        return state

    def _session_uuid(self, sessions_dir: str, session_id: str) -> str | None:
        key = (sessions_dir, session_id)
        cached = self._uuid.get(key)
        if cached and os.path.isfile(os.path.join(sessions_dir, f"{cached}.jsonl")):
            return cached
        from agent_os.daemon_v2.session_index import resolve_session_uuid
        found = resolve_session_uuid(sessions_dir, session_id)
        if found:
            self._uuid[key] = found
        return found

    def named(self, workspace: str, session_id: str | None) -> NamedPaths | None:
        """What ``session_id`` (a chat session of the project at
        ``workspace``) names, or ``None`` for no / an unknown session."""
        if not session_id or not workspace or not SESSION_STEM_RE.fullmatch(session_id):
            return None
        sessions_dir = ProjectPaths(workspace).sessions_dir
        with self._lock:
            stem = self._session_uuid(sessions_dir, session_id)
            if not stem or not SESSION_STEM_RE.fullmatch(stem):
                return None
            session_path = os.path.join(sessions_dir, f"{stem}.jsonl")
            session = self._read_session(session_path)
            if session is None:
                return None
            absolute = set(session.absolute)
            relative = set(session.relative)
            version = [(session_path, session.offset, len(session.dispatches))]
            for tp in sorted({tp for tp, _ in session.dispatches}):
                transcript = self._read_transcript(tp)
                if transcript is None:
                    continue
                version.append((tp, transcript.offset))
                for t_path, did in session.dispatches:
                    if t_path != tp:
                        continue
                    held = transcript.by_dispatch.get(did)
                    if held:
                        absolute |= held[0]
                        relative |= held[1]
            stamp = tuple(version)
            cached = self._unions.get(session_path)
            if cached and cached[0] == stamp:
                return cached[1]
            named = NamedPaths(absolute, relative)
            self._unions[session_path] = (stamp, named)
            return named

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
            self._uuid.clear()
            self._unions.clear()


#: The daemon's one cache.
cache = NamedPathCache()
