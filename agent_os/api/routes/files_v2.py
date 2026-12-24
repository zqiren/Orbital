# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""File browsing endpoints for Agent OS v2 API.

Provides directory listing, file content preview, upload, download, and
"reveal in the OS file manager" within project workspaces.
"""

import asyncio
import base64
import codecs
import heapq
import io
import ipaddress
import logging
import mimetypes
import ntpath
import os
import shutil
import stat as stat_mod
import subprocess
import sys
from typing import BinaryIO
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from agent_os.agent.project_paths import ProjectPaths
from agent_os.api import chat_named_paths
from agent_os.history import rules as history_rules
from agent_os.queue.models import ItemState, QueueRunState
from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

# ---- Dependency holders ----

_project_store = None
_agent_manager = None
_ws_manager = None


def configure(project_store, agent_manager=None, ws_manager=None):
    """Called by app factory to inject dependencies.

    ``agent_manager`` and ``ws_manager`` are optional so legacy/unit callers
    that only pass ``project_store`` keep working (upload then simply skips
    queue notification).
    """
    global _project_store, _agent_manager, _ws_manager
    _project_store = project_store
    _agent_manager = agent_manager
    _ws_manager = ws_manager


MAX_PREVIEW_BYTES = 512_000  # 500KB
# The upload cap for a request that came through the mobile relay, and the cap
# on a text file saved from the editor. A direct upload (this computer, a phone
# on the same Wi-Fi) has no cap.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB
# Ceiling for handing a whole file to the client: the binary card's base64
# payload and the spec-090 document preview bytes share it.
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50MB

# Spec 090: documents the client renders itself from raw bytes (pdf.js,
# docx-preview, SheetJS / papaparse). Classified BEFORE the UTF-8 attempt, so a
# PDF or a GBK-encoded CSV never lands in the base64 binary branch. The content
# type comes from this fixed map, never from `mimetypes` (which reads per-OS
# registries and can differ between machines).
DOCUMENT_FORMATS = {
    ".pdf": ("pdf", "application/pdf"),
    ".doc": ("doc", "application/msword"),
    ".docx": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ".xlsx": ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ".xls": ("xls", "application/vnd.ms-excel"),
    ".csv": ("csv", "text/csv"),
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}

# HTML files are read as UTF-8 text but tagged ``type: "html"`` so the frontend
# can render them in a sandboxed iframe (spec 003). ``.svg`` deliberately stays
# on the image branch above — it renders via a ``data:`` image URL, not the
# HTML document path.
HTML_EXTENSIONS = {".html", ".htm"}


class WriteFileRequest(BaseModel):
    path: str
    content: str
    session_id: str | None = None  # a worktree session: its working folder


class RevealRequest(BaseModel):
    path: str = ""  # workspace-relative; "" = the workspace root
    session_id: str | None = None  # a worktree session: its working folder


def _is_network_or_device_path(path: str) -> bool:
    """True for ``\\\\host\\share``, ``//host/share``, ``\\\\?\\…`` and ``\\\\.\\…``.

    Windows only (elsewhere ``//x`` is an ordinary absolute path and a
    backslash an ordinary character). Either slash counts in either position.
    """
    if sys.platform != "win32":
        return False
    return path.replace("/", "\\").startswith("\\\\")


def _session_root(project_id: str, workspace: str, session_id: str | None) -> str:
    """The folder a session's files live in: its worktree when it has one,
    else the project folder (also for no session, or no agent manager)."""
    if not session_id or _agent_manager is None:
        return workspace
    resolver = getattr(_agent_manager, "session_working_dir", None)
    if resolver is None:
        return workspace
    try:
        return resolver(project_id, session_id) or workspace
    except Exception:  # noqa: BLE001 - an unreadable session is the project folder
        logger.debug("session working folder lookup failed", exc_info=True)
        return workspace


def _resolve_path(project_id: str, path: str, session_id: str | None = None):
    """Resolve a relative path within the project workspace, or within the
    session's worktree when ``session_id`` names a session that has one.

    Returns (workspace, target) or raises HTTPException on error.
    """
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    workspace = _session_root(project_id, project["workspace"], session_id)
    return workspace, _contained_target(workspace, path)


def _contained_target(workspace: str, path: str) -> str:
    """``path`` joined onto ``workspace``, or HTTPException(400) when it
    leaves it. The containment half of ``_resolve_path``, also run per path
    by the batch check (spec 213), which looks the workspace up once."""
    # 2026-12-02: a UNC or device path is refused on its spelling, before any
    # filesystem call. On Windows ``realpath`` below opens the path, and for
    # ``\\host\share\x`` that is an SMB connection to ``host`` (a stall of
    # tens of seconds, and the user's credentials offered to that host). It
    # could never be inside the workspace anyway: joining an absolute path
    # discards the workspace.
    if _is_network_or_device_path(path):
        raise HTTPException(status_code=400, detail="Path outside workspace")
    target = os.path.normpath(os.path.join(workspace, path))

    # Path containment. Compare REALPATHS (symlinks fully resolved) so that
    # neither (a) a symlink planted inside the workspace that points OUT of it
    # (e.g. notes.md -> ~/.ssh/authorized_keys — a daemon-privileged read/write
    # escape, since the daemon runs UNSANDBOXED while agents are confined by
    # sandbox-exec), nor (b) a sibling directory that merely shares the
    # workspace's name prefix (/a/proj vs /a/proj-evil), can slip past. The
    # trailing os.sep enforces a real path boundary; realpath is applied to
    # BOTH sides so a symlinked ancestor of the workspace itself
    # (e.g. /tmp -> /private/tmp on macOS) stays consistent.
    real_ws = os.path.realpath(workspace)
    real_target = os.path.realpath(target)
    if real_target != real_ws and not real_target.startswith(real_ws + os.sep):
        raise HTTPException(status_code=400, detail="Path outside workspace")

    return target


@router.get("/projects/{project_id}/files")
async def list_files(project_id: str, path: str = "", session_id: str | None = None):
    # Spec 103 (R4): listdir + a stat per entry off the event loop, which is
    # also streaming the running agent's output. An HTTPException raised in
    # the worker propagates through ``to_thread`` unchanged.
    return await asyncio.to_thread(_list_files_sync, project_id, path, session_id)


def _list_files_sync(project_id: str, path: str, session_id: str | None = None):
    _workspace, target = _resolve_path(project_id, path, session_id)

    if not os.path.isdir(target):
        raise HTTPException(status_code=404, detail="Directory not found")

    entries = []
    for name in sorted(os.listdir(target)):
        full = os.path.join(target, name)
        if os.path.isdir(full):
            entries.append({"name": name, "type": "directory"})
        else:
            try:
                stat = os.stat(full)
                entries.append({
                    "name": name,
                    "type": "file",
                    "size": stat.st_size,
                    "modified_at": stat.st_mtime,
                })
            except OSError:
                entries.append({"name": name, "type": "file", "size": 0})
    return {"path": path, "entries": entries}


# Spec 187: the right panel's 最近修改 group always takes this many; there is
# no limit parameter because its only consumer never asks for another number.
RECENT_FILES_MAX = 50


@router.get("/projects/{project_id}/files/recent")
async def recent_files(project_id: str, session_id: str | None = None):
    """The project's most recently modified files, newest first.

    ``session_id`` (a session working in a git worktree): that worktree's
    files instead, by the same rule, like the tree beside it.

    Membership is file history's rule (``history.rules.list_tracked``: rg
    with gitignore semantics, minus the deny list that drops ``orbital/``,
    ``.git``, ``node_modules`` and venvs), minus any dot-path, plus the one
    deliverable folder inside ``orbital/``: the PDFs the agent saves. The
    time is the disk's mtime. Read-only: nothing is created, not even
    ``orbital/`` in an untouched imported folder.
    """
    # Spec 103 (R4): one rg run plus a stat per file, off the event loop.
    return await asyncio.to_thread(_recent_files_sync, project_id, session_id)


def _nested_roots(project_id: str, workspace: str) -> tuple[str, ...]:
    """Workspace-relative roots of other registered projects inside this one
    (that project owns those files), as file history computes them."""
    real = os.path.realpath(workspace)
    roots = set()
    for other in _project_store.list_projects():
        other_ws = other.get("workspace")
        if other.get("project_id") == project_id or not other_ws:
            continue
        other_real = os.path.realpath(other_ws)
        if other_real.startswith(real + os.sep):
            roots.add(history_rules.to_rel(other_real[len(real) + 1:]))
    return tuple(sorted(roots))


def _saved_pdfs(workspace: str) -> list[str]:
    """The files directly in ``ProjectPaths.pdfs_dir`` (where the browser
    tool saves PDFs), workspace-relative. The deny list drops all of
    ``orbital/``, but these are deliverables. Looked at, never created."""
    pdfs_dir = ProjectPaths(workspace).pdfs_dir
    rel_dir = history_rules.to_rel(os.path.relpath(pdfs_dir, workspace))
    out = []
    try:
        with os.scandir(pdfs_dir) as it:
            for entry in it:
                if entry.name.startswith(".") or not entry.is_file(follow_symlinks=False):
                    continue
                out.append(f"{rel_dir}/{entry.name}")
    except OSError:  # absent (the usual case) or unreadable
        return []
    return out


def _recent_files_sync(project_id: str, session_id: str | None = None):
    workspace, _root = _resolve_path(project_id, "", session_id)
    try:
        listing = history_rules.list_tracked(workspace, _nested_roots(project_id, workspace))
    except history_rules.ListingUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    candidates = [rel for rel in listing if not any(seg.startswith(".") for seg in rel.split("/"))]
    candidates += _saved_pdfs(workspace)
    stamped = []
    for rel in candidates:
        try:
            # lstat: a symlink is never a recent file, so its target (which
            # may sit outside the workspace) is never stat'ed or shown.
            st = os.lstat(os.path.join(workspace, rel))
        except OSError:  # deleted or renamed since the listing
            continue
        if stat_mod.S_ISREG(st.st_mode):
            stamped.append((st.st_mtime, rel))
    newest = heapq.nsmallest(RECENT_FILES_MAX, stamped, key=lambda item: (-item[0], item[1]))
    return {"files": [{"path": rel, "modified_at": mtime} for mtime, rel in newest]}


# Directories resolve never descends into: VCS/dependency internals are huge
# and never what a chat reply refers to. Dot-directories are skipped wholesale.
_RESOLVE_SKIP_DIRS = {"node_modules", "__pycache__", "venv", "dist", "build"}
# Bounds: a resolve call is a click-time fallback, not a search engine. Cap the
# result list and the total files scanned so a pathological workspace (huge
# vendored tree outside the skip list) can't hang the request.
MAX_RESOLVE_MATCHES = 20
MAX_RESOLVE_SCAN = 50_000


@router.get("/projects/{project_id}/files/resolve")
async def resolve_file(project_id: str, path: str, session_id: str | None = None):
    """Resolve an abbreviated workspace path to full workspace-relative paths.

    Agents abbreviate paths in chat replies ('drafts/x.md' for
    'content/drafts/x.md', bare 'DECISIONS.md' for 'orbital/DECISIONS.md'), so
    a click on such a chip 404s. This endpoint returns every workspace file
    whose relative path ends with the requested path on a whole-segment
    boundary, letting the client open a unique match instead of toasting.
    """
    # Spec 103 (R4): the bounded os.walk runs off the event loop.
    return await asyncio.to_thread(_resolve_file_sync, project_id, path, session_id)


def _resolve_file_sync(project_id: str, path: str, session_id: str | None = None):
    workspace, target = _resolve_path(project_id, path, session_id)

    rel = path.replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]

    # Exact hit — no walk needed; answer is the (normalized) path itself.
    if os.path.isfile(target):
        rel_exact = os.path.relpath(target, workspace).replace(os.sep, "/")
        return {"path": path, "matches": [rel_exact]}

    suffix_parts = [p for p in rel.split("/") if p]
    if not suffix_parts:
        return {"path": path, "matches": []}

    matches: list[str] = []
    for rel_file in _walk_named_files(workspace, {suffix_parts[-1]}):
        if rel_file.split("/")[-len(suffix_parts):] == suffix_parts:
            matches.append(rel_file)
            if len(matches) >= MAX_RESOLVE_MATCHES:
                break

    return {"path": path, "matches": sorted(matches)}


def _walk_named_files(workspace: str, names: set[str]):
    """Yield the workspace-relative path of every file whose name is in
    ``names``: one bounded walk, shared by the click-time resolve and the
    batch check (spec 213). Skips dot-folders and ``_RESOLVE_SKIP_DIRS``,
    stops after ``MAX_RESOLVE_SCAN`` files seen, and never yields a file
    whose real path leaves the workspace (a symlink out: the content route
    refuses it, so a click could not open it)."""
    real_ws = os.path.realpath(workspace)
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(workspace):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in _RESOLVE_SKIP_DIRS
        ]
        for name in filenames:
            scanned += 1
            if scanned > MAX_RESOLVE_SCAN:
                return
            if name not in names:
                continue
            full = os.path.join(dirpath, name)
            real = os.path.realpath(full)
            if not real.startswith(real_ws + os.sep) or not os.path.isfile(real):
                continue
            yield os.path.relpath(full, workspace).replace(os.sep, "/")


# Spec 213: one check answers at most this many paths (a reply's worth).
MAX_CHECK_PATHS = 200


class CheckPathsRequest(BaseModel):
    paths: list[str] = Field(default_factory=list, max_length=MAX_CHECK_PATHS)
    session_id: str | None = None  # a worktree session: its working folder
    # 2026-12-16: the chat session the spans come from. Only with it can a
    # path outside the project answer, and only when that session names it.
    chat_session_id: str | None = None


@router.post("/projects/{project_id}/files/check-paths")
async def check_paths(project_id: str, req: CheckPathsRequest):
    """Spec 213: which of these chat spans would open a file on click.

    Each path answers, keyed as sent: ``exact`` (it is a file), ``unique`` or
    ``ambiguous`` (files ending with it on a segment boundary, the resolve
    rule; ``matches`` lists them, at most ``MAX_RESOLVE_MATCHES``), or
    ``none``. A path that fails containment answers ``none`` without failing
    the batch. Everything not exact is answered from one walk, off the loop.

    2026-12-16, additive (an older client reads an unknown status as
    ``none``): ``dir`` for a folder inside the project (``matches``: its
    relative path); a leading ``~`` is expanded here, never in the browser;
    and with ``chat_session_id``, a path outside the project that the chat
    session names (``chat_named_paths``) answers ``outside`` (a file) or
    ``outside_dir`` (a folder), ``matches`` holding the absolute path the
    outside routes serve.
    """
    return await asyncio.to_thread(
        _check_paths_sync, project_id, req.paths, req.session_id, req.chat_session_id)


def _expand_home(path: str) -> str:
    """``path`` with a leading ``~`` expanded on the daemon; the same object
    otherwise."""
    if path == "~" or path.startswith("~/") or path.startswith("~\\"):
        return os.path.expanduser(path)
    return path


def _check_paths_sync(project_id: str, paths: list[str], session_id: str | None = None,
                      chat_session_id: str | None = None):
    workspace, _root = _resolve_path(project_id, "", session_id)
    results: dict[str, dict] = {}
    # Base name -> the (path as sent, its segments) waiting on the walk.
    wanted: dict[str, list[tuple[str, list[str]]]] = {}
    # Paths that left the project: asked of the chat session afterwards.
    outside: list[str] = []
    for path in paths:
        if path in results:
            continue
        results[path] = {"status": "none", "matches": []}
        probe = _expand_home(path)
        try:
            target = _contained_target(workspace, probe)
        except HTTPException:
            outside.append(path)
            continue
        if os.path.isfile(target):
            rel_exact = os.path.relpath(target, workspace).replace(os.sep, "/")
            results[path] = {"status": "exact", "matches": [rel_exact]}
            continue
        if os.path.isdir(target):
            rel_dir = os.path.relpath(target, workspace).replace(os.sep, "/")
            if rel_dir != ".":
                results[path] = {"status": "dir", "matches": [rel_dir]}
            continue
        if probe is not path:
            continue  # a ``~`` path is exact or nothing, never a suffix
        rel = path.replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        parts = [p for p in rel.split("/") if p]
        if parts:
            wanted.setdefault(parts[-1], []).append((path, parts))

    if wanted:
        found: dict[str, list[str]] = {}
        for rel_file in _walk_named_files(workspace, set(wanted)):
            segments = rel_file.split("/")
            for path, parts in wanted[segments[-1]]:
                hits = found.setdefault(path, [])
                if len(hits) < MAX_RESOLVE_MATCHES and segments[-len(parts):] == parts:
                    hits.append(rel_file)
        for path, hits in found.items():
            if hits:
                status = "unique" if len(hits) == 1 else "ambiguous"
                results[path] = {"status": status, "matches": sorted(hits)}

    if outside and chat_session_id:
        project = _project_store.get_project(project_id) or {}
        named = chat_named_paths.cache.named(project.get("workspace") or "", chat_session_id)
        for path in outside if named is not None else ():
            if _is_network_or_device_path(path):
                continue
            allowed = named.allows(path)
            if allowed is None:
                continue
            if os.path.isfile(allowed):
                results[path] = {"status": "outside", "matches": [allowed]}
            elif os.path.isdir(allowed):
                results[path] = {"status": "outside_dir", "matches": [allowed]}

    return {"results": results}


def _read_text_capped(target: str) -> str:
    """The text / HTML preview body: at most ``MAX_PREVIEW_BYTES`` *bytes*.

    Spec 103 (R5). Reading in text mode counted characters, so a CJK-heavy
    file sent up to three times the cap. Read bytes instead and decode after
    the cut. When the cap lands inside a multibyte sequence, drop that
    partial tail (at most 3 bytes); a decode error anywhere else, or at the
    true end of a file the cap did not touch, is the caller's binary branch,
    exactly as before. Newlines fold like the old text-mode read did
    (``\r\n`` and ``\r`` → ``\n``) so the body stays byte-identical.
    """
    with open(target, "rb") as f:
        data = f.read(MAX_PREVIEW_BYTES)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        cut_by_cap = len(data) == MAX_PREVIEW_BYTES
        incomplete_tail = (
            e.end == len(data)
            and len(data) - e.start <= 3
            and e.reason == "unexpected end of data"
        )
        if not (cut_by_cap and incomplete_tail):
            raise
        text = data[: e.start].decode("utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n")


@router.get("/projects/{project_id}/files/content")
async def get_file_content(
    project_id: str,
    path: str,
    request: Request,
    document_preview: bool = False,
    if_revision: str | None = None,
    session_id: str | None = None,
):
    # Spec 103 (R4): the read + base64 run off the event loop.
    return await asyncio.to_thread(
        _get_file_content_sync, project_id, path, document_preview, if_revision, session_id,
        not _via_relay(request),
    )


def _get_file_content_sync(
    project_id: str, path: str, document_preview: bool, if_revision: str | None,
    session_id: str | None = None, page_links: bool = False,
):
    _workspace, target = _resolve_path(project_id, path, session_id)
    # A worktree session's file links carry its session, so the bytes come
    # from the same folder. Absent for every other session: URLs unchanged.
    worktree = bool(session_id) and os.path.realpath(_workspace) != os.path.realpath(
        _project_store.get_project(project_id)["workspace"])
    in_session = f"&session_id={quote(session_id, safe='')}" if worktree else ""

    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")

    encoded_path = quote(path, safe="/")
    base = f"/api/v2/projects/{project_id}/files"
    # The page route takes the session in the path, so the page's relative
    # URLs keep it (a query is dropped by relative resolution).
    page_base = (f"/api/v2/projects/{project_id}/sessions/{quote(session_id, safe='')}/files/page"
                 if worktree else f"{base}/page")

    def url_for(kind: str, revision: str | None = None) -> str | None:
        if kind == "preview":
            return f"{base}/preview?path={encoded_path}&v={revision}{in_session}"
        if kind == "download":
            return f"{base}/download?path={encoded_path}{in_session}"
        if kind == "page":
            # Only for this computer: a phone renders the text (see page_file).
            return f"{page_base}/{encoded_path}?v={revision}" if page_links else None
        return f"{base}/download?path={path}{in_session}"  # the binary card's, as it always was

    return _content_envelope(target, path, document_preview, if_revision, url_for)


def _content_envelope(target: str, path: str, document_preview: bool,
                      if_revision: str | None, url_for) -> dict:
    """The preview envelope for the file at ``target`` (named ``path`` in the
    answer). ``url_for(kind, revision)`` builds the document preview /
    download links, so the in-project and outside routes each link to
    themselves. Blocking; run it off the loop."""
    stat = os.stat(target)
    size = stat.st_size
    # Same revision the /files/preview ETag uses. The workspace panel compares
    # it to tell a changed file from an unchanged one when it re-reads the
    # open file after each tool result, so an unchanged file never re-renders.
    revision = f"{stat.st_mtime_ns:x}-{stat.st_size:x}"

    # Spec 103 (P2): conditional re-read. The panel's silent refresh sends the
    # revision it already holds; a match answers ~100 bytes without opening
    # the file, so an unchanged image or binary no longer travels again on
    # every tool result. OPT-IN (a query param, so it survives the relay
    # tunnel): a client that never sends it — the relay's own SPA build, a
    # cached bundle — keeps getting the full envelopes below, byte for byte.
    if if_revision is not None and if_revision == revision:
        return {"path": path, "revision": revision, "unchanged": True}

    ext = os.path.splitext(target)[1].lower()
    mime_type = mimetypes.guess_type(target)[0] or "application/octet-stream"

    # Documents (spec 090): metadata only. The client fetches the bytes from
    # `preview_url` and renders them itself; nothing is base64'd into JSON.
    # OPT-IN via `document_preview=1`: older frontends (the relay serves its own
    # SPA build; a cached bundle) don't know `type: "document"` and must keep
    # getting the pre-090 shapes below — binary for PDF/Office, text for CSV.
    # A query param, not a header, because it survives the relay tunnel.
    document = DOCUMENT_FORMATS.get(ext) if document_preview else None
    if document is not None:
        doc_format, doc_mime = document
        envelope = {
            "path": path,
            "type": "document",
            "format": doc_format,
            "mime": doc_mime,
            "size": size,
            "revision": revision,
            "content": "",
            "truncated": False,
            # `v` is ignored by the route: it makes a changed document a new URL,
            # which is what the client keys its byte fetch on.
            "preview_url": url_for("preview", revision),
            "download_url": url_for("download"),
        }
        if size > MAX_DOWNLOAD_BYTES:
            envelope["preview_unavailable"] = "too_large"
        return envelope

    # Image files: return base64 encoded
    if ext in IMAGE_EXTENSIONS:
        try:
            with open(target, "rb") as f:
                data = f.read()
            content_b64 = base64.b64encode(data).decode("ascii")
        except OSError as e:
            raise HTTPException(status_code=400, detail=f"Cannot read file: {e}")
        return {
            "path": path,
            "content": content_b64,
            "type": "image",
            "mime": mime_type,
            "size": size,
            "revision": revision,
        }

    # HTML files: same UTF-8 read + preview cap as text, but tagged "html" so
    # the client renders them in a sandboxed iframe rather than as a <pre> blob.
    if ext in HTML_EXTENSIONS:
        try:
            content = _read_text_capped(target)
        except (UnicodeDecodeError, ValueError, OSError) as e:
            raise HTTPException(status_code=400, detail=f"Cannot read file: {e}")
        envelope = {
            "path": path,
            "content": content,
            "type": "html",
            "mime": "text/html",
            "size": size,
            "revision": revision,
            "truncated": size > MAX_PREVIEW_BYTES,
        }
        # Where the page renders from, so its pictures and other relative
        # links load (2026-12-18). `v` changes with the file, which reloads
        # the frame. Absent for a phone, a file outside the project, and an
        # older daemon: the panel renders `content` as before.
        page_url = url_for("page", revision)
        if page_url:
            envelope["page_url"] = page_url
        return envelope

    # Try reading as text
    try:
        content = _read_text_capped(target)
        truncated = size > MAX_PREVIEW_BYTES
        return {
            "path": path,
            "content": content,
            "type": "text",
            "size": size,
            "revision": revision,
            "truncated": truncated,
        }
    except (UnicodeDecodeError, ValueError):
        # Binary file (not text, not image) — include base64 for relay download
        content_b64 = ""
        if size <= MAX_DOWNLOAD_BYTES:
            try:
                with open(target, "rb") as f:
                    content_b64 = base64.b64encode(f.read()).decode("ascii")
            except OSError:
                pass
        return {
            "path": path,
            "type": "binary",
            "mime": mime_type,
            "size": size,
            "revision": revision,
            "content": content_b64,
            "download_url": url_for("binary"),
        }
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Cannot read file: {e}")


@router.put("/projects/{project_id}/files/content")
async def write_file_content(project_id: str, req: WriteFileRequest):
    """Overwrite an EXISTING text file with new UTF-8 content (last-write-wins).

    Edit-only — a missing target is a 404, never a create. Image extensions are
    refused (415). Content is capped at ``MAX_UPLOAD_BYTES`` (413). Containment
    (incl. symlink-out and sibling-prefix escapes) is enforced by
    ``_resolve_path`` via realpath — no redundant lexical re-check here.

    Note on the truncation guard: the read endpoint caps content at
    ``MAX_PREVIEW_BYTES`` (500KB) and flags ``truncated`` when the file is
    larger. The client refuses to enter edit mode for a truncated file so a
    partial draft can never clobber the tail. This endpoint does NOT re-derive
    that — it trusts the client not to send a truncated draft — but the
    ``MAX_UPLOAD_BYTES`` (10MB) cap here is a separate, larger backstop against
    an oversized body.
    """
    _workspace, target = _resolve_path(project_id, req.path, req.session_id)
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")
    ext = os.path.splitext(target)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Not an editable text file")
    data = req.content.encode("utf-8")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Content too large")
    # Spec 065: the Files panel save is the user's version (exact), written
    # and recorded under the project's history lock. Same bytes as before.
    from agent_os.history import USER_ATTRIB, recording
    with recording(target, USER_ATTRIB):
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(req.content)
    return {"path": req.path, "size": len(data)}


_MAX_UPLOAD_NAME_TRIES = 1000


_COPY_CHUNK = 1024 * 1024


def _source_size(src: BinaryIO) -> int:
    src.seek(0, os.SEEK_END)
    return src.tell()


def _same_file_bytes(path: str, src: BinaryIO) -> bool:
    """True when ``path`` is a regular file holding exactly ``src``'s bytes
    (compared in chunks: an upload may be large)."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) != _source_size(src):
            return False
        src.seek(0)
        with open(path, "rb") as f:
            while True:
                chunk = src.read(_COPY_CHUNK)
                if f.read(len(chunk) or 1) != chunk:
                    return False
                if not chunk:
                    return True
    except OSError:
        return False


def _write_upload_no_clobber(
    target_dir: str, safe_name: str, data: bytes | BinaryIO, real_ws: str,
) -> tuple[str, str]:
    """Write an upload without ever replacing an existing file.

    Tries ``name.ext``, then ``name-2.ext``, ``name-3.ext``, ... Each try
    creates the file with exclusive create (``"xb"``), so two concurrent
    uploads of one name cannot both claim it. A taken name that already
    holds exactly these bytes IS this upload (a retry or a re-attach of the
    same file): it is reused, not copied, which keeps the upload queue
    item's ``upload:{rel_path}:{size}`` dedup working.

    Each candidate is containment-checked with realpath before the write, so
    a pre-planted symlink pointing outside the workspace is refused (400)
    rather than followed. ``data`` is the bytes or a seekable file, copied in
    chunks. Returns ``(final_name, dest_path)``.
    """
    src = io.BytesIO(data) if isinstance(data, bytes) else data
    stem, ext = os.path.splitext(safe_name)
    for n in range(1, _MAX_UPLOAD_NAME_TRIES + 1):
        name = safe_name if n == 1 else f"{stem}-{n}{ext}"
        dest = os.path.join(target_dir, name)
        real_dest = os.path.realpath(dest)
        if real_dest != real_ws and not real_dest.startswith(real_ws + os.sep):
            raise HTTPException(status_code=400, detail="Path outside workspace")
        try:
            f = open(dest, "xb")
        except FileExistsError:
            if _same_file_bytes(dest, src):
                return name, dest
            continue
        except PermissionError:
            # Windows raises this, not FileExistsError, when the name is
            # taken by a folder; take the next name as POSIX does.
            if os.path.isdir(dest):
                continue
            raise
        try:
            src.seek(0)
            with f:
                shutil.copyfileobj(src, f, _COPY_CHUNK)
        except BaseException:
            # Don't leave a half-written file squatting on the name.
            try:
                os.unlink(dest)
            except OSError:
                pass
            raise
        return name, dest
    raise HTTPException(status_code=409, detail="No free file name for this upload")


def _store_upload(
    workspace: str, target_dir: str, filename: str | None, src: BinaryIO,
) -> tuple[str, str]:
    """Write one uploaded file into ``target_dir``: ``(final_name, dest_path)``.

    Never overwrites: a name already taken by different content gets a suffix
    (``name-2.csv``), and the caller reports the name actually written.
    """
    os.makedirs(target_dir, exist_ok=True)
    # Only the basename: no path traversal through the filename.
    safe_name = os.path.basename(filename or "upload")
    if safe_name in ("", ".", ".."):
        safe_name = "upload"
    return _write_upload_no_clobber(
        target_dir, safe_name, src, os.path.realpath(workspace))


def save_into_uploads(project_id: str, filename: str, src_path: str) -> dict:
    """The upload route's result for a file already on this computer: copied
    into the project's ``uploads/`` under the same rules. The desktop shell
    calls this in-process for a pasted or dropped item that has no path of
    its own (``agent_os/desktop/native_files.py``)."""
    workspace, target_dir = _resolve_path(project_id, "uploads/")
    with open(src_path, "rb") as src:
        size = _source_size(src)
        name, _dest = _store_upload(workspace, target_dir, filename, src)
    return {"path": f"uploads/{name}", "size": size}


@router.post("/projects/{project_id}/files/upload")
async def upload_file(
    project_id: str,
    file: UploadFile,
    request: Request,
    path: str = "/uploads/",
    notify: bool = True,
    session_id: str | None = None,
):
    # ``session_id`` (a worktree session's files panel): the file lands in the
    # folder that panel shows.
    workspace, target_dir = _resolve_path(project_id, path.lstrip("/"), session_id)

    # The form parser spools the file to disk; it is never read whole into
    # memory here. Only a request through the relay has a size limit.
    size = await asyncio.to_thread(_source_size, file.file)
    if _through_relay(request) and size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 10MB)")

    safe_name, dest = await asyncio.to_thread(
        _store_upload, workspace, target_dir, file.filename, file.file)

    rel_path = os.path.join(path.lstrip("/"), safe_name)

    # Notify the agent of the upload via a queue item (best-effort). The file
    # write above is the authoritative result — queue failures must never fail
    # the upload, so this is wrapped and swallowed with a warning.
    #
    # ``notify`` lets the caller opt out: the chat composer passes
    # notify=false because the attachment is already delivered inline in the
    # outgoing message, so a standalone "read this file" queue item would
    # double-process it (and orphans a task if the user never sends). The file
    # explorer / drag-to-project keep the default (notify=true) — there the
    # queue item IS the intent.
    if notify:
        # The queue runs its items in the project folder, so a file that
        # landed in a session's worktree is named by its absolute path.
        project = _project_store.get_project(project_id) or {}
        in_worktree = os.path.realpath(workspace) != os.path.realpath(
            project.get("workspace") or workspace)
        await _notify_upload(project_id, dest if in_worktree else rel_path,
                             safe_name, size)

    return {"path": rel_path, "size": size}


async def _notify_upload(project_id: str, rel_path: str, filename: str, size: int) -> None:
    """Enqueue an 'upload' queue item so the agent is notified.

    Idempotency key is ``upload:{rel_path}:{size}`` (no wall-clock component):
    re-uploading the same file — e.g. a network retry — must dedup to a single
    queue item rather than spamming the agent. (The TASK draft suggested adding
    a timestamp, but that would defeat dedup on retry, which its own
    integration test requires; dropped deliberately.)

    Wake semantics (product decision 2026-06-11): the upload itself is user
    intent, so it may WAKE an IDLE queue that holds no other queueable item
    (via dispatcher.resume(), same as POST /queue/start). It must NOT wake a
    PAUSED queue (pause is a consent boundary) and must NOT start an idle
    queue holding staged user items (those keep explicit-start semantics) —
    in both cases the item stages and the dispatcher is merely poked.
    Onboarding-incomplete projects never wake (mirrors /queue/start's gate).
    """
    if _agent_manager is None:
        # Minimal/unit configuration without an agent manager — nothing to
        # notify. File is on disk; that's the contract.
        return
    try:
        project = _project_store.get_project(project_id) if _project_store else None
        workspace = (project or {}).get("workspace") if project else None
        if not workspace:
            return
        store = _agent_manager.get_queue_store(project_id, workspace=workspace)
        item = store.add_item(
            content=(
                # Memory files are written only in the end-of-run record
                # turn, which lists new files in INDEX.md itself.
                f"User uploaded `{filename}` to `{rel_path}`. Read the file and "
                "use it if it is relevant to your current work."
            ),
            file_refs=[rel_path],
            source="upload",
            priority=0,
            review_before_advance=False,
            idempotency_key=f"upload:{rel_path}:{size}",
        )

        qstate = store.load()
        queueable = (ItemState.QUEUED, ItemState.RUNNING, ItemState.BLOCKED)
        others = [
            it for it in qstate.items
            if it.id != item.id and it.state in queueable
        ]
        should_wake = (
            qstate.state == QueueRunState.IDLE
            and not others
            and item.state == ItemState.QUEUED  # dedup hit on a DONE item must not wake
            and _agent_manager.is_onboarding_complete(project_id)
        )

        dispatcher = _agent_manager.get_dispatcher(project_id)
        if dispatcher is None and should_wake:
            await _agent_manager._ensure_dispatcher(project_id, workspace)
            dispatcher = _agent_manager.get_dispatcher(project_id)
        if dispatcher is not None:
            # Re-check IDLE right before resuming: an interleaved pause (the
            # awaits above can yield) must win — an upload never overrides
            # PAUSED.
            if should_wake and store.load().state == QueueRunState.IDLE:
                await dispatcher.resume()
            else:
                dispatcher.notify_new_item()
        if _ws_manager is not None:
            _ws_manager.broadcast(project_id, {
                "type": "queue.item_added",
                "project_id": project_id,
                "item_id": item.id,
            })
    except Exception:
        logger.warning(
            "upload queue notification failed for %s (%s)",
            project_id, rel_path, exc_info=True,
        )


@router.get("/projects/{project_id}/files/download")
async def download_file(project_id: str, path: str, session_id: str | None = None):
    _workspace, target = _resolve_path(project_id, path, session_id)

    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")

    mime_type = mimetypes.guess_type(target)[0] or "application/octet-stream"
    return FileResponse(target, media_type=mime_type)


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    if if_none_match.strip() == "*":
        return True
    return etag in {tag.strip().removeprefix("W/") for tag in if_none_match.split(",")}


@router.get("/projects/{project_id}/files/preview")
async def preview_file(
    project_id: str, path: str, request: Request, session_id: str | None = None,
):
    """Raw bytes of a document for the client-side renderer (spec 090).

    Only ``DOCUMENT_FORMATS`` are served (415 otherwise), always inline, with
    the content type from that fixed map. Containment is ``_resolve_path``'s
    realpath check (symlink-out and sibling-prefix escapes refused). The
    revision (``mtime_ns`` + size) is the ETag, so re-opening an unchanged file
    revalidates to a 304. Above the download ceiling it is a 413 and the client
    shows its download card.

    Through the anywhere address (spec 211) the bytes pass untouched, so the
    old relay's base64 envelope is gone.
    """
    _workspace, target = _resolve_path(project_id, path, session_id)
    return _document_response(target, request)


def _document_response(target: str, request: Request):
    """The raw bytes of the document at ``target`` (spec 090), or the 404 /
    415 / 413 / 304 the preview route answers."""
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")

    document = DOCUMENT_FORMATS.get(os.path.splitext(target)[1].lower())
    if document is None:
        raise HTTPException(status_code=415, detail="preview_unavailable: unsupported")
    doc_format, doc_mime = document

    stat = os.stat(target)
    if stat.st_size > MAX_DOWNLOAD_BYTES:
        raise HTTPException(status_code=413, detail="preview_unavailable: too_large")

    etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
    headers = {
        "ETag": etag,
        "Cache-Control": "no-cache",
        "X-Content-Type-Options": "nosniff",
    }
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return FileResponse(
        target,
        media_type=doc_mime,
        headers=headers,
        filename=os.path.basename(target),
        content_disposition_type="inline",
        stat_result=stat,
    )


# ---- An HTML page from its real place (2026-12-18) ----
#
# The side panel used to hand an HTML file to its frame as text (srcdoc), so
# the page's relative URLs (`<img src="m/01.jpg">`, a sibling stylesheet,
# script, video, font) resolved against the app's address and failed. The
# frame now loads the file from this route, which has the file's path in the
# URL PATH: a relative URL on the page lands on its sibling through the same
# route and the same containment. A worktree session's pages live under
# `/sessions/<id>/files/page/`, so the session survives relative resolution.
#
# Every answer, errors and 304s included, says `sandbox allow-scripts`: the
# document has an opaque origin wherever it is opened (the panel's frame, a
# tab someone pastes the URL into), so it can never act as the Orbital app;
# the frame's own `sandbox` attribute says the same. The local-callers guard
# lets this read-only route, and only it, answer the opaque page's own loads
# (see `local_callers.page_load_allowed`).

PAGE_HEADERS = {
    "Content-Security-Policy": "sandbox allow-scripts",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",
}


def _page_charset_ok(target: str, size: int) -> bool:
    """Whether a text file may be sent as UTF-8: a header charset beats the
    page's own `<meta charset>`, so a GBK page is sent without one."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(target, "rb") as f:
            decoder.decode(f.read(65536), final=size <= 65536)
    except (UnicodeDecodeError, OSError):
        return False
    return True


def _page_target(project_id: str, path: str, session_id: str | None):
    """``(target, stat)`` of the file a page URL names, or HTTPException.
    Blocking; run it off the loop."""
    _workspace, target = _resolve_path(project_id, path, session_id)
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")
    return target, os.stat(target)


async def _page_response(project_id: str, path: str, session_id: str | None, request: Request):
    from agent_os.api.local_callers import PAGE_CORS_DESTS

    headers = dict(PAGE_HEADERS)
    try:
        if _via_relay(request):
            # A phone's device cookie is SameSite=Strict, which the opaque
            # page's own loads never carry; the envelope has no page_url
            # there and the panel renders the text instead.
            raise HTTPException(status_code=403, detail="Pages render from their text on a phone")
        target, stat = await asyncio.to_thread(_page_target, project_id, path, session_id)
        mime = mimetypes.guess_type(target)[0] or "application/octet-stream"
        if mime.startswith("text/") and await asyncio.to_thread(_page_charset_ok, target, stat.st_size):
            mime += "; charset=utf-8"
    except HTTPException as e:
        raise HTTPException(e.status_code, e.detail, headers={**(e.headers or {}), **headers})
    except (OSError, ValueError) as e:
        logger.warning("page: cannot serve %r: %s", path, e)
        raise HTTPException(400, "Path cannot be opened", headers=headers)

    # A module script, a font, a crossorigin stylesheet: the opaque page asks
    # for those with `Origin: null` and CORS. Their bytes reach no script.
    if (request.headers.get("origin") == "null"
            and request.headers.get("sec-fetch-dest", "") in PAGE_CORS_DESTS):
        headers["Access-Control-Allow-Origin"] = "null"
    headers["Vary"] = "Origin"
    etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
    headers["ETag"] = etag
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    headers["Content-Type"] = mime  # as is: no charset appended for a page that is not UTF-8
    return FileResponse(target, headers=headers, stat_result=stat)


@router.api_route("/projects/{project_id}/files/page/{path:path}", methods=["GET", "HEAD"])
async def page_file(project_id: str, path: str, request: Request):
    """A project file's raw bytes, for an HTML page and everything it links
    relatively. See the block comment above."""
    return await _page_response(project_id, path, None, request)


@router.api_route("/projects/{project_id}/sessions/{session_id}/files/page/{path:path}",
                  methods=["GET", "HEAD"])
async def session_page_file(project_id: str, session_id: str, path: str, request: Request):
    """``page_file`` in a worktree session's folder."""
    return await _page_response(project_id, path, session_id, request)


# ---- Reveal in Finder / Show in File Explorer (spec 093) ----

_REVEAL_PLATFORMS = ("darwin", "win32")


def _reveal_argv(target: str, is_root: bool, platform: str) -> list[str] | str | None:
    """The command that shows ``target`` in the OS file manager.

    A file or directory is revealed SELECTED in its parent folder; the
    workspace root is opened itself (selecting it in its parent reads as "the
    wrong folder"). ``None`` means the Windows root, which goes through
    ``os.startfile``. ``target`` is absolute (``_resolve_path`` joins it onto
    the workspace), so it can never be mistaken for an option.
    """
    if platform == "darwin":
        return ["open", target] if is_root else ["open", "-R", target]
    if platform == "win32":
        # `/select,` splits its argument on commas, so a path containing one
        # opens a default folder instead (spec 093 R1). The robust fix, if it
        # ever matters, is SHOpenFolderAndSelectItems via ctypes. A raw command
        # line, not an argv: list2cmdline would quote the whole `/select,<path>`
        # when the path has a space, and Explorer then opens Documents (#63).
        return None if is_root else f'explorer /select,"{target}"'
    raise ValueError(f"reveal is not supported on {platform}")


def _spawn_reveal(target: str, is_root: bool, platform: str) -> None:
    """Hand ``target`` to the file manager. Blocking; run it off the loop."""
    argv = _reveal_argv(target, is_root, platform)
    if argv is None:
        startfile = getattr(os, "startfile", None)  # Windows-only attribute
        if startfile is None:
            raise OSError("os.startfile is unavailable")
        startfile(target)
        return
    result = subprocess.run(
        argv,
        check=False,
        timeout=10,
        capture_output=True,
        creationflags=win_no_window_flags(),
    )
    # explorer.exe exits 1 even when the window opened, so its code means
    # nothing. `open` does report failures; log them, the reveal is best-effort.
    if platform == "darwin" and result.returncode != 0:
        logger.warning(
            "open exited %s revealing %s: %s",
            result.returncode, target,
            (result.stderr or b"").decode("utf-8", "replace").strip(),
        )


@router.post("/projects/{project_id}/files/reveal")
async def reveal_path(project_id: str, req: RevealRequest, request: Request):
    """Show a workspace file or folder in Finder / File Explorer.

    The file manager opens on the machine running the daemon, so a paired
    phone (on Wi-Fi or through the anywhere address) is refused outright. The
    target goes through
    ``_resolve_path``: realpath containment on both sides with a trailing
    separator, so ``..``, absolute paths, symlinks pointing out and sibling
    prefixes are all a 400 before anything is spawned.
    """
    if _via_relay(request):
        raise HTTPException(
            status_code=403,
            detail="Reveal is only available on the computer running Orbital",
        )
    workspace, target = _resolve_path(project_id, req.path, req.session_id)
    if not os.path.exists(target):
        raise HTTPException(status_code=404, detail="Path not found")
    platform = sys.platform
    if platform not in _REVEAL_PLATFORMS:
        raise HTTPException(status_code=501, detail="Reveal not supported on this platform")
    is_root = os.path.realpath(target) == os.path.realpath(workspace)
    try:
        await asyncio.to_thread(_spawn_reveal, target, is_root, platform)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("reveal failed for %s: %s", target, e)
        raise HTTPException(status_code=500, detail="Could not open the file manager")
    return {"revealed": True, "path": req.path}


# ---- Paths outside the project that the chat names (2026-12-16) ----
#
# Read-only: content, document bytes, download and reveal. There is no write
# route here, and every write route above stays behind ``_resolve_path``'s
# containment. ``session_id`` on these routes is the CHAT session whose
# transcript must name the path (``chat_named_paths``), never a files scope.


def _outside_target(project_id: str, path: str, session_id: str | None) -> str:
    """The absolute path to serve for ``path``, or an HTTPException: 404 for
    an unknown project, 400 for a UNC / device spelling (before any
    filesystem call), 403 unless the chat session names it. Blocking (reads
    the transcript); run it off the loop."""
    project = _project_store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if _is_network_or_device_path(path):
        raise HTTPException(status_code=400, detail="Path cannot be opened")
    named = chat_named_paths.cache.named(project.get("workspace") or "", session_id)
    allowed = named.allows(path) if named is not None else None
    if allowed is None:
        raise HTTPException(status_code=403, detail="Path is not named in this chat")
    return allowed


@router.get("/projects/{project_id}/files/outside/content")
async def get_outside_file_content(
    project_id: str,
    path: str,
    session_id: str,
    document_preview: bool = False,
    if_revision: str | None = None,
):
    """The preview envelope of a file outside the project that the chat
    session names: the in-project envelope plus ``outside: true`` (the client
    shows it read-only). Documents link to the outside preview route."""
    return await asyncio.to_thread(
        _outside_content_sync, project_id, path, session_id, document_preview, if_revision)


def _outside_content_sync(project_id: str, path: str, session_id: str,
                          document_preview: bool, if_revision: str | None) -> dict:
    target = _outside_target(project_id, path, session_id)
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")
    query = f"path={quote(target, safe='/')}&session_id={quote(session_id, safe='')}"
    base = f"/api/v2/projects/{project_id}/files/outside"

    def url_for(kind: str, revision: str | None = None) -> str | None:
        if kind == "preview":
            return f"{base}/preview?{query}&v={revision}"
        if kind == "page":
            return None  # an outside page renders from its text
        return f"{base}/download?{query}"

    envelope = _content_envelope(target, target, document_preview, if_revision, url_for)
    envelope["outside"] = True
    return envelope


@router.get("/projects/{project_id}/files/outside/preview")
async def preview_outside_file(project_id: str, path: str, session_id: str, request: Request):
    """Raw document bytes (spec 090) of an outside file the chat names."""
    target = await asyncio.to_thread(_outside_target, project_id, path, session_id)
    return _document_response(target, request)


@router.get("/projects/{project_id}/files/outside/download")
async def download_outside_file(project_id: str, path: str, session_id: str):
    target = await asyncio.to_thread(_outside_target, project_id, path, session_id)
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")
    mime_type = mimetypes.guess_type(target)[0] or "application/octet-stream"
    return FileResponse(target, media_type=mime_type)


class OutsideRevealRequest(BaseModel):
    path: str
    session_id: str  # the chat session that names the path


@router.post("/projects/{project_id}/files/outside/reveal")
async def reveal_outside_path(project_id: str, req: OutsideRevealRequest, request: Request):
    """Show an outside file or folder the chat names in Finder / File
    Explorer, selected in its parent (an ``.app`` bundle included: it is
    revealed, never launched). Refused to a paired phone, like the in-project
    reveal."""
    if _via_relay(request):
        raise HTTPException(
            status_code=403,
            detail="Reveal is only available on the computer running Orbital",
        )
    target = await asyncio.to_thread(_outside_target, project_id, req.path, req.session_id)
    if not os.path.exists(target):
        raise HTTPException(status_code=404, detail="Path not found")
    platform = sys.platform
    if platform not in _REVEAL_PLATFORMS:
        raise HTTPException(status_code=501, detail="Reveal not supported on this platform")
    try:
        await asyncio.to_thread(_spawn_reveal, target, False, platform)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("reveal failed for %s: %s", target, e)
        raise HTTPException(status_code=500, detail="Could not open the file manager")
    return {"revealed": True, "path": target}


# ---- Open an HTML file in the browser (next to Reveal) ----


def _open_in_browser_argv(target: str, platform: str) -> list[str] | None:
    """The command that opens an HTML ``target`` in the browser.

    Both routes hand the file to the system's default handler for ``.html``,
    which is the default browser on a normal machine. macOS: ``open`` goes
    through LaunchServices, so the packaged (hardened-runtime) app raises no
    Automation prompt; ``webbrowser.open`` is avoided because on macOS it
    drives the browser through osascript. ``None`` means Windows, which goes
    through ``os.startfile``. ``target`` is absolute, so never an option.
    """
    if platform == "darwin":
        return ["open", target]
    if platform == "win32":
        return None
    raise ValueError(f"open in browser is not supported on {platform}")


def _spawn_open_in_browser(target: str, platform: str) -> None:
    """Open ``target`` in the browser. Blocking; run it off the loop."""
    argv = _open_in_browser_argv(target, platform)
    if argv is None:
        startfile = getattr(os, "startfile", None)  # Windows-only attribute
        if startfile is None:
            raise OSError("os.startfile is unavailable")
        startfile(target)
        return
    result = subprocess.run(
        argv,
        check=False,
        timeout=10,
        capture_output=True,
        creationflags=win_no_window_flags(),
    )
    if result.returncode != 0:
        raise OSError(
            f"open exited {result.returncode}: "
            + (result.stderr or b"").decode("utf-8", "replace").strip()
        )


def _is_html_name(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in HTML_EXTENSIONS


def _via_relay(request: Request) -> bool:
    """Not this computer: a paired phone (spec 210), on Wi-Fi or through the
    anywhere address (spec 211, the in-process flag). The computer-only
    actions refuse it."""
    from agent_os.api.paired_phones import caller_is_remote
    return caller_is_remote(request)


def _through_relay(request: Request) -> bool:
    """The request came through the mobile relay. The in-process flag
    ``agent_os.relay.endpoint`` sets; no header can set or clear it. A phone
    on the same Wi-Fi talks to the daemon directly and is not relayed."""
    from agent_os.relay.endpoint import is_remote_scope
    return is_remote_scope(request.scope)


def _is_loopback_host(host: str) -> bool:
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _origin_is_local(request: Request) -> bool:
    """Whether the page that sent this request is the Orbital UI itself.

    The daemon answers CORS with ``*``, so a web page the user merely visits
    can POST here. A browser states the page in ``Origin`` on every
    cross-origin request and on every POST; this lets through only:

    - no ``Origin`` at all (curl, scripts, the desktop shell's own calls);
    - a loopback origin: the packaged window loads ``http://127.0.0.1:<port>``
      and the dev UI ``http://127.0.0.1:5173``, both on this machine;
    - an origin equal to the request's own ``Host``: the dev UI opened by
      this machine's LAN address (Vite's proxy forwards ``Host`` unchanged).

    Everything else, ``null`` (a sandboxed frame, a ``file://`` page)
    included, is foreign.
    """
    origins = request.headers.getlist("origin")
    if not origins:
        return True
    own_host = request.headers.get("host", "").strip().lower()
    for origin in origins:
        try:
            parts = urlsplit(origin.strip())
            host, port = parts.hostname, parts.port
        except ValueError:
            return False
        if parts.scheme not in ("http", "https") or not host:
            return False
        if _is_loopback_host(host):
            continue
        default = 443 if parts.scheme == "https" else 80
        if own_host and own_host in (
            parts.netloc.lower(), f"{host}:{port or default}",
        ):
            continue
        return False
    return True


def _html_target_or_refuse(project_id: str, path: str, session_id: str | None = None) -> str:
    """The absolute path of the workspace HTML file to open, or an HTTPException.

    Blocking (stat / realpath); run it off the loop.
    """
    _workspace, target = _resolve_path(project_id, path, session_id)
    # An NTFS alternate data stream (``run.bat:.html``) is a regular file whose
    # name ends in ``.html`` as far as the checks below can tell. Nothing after
    # the drive part of a Windows path may hold a colon.
    if sys.platform == "win32" and ":" in ntpath.splitdrive(path)[1]:
        raise HTTPException(status_code=400, detail="Only HTML files open in the browser")
    if not os.path.exists(target):
        raise HTTPException(status_code=404, detail="Path not found")
    if not (
        os.path.isfile(target)
        and _is_html_name(target)
        and _is_html_name(os.path.realpath(target))
    ):
        raise HTTPException(status_code=400, detail="Only HTML files open in the browser")
    return target


@router.post("/projects/{project_id}/files/open-in-browser")
async def open_in_browser(project_id: str, req: RevealRequest, request: Request):
    """Open a workspace ``.html`` / ``.htm`` file in the browser.

    Same guards as :func:`reveal_path` (relay refused on every header value,
    ``_resolve_path`` containment, 404, 501), plus: only a regular file whose
    name AND resolved name end in ``.html``/``.htm``. That check is what keeps
    this endpoint from becoming "run any file with its default handler"; an
    ``.html`` symlink to a script inside the workspace is refused too, since
    ``open`` / ``startfile`` follow the link.

    2026-12-02: also refused are a request from a foreign web page
    (:func:`_origin_is_local`), UNC / device paths before any filesystem call
    (``_resolve_path``), and alternate data streams. The path checks run off
    the event loop, and a lookup that fails is a 400.
    """
    if _via_relay(request):
        raise HTTPException(
            status_code=403,
            detail="Open in browser is only available on the computer running Orbital",
        )
    if not _origin_is_local(request):
        raise HTTPException(
            status_code=403,
            detail="Open in browser is only available from the Orbital window",
        )
    try:
        target = await asyncio.to_thread(_html_target_or_refuse, project_id, req.path, req.session_id)
    except (OSError, ValueError) as e:
        logger.warning("open in browser: cannot resolve %r: %s", req.path, e)
        raise HTTPException(status_code=400, detail="Path cannot be opened")
    platform = sys.platform
    if platform not in _REVEAL_PLATFORMS:
        raise HTTPException(
            status_code=501, detail="Open in browser not supported on this platform",
        )
    try:
        await asyncio.to_thread(_spawn_open_in_browser, target, platform)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("open in browser failed for %s: %s", target, e)
        raise HTTPException(status_code=500, detail="Could not open the browser")
    return {"opened": True, "path": req.path}
