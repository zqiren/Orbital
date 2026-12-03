# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""``GET /api/v2/projects/{id}/context`` — the project context page.

One read-only answer per project (``agent_os/context_page``): the project's
memory files, its sessions with their recorded tokens, what its agents made,
and who worked in it. Everything is read from disk in a worker thread, never
on the event loop; two requests for the same project while one is being
built share it. Nothing is written in the project's folder.

**The stored answer.** The first build of a project after the app starts
reads every transcript and session log cold (seconds on a large project), so
each fresh answer is also kept in the app's data dir
(``{data_dir}/context-pages/{project_id}.json``, written atomically) and the
page gets something to draw at once:

* ``GET …/context`` — when this process has not built the project's page yet
  and a stored answer can be trusted, that answer at once with
  ``"stale": true``, and a fresh build starts in the background; otherwise
  the fresh answer (``"stale": false``), built now or joined.
* ``GET …/context?fresh=1`` — always the fresh answer (joins the build
  already running), ``"stale": false``.

The client: draw what the first request answers; when it says ``stale``,
ask again with ``fresh=1`` and draw that. A stored answer that is missing,
unreadable, of another project or written by another version of this file
(``STORE_VERSION``) is ignored. The file is written only when the answer
changed, and the files of deleted projects are removed (when one is asked
for, and with any project's next build).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/projects")

# Bump whenever the answer's meaning or shape changes: an answer stored by
# another version is not served (a downgrade or upgrade builds fresh).
# 2: ``tokens_fresh`` and each day's ``fresh`` (a v1 answer has neither).
# 3: those two dropped again; the page's headline counts ``tokens``, cached
#    re-reads included.
# 4: every file an agent wrote is listed whatever its format, each with its
#    ``document`` mark (a v3 answer has neither the files nor the mark).
# 5: the files imported sessions' commands made are listed and credited (a v4
#    answer has them, if at all, as the folder's own documents).
# 6: media, fonts, binaries and logs an agent wrote are neither listed nor
#    counted; an agent's document is listed as the documents-only rule
#    listed it (``SKIP_FOLDERS`` and hidden parts no longer drop it); under
#    the cap every document comes before the agents' other files.
STORE_VERSION = 6
STORE_DIRNAME = "context-pages"

_project_store = None
_agent_manager = None
_data_dir: str | None = None
_inflight: dict[str, asyncio.Future] = {}
# Projects whose page this process has built (a plain request then builds).
_built: set[str] = set()
# stored file path -> (the digest of the answer in it, or None when it holds
# no usable one; the file's (mtime_ns, size) when that was learned).
_kept: dict[str, tuple] = {}


def configure(project_store, agent_manager=None, data_dir: str | None = None) -> None:
    global _project_store, _agent_manager, _data_dir
    _project_store = project_store
    _agent_manager = agent_manager
    _data_dir = data_dir


def _build(project: dict) -> dict:
    from agent_os.api.routes.onboarding import get_scanner
    from agent_os.context_page.page import project_context

    pid = project.get("project_id")
    entries = []
    if _agent_manager is not None and pid:
        try:
            entries = _agent_manager.list_sessions(pid)
        except Exception:
            logger.warning("context page: session list failed for %s", pid, exc_info=True)
    scanner = None if project.get("is_scratch") else get_scanner()
    # No left-off rows: the page draws none (``unfinished`` stays false).
    out = project_context(dict(project), entries, scanner=scanner, left_off=None)
    if pid:
        _store(pid, out)
        _sweep()
    return out


# -- the stored answer --------------------------------------------------------


def _store_path(project_id: str) -> str | None:
    if not _data_dir or not isinstance(project_id, str):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", project_id) or project_id.startswith("."):
        return None
    return os.path.join(_data_dir, STORE_DIRNAME, project_id + ".json")


def _sig(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _digest(answer: dict) -> str | None:
    """What an answer says, apart from when it was built (``now`` moves on
    every build)."""
    try:
        body = json.dumps({k: v for k, v in answer.items() if k != "now"}, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()


def _store(project_id: str, answer: dict) -> None:
    """Keep the answer, atomically (a temp file renamed over). Best-effort.
    Not written again while it says the same (2026-12-02: it used to be
    rewritten on every request, megabytes on a large folder): compared with
    what this process last kept, or once with the file a previous process
    left."""
    path = _store_path(project_id)
    if path is None:
        return
    digest = _digest(answer)
    if digest is not None:
        sig = _sig(path)
        known = _kept.get(path)
        if sig is not None and (known is None or known[1] != sig):
            # Not a file this process wrote (a restart, or it was replaced):
            # read what it says, once.
            before = _stored(project_id)
            known = (_digest(before) if before is not None else None, sig)
            _kept[path] = known
        if sig is not None and known is not None and known[0] == digest:
            return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"v": STORE_VERSION, "project_id": project_id,
                       "saved_at": datetime.now(timezone.utc).isoformat(),
                       "answer": answer}, fh, ensure_ascii=False)
        os.replace(tmp, path)
        _kept[path] = (digest, _sig(path))
    except (OSError, TypeError, ValueError):
        logger.warning("context page: could not keep the answer for %s", project_id, exc_info=True)
        _kept.pop(path, None)
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _forget(project_id: str) -> None:
    """Remove the stored answer of a project that is no longer there."""
    _built.discard(project_id)
    path = _store_path(project_id)
    if path is None:
        return
    _kept.pop(path, None)
    try:
        os.unlink(path)
    except OSError:
        pass


def _sweep() -> None:
    """Remove the stored answers of deleted projects (their file names and
    session titles would otherwise stay in the data dir for good). Only this
    module's own ``<project id>.json`` files; best-effort."""
    if not _data_dir or _project_store is None:
        return
    folder = os.path.join(_data_dir, STORE_DIRNAME)
    try:
        names = os.listdir(folder)
        alive = {p.get("project_id") for p in _project_store.list_projects() if isinstance(p, dict)}
    except Exception:
        return
    for name in names:
        pid = name[:-len(".json")] if name.endswith(".json") else None
        if pid and pid not in alive and _store_path(pid) is not None and _project_store.get_project(pid) is None:
            _forget(pid)


def _stored(project_id: str) -> dict | None:
    """The kept answer, or None when there is none that can be trusted."""
    path = _store_path(project_id)
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("v") != STORE_VERSION or data.get("project_id") != project_id:
        return None
    answer = data.get("answer")
    if (not isinstance(answer, dict) or not isinstance(answer.get("sessions"), list)
            or not isinstance(answer.get("by_agent"), dict) or not isinstance(answer.get("project"), dict)):
        return None
    return answer


# -- the route ------------------------------------------------------------------


def _start(project_id: str, project: dict) -> asyncio.Future:
    """The project's build: the one running, or a new one."""
    running = _inflight.get(project_id)
    if running is not None:
        return running
    task = asyncio.ensure_future(asyncio.to_thread(_build, dict(project)))
    _inflight[project_id] = task

    def done(t: asyncio.Future) -> None:
        if _inflight.get(project_id) is t:
            _inflight.pop(project_id, None)
        if not t.cancelled() and t.exception() is None:
            _built.add(project_id)
        elif not t.cancelled():
            logger.warning("context page: build failed for %s", project_id, exc_info=t.exception())

    task.add_done_callback(done)
    return task


@router.get("/{project_id}/context")
async def project_context_page(project_id: str, fresh: bool = False):
    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    project = _project_store.get_project(project_id)
    if project is None:
        await asyncio.to_thread(_forget, project_id)
        raise HTTPException(status_code=404, detail="Project not found")
    if not fresh and project_id not in _built:
        stored = await asyncio.to_thread(_stored, project_id)
        if stored is not None:
            _start(project_id, project)
            return {**stored, "stale": True}
    out = await asyncio.shield(_start(project_id, project))
    return {**out, "stale": False}
