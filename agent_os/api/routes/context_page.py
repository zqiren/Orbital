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
(``STORE_VERSION``) is ignored.
"""

from __future__ import annotations

import asyncio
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
STORE_VERSION = 3
STORE_DIRNAME = "context-pages"

_project_store = None
_agent_manager = None
_data_dir: str | None = None
_inflight: dict[str, asyncio.Future] = {}
# Projects whose page this process has built (a plain request then builds).
_built: set[str] = set()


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
    return out


# -- the stored answer --------------------------------------------------------


def _store_path(project_id: str) -> str | None:
    if not _data_dir or not isinstance(project_id, str):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", project_id) or project_id.startswith("."):
        return None
    return os.path.join(_data_dir, STORE_DIRNAME, project_id + ".json")


def _store(project_id: str, answer: dict) -> None:
    """Keep the answer, atomically (a temp file renamed over). Best-effort."""
    path = _store_path(project_id)
    if path is None:
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"v": STORE_VERSION, "project_id": project_id,
                       "saved_at": datetime.now(timezone.utc).isoformat(),
                       "answer": answer}, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        logger.warning("context page: could not keep the answer for %s", project_id, exc_info=True)
        try:
            os.unlink(tmp)
        except OSError:
            pass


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
        raise HTTPException(status_code=404, detail="Project not found")
    if not fresh and project_id not in _built:
        stored = await asyncio.to_thread(_stored, project_id)
        if stored is not None:
            _start(project_id, project)
            return {**stored, "stale": True}
    out = await asyncio.shield(_start(project_id, project))
    return {**out, "stale": False}
