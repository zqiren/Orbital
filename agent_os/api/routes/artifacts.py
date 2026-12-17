# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""``GET /api/v2/artifacts`` — the Artifacts page (spec 225 §5.3.3).

The documents agents wrote, across projects, grouped by the session that
wrote them, newest first (``agent_os/context_page/reader_docs``). Read-only;
built in a worker thread, never on the event loop.

Query: ``q`` (file, session and project names), ``project_id`` (one
project), ``session=<project id>/<session id>`` (that session's items in
full, ``limit`` at a time: the "+N" expansion, the reader's previous/next,
the session's document pill), ``limit_sessions``, ``per_session``,
``cursor`` (the answer's ``next_cursor``).

Scope: every project not excluded from the global views
(``workbench_exclude_global``), Quick Tasks included. A project named by
``project_id`` or ``session`` is answered even when excluded (asked for by
name, as the Workbench's project lens does).
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

_project_store = None
_agent_manager = None


def configure(project_store, agent_manager=None) -> None:
    global _project_store, _agent_manager
    _project_store = project_store
    _agent_manager = agent_manager


def _sessions_of(project_id: str) -> list[dict]:
    if _agent_manager is None:
        return []
    try:
        return _agent_manager.list_sessions(project_id)
    except Exception:
        logger.warning("artifacts: session list failed for %s", project_id, exc_info=True)
        return []


def _answer(q: str, project_id: str | None, session: str | None, limit_sessions: int,
            per_session: int, cursor: str | None, limit: int) -> dict:
    from agent_os.context_page.reader_docs import list_artifacts
    named = project_id or (session.partition("/")[0] if session else None)
    projects = [p for p in _project_store.list_projects()
                if isinstance(p, dict) and (p.get("project_id") == named if named
                                            else not p.get("workbench_exclude_global"))]
    return list_artifacts(projects, _sessions_of, q=q, project_id=project_id, session=session,
                          limit_sessions=limit_sessions, per_session=per_session,
                          cursor=cursor, limit=limit)


@router.get("/artifacts")
async def list_artifacts_route(
    q: str = Query("", max_length=200),
    project_id: str | None = Query(None),
    session: str | None = Query(None, max_length=300),
    limit_sessions: int = Query(30, ge=1, le=100),
    per_session: int = Query(8, ge=1, le=24),
    cursor: str | None = Query(None, max_length=20),
    limit: int = Query(60, ge=1, le=200),
):
    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    return await asyncio.to_thread(_answer, q, project_id, session, limit_sessions,
                                   per_session, cursor, limit)
