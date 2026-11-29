# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""``GET /api/v2/projects/{id}/context`` — the project context page.

One read-only answer per project (``agent_os/context_page``): the project's
memory files, its sessions with their recorded tokens, what its agents made,
and who worked in it. Everything is read from disk in a worker thread, never
on the event loop; two requests for the same project while one is being
built share it. Nothing is written.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/projects")

_project_store = None
_agent_manager = None
_inflight: dict[str, asyncio.Future] = {}


def configure(project_store, agent_manager=None) -> None:
    global _project_store, _agent_manager
    _project_store = project_store
    _agent_manager = agent_manager


def _build(project: dict) -> dict:
    from agent_os.api.routes.onboarding import get_scanner
    from agent_os.context_page.page import project_context
    from agent_os.onboarding.left_off import left_off_for_project

    pid = project.get("project_id")
    entries = []
    if _agent_manager is not None and pid:
        try:
            entries = _agent_manager.list_sessions(pid)
        except Exception:
            logger.warning("context page: session list failed for %s", pid, exc_info=True)
    scanner = None if project.get("is_scratch") else get_scanner()
    try:
        left_off = left_off_for_project(dict(project), scanner)
    except Exception:
        logger.warning("context page: left-off failed for %s", pid, exc_info=True)
        left_off = None
    return project_context(dict(project), entries, scanner=scanner, left_off=left_off)


@router.get("/{project_id}/context")
async def project_context_page(project_id: str):
    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    running = _inflight.get(project_id)
    if running is not None:
        return await asyncio.shield(running)
    task = asyncio.ensure_future(asyncio.to_thread(_build, dict(project)))
    _inflight[project_id] = task
    try:
        return await asyncio.shield(task)
    finally:
        if _inflight.get(project_id) is task:
            _inflight.pop(project_id, None)
