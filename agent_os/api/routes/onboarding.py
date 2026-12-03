# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""REST endpoints for onboarding from the user's agent history (backlog #34,
spec 138).

* ``GET /onboarding/history`` — starts the background history scan once and
  reports its progress (never blocks).
* ``GET /onboarding/importable-projects`` — folder candidates from the
  metadata-only :mod:`agent_os.onboarding.import_scanner` (available at
  once) plus, when the scan is done, the groups of scattered conversations.
* ``POST /onboarding/import`` — creates the checked folders and groups as
  projects through the one project-creation path. A list write (batch 1114):
  no process, no model call, nothing written into the folder until the user
  first works there (:mod:`agent_os.onboarding.deferred_seed`); the project
  gets its goals at the end of its first run (spec 167).
* ``GET /projects/{id}/left-off`` — the "Last time" / "Didn't finish" cards.
* ``POST /telemetry/event`` — the allowlisted onboarding events the web UI
  reports (counters and enums only).

Everything is local; nothing read here leaves the machine.
"""

import asyncio
import dataclasses
import logging
import os
import threading
import time

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from agent_os.onboarding import scan_importable_projects
from agent_os.onboarding.import_scanner import candidates_from_analysis

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/onboarding")
projects_router = APIRouter(prefix="/api/v2/projects")
telemetry_router = APIRouter(prefix="/api/v2/telemetry")

_project_store = None
_data_dir: str | None = None
_setup_engine = None
_scanner = None

# How long an import waits for the scan before groups are reported missing.
_IMPORT_SCAN_WAIT_SECONDS = 30.0

# The git repos found on disk (batch 1114), walked in the background so the
# list fills in while the walk runs (batch 1115). One walk at a time: every
# request while it runs reads its rows so far. A finished walk's rows are
# reused for _REPO_FRESH_SECONDS after it ends; the first request after that
# starts a new walk and is offered the old rows until it is done. 120 s: a
# walk starts at the list's first request and ends within its bound (60 s),
# so one opening of the list (90 s of polling) never walks twice, closing and
# reopening it does not walk again, and a repo cloned since shows up on an
# opening two minutes after the last walk, without restarting the app.
_REPO_FRESH_SECONDS = 120.0
_repo_lock = threading.Lock()
_repo_walk = None   # the latest RepoWalk, running or finished
_repo_last: tuple[str, list] | None = None  # home + rows of the last finished walk


def configure(project_store=None, *, data_dir: str | None = None, setup_engine=None,
              scanner=None) -> None:
    """Inject the project store (spec 084 §3.2) so the scan can mark folders
    that are already a project's workspace, the daemon data dir (history
    cache) and the setup engine (``agents_detected``). All optional: with no
    store the scan runs without exclusion, which keeps the pure-scanner tests
    dependency-free.
    """
    global _project_store, _data_dir, _setup_engine, _scanner
    _project_store = project_store
    _data_dir = data_dir
    _setup_engine = setup_engine
    _scanner = scanner


def get_scanner():
    """The process's history scanner (created on first use)."""
    global _scanner
    if _scanner is None:
        from agent_os.onboarding.history import HistoryScanner
        # The project page draws the files imported sessions' commands made
        # (commands_made.py): found by the scanner's own pass, only for the
        # sessions imported into a project (``_made_scope``).
        _scanner = HistoryScanner(_data_dir, on_ready=_report_scan, commands_made=True,
                                  made_scope=_made_scope)
    return _scanner


def _made_scope() -> list[tuple[str, str]]:
    """``[(agent, native id)]``: the native sessions imported into the
    non-scratch projects (``session_import.imported_pairs``: run in a
    project's folder and not Orbital's own, a group project's
    ``imported_sessions``, or opened there). The scanner's commands' files
    pass reads only these; the project page credits no other. Metadata
    only, cached by the session import (warm: a few ms per project)."""
    if _project_store is None:
        return []
    from agent_os.onboarding.session_import import imported_pairs
    out: list[tuple[str, str]] = []
    for p in _project_store.list_projects():
        if not isinstance(p, dict) or p.get("is_scratch"):
            continue
        ws = p.get("workspace")
        if isinstance(ws, str) and ws:
            out.extend(imported_pairs(ws, members=p.get("imported_sessions") or None))
    return out


def _report_scan(scanner) -> None:
    """Telemetry once the first scan is done: how much history there was and
    how many supported agents are installed. Counts only."""
    from agent_os import telemetry
    from agent_os.telemetry.rollup import history_bucket

    status = scanner.status()
    telemetry.emit("history_sessions_bucket",
                   {"bucket": history_bucket(status["sessions_total"])})
    # Spec 153 §4.5: the private-notes count each agent's wizard row shows.
    for agent, n in (status.get("notes_by_agent") or {}).items():
        telemetry.emit("notes_found", {"agent": agent, "n": int(n)})
    if _setup_engine is not None:
        try:
            n = sum(1 for s in _setup_engine.check_all()
                    if s.slug != "built-in" and s.installed)
            telemetry.emit("agents_detected", {"n": n})
        except Exception:
            logger.warning("agents_detected: could not check agents", exc_info=True)


def _existing_projects() -> list[dict]:
    if _project_store is None:
        return []
    try:
        return list(_project_store.list_projects())
    except Exception:
        logger.exception("importable-projects: could not list existing projects")
        return []


def _git_repos() -> tuple[list, bool]:
    """The git repos found so far and whether a walk is still running. Never
    blocks: starts the background walk when there is none or its rows are
    stale (and the last walk's thread has ended: a walk cut in a stuck read
    is not stacked on)."""
    global _repo_walk, _repo_last
    from agent_os.onboarding.history_paths import history_home
    from agent_os.onboarding.import_scanner import RepoWalk, path_key
    home = history_home()
    with _repo_lock:
        walk = _repo_walk if _repo_walk is not None and _repo_walk.home == home else None
        last = _repo_last[1] if _repo_last is not None and _repo_last[0] == home else []
        if walk is not None and walk.finished():
            last = walk.rows()
            _repo_last = (home, last)
            stale = time.monotonic() - walk.finished_at >= _REPO_FRESH_SECONDS
            if not stale or walk.alive():
                return [dataclasses.replace(c) for c in last], False
            walk = None
        if walk is None:
            walk = _repo_walk = RepoWalk(home, exclude=[_data_dir] if _data_dir else ()).start()
        rows = {path_key(c.path): c for c in last}
        rows.update((path_key(c.path), c) for c in walk.rows())
        return [dataclasses.replace(c) for c in rows.values()], True


def _reset_repo_walk() -> None:
    """Forget the walk and its rows (tests)."""
    global _repo_walk, _repo_last
    with _repo_lock:
        _repo_walk = None
        _repo_last = None


def _existing_workspaces() -> set[str]:
    return {p.get("workspace") for p in _existing_projects() if p.get("workspace")}


def _imported_members() -> set[tuple]:
    out = set()
    for p in _existing_projects():
        for m in p.get("imported_sessions") or []:
            if isinstance(m, dict):
                out.add((m.get("agent"), m.get("native_id")))
    return out


# --------------------------------------------------------------------------
# History scan + candidates
# --------------------------------------------------------------------------


@router.get("/history")
async def history_status():
    """Start the background scan (idempotent) and report where it is."""
    scanner = get_scanner()
    scanner.start()
    return scanner.status()


def _groups_payload(scanner) -> list[dict]:
    analysis = scanner.analysis()
    if analysis is None:
        return []
    taken = _imported_members()
    out = []
    for group in analysis.groups:
        if any((s.agent, s.native_id) in taken for s in group.members):
            continue  # already brought in as a project
        out.append(group.to_dict())
    return out


@router.get("/importable-projects")
async def importable_projects():
    """Ranked, deduped, path-verified folder candidates for link-only import
    (metadata only, available at once) plus, once the history scan is done,
    the groups of scattered conversations (spec 138 contract §3). Never
    raises: an unreadable or missing source contributes nothing."""
    scanner = get_scanner()
    scanner.start()
    # The history scan runs once per daemon life; a folder the user worked in
    # since then reaches the list when Import opens (1111 keyed smoke D28).
    # Incremental, ~0.3 s warm on a 900-session history; a no-op while the
    # first scan still runs.
    await asyncio.to_thread(scanner.refresh)
    try:
        candidates = await asyncio.to_thread(
            lambda: scan_importable_projects(existing_workspaces=_existing_workspaces()))
    except Exception:
        logger.exception("importable-projects scan failed")
        candidates = []
    # Once the history scan is done the folder rows come from its analysis:
    # the folder scan above counts the sessions Orbital itself ran as a
    # worker (rc DMG: 42 rows on a dev Mac, 35 of them smoke workspaces) and
    # is only the instant first answer while the history is read.
    # Batch 1114/1115: plus the git repos on this computer no agent opened.
    # The walk starts with the list's first request (alongside the history
    # scan) and runs in its own thread; the list says scanning until it is
    # done, carrying the repos found so far once the history is ready.
    try:
        repos, walking = await asyncio.to_thread(_git_repos)
    except Exception:
        logger.exception("importable-projects: repo walk failed")
        repos, walking = [], False
    ready = scanner.status()["status"] == "ready"
    analysis = scanner.analysis() if ready else None
    if analysis is not None:
        try:
            candidates = candidates_from_analysis(
                analysis, vaults=candidates, existing_workspaces=_existing_workspaces(),
                notes=scanner.notes(), repos=repos)
        except Exception:
            logger.exception("importable-projects: rows from the history scan failed")
    try:
        groups = _groups_payload(scanner)
    except Exception:
        logger.exception("importable-projects: grouping failed")
        groups = []
    return {"status": "ready" if ready and not walking else "scanning",
            "candidates": [c.to_dict() for c in candidates],
            "groups": groups}


# --------------------------------------------------------------------------
# Batch import
# --------------------------------------------------------------------------


class ImportGroupBody(BaseModel):
    id: str
    workspace: str | None = None


class ImportBody(BaseModel):
    # An older web build also sends ``lang``, ``import_scan`` and
    # ``defer_scan`` (the retired background read); they are ignored.
    folders: list[str] = []
    groups: list[ImportGroupBody] = []


def _members_json(sessions) -> list[dict]:
    return [{"agent": s.agent, "native_id": s.native_id} for s in sessions]


def _folder_members(analysis, folder: str) -> list[dict]:
    """Sessions placed in ``folder`` that its own folder match would miss
    (worktrees, and sessions attached by the files they touched): stored so
    the project's session list and left-off cards include them."""
    if analysis is None:
        return []
    from agent_os.onboarding.import_scanner import path_key
    want = path_key(folder)
    for root, project in analysis.projects.items():
        if path_key(root) == want:
            return _members_json(s for s in project.sessions
                                 if not s.cwd or path_key(s.cwd) != want)
    return []


async def _create_imported(folder: str, members: list[dict]) -> dict:
    from agent_os.api.routes import agents_v2
    req = agents_v2.CreateProjectRequest(
        name=os.path.basename(os.path.normpath(folder)) or folder,
        workspace=folder, auto_unique_name=True)
    from agent_os.onboarding.deferred_seed import IMPORTED_FIELD

    extra = {IMPORTED_FIELD: True}
    if members:
        extra["imported_sessions"] = members
    return await agents_v2.create_project_from_request(
        req, deferred_seed=True, extra_fields=extra)


def _merge_imported_members(project_id: str | None, members: list[dict]) -> None:
    """Add ``members`` to a project's stored ``imported_sessions`` (dedup)."""
    if not project_id or not members or _project_store is None:
        return
    project = _project_store.get_project(project_id) or {}
    have = list(project.get("imported_sessions") or [])
    keys = {(m.get("agent"), m.get("native_id")) for m in have if isinstance(m, dict)}
    added = [m for m in members if (m.get("agent"), m.get("native_id")) not in keys]
    if added:
        _project_store.update_project(project_id, {"imported_sessions": have + added})


@router.post("/import")
async def import_projects(body: ImportBody):
    """Create the checked folders and groups as projects (contract §3)."""
    from agent_os import telemetry
    from agent_os.onboarding.import_scanner import path_key

    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    scanner = get_scanner()
    scanner.start()
    if body.groups or body.folders:
        await asyncio.to_thread(scanner.wait, _IMPORT_SCAN_WAIT_SECONDS)
    analysis = scanner.analysis()
    taken = {path_key(w) for w in _existing_workspaces()}
    created: list[dict] = []
    skipped: list[dict] = []

    async def create(path: str, origin: str, members: list[dict]) -> None:
        if not path or not os.path.isabs(path):
            skipped.append({"path": path, "reason": "invalid"})
            return
        if not os.path.isdir(path):
            skipped.append({"path": path, "reason": "missing"})
            return
        if path_key(path) in taken:
            skipped.append({"path": path, "reason": "already_imported"})
            return
        try:
            project = await _create_imported(path, members)
        except HTTPException as e:
            logger.warning("onboarding import: %s refused (%s)", path, e.detail)
            skipped.append({"path": path, "reason": "invalid"})
            return
        except Exception:
            logger.exception("onboarding import: could not create a project for %s", path)
            skipped.append({"path": path, "reason": "invalid"})
            return
        if path_key(project.get("workspace") or "") != path_key(path):
            # Session worktree (2026-12-03): ``path`` is a linked worktree of
            # a repository whose main checkout is already a project; it
            # resolved to that project. Its sessions join that project's
            # imported list (their working folder is the worktree).
            _merge_imported_members(project.get("project_id"), members)
            skipped.append({"path": path, "reason": "worktree_of_project",
                            "project_id": project.get("project_id")})
            return
        taken.add(path_key(path))
        created.append({"project_id": project.get("project_id"), "name": project.get("name"),
                        "workspace": project.get("workspace"), "from": origin})

    for folder in body.folders:
        await create(folder, "folder", _folder_members(analysis, folder) if folder else [])
    for g in body.groups:
        group = analysis.group(g.id) if analysis is not None else None
        if group is None:
            skipped.append({"path": g.workspace or g.id, "reason": "invalid"})
            continue
        await create(g.workspace or "", "group", _members_json(group.members))

    n_folder = sum(1 for c in created if c["from"] == "folder")
    n_group = len(created) - n_folder
    if created:
        telemetry.emit("projects_imported", {"folder": n_folder, "group": n_group})
        telemetry.latch("first_import")
    return {"created": created, "skipped": skipped}


# --------------------------------------------------------------------------
# Left-off cards
# --------------------------------------------------------------------------


@projects_router.get("/{project_id}/left-off")
async def project_left_off(project_id: str):
    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    from agent_os.onboarding.left_off import left_off_for_project
    try:
        return await asyncio.to_thread(left_off_for_project, dict(project), get_scanner())
    except Exception:
        logger.exception("left-off failed for %s", project_id)
        return {"last_time": None, "unfinished": []}


async def _seed_on_open(project_id: str) -> None:
    """The first-use seed, as the session paths run it (off the event loop,
    then the queue dispatcher creation skipped); a direct seed when the
    agents routes are not configured on this same store (unit tests).
    Never raises."""
    from agent_os.api.routes import agents_v2
    from agent_os.onboarding.deferred_seed import ensure_project_seeded
    if agents_v2._project_store is not None and agents_v2._project_store is _project_store:
        await agents_v2._ensure_seeded(project_id)
        return
    await asyncio.to_thread(ensure_project_seeded, _project_store, project_id,
                            scanner=get_scanner())


@projects_router.get("/{project_id}/imported-notes")
async def project_imported_notes(project_id: str, seed: bool = False):
    """Spec 153 §4.4: how many private notes Claude Code kept about this
    project's folder (the scanner's count, or a direct read of this one
    workspace before the scan is done) and whether the fold has put them in
    the project: the seed field is cleared and the imported index exists.

    ``seed`` (the card's 打开): run the first-use seed before answering, so
    the index it opens exists. Without it the read writes nothing (spec 138)."""
    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    project = _project_store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    from agent_os.onboarding.deferred_seed import (
        IMPORTED_INDEX_PATH, ORBITAL_SEEDED_FIELD, is_deferred, workspace_notes,
    )
    if seed and is_deferred(project):
        await _seed_on_open(project_id)
        project = _project_store.get_project(project_id) or project
    from agent_os.onboarding.sources.claude_code import AGENT

    workspace = project.get("workspace") or ""
    try:
        notes = await asyncio.to_thread(workspace_notes, workspace, get_scanner())
    except Exception:
        logger.exception("imported-notes failed for %s", project_id)
        notes = []
    index = os.path.join(workspace, *IMPORTED_INDEX_PATH.split("/")) if workspace else ""
    # A v0.20-v0.22 import ran the fold at import (``orbital_seeded``) while
    # the seed field waited for the root AGENTS.md.
    seeded = not is_deferred(project) or bool(project.get(ORBITAL_SEEDED_FIELD))
    folded = seeded and bool(index) and os.path.isfile(index)
    return {"agent": AGENT, "count": sum(1 for n in notes if n.agent == AGENT),
            "folded": folded, "index_path": IMPORTED_INDEX_PATH}


# --------------------------------------------------------------------------
# Allowlisted UI telemetry events
# --------------------------------------------------------------------------


class TelemetryEventBody(BaseModel):
    event: str
    fields: dict = {}


def _enum(fields: dict, key: str, allowed: tuple, *, required: bool = True):
    value = fields.get(key)
    if value is None and not required:
        return None
    if value not in allowed:
        raise ValueError(f"{key} must be one of {', '.join(allowed)}")
    return value


def _int(fields: dict, key: str) -> int:
    value = fields.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100_000:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _validate_event(event: str, fields: dict) -> dict:
    """The spooled fields of an allowlisted event; ValueError otherwise.
    Only enum and integer values ever pass — never text."""
    from agent_os.telemetry.rollup import LEFTOFF_KINDS, STOP_CAUSES, WIZARD_STEPS

    if event == "wizard_step_reached":
        return {"step": _enum(fields, "step", WIZARD_STEPS)}
    if event in ("agent_located", "leftoff_shown", "agent_switch_after_open"):
        return {}
    if event == "leftoff_opened":
        out = {"kind": _enum(fields, "kind", LEFTOFF_KINDS)}
        cause = _enum(fields, "cause", STOP_CAUSES, required=False)
        if cause is not None:
            out["cause"] = cause
        return out
    if event == "projects_unchecked":
        return {"n": _int(fields, "n")}
    raise ValueError(f"unknown event {event!r}")


_MILESTONE_FOR_EVENT = {"leftoff_opened": "first_leftoff_open"}


@telemetry_router.post("/event", status_code=204)
async def telemetry_event(body: TelemetryEventBody):
    from agent_os import telemetry

    try:
        fields = _validate_event(body.event, body.fields if isinstance(body.fields, dict) else {})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    telemetry.emit(body.event, fields)
    milestone = _MILESTONE_FOR_EVENT.get(body.event)
    if milestone:
        telemetry.latch(milestone)
    return Response(status_code=204)
