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
* ``POST /onboarding/agent-setup`` and ``…/agent-setup/import`` — the
  install command run by the user's agent: what it found (for the agent to
  ask the user once), then the answer, through the import above.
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
from agent_os.onboarding.import_scanner import apply_default_ticks, candidates_from_analysis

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
    rows = [c.to_dict() for c in candidates]
    # 1216: the default ticks (worked on in the last 30 days), decided here
    # once for Welcome, the Import dialog and the install command.
    apply_default_ticks(rows, groups)
    return {"status": "ready" if ready and not walking else "scanning",
            "candidates": rows,
            "groups": groups}


@router.get("/folder-candidates")
async def folder_candidates(path: str):
    """1219, Add folder in the import list: the rows a picked folder adds
    (:func:`import_scanner.scan_folder`): its sub-folders, or the folder
    itself as one row. Read-only; nothing is stored. The rows come in
    ticked (``preticked``) unless already a project, and are imported by
    ``POST /import`` like every other row. 404 for a folder that is not
    there, 403 for one that cannot be read."""
    from agent_os.onboarding.import_scanner import path_key, scan_folder

    if not path or not os.path.isabs(path):
        raise HTTPException(status_code=400, detail="not an absolute path")
    analysis = get_scanner().analysis()
    convo = list(analysis.projects) if analysis is not None else []
    # Orbital's own folders, as the repo walk leaves out its data dir.
    exclude = [d for d in (_data_dir, os.path.join(os.path.expanduser("~"), "orbital")) if d]
    try:
        found = await asyncio.to_thread(
            scan_folder, path, existing_workspaces=_existing_workspaces(),
            conversation_folders=convo, exclude=exclude)
    except PermissionError:
        raise HTTPException(status_code=403, detail="this folder cannot be read")
    except (FileNotFoundError, NotADirectoryError):
        raise HTTPException(status_code=404, detail="no such folder")
    rows = [c.to_dict() for c in found.rows]
    for row in rows:
        row["preticked"] = not row["already_imported"]
    return {"path": found.path, "key": path_key(found.path), "single": found.single,
            "candidates": rows}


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


async def _create_imported(folder: str, members: list[dict],
                           sort_key: int | None = None) -> dict:
    """``sort_key``: the block slot a batch import reserved; ``None`` puts the
    project on top like any new project."""
    from agent_os.api.routes import agents_v2
    req = agents_v2.CreateProjectRequest(
        name=os.path.basename(os.path.normpath(folder)) or folder,
        workspace=folder, auto_unique_name=True)
    from agent_os.onboarding.deferred_seed import IMPORTED_FIELD

    extra: dict = {IMPORTED_FIELD: True}
    if sort_key is not None:
        extra["sort_key"] = sort_key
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
    # 2026-12-19: the import lands as one block on top of the list, in the
    # request's own order. Every slot is reserved below the current top up
    # front, so the block is in order while the import is still running (the
    # sidebar polls the list meanwhile); skipped folders leave harmless gaps.
    from agent_os.api.routes import agents_v2
    top = agents_v2.top_sort_position()
    slots = iter(range(top - len(body.folders) - len(body.groups), top))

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
            project = await _create_imported(path, members, next(slots))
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
# The install command, run by the user's own agent (``--project <dir>``)
# --------------------------------------------------------------------------
#
# The pasted line installs Orbital and starts it with its window held back
# (agent_os/desktop/open_project.py), then asks ``POST /agent-setup`` what
# to tell the agent: the agents here, the projects Welcome would bring in by
# default (numbered), and the follow-up line. The agent asks the user once
# and runs that line, which posts the answer to ``POST /agent-setup/import``:
# the same import Welcome's Start fires, then the window comes forward on the
# agent's folder. Already past Welcome: the folder is opened at once, no
# question. Pure parts (the list, its numbers, the words) in
# agent_os/onboarding/agent_setup.py.

# One report's longest wait for the scan. The script asks again (printing a
# progress line) and finally with ``final``, so it never waits forever.
_AGENT_SETUP_MAX_WAIT_S = 30.0
_AGENT_SETUP_POLL_S = 2.0


class AgentSetupBody(BaseModel):
    workspace: str
    shell: str = "sh"            # how the follow-up lines are written: sh | powershell
    script_url: str | None = None
    wait: float = 0.0            # seconds this report may wait for the scan
    final: bool = True           # report what is there even if the scan is not done


class AgentImportBody(BaseModel):
    choice: str = "all"          # all | none | except:2,5 | only:1,3
    agent: str | None = None
    workspace: str | None = None


def _refused_folder(path: str) -> str | None:
    """Why ``path`` is not made a project, or None. Decidable only: not an
    absolute path to an existing folder, the filesystem root, or the home
    folder (the folder of everything, never one project)."""
    from agent_os.onboarding.import_scanner import path_key
    if not path or not os.path.isabs(path):
        return "not an absolute path"
    if not os.path.isdir(path):
        return "no such folder"
    real = os.path.realpath(path)
    if os.path.dirname(real) == real:
        return "the filesystem root"
    if path_key(real) == path_key(os.path.realpath(os.path.expanduser("~"))):
        return "the home folder"
    return None


def _has_key(settings_store) -> bool:
    card = settings_store.default_card()
    return card is not None and bool(settings_store.key_for(card.id))


def _welcome_done(settings_store) -> bool:
    """The SPA's first-run gate, closed (web/src/utils/firstRun.ts
    ``needsSetupWizard``: no key and not skipped shows Welcome)."""
    if settings_store is None:
        return False
    return _has_key(settings_store) or bool(settings_store.get().setup_api_key_skipped)


def _mark_first_run_done(settings_store) -> None:
    """What the Welcome page's Start writes when there is no key
    (``setup_api_key_skipped``). Writes only while the gate is open: a key,
    or Welcome done, leaves the settings file as it is."""
    if settings_store is None or _welcome_done(settings_store):
        return

    def skip(current):
        if current.setup_api_key_skipped:
            return False
        current.setup_api_key_skipped = True

    settings_store.mutate(skip)


def _project_for(workspace: str) -> dict | None:
    from agent_os.onboarding.import_scanner import path_key
    want = path_key(workspace)
    return next((p for p in _existing_projects()
                 if not p.get("is_scratch") and p.get("workspace")
                 and path_key(p["workspace"]) == want), None)


async def _agents_here() -> list[dict]:
    """The Welcome agents band's list (GET /settings/sub-agents)."""
    from agent_os.api.routes import settings as settings_routes
    if settings_routes._setup_engine is None:
        return []
    try:
        return await asyncio.to_thread(settings_routes._status_entries, True)
    except Exception:
        logger.exception("agent setup: could not list the agents")
        return []


async def _importable_within(wait: float) -> dict:
    """``importable_projects()`` once it says ready, or at ``wait``."""
    deadline = time.monotonic() + max(0.0, min(float(wait), _AGENT_SETUP_MAX_WAIT_S))
    while True:
        data = await importable_projects()
        if data.get("status") == "ready" or time.monotonic() >= deadline:
            return data
        await asyncio.sleep(_AGENT_SETUP_POLL_S)


async def _show(project_id: str | None) -> bool:
    from agent_os.desktop import open_project
    if not project_id:
        return False
    return await asyncio.to_thread(open_project.show_project, project_id)


@router.post("/agent-setup")
async def agent_setup(body: AgentSetupBody):
    """What the install command prints for the agent that ran it."""
    from agent_os.api.routes import agents_v2
    from agent_os.onboarding import agent_setup as setup

    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    reason = _refused_folder(body.workspace)
    if reason:
        raise HTTPException(status_code=400, detail=f"not made a project: {reason}")
    workspace = os.path.normpath(body.workspace)
    shell = body.shell if body.shell in setup.DEFAULT_URLS else "sh"

    # Already past Welcome: no question. The folder becomes a project (or is
    # found) and the window comes forward on it.
    if await asyncio.to_thread(_welcome_done, agents_v2._settings_store):
        existing = _project_for(workspace)
        if existing is not None:
            project, created = existing, False
        else:
            before = {p.get("project_id") for p in _existing_projects()}
            scanner = get_scanner()
            scanner.start()
            project = await _create_imported(workspace, _folder_members(scanner.analysis(), workspace))
            created = project.get("project_id") not in before
        pid = project.get("project_id")
        shown = await _show(pid)
        return {"state": "opened", "project_id": pid, "created": created, "shown": shown,
                "text": setup.opened_text(workspace, created)}

    data = await _importable_within(body.wait)
    still = data.get("status") != "ready"
    if still and not body.final:
        return {"state": "scanning", "text": setup.scanning_text()}
    rows, more, _group = setup.default_rows(data, workspace)
    offer = await asyncio.to_thread(setup.load_offer, _data_dir) or {}
    listed, stored = setup.number_rows(offer.get("rows") or [], rows)
    await asyncio.to_thread(setup.save_offer, _data_dir, workspace, stored, listed)
    agents = await _agents_here()
    text = setup.report_text(agents=agents, workspace=workspace, rows=listed, more=more,
                             still_scanning=still, shell=shell, url=body.script_url)
    return {"state": "ask" if listed else "nothing_to_ask", "projects": len(listed) + 1,
            "more": more, "agents_ready": setup.ready_slugs(agents), "text": text}


@router.post("/agent-setup/import")
async def agent_setup_import(body: AgentImportBody):
    """The user's answer: bring the chosen projects in exactly as Welcome's
    Start does, the agent's folder always, past Welcome, and show it."""
    from agent_os.api.routes import agents_v2
    from agent_os.onboarding import agent_setup as setup
    from agent_os.onboarding.import_scanner import path_key

    if _project_store is None:
        raise HTTPException(status_code=503, detail="project store unavailable")
    offer = await asyncio.to_thread(setup.load_offer, _data_dir)
    workspace = body.workspace or (offer or {}).get("workspace")
    if not workspace:
        raise HTTPException(status_code=400, detail="no folder: run the install line with --project first")
    reason = _refused_folder(workspace)
    if reason:
        raise HTTPException(status_code=400, detail=f"not made a project: {reason}")
    workspace = os.path.normpath(workspace)
    try:
        kind, numbers = setup.parse_choice(body.choice)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # The numbers mean the list the user was shown; with none shown yet, the
    # default list as it is now.
    data = await importable_projects()
    rows_now, _more, ws_group = setup.default_rows(data, workspace)
    if offer and offer.get("listed"):
        shown_ns = set(offer["listed"])
        rows = [r for r in offer["rows"] if r.get("n") in shown_ns
                and path_key(r.get("path") or "") != path_key(workspace)]
    else:
        rows, stored = setup.number_rows((offer or {}).get("rows") or [], rows_now)
        await asyncio.to_thread(setup.save_offer, _data_dir, workspace, stored, rows)
    chosen, unknown = setup.choose(rows, kind, numbers)

    before = {p.get("project_id") for p in _existing_projects()}
    # The agent's folder first: as its group when one points at it (its
    # conversations come in with it), else as a folder.
    folders = [] if ws_group else [workspace]
    groups = [ImportGroupBody(id=ws_group["group_id"], workspace=workspace)] if ws_group else []
    for r in chosen:
        if r.get("kind") == "group" and r.get("group_id"):
            groups.append(ImportGroupBody(id=r["group_id"], workspace=r["path"]))
        else:
            folders.append(r["path"])
    result = await import_projects(ImportBody(folders=folders, groups=groups))
    # A group the scan no longer has (its id follows its conversations):
    # its folder comes in as a folder.
    group_paths = {path_key(g.workspace or "") for g in groups}
    retry = [s["path"] for s in result["skipped"]
             if s.get("reason") == "invalid" and path_key(s.get("path") or "") in group_paths
             and os.path.isdir(s.get("path") or "")]
    if retry:
        again = await import_projects(ImportBody(folders=retry))
        result = {"created": result["created"] + again["created"],
                  "skipped": [s for s in result["skipped"] if s.get("path") not in retry]
                  + again["skipped"]}

    project = _project_for(workspace)
    if project is None:
        mapped = next((s.get("project_id") for s in result["skipped"]
                       if path_key(s.get("path") or "") == path_key(workspace) and s.get("project_id")),
                      None)
        project = _project_store.get_project(mapped) if mapped else None
    pid = (project or {}).get("project_id")
    created_here = bool(pid) and pid not in before

    agents = await _agents_here()
    manager = agents_v2._agent_manager
    asked = body.agent if body.agent and setup.SLUG.match(body.agent) else None
    pinned = False
    if created_here and asked and manager is not None:
        reachable = await asyncio.to_thread(manager.available_worker_slugs, pid)
        if asked in reachable and asked in setup.ready_slugs(agents):
            manager.set_default_pinned_target(pid, asked)
            pinned = True
        else:
            logger.info("agent setup: %r is not a ready agent here; the default answers", asked)
    try:
        await asyncio.to_thread(_mark_first_run_done, agents_v2._settings_store)
    except Exception:
        logger.exception("agent setup: could not mark the first run done")

    answering, ready_manager = None, False
    if pid and manager is not None:
        try:
            ready_manager = await asyncio.to_thread(manager.manager_ready, pid)
            answering = await asyncio.to_thread(manager.effective_pinned_target, pid,
                                                ready=ready_manager)
        except Exception:
            logger.exception("agent setup: could not tell who answers in %s", pid)
    names = {e.get("slug"): e.get("name") for e in agents}
    already = sum(1 for s in result["skipped"]
                  if s.get("reason") in ("already_imported", "worktree_of_project"))
    shown = await _show(pid)
    text = setup.import_text(
        workspace=workspace, created=len(result["created"]), already=already, unknown=unknown,
        answering=answering, answering_name=names.get(answering), asked_agent=body.agent or None,
        pinned=pinned, manager_ready=ready_manager, folder_was_project=bool(pid) and not created_here)
    if not pid:
        text = (f"Orbital could not add {workspace} as a project. "
                "The user can add it in Orbital with New Project.")
    return {"project_id": pid, "created": result["created"], "skipped": result["skipped"],
            "agent": asked if pinned else None, "answering": answering, "shown": shown,
            "text": text}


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
