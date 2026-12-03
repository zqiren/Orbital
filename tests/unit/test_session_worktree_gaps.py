"""Session worktree, two gaps closed after the first build:

1. The files panel's Recent group and its upload follow the session's
   working folder (the same ``session_id`` the tree already sends).
2. Moving a worktree session to another project: kept when the destination
   is the same place in the same repository, refused otherwise (the work in
   the worktree would be left where nothing points at it). Never removes the
   worktree.
"""
import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

A, B = "projA", "projB"
STEM = "proja_1a2b3c4d"


def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True, text=True).stdout


def _repo(path):
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "t")
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    (path / ".gitignore").write_text("orbital/\n", encoding="utf-8")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "init")
    return path


def _sessions(ws):
    return os.path.join(str(ws), "orbital", "sessions")


def _session_log(workspace, sid, worktree=None):
    sessions = Path(_sessions(workspace))
    sessions.mkdir(parents=True, exist_ok=True)
    meta = {"role": "meta", "event": "session_start", "session_id": sid,
            "session_uuid": sid, "origin": "chat",
            "timestamp": "2026-12-03T08:00:00+00:00"}
    if worktree is not None:
        meta["worktree"] = worktree
    rows = [meta, {"role": "user", "content": "hi", "source": "user", "session_id": sid,
                   "timestamp": "2026-12-03T08:00:00+00:00"}]
    path = sessions / f"{sid}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _start(path):
    from agent_os.agent.session import read_session_start
    return read_session_start(str(path))


# ---------------------------------------------------------------------------
# Gap 1: Recent and upload
# ---------------------------------------------------------------------------


@pytest.fixture
def files_client(tmp_path):
    from agent_os.api.routes import files_v2
    saved = (files_v2._project_store, files_v2._agent_manager, files_v2._ws_manager)
    proj = tmp_path / "proj"
    wt = tmp_path / "wt"
    proj.mkdir()
    wt.mkdir()
    store = MagicMock()
    store.get_project.side_effect = lambda pid: (
        {"project_id": "p", "workspace": str(proj)} if pid == "p" else None)
    store.list_projects.side_effect = lambda: [{"project_id": "p", "workspace": str(proj)}]
    mgr = MagicMock()
    mgr.session_working_dir.side_effect = lambda pid, sid: str(wt) if sid == "W" else str(proj)
    files_v2.configure(store, agent_manager=mgr)
    app = FastAPI()
    app.include_router(files_v2.router)
    try:
        yield TestClient(app), proj, wt, files_v2
    finally:
        files_v2._project_store, files_v2._agent_manager, files_v2._ws_manager = saved


def _recent_paths(client, **params):
    resp = client.get("/api/v2/projects/p/files/recent", params=params)
    assert resp.status_code == 200, resp.text
    return [f["path"] for f in resp.json()["files"]]


def test_recent_lists_the_sessions_worktree(files_client):
    client, proj, wt, _ = files_client
    (proj / "main_note.txt").write_text("p", encoding="utf-8")
    (wt / "greet.py").write_text("w", encoding="utf-8")
    assert _recent_paths(client, session_id="W") == ["greet.py"]
    # No session, or a project-folder session: the project folder, as before.
    assert _recent_paths(client) == ["main_note.txt"]
    assert _recent_paths(client, session_id="P") == ["main_note.txt"]


def test_upload_lands_in_the_sessions_worktree(files_client, monkeypatch):
    client, proj, wt, files_v2 = files_client
    notify = AsyncMock()
    monkeypatch.setattr(files_v2, "_notify_upload", notify)
    r = client.post("/api/v2/projects/p/files/upload", params={"session_id": "W"},
                    files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 200, r.text
    assert r.json()["path"] == os.path.join("uploads", "a.txt")
    assert (wt / "uploads" / "a.txt").read_bytes() == b"hello"
    assert not (proj / "uploads").exists()
    # The agent is told where the file is: the queue runs its items in the
    # project folder, so a worktree upload is named by its absolute path.
    notify.assert_awaited_once()
    assert notify.await_args.args[1] == os.path.join(str(wt), "uploads", "a.txt")


def test_upload_without_a_worktree_session_is_unchanged(files_client, monkeypatch):
    client, proj, wt, files_v2 = files_client
    notify = AsyncMock()
    monkeypatch.setattr(files_v2, "_notify_upload", notify)
    for params in ({}, {"session_id": "P"}):
        r = client.post("/api/v2/projects/p/files/upload", params=params,
                        files={"file": ("a.txt", b"hello", "text/plain")})
        assert r.status_code == 200, r.text
        assert notify.await_args.args[1] == os.path.join("uploads", "a.txt")
    assert (proj / "uploads" / "a.txt").read_bytes() == b"hello"
    assert not (wt / "uploads").exists()


# ---------------------------------------------------------------------------
# Gap 2: move
# ---------------------------------------------------------------------------


def _manager(a_ws, b_ws):
    from agent_os.daemon_v2.agent_manager import AgentManager
    store = MagicMock()
    projects = {A: {"project_id": A, "name": "A", "workspace": str(a_ws)},
                B: {"project_id": B, "name": "B", "workspace": str(b_ws)}}
    store.get_project.side_effect = lambda pid: projects.get(pid)
    store.list_projects.return_value = list(projects.values())
    sub = MagicMock()
    sub.list_active = MagicMock(return_value=[])
    sub.stop_all = AsyncMock()
    sub.stop_for_user = AsyncMock()
    sub.running_session_ids = MagicMock(return_value=set())
    mgr = AgentManager(project_store=store, ws_manager=MagicMock(),
                       sub_agent_manager=sub, activity_translator=MagicMock(),
                       process_manager=MagicMock())
    mgr._ws.broadcast = MagicMock()
    mgr._platform_provider = None
    return mgr


@pytest.fixture
def repo_session(tmp_path):
    """Project A at a repo; its session works in an Orbital-made worktree."""
    from agent_os.daemon_v2 import worktrees
    repo = _repo(tmp_path / "repo")
    meta = worktrees.create_worktree(str(repo), data_dir=str(tmp_path / "data"),
                                     project_id=A, first_message="add greet",
                                     session_id=STEM)
    Path(meta["path"], "greet.py").write_text("print('hi')\n", encoding="utf-8")
    log = _session_log(repo, STEM, worktree=meta)
    return repo, meta, log


def test_move_to_another_repository_is_refused_and_touches_nothing(tmp_path, repo_session):
    from agent_os.daemon_v2.session_move import MoveError
    repo, meta, log = repo_session
    for b_ws in (_repo(tmp_path / "other"), tmp_path / "plain"):
        b_ws.mkdir(exist_ok=True)
        before = log.read_bytes()
        mgr = _manager(repo, b_ws)
        with pytest.raises(MoveError) as e:
            asyncio.run(mgr.move_session(A, STEM, to_project_id=B))
        assert (e.value.code, e.value.status) == ("worktree", 409)
        assert log.read_bytes() == before
        assert not os.path.exists(os.path.join(_sessions(b_ws), f"{STEM}.jsonl"))
        assert Path(meta["path"], "greet.py").is_file()


def test_move_to_the_same_place_in_the_same_repository_keeps_the_worktree(tmp_path, repo_session):
    repo, meta, _log = repo_session
    twin = tmp_path / "repo-twin"
    _git(repo, "worktree", "add", "-q", "-b", "twin", str(twin))
    mgr = _manager(repo, twin)
    asyncio.run(mgr.move_session(A, STEM, to_project_id=B))
    start = _start(os.path.join(_sessions(twin), f"{STEM}.jsonl"))
    assert start["worktree"] == meta
    assert mgr.session_working_dir(B, STEM) == meta["path"]
    assert Path(meta["path"], "greet.py").is_file()


def test_move_of_a_session_whose_worktree_is_gone_drops_the_record(tmp_path, repo_session):
    repo, meta, _log = repo_session
    shutil.rmtree(meta["path"])
    plain = tmp_path / "plain"
    plain.mkdir()
    mgr = _manager(repo, plain)
    asyncio.run(mgr.move_session(A, STEM, to_project_id=B))
    start = _start(os.path.join(_sessions(plain), f"{STEM}.jsonl"))
    assert "worktree" not in start
    assert mgr.session_working_dir(B, STEM) == str(plain)


def test_move_route_refuses_a_worktree_session(tmp_path, repo_session):
    from agent_os.api.routes import agents_v2
    repo, meta, log = repo_session
    other = _repo(tmp_path / "other")
    mgr = _manager(repo, other)
    saved = {k: getattr(agents_v2, k) for k in
             ("_project_store", "_agent_manager", "_ws_manager", "_sub_agent_manager")}
    agents_v2.configure(project_store=mgr._project_store, agent_manager=mgr,
                        ws_manager=MagicMock(), sub_agent_manager=mgr._sub_agent_manager)
    app = FastAPI()
    app.include_router(agents_v2.router)
    try:
        r = TestClient(app).post(f"/api/v2/agents/{A}/sessions/{STEM}/move",
                                 json={"to_project_id": B})
    finally:
        for k, v in saved.items():
            setattr(agents_v2, k, v)
    assert r.status_code == 409 and r.json()["detail"] == "worktree"
    assert log.is_file()


def test_project_folder_session_moves_as_before(tmp_path):
    repo = _repo(tmp_path / "repo")
    other = _repo(tmp_path / "other")
    _session_log(repo, STEM)
    mgr = _manager(repo, other)
    asyncio.run(mgr.move_session(A, STEM, to_project_id=B))
    assert "worktree" not in _start(os.path.join(_sessions(other), f"{STEM}.jsonl"))


def test_workbench_feed_row_carries_the_worktree():
    from datetime import datetime, timezone
    from agent_os.api.routes import workbench
    project = {"project_id": A, "workspace": ""}
    now = datetime(2026, 12, 3, 9, tzinfo=timezone.utc)
    rows = workbench.feed_rows(project, [
        {"session_id": "s_w", "status": "running", "worktree": {"path": "/w", "branch": "orbital/x"}},
        {"session_id": "s_p", "status": "running"},
    ], now)
    by = {r["session_id"]: r for r in rows}
    assert by["s_w"]["worktree"] == {"path": "/w", "branch": "orbital/x"}
    assert by["s_p"]["worktree"] is None
