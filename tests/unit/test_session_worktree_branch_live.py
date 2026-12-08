"""Session worktree: the branch mark shows what is checked out in the
worktree now, not the name saved when the session was made.

The agent has a normal shell in the worktree and may rename the branch,
switch branches or detach HEAD. The saved record (``branch`` in the
session_start meta) never changes (cleanup deletes the ``orbital/...``
branch by that name), so every display path reads the worktree's HEAD at
read time, outside every cached list row.
"""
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


def _new_worktree(tmp_path, repo, sid="s_1", msg="fix the login"):
    from agent_os.daemon_v2 import worktrees
    data = tmp_path / "wtdata"
    data.mkdir(exist_ok=True)
    return worktrees.create_worktree(str(repo), data_dir=str(data), project_id="p",
                                     first_message=msg, session_id=sid)


# ---------------------------------------------------------------------------
# worktrees.current_branch
# ---------------------------------------------------------------------------


def test_current_branch_is_the_saved_one_before_any_change(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    assert current_branch(meta) == meta["branch"] == "orbital/fix-the-login"


def test_current_branch_follows_a_rename(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    _git(meta["path"], "branch", "-m", "feature/login")
    assert current_branch(meta) == "feature/login"
    assert meta["branch"] == "orbital/fix-the-login"  # the record is not rewritten


def test_current_branch_follows_a_switch(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    _git(meta["path"], "checkout", "-q", "-b", "other")
    assert current_branch(meta) == "other"


def test_detached_head_reads_as_a_short_commit_id(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    _git(meta["path"], "checkout", "-q", "--detach")
    sha = _git(meta["path"], "rev-parse", "HEAD").strip()
    got = current_branch(meta)
    assert got == sha[:7]


def test_missing_folder_falls_back_to_the_saved_name(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    _git(meta["path"], "branch", "-m", "renamed")
    shutil.rmtree(meta["path"])
    assert current_branch(meta) == "orbital/fix-the-login"


def test_git_unavailable_falls_back_to_the_saved_name(tmp_path, monkeypatch):
    from agent_os.daemon_v2 import worktrees
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    _git(meta["path"], "branch", "-m", "renamed")
    monkeypatch.setattr(worktrees.shutil, "which", lambda *_a, **_k: None)
    assert worktrees.current_branch(meta) == "orbital/fix-the-login"


def test_unreadable_head_falls_back_to_the_saved_name(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    gitfile = Path(meta["path"], ".git")
    # Replace, not overwrite: git on Windows marks ``.git`` hidden, and opening
    # a hidden file for writing is refused there.
    gitfile.unlink()
    gitfile.write_text("gitdir: /nowhere/at/all\n", encoding="utf-8")
    assert current_branch(meta) == "orbital/fix-the-login"


def test_project_in_a_subfolder_of_the_repo(tmp_path):
    """``path`` is the worktree root plus the project's place in the repo."""
    from agent_os.daemon_v2.worktrees import current_branch
    repo = _repo(tmp_path / "repo")
    (repo / "app").mkdir()
    (repo / "app" / "x.txt").write_text("x\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "app")
    meta = _new_worktree(tmp_path, repo / "app")
    assert os.path.basename(meta["path"]) == "app"
    _git(meta["path"], "branch", "-m", "sub-renamed")
    assert current_branch(meta) == "sub-renamed"


def test_users_own_checkout_and_the_main_checkout(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    repo = _repo(tmp_path / "repo")
    mine = tmp_path / "mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    _git(mine, "branch", "-m", "mine2")
    assert current_branch({"path": str(mine), "branch": "mine", "orbital": False}) == "mine2"
    # The main checkout (.git is a folder) chosen from a linked project folder.
    assert current_branch({"path": str(repo), "branch": "main", "orbital": False}) == "main"


def test_no_saved_branch_and_nothing_readable_is_none(tmp_path):
    from agent_os.daemon_v2.worktrees import current_branch
    assert current_branch({"path": str(tmp_path / "gone"), "branch": None}) is None
    assert current_branch(None) is None


def test_live_branches_never_mutates_a_cached_worktree_mark(tmp_path):
    from agent_os.daemon_v2.worktrees import live_branches
    meta = _new_worktree(tmp_path, _repo(tmp_path / "repo"))
    _git(meta["path"], "branch", "-m", "renamed")
    cached = {"path": meta["path"], "branch": meta["branch"]}
    rows = [{"session_id": "s_1", "worktree": cached}, {"session_id": "s_2"}]
    out = live_branches(rows)
    assert out[0]["worktree"] == {"path": meta["path"], "branch": "renamed"}
    assert cached["branch"] == "orbital/fix-the-login"  # a cached row stays as it was
    assert "worktree" not in out[1]


# ---------------------------------------------------------------------------
# The session list route and the Workbench feed
# ---------------------------------------------------------------------------


def _manager(tmp_path, workspace):
    from agent_os.daemon_v2.agent_manager import AgentManager
    from agent_os.daemon_v2.project_store import ProjectStore
    data = tmp_path / "data"
    data.mkdir()
    store = ProjectStore(data_dir=str(data))
    pid = store.create_project({"name": "Repo", "workspace": str(workspace),
                                "model": "m", "api_key": "sk-test"})
    sam = MagicMock()
    sam.list_active.return_value = []
    sam.running_session_ids.return_value = set()
    mgr = AgentManager(
        project_store=store, ws_manager=MagicMock(), sub_agent_manager=sam,
        activity_translator=MagicMock(), process_manager=MagicMock(),
        platform_provider=None, registry=MagicMock(), setup_engine=MagicMock(),
        settings_store=None, credential_store=None,
    )
    mgr.stop_agent = AsyncMock()
    return mgr, pid


def _session_log(workspace, sid, worktree):
    from agent_os.agent.project_paths import ProjectPaths
    sessions = Path(ProjectPaths(str(workspace)).sessions_dir)
    sessions.mkdir(parents=True, exist_ok=True)
    meta = {"role": "meta", "event": "session_start", "session_id": sid,
            "session_uuid": sid, "origin": "chat",
            "timestamp": "2026-12-03T08:00:00+00:00", "worktree": worktree}
    rows = [meta, {"role": "user", "content": "hi", "source": "user", "session_id": sid,
                   "timestamp": "2026-12-03T08:00:00+00:00"}]
    path = sessions / f"{sid}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _list_client(mgr):
    from agent_os.api.routes import agents_v2
    saved = {k: getattr(agents_v2, k) for k in
             ("_project_store", "_agent_manager", "_ws_manager", "_sub_agent_manager")}
    agents_v2.configure(project_store=mgr._project_store, agent_manager=mgr,
                        ws_manager=MagicMock(), sub_agent_manager=mgr._sub_agent_manager)
    app = FastAPI()
    app.include_router(agents_v2.router)
    return TestClient(app), lambda: [setattr(agents_v2, k, v) for k, v in saved.items()]


def _row_branch(client, pid, sid):
    r = client.get(f"/api/v2/projects/{pid}/sessions")
    assert r.status_code == 200, r.text
    rows = {s["session_id"]: s for s in r.json()["sessions"]}
    return rows[sid]["worktree"]["branch"]


@pytest.mark.parametrize("indexed", [False, True])
def test_session_list_row_follows_a_rename_through_the_cache(tmp_path, indexed):
    repo = _repo(tmp_path / "repo")
    mgr, pid = _manager(tmp_path, repo)
    meta = _new_worktree(tmp_path, repo, sid="s_1")
    log = _session_log(repo, "s_1", meta)
    if indexed:
        assert mgr.build_session_index(str(repo), pid) is not None
    client, restore = _list_client(mgr)
    try:
        assert _row_branch(client, pid, "s_1") == "orbital/fix-the-login"
        before = log.read_bytes()
        _git(meta["path"], "branch", "-m", "feature/login")
        # The log is untouched, so the list row is served from its cache.
        assert _row_branch(client, pid, "s_1") == "feature/login"
        _git(meta["path"], "checkout", "-q", "--detach")
        sha = _git(meta["path"], "rev-parse", "HEAD").strip()
        assert _row_branch(client, pid, "s_1") == sha[:7]
    finally:
        restore()
    assert log.read_bytes() == before  # the saved record is never rewritten
    from agent_os.agent.session import read_session_start
    assert read_session_start(str(log))["worktree"]["branch"] == "orbital/fix-the-login"


def test_live_session_row_follows_a_rename(tmp_path):
    """A hydrated session's row (the live handle path) reads W too."""
    repo = _repo(tmp_path / "repo")
    mgr, pid = _manager(tmp_path, repo)
    meta = _new_worktree(tmp_path, repo, sid="s_live")
    from agent_os.daemon_v2.agent_manager import make_session_key
    session = MagicMock()
    session.is_stopped.return_value = False
    session._paused_for_approval = False
    session._messages = []
    session.session_uuid = "s_live"
    session.origin = "chat"
    session.trigger_type = None
    session.name = "x"
    session.pinned = False
    session.pinned_target = None
    session.routed_by = None
    session.worktree = dict(meta)
    handle = MagicMock()
    handle.session = session
    handle.task = None
    mgr._handles[make_session_key(pid, "s_live")] = handle
    client, restore = _list_client(mgr)
    try:
        _git(meta["path"], "branch", "-m", "live-renamed")
        assert _row_branch(client, pid, "s_live") == "live-renamed"
    finally:
        restore()
    assert session.worktree["branch"] == "orbital/fix-the-login"


def test_workbench_feed_row_follows_a_rename(tmp_path):
    from agent_os.api.routes import workbench
    repo = _repo(tmp_path / "repo")
    mgr, pid = _manager(tmp_path, repo)
    meta = _new_worktree(tmp_path, repo, sid="s_1")
    _session_log(repo, "s_1", meta)
    _git(meta["path"], "branch", "-m", "wb-renamed")
    saved = (workbench._agent_manager, workbench._sub_agent_manager)
    workbench._agent_manager = mgr
    workbench._sub_agent_manager = None
    try:
        import asyncio
        rows = asyncio.run(workbench._project_sessions(pid))
    finally:
        workbench._agent_manager, workbench._sub_agent_manager = saved
    row = next(r for r in rows if r["session_id"] == "s_1")
    assert row["worktree"]["branch"] == "wb-renamed"


def test_worker_brief_base_branch_comes_from_the_record():
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    sam = SubAgentManager(process_manager=MagicMock())
    assert sam._launch_base_branch("p", "s") is None  # unwired
    sam._worktree_resolver = lambda pid, sid: {
        "W": {"path": "/wt", "branch": "orbital/x", "base_branch": "main"},
        "U": {"path": "/mine", "branch": "mine", "orbital": False},
    }.get(sid)
    assert sam._launch_base_branch("p", "W") == "main"
    assert sam._launch_base_branch("p", "U") is None
    assert sam._launch_base_branch("p", "S") is None
    sam._worktree_resolver = lambda pid, sid: 1 / 0
    assert sam._launch_base_branch("p", "W") is None
