"""Session delete dialog × worktree: the state line (uncommitted files,
unmerged commits) and the "Also delete this worktree" option (forced
removal of the session's own Orbital-made worktree only). Real git in temp
repos."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_os.daemon_v2 import worktrees as wt

from tests.unit.test_session_worktree_wiring import _git, _manager, _repo, _session_log

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _made(tmp_path, repo, msg="fix login", sid="s1"):
    return wt.create_worktree(str(repo), data_dir=str(tmp_path / "d"), project_id="p",
                              first_message=msg, session_id=sid)


def _commit(path, name, text="x"):
    Path(path, name).write_text(text, encoding="utf-8")
    _git(path, "add", name)
    _git(path, "commit", "-q", "-m", name)


def _branches(repo):
    return _git(repo, "branch", "--format=%(refname:short)").split()


# --------------------------------------------------------------------------
# worktree_state
# --------------------------------------------------------------------------

def test_state_clean(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    assert wt.worktree_state(meta) == {"branch": "orbital/fix-login", "uncommitted": 0,
                                       "unmerged": 0, "removable": True}


def test_state_uncommitted_counts_each_file(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    Path(meta["path"], "README.md").write_text("changed\n", encoding="utf-8")
    os.makedirs(os.path.join(meta["path"], "new"))
    Path(meta["path"], "new", "a.txt").write_text("a", encoding="utf-8")
    Path(meta["path"], "new", "b.txt").write_text("b", encoding="utf-8")
    st = wt.worktree_state(meta)
    assert st == {"branch": "orbital/fix-login", "uncommitted": 3, "unmerged": 0,
                  "removable": False}


def test_state_unmerged(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    for i in range(3):
        _commit(meta["path"], f"f{i}.txt")
    st = wt.worktree_state(meta)
    assert st["uncommitted"] == 0 and st["unmerged"] == 3 and st["removable"] is False
    # Merged into the base branch: the count follows the verdict to zero.
    _git(repo, "merge", "-q", meta["branch"])
    st = wt.worktree_state(meta)
    assert st["unmerged"] == 0 and st["removable"] is True


def test_state_pushed_commits_are_not_unmerged(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    repo = _repo(tmp_path / "r")
    _git(repo, "remote", "add", "origin", str(remote))
    meta = _made(tmp_path, repo)
    _commit(meta["path"], "a.txt")
    _commit(meta["path"], "b.txt")
    _git(meta["path"], "push", "-q", "origin", meta["branch"])
    _commit(meta["path"], "c.txt")  # one more, not pushed
    st = wt.worktree_state(meta)
    assert st["unmerged"] == 1 and st["removable"] is False


def test_state_both(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    _commit(meta["path"], "a.txt")
    _commit(meta["path"], "b.txt")
    Path(meta["path"], "dirty.txt").write_text("d", encoding="utf-8")
    st = wt.worktree_state(meta)
    assert st == {"branch": "orbital/fix-login", "uncommitted": 1, "unmerged": 2,
                  "removable": False}


def test_state_none_for_hand_made_missing_or_no_git(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "r")
    mine = tmp_path / "mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    Path(mine, "x.txt").write_text("x", encoding="utf-8")
    assert wt.worktree_state(wt.existing_worktree_meta(str(repo), str(mine))) is None
    meta = _made(tmp_path, repo)
    shutil.rmtree(meta["path"])
    assert wt.worktree_state(meta) is None
    meta2 = _made(tmp_path, repo, msg="other", sid="s2")
    monkeypatch.setattr(wt, "git_binary", lambda: None)
    assert wt.worktree_state(meta2) is None
    assert wt.worktree_state(None) is None


# --------------------------------------------------------------------------
# force_remove_worktree
# --------------------------------------------------------------------------

def test_force_remove_takes_folder_and_branch(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    _commit(meta["path"], "a.txt")
    Path(meta["path"], "dirty.txt").write_text("d", encoding="utf-8")
    assert wt.force_remove_worktree(meta) == "removed"
    assert not os.path.exists(meta["path"])
    assert "orbital/fix-login" not in _branches(repo)
    assert "main" in _branches(repo)


def test_force_remove_refuses_hand_made_and_main_checkout(tmp_path):
    repo = _repo(tmp_path / "r")
    mine = tmp_path / "mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    assert wt.force_remove_worktree({"path": str(mine), "branch": "mine",
                                     "orbital": False}) == "not_orbital"
    assert mine.is_dir()
    # A record that (wrongly) claims the main checkout is never removed.
    assert wt.force_remove_worktree({"path": str(repo), "branch": "orbital/x",
                                     "orbital": True}) == "kept"
    assert (repo / "README.md").is_file()
    # A folder that is not a checkout of any repository: nothing happens.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert wt.force_remove_worktree({"path": str(plain), "orbital": True}) == "no_git"
    assert plain.is_dir()


# --------------------------------------------------------------------------
# AgentManager: state + delete with / without the option
# --------------------------------------------------------------------------

def test_manager_state_rules(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    meta = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "fix login")
    _session_log(repo, "a_1", worktree=meta)
    _commit(meta["path"], "a.txt")
    st = mgr.session_worktree_state(pid, "a_1")
    assert st["unmerged"] == 1 and st["removable"] is False
    # No worktree / unknown session: nothing.
    _session_log(repo, "plain_1")
    assert mgr.session_worktree_state(pid, "plain_1") is None
    assert mgr.session_worktree_state(pid, "nope") is None
    # Hand-made checkout: nothing.
    mine = tmp_path / "repo-mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    _session_log(repo, "u_1", worktree={"path": str(mine), "branch": "mine", "orbital": False})
    assert mgr.session_worktree_state(pid, "u_1") is None
    # Another session works in it too (a fork): nothing, deleting keeps it.
    _session_log(repo, "a_2", worktree=meta)
    assert mgr.session_worktree_state(pid, "a_1") is None


@pytest.mark.asyncio
async def test_delete_without_option_keeps_dirty_worktree(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    meta = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "fix login")
    _session_log(repo, "a_1", worktree=meta)
    _commit(meta["path"], "a.txt")
    Path(meta["path"], "dirty.txt").write_text("d", encoding="utf-8")
    out = await mgr.delete_session(pid, "a_1")
    assert out["worktree"] == "dirty"
    assert Path(meta["path"], "dirty.txt").is_file()
    assert meta["branch"] in _branches(repo)


@pytest.mark.asyncio
async def test_delete_with_option_removes_folder_and_branch(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    meta = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "fix login")
    _session_log(repo, "a_1", worktree=meta)
    _commit(meta["path"], "a.txt")
    Path(meta["path"], "dirty.txt").write_text("d", encoding="utf-8")
    out = await mgr.delete_session(pid, "a_1", remove_worktree=True)
    assert out == {"status": "deleted", "session_id": "a_1", "worktree": "removed"}
    assert not os.path.exists(meta["path"])
    assert meta["branch"] not in _branches(repo)
    assert "orbital/fix-login" not in _git(repo, "worktree", "list")


@pytest.mark.asyncio
async def test_option_never_touches_hand_made_or_shared(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    mine = tmp_path / "repo-mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    Path(mine, "x.txt").write_text("x", encoding="utf-8")
    _session_log(repo, "u_1", worktree={"path": str(mine), "branch": "mine", "orbital": False})
    out = await mgr.delete_session(pid, "u_1", remove_worktree=True)
    assert out.get("worktree") in (None, "not_orbital")
    assert Path(mine, "x.txt").is_file() and "mine" in _branches(repo)
    # Shared by a fork: the option does not take it from the other session.
    shared = mgr.prepare_session_worktree(pid, "f_1", {"new": True}, "shared")
    _session_log(repo, "f_1", worktree=shared)
    _session_log(repo, "f_2", worktree=shared)
    Path(shared["path"], "d.txt").write_text("d", encoding="utf-8")
    out = await mgr.delete_session(pid, "f_1", remove_worktree=True)
    assert out["worktree"] == "in_use"
    assert Path(shared["path"], "d.txt").is_file()


@pytest.mark.asyncio
async def test_option_on_a_clean_worktree_is_the_normal_removal(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    meta = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "fix login")
    _session_log(repo, "a_1", worktree=meta)
    out = await mgr.delete_session(pid, "a_1", remove_worktree=True)
    assert out["worktree"] == "removed"
    assert not os.path.exists(meta["path"])


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

def _client(mgr, store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agent_os.api.routes import agents_v2
    app = FastAPI()
    app.include_router(agents_v2.router)
    agents_v2._agent_manager = mgr
    agents_v2._project_store = store
    return TestClient(app)


@pytest.fixture
def _restore_routes():
    from agent_os.api.routes import agents_v2
    saved = (agents_v2._agent_manager, agents_v2._project_store)
    yield
    agents_v2._agent_manager, agents_v2._project_store = saved


def test_routes_state_and_delete_option(tmp_path, _restore_routes, monkeypatch):
    from agent_os.api.routes import agents_v2
    monkeypatch.setattr(agents_v2, "_cancel_jobs", _noop_async, raising=False)
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    client = _client(mgr, mgr._project_store)

    dirty = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "fix login")
    _session_log(repo, "a_1", worktree=dirty)
    _commit(dirty["path"], "a.txt")
    Path(dirty["path"], "x.txt").write_text("x", encoding="utf-8")
    keep = mgr.prepare_session_worktree(pid, "b_1", {"new": True}, "keep me")
    _session_log(repo, "b_1", worktree=keep)
    Path(keep["path"], "y.txt").write_text("y", encoding="utf-8")
    _session_log(repo, "plain_1")

    r = client.get(f"/api/v2/agents/{pid}/sessions/a_1/worktree")
    assert r.status_code == 200
    assert r.json() == {"worktree": {"branch": "orbital/fix-login", "uncommitted": 1,
                                     "unmerged": 1, "removable": False}}
    assert client.get(f"/api/v2/agents/{pid}/sessions/plain_1/worktree").json() == {"worktree": None}
    assert client.get(f"/api/v2/agents/{pid}/sessions/nope/worktree").status_code == 404
    assert client.get("/api/v2/agents/no-such/sessions/a_1/worktree").status_code == 404

    # Default delete: unchanged (dirty worktree kept).
    r = client.delete(f"/api/v2/agents/{pid}/sessions/b_1")
    assert r.status_code == 200 and r.json()["worktree"] == "dirty"
    assert Path(keep["path"], "y.txt").is_file()

    r = client.delete(f"/api/v2/agents/{pid}/sessions/a_1?remove_worktree=true")
    assert r.status_code == 200 and r.json()["worktree"] == "removed"
    assert not os.path.exists(dirty["path"])
    assert dirty["branch"] not in _branches(repo)


async def _noop_async(*a, **k):
    return None
