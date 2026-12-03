"""Session worktree wiring: the one resolver, the delete rule, the files
panel, imported sessions and the worker launch folder."""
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
    mgr = AgentManager(
        project_store=store, ws_manager=MagicMock(), sub_agent_manager=sam,
        activity_translator=MagicMock(), process_manager=MagicMock(),
        platform_provider=None, registry=MagicMock(), setup_engine=MagicMock(),
        settings_store=None, credential_store=None,
    )
    mgr.stop_agent = AsyncMock()
    return mgr, pid, data


def _session_log(workspace, sid, worktree=None):
    from agent_os.agent.project_paths import ProjectPaths
    sessions = Path(ProjectPaths(str(workspace)).sessions_dir)
    sessions.mkdir(parents=True, exist_ok=True)
    meta = {"role": "meta", "event": "session_start", "session_id": sid,
            "session_uuid": sid, "timestamp": "2026-12-03T08:00:00+00:00"}
    if worktree is not None:
        meta["worktree"] = worktree
    rows = [meta, {"role": "user", "content": "hi", "session_id": sid,
                   "timestamp": "2026-12-03T08:00:00+00:00"}]
    path = sessions / f"{sid}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_resolver_defaults_to_the_project_folder(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    _session_log(repo, "plain_1")
    assert mgr.session_working_dir(pid, "plain_1") == str(repo)
    assert mgr.session_working_dir(pid, None) == str(repo)
    assert mgr.session_worktree(pid, "plain_1") is None
    assert mgr.session_working_dir(pid, "../escape") == str(repo)


def test_new_worktree_is_made_in_the_data_folder_and_resolved(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, data = _manager(tmp_path, repo)
    opts = mgr.worktree_options(pid)
    assert opts["available"] and opts["can_create"]
    meta = mgr.prepare_session_worktree(pid, "s_1", {"new": True}, "Add a login page")
    assert meta["branch"] == "orbital/add-a-login-page"
    assert os.path.realpath(meta["path"]).startswith(os.path.realpath(data / "worktrees" / pid))
    _session_log(repo, "s_1", worktree=meta)
    assert mgr.session_working_dir(pid, "s_1") == meta["path"]
    # The worktree folder gone: back to the project folder, never an error.
    shutil.rmtree(meta["path"])
    assert mgr.session_working_dir(pid, "s_1") == str(repo)


def test_existing_choice_must_be_a_checkout_of_this_repo(tmp_path):
    repo = _repo(tmp_path / "repo")
    other = _repo(tmp_path / "other")
    mgr, pid, _ = _manager(tmp_path, repo)
    with pytest.raises(ValueError):
        mgr.prepare_session_worktree(pid, "s", {"path": str(other)}, "x")
    mine = tmp_path / "repo-mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    meta = mgr.prepare_session_worktree(pid, "s", {"path": str(mine)}, "x")
    assert meta == {"path": str(mine), "branch": "mine", "orbital": False}
    assert mgr.prepare_session_worktree(pid, "s", None, "x") is None


@pytest.mark.asyncio
async def test_delete_removes_clean_merged_and_keeps_dirty(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    clean = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "clean one")
    dirty = mgr.prepare_session_worktree(pid, "b_1", {"new": True}, "dirty one")
    _session_log(repo, "a_1", worktree=clean)
    _session_log(repo, "b_1", worktree=dirty)
    Path(dirty["path"], "work.txt").write_text("unsaved", encoding="utf-8")

    out = await mgr.delete_session(pid, "a_1")
    assert out.get("worktree") == "removed"
    assert not os.path.exists(clean["path"])

    out = await mgr.delete_session(pid, "b_1")
    assert out.get("worktree") == "dirty"
    assert Path(dirty["path"], "work.txt").read_text(encoding="utf-8") == "unsaved"


@pytest.mark.asyncio
async def test_delete_never_touches_a_users_own_worktree_or_a_shared_one(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    mine = tmp_path / "repo-mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    _session_log(repo, "u_1", worktree={"path": str(mine), "branch": "mine", "orbital": False})
    out = await mgr.delete_session(pid, "u_1")
    assert "worktree" not in out or out["worktree"] in (None, "not_orbital")
    assert mine.is_dir()
    # Two sessions (a fork) share one Orbital worktree: deleting one keeps it.
    shared = mgr.prepare_session_worktree(pid, "f_1", {"new": True}, "shared")
    _session_log(repo, "f_1", worktree=shared)
    _session_log(repo, "f_2", worktree=shared)
    out = await mgr.delete_session(pid, "f_1")
    assert out.get("worktree") == "in_use"
    assert os.path.isdir(shared["path"])
    out = await mgr.delete_session(pid, "f_2")
    assert out.get("worktree") == "removed"


def test_project_delete_keeps_worktrees_with_unsaved_work(tmp_path):
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    clean = mgr.prepare_session_worktree(pid, "a_1", {"new": True}, "clean")
    dirty = mgr.prepare_session_worktree(pid, "b_1", {"new": True}, "dirty")
    _session_log(repo, "a_1", worktree=clean)
    _session_log(repo, "b_1", worktree=dirty)
    Path(dirty["path"], "x.txt").write_text("x", encoding="utf-8")
    out = mgr.remove_project_worktrees(pid)
    assert out == {clean["path"]: "removed", dirty["path"]: "dirty"}
    assert os.path.isdir(dirty["path"])


def test_files_panel_follows_the_sessions_worktree(tmp_path):
    from agent_os.api.routes import files_v2
    proj = tmp_path / "proj"
    wt = tmp_path / "wt"
    proj.mkdir(); wt.mkdir()
    (proj / "a.txt").write_text("project copy", encoding="utf-8")
    (wt / "a.txt").write_text("worktree copy", encoding="utf-8")
    (wt / "only-here.txt").write_text("w", encoding="utf-8")
    store = MagicMock()
    store.get_project.return_value = {"project_id": "p", "workspace": str(proj)}
    mgr = MagicMock()
    mgr.session_working_dir.side_effect = lambda pid, sid: str(wt) if sid == "W" else str(proj)
    files_v2.configure(store, agent_manager=mgr)
    app = FastAPI()
    app.include_router(files_v2.router)
    c = TestClient(app)
    try:
        assert c.get("/api/v2/projects/p/files/content", params={"path": "a.txt"}).json()["content"] == "project copy"
        got = c.get("/api/v2/projects/p/files/content", params={"path": "a.txt", "session_id": "W"}).json()
        assert got["content"] == "worktree copy"
        names = [e["name"] for e in c.get("/api/v2/projects/p/files", params={"session_id": "W"}).json()["entries"]]
        assert "only-here.txt" in names
        assert c.get("/api/v2/projects/p/files", params={"session_id": "P"}).json()["entries"] == [
            e for e in c.get("/api/v2/projects/p/files").json()["entries"]]
        r = c.put("/api/v2/projects/p/files/content", json={"path": "a.txt", "content": "edited", "session_id": "W"})
        assert r.status_code == 200
        assert (wt / "a.txt").read_text(encoding="utf-8") == "edited"
        assert (proj / "a.txt").read_text(encoding="utf-8") == "project copy"
        # Containment holds inside the worktree too.
        assert c.get("/api/v2/projects/p/files/content", params={"path": "../proj/a.txt", "session_id": "W"}).status_code == 400
    finally:
        files_v2.configure(store)


def test_imported_session_from_a_worktree_carries_it(tmp_path):
    from agent_os.agent.session import read_session_start
    from agent_os.onboarding import session_import as si
    repo = _repo(tmp_path / "repo")
    other = tmp_path / "repo-feature"
    _git(repo, "worktree", "add", "-q", "-b", "feature", str(other))
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(json.dumps({
        "type": "user", "cwd": str(other), "sessionId": "abc",
        "timestamp": "2026-12-03T08:00:00Z",
        "message": {"role": "user", "content": "hello"}}) + "\n", encoding="utf-8")
    base = dict(agent="claude-code", native_id="abc", path=str(transcript),
                title="hello", last_activity=None, size_bytes=transcript.stat().st_size)
    out = si.materialize_session(str(repo), si.NativeSession(**base, cwd=str(other)), project_id="p")
    wt = read_session_start(out)["worktree"]
    assert wt == {"path": str(other), "branch": "feature", "orbital": False}
    os.remove(out)
    out = si.materialize_session(str(repo), si.NativeSession(**base, cwd=str(repo)), project_id="p")
    assert "worktree" not in read_session_start(out)


def test_codex_worker_in_a_worktree_may_write_the_project_memory():
    from agent_os.agent.transports.codex_transport import CodexTransport
    assert CodexTransport()._dispatch_argv() == []
    argv = CodexTransport(extra_writable_roots=["/p/proj/orbital"])._dispatch_argv()
    assert argv == ["-c", 'sandbox_workspace_write.writable_roots=["/p/proj/orbital"]']
    both = CodexTransport(dispatch_url="http://127.0.0.1:1/mcp",
                          extra_writable_roots=["/p/proj/orbital"])._dispatch_argv()
    assert both[:2] == argv and "mcp_servers.orbital.url=http://127.0.0.1:1/mcp" in both


def test_worker_launch_dir_follows_the_session():
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    sam = SubAgentManager(process_manager=MagicMock())
    assert sam._launch_dir("p", "s", "/p/proj") == "/p/proj"
    sam._working_dir_resolver = lambda pid, sid: "/wt" if sid == "W" else "/p/proj"
    assert sam._launch_dir("p", "W", "/p/proj") == "/wt"
    assert sam._launch_dir("p", "S", "/p/proj") == "/p/proj"
    sam._working_dir_resolver = lambda pid, sid: 1 / 0
    assert sam._launch_dir("p", "W", "/p/proj") == "/p/proj"


def test_worker_usage_ledger_stays_in_the_project_folder(tmp_path):
    from agent_os.agent.transports.codex_transport import CodexTransport
    proj, wt = tmp_path / "proj", tmp_path / "wt"
    proj.mkdir(); wt.mkdir()
    t = CodexTransport()
    t._workspace = str(wt)
    t.ledger_workspace = str(proj)
    t._thread_id = "th"
    t._codex_last_usage[("th", "tu")] = {"inputTokens": 10, "outputTokens": 2, "cachedInputTokens": 0}
    t._emit_token_usage("tu")
    assert (proj / "orbital" / "ledger" / "usage.jsonl").is_file()
    assert not (wt / "orbital").exists()


def test_left_off_card_reports_the_worktree_git_state(tmp_path):
    from agent_os.onboarding.left_off import left_off_for_project
    repo = _repo(tmp_path / "repo")
    mgr, pid, _ = _manager(tmp_path, repo)
    meta = mgr.prepare_session_worktree(pid, "w_1", {"new": True}, "side work")
    Path(meta["path"], "new.txt").write_text("x", encoding="utf-8")
    log = _session_log(repo, "w_1", worktree=meta)
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"role": "assistant", "content": "done", "source": "management",
                            "session_id": "w_1", "timestamp": "2026-12-03T08:01:00+00:00"}) + "\n")
    out = left_off_for_project({"project_id": pid, "workspace": str(repo)}, None)
    git = out["last_time"]["git"]
    assert git["branch"] == meta["branch"]
    assert git["uncommitted"] == 1  # the worktree's new.txt, not the main checkout's orbital/
