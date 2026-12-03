"""Session worktrees: the git module (real git in temp repos)."""
import os
import shutil
import subprocess

import pytest

from agent_os.daemon_v2 import worktrees as wt

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True, text=True).stdout


def _repo(path, commit=True):
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "t")
    if commit:
        (path / "README.md").write_text("hi\n")
        _git(path, "add", ".")
        _git(path, "commit", "-q", "-m", "init")
    return path


def test_not_a_repo_is_not_available(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    assert wt.worktree_options(str(folder)) == {"available": False}


def test_no_git_binary_is_not_available(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "r")
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    assert wt.git_available() is False
    assert wt.worktree_options(str(repo)) == {"available": False}
    assert wt.run_git(str(repo), "status") is None


def test_repo_without_commits_cannot_create(tmp_path):
    repo = _repo(tmp_path / "r", commit=False)
    opts = wt.worktree_options(str(repo))
    assert opts == {"available": True, "can_create": False, "worktrees": []}


def test_options_list_other_checkouts_not_own(tmp_path):
    repo = _repo(tmp_path / "r")
    other = tmp_path / "r-feature"
    _git(repo, "worktree", "add", "-q", "-b", "feature", str(other))
    opts = wt.worktree_options(str(repo))
    assert opts["available"] and opts["can_create"]
    assert [(os.path.realpath(o["path"]), o["branch"]) for o in opts["worktrees"]] == [
        (os.path.realpath(other), "feature")]
    # From the linked worktree, the main checkout is the other option.
    back = wt.worktree_options(str(other))["worktrees"]
    assert [(os.path.realpath(o["path"]), o["main"]) for o in back] == [(os.path.realpath(repo), True)]


def test_subfolder_project_maps_into_the_worktree(tmp_path):
    repo = _repo(tmp_path / "r")
    (repo / "app").mkdir()
    (repo / "app" / "x.txt").write_text("x")
    _git(repo, "add", "."); _git(repo, "commit", "-q", "-m", "app")
    other = tmp_path / "r2"
    _git(repo, "worktree", "add", "-q", "-b", "b2", str(other))
    opts = wt.worktree_options(str(repo / "app"))
    assert [os.path.realpath(o["path"]) for o in opts["worktrees"]] == [os.path.realpath(other / "app")]


def test_create_worktree_outside_repo_with_slug_branch(tmp_path):
    repo = _repo(tmp_path / "r")
    data = tmp_path / "data"
    meta = wt.create_worktree(str(repo), data_dir=str(data), project_id="proj_1",
                              first_message="Fix the login bug, please!", session_id="proj_1_ab12cd34")
    assert meta["branch"] == "orbital/fix-the-login-bug-please"
    assert meta["orbital"] is True
    assert meta["base"] == _git(repo, "rev-parse", "HEAD").strip()
    assert meta["base_branch"] == "main"
    path = os.path.realpath(meta["path"])
    assert path.startswith(os.path.realpath(data / "worktrees" / "proj_1") + os.sep)
    assert not path.startswith(os.path.realpath(repo) + os.sep)
    assert os.path.isfile(os.path.join(path, "README.md"))
    assert _git(path, "rev-parse", "--abbrev-ref", "HEAD").strip() == meta["branch"]
    # The same first message again: a unique branch, not a failure.
    meta2 = wt.create_worktree(str(repo), data_dir=str(data), project_id="proj_1",
                               first_message="Fix the login bug, please!", session_id="proj_1_ab12cd34")
    assert meta2["branch"] != meta["branch"]
    assert meta2["branch"].startswith("orbital/fix-the-login-bug-please-")


def test_slug_falls_back_to_session_id_for_cjk():
    assert wt.slugify("修复登录问题", "proj_9f3e") == "proj-9f3e"
    assert wt.slugify("", "x") == "x"
    long = wt.slugify("word " * 40, "s")
    assert len(long) <= 40 and long.startswith("word-word")


def test_create_refuses_repo_without_commit(tmp_path):
    repo = _repo(tmp_path / "r", commit=False)
    with pytest.raises(wt.WorktreeError):
        wt.create_worktree(str(repo), data_dir=str(tmp_path / "d"), project_id="p",
                           first_message="hi", session_id="s")


def test_worktreeinclude_copies_only_listed_ignored_paths(tmp_path):
    repo = _repo(tmp_path / "r")
    (repo / ".gitignore").write_text(".env\nnode_modules/\nsecret.txt\n")
    (repo / ".env").write_text("KEY=1\n")
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "node_modules" / "pkg" / "i.js").write_text("x")
    (repo / "secret.txt").write_text("not listed")
    (repo / ".worktreeinclude").write_text("# copy these\n.env\nnode_modules\nmissing.txt\nREADME.md\n../outside\n")
    _git(repo, "add", ".gitignore", ".worktreeinclude"); _git(repo, "commit", "-q", "-m", "ign")
    meta = wt.create_worktree(str(repo), data_dir=str(tmp_path / "d"), project_id="p",
                              first_message="go", session_id="s")
    root = meta["path"]
    assert open(os.path.join(root, ".env")).read() == "KEY=1\n"
    assert os.path.isfile(os.path.join(root, "node_modules", "pkg", "i.js"))
    assert not os.path.exists(os.path.join(root, "secret.txt"))
    assert not os.path.exists(os.path.join(root, "missing.txt"))


def test_no_worktreeinclude_copies_nothing(tmp_path):
    repo = _repo(tmp_path / "r")
    (repo / ".gitignore").write_text(".env\n")
    (repo / ".env").write_text("KEY=1\n")
    _git(repo, "add", ".gitignore"); _git(repo, "commit", "-q", "-m", "ign")
    meta = wt.create_worktree(str(repo), data_dir=str(tmp_path / "d"), project_id="p",
                              first_message="go", session_id="s")
    assert not os.path.exists(os.path.join(meta["path"], ".env"))


def _made(tmp_path, repo):
    return wt.create_worktree(str(repo), data_dir=str(tmp_path / "d"), project_id="p",
                              first_message="work", session_id="s1")


def test_remove_clean_and_merged(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    assert wt.removal_verdict(meta) == "remove"  # no commits of its own
    assert wt.remove_worktree(meta) == "removed"
    assert not os.path.exists(meta["path"])
    assert "orbital/work" not in _git(repo, "branch")


def test_keep_dirty_or_untracked(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    with open(os.path.join(meta["path"], "new.txt"), "w") as f:
        f.write("untracked")
    assert wt.remove_worktree(meta) == "dirty"
    assert os.path.isfile(os.path.join(meta["path"], "new.txt"))


def test_keep_committed_but_unmerged_and_unpushed(tmp_path):
    repo = _repo(tmp_path / "r")
    meta = _made(tmp_path, repo)
    p = meta["path"]
    with open(os.path.join(p, "f.txt"), "w") as f:
        f.write("work")
    _git(p, "add", "."); _git(p, "commit", "-q", "-m", "work")
    assert wt.remove_worktree(meta) == "unmerged"
    assert os.path.isdir(p)
    # Merged into main: now it may go.
    _git(repo, "merge", "-q", meta["branch"])
    assert wt.remove_worktree(meta) == "removed"


def test_pushed_branch_may_go(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    repo = _repo(tmp_path / "r")
    _git(repo, "remote", "add", "origin", str(remote))
    meta = _made(tmp_path, repo)
    p = meta["path"]
    with open(os.path.join(p, "f.txt"), "w") as f:
        f.write("work")
    _git(p, "add", "."); _git(p, "commit", "-q", "-m", "work")
    _git(p, "push", "-q", "origin", meta["branch"])
    assert wt.removal_verdict(meta) == "remove"
    assert wt.remove_worktree(meta) == "removed"


def test_never_removes_a_worktree_orbital_did_not_create(tmp_path):
    repo = _repo(tmp_path / "r")
    other = tmp_path / "mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(other))
    meta = wt.existing_worktree_meta(str(repo), str(other))
    assert meta == {"path": str(other), "branch": "mine", "orbital": False}
    assert wt.remove_worktree(meta) == "not_orbital"
    assert os.path.isdir(other)


def test_existing_meta_refuses_a_foreign_folder(tmp_path):
    repo = _repo(tmp_path / "r")
    other = _repo(tmp_path / "unrelated")
    assert wt.existing_worktree_meta(str(repo), str(other)) is None
    assert wt.existing_worktree_meta(str(repo), str(repo)) is None


def test_linked_worktree_resolves_to_existing_project(tmp_path):
    from agent_os.onboarding.history import clear_git_cache
    clear_git_cache()
    repo = _repo(tmp_path / "r")
    other = tmp_path / "r-wt"
    _git(repo, "worktree", "add", "-q", "-b", "x", str(other))
    projects = [{"project_id": "a", "workspace": str(tmp_path / "elsewhere")},
                {"project_id": "b", "workspace": str(repo)}]
    assert wt.project_for_worktree(projects, str(other))["project_id"] == "b"
    # The main checkout itself is not a linked worktree.
    assert wt.project_for_worktree(projects, str(repo)) is None
    # No project on the main checkout: nothing to fold into.
    assert wt.project_for_worktree(projects[:1], str(other)) is None


def test_worktree_meta_for_imported_cwd(tmp_path):
    repo = _repo(tmp_path / "r")
    other = tmp_path / "r-wt"
    _git(repo, "worktree", "add", "-q", "-b", "y", str(other))
    assert wt.worktree_meta_for_cwd(str(repo), str(other))["branch"] == "y"
    assert wt.worktree_meta_for_cwd(str(repo), str(repo)) is None
    assert wt.worktree_meta_for_cwd(str(repo), str(tmp_path / "gone")) is None
