# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1219: "Add folder" in the import list.

A first-time user (v0.28.0) with many projects could not pick their projects
folder and bring in the projects inside it, nor add a folder Orbital did not
detect. The import list now has one Add folder control: the folder picked is
listed by ``import_scanner.scan_folder`` (one read-only call,
``GET /onboarding/folder-candidates``) and its sub-folders join the list as
one block, ticked. A folder that is itself a project (git, AGENTS.md /
CLAUDE.md, conversations) or has no sub-folders comes in as one row. Git is
never required. The rows are the scanner's row shape; the import is the
existing ``POST /onboarding/import``.
"""

from __future__ import annotations

import os

import httpx
import pytest
from fastapi import FastAPI

from agent_os.api.routes import onboarding as onboarding_routes
from agent_os.onboarding.history_paths import HistoryEnv
from agent_os.onboarding.import_scanner import (
    SOURCE_FOLDER, path_key, scan_folder,
)


def _env(home, temp_roots=()):
    return HistoryEnv.for_home(str(home), temp_roots=tuple(str(t) for t in temp_roots))


def _mk(root, *names):
    for n in names:
        os.makedirs(os.path.join(root, n), exist_ok=True)


def _names(result):
    return [c.name for c in result.rows]


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------


def test_sub_folders_are_listed_by_name_and_git_is_not_required(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "beta", "Alpha", "gamma-docs")
    (parent / "beta" / ".git").mkdir()
    (parent / "notes.txt").write_text("a file is not a project")
    res = scan_folder(str(parent), env=_env(tmp_path / "home"))
    assert res.single is False
    assert _names(res) == ["Alpha", "beta", "gamma-docs"]
    assert all(c.source == SOURCE_FOLDER for c in res.rows)
    assert all(not c.minor for c in res.rows)
    by_name = {c.name: c for c in res.rows}
    assert by_name["beta"].is_git is True
    assert by_name["gamma-docs"].is_git is False
    assert by_name["Alpha"].path == os.path.join(str(parent), "Alpha")


def test_the_rows_are_the_scanners_row_shape(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "one")
    row = scan_folder(str(parent), env=_env(tmp_path / "home")).rows[0].to_dict()
    assert {"source", "name", "path", "session_count", "last_activity", "already_imported",
            "kind", "minor", "is_git", "by_agent", "notes", "key", "native", "native_in"} == set(row)
    assert row["kind"] == "folder" and row["by_agent"] == {}
    assert row["key"] == path_key(str(parent / "one"))


def test_hidden_and_container_folders_are_left_out(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, ".cache", ".venv", "node_modules", "__pycache__", "venv", "Library", "real")
    assert _names(scan_folder(str(parent), env=_env(tmp_path / "home"))) == ["real"]


def test_picking_the_home_folder_lists_its_projects_not_desktop_or_documents(tmp_path):
    home = tmp_path / "home"
    _mk(home, "Desktop", "Documents", "Downloads", "Library", "Pictures", "code", "writing")
    (home / ".git").mkdir()  # a dotfiles repo in ~ does not make ~ one project
    res = scan_folder(str(home), env=_env(home))
    assert res.single is False
    assert _names(res) == ["code", "writing"]


def test_a_temp_folder_inside_the_pick_is_left_out_but_a_pick_inside_temp_is_honoured(tmp_path):
    home = tmp_path / "home"
    parent = tmp_path / "work"
    _mk(parent, "tmp", "keep")
    res = scan_folder(str(parent), env=_env(home, temp_roots=[parent / "tmp"]))
    assert _names(res) == ["keep"]
    # The user picked a folder under a temp root: its sub-folders are what
    # they asked for.
    scratch = tmp_path / "scratch"
    _mk(scratch, "a", "b")
    assert _names(scan_folder(str(scratch), env=_env(home, temp_roots=[tmp_path]))) == ["a", "b"]


def test_orbitals_own_folders_are_never_offered(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "orbital-data", "mine")
    res = scan_folder(str(parent), env=_env(tmp_path / "home"),
                      exclude=[str(parent / "orbital-data")])
    assert _names(res) == ["mine"]


@pytest.mark.parametrize("marker", ["git", "AGENTS.md", "CLAUDE.md", "conversations"])
def test_a_folder_that_is_itself_a_project_comes_in_as_one_row(tmp_path, marker):
    proj = tmp_path / "app"
    _mk(proj, "src", "docs")
    convo = ()
    if marker == "git":
        (proj / ".git").mkdir()
    elif marker == "conversations":
        convo = (str(proj),)
    else:
        (proj / marker).write_text("# my rules\n")
    res = scan_folder(str(proj), env=_env(tmp_path / "home"), conversation_folders=convo)
    assert res.single is True
    assert [c.path for c in res.rows] == [str(proj)]


def test_a_folder_with_no_sub_folders_comes_in_as_one_row(tmp_path):
    leaf = tmp_path / "essay"
    leaf.mkdir()
    (leaf / "draft.md").write_text("words")
    res = scan_folder(str(leaf), env=_env(tmp_path / "home"))
    assert res.single is True and _names(res) == ["essay"]


def test_long_and_chinese_names_are_kept_verbatim(tmp_path):
    parent = tmp_path / "projects"
    long = "a-very-long-project-folder-name-" * 4
    _mk(parent, "客户资料", long)
    assert sorted(_names(scan_folder(str(parent), env=_env(tmp_path / "home")))) == sorted([long, "客户资料"])


def test_symlinks_are_never_followed_so_a_loop_cannot_hang_or_duplicate(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "real")
    os.symlink(str(parent), str(parent / "loop"))            # points back at the parent
    os.symlink(str(parent / "real"), str(parent / "alias"))  # a second name for real
    os.symlink(str(parent / "b"), str(parent / "a"))         # a dangling pair
    os.symlink(str(parent / "a"), str(parent / "b"))
    assert _names(scan_folder(str(parent), env=_env(tmp_path / "home"))) == ["real"]


def test_rows_already_a_project_are_marked_on_realpath(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "done", "new")
    link = tmp_path / "link-to-done"
    os.symlink(str(parent / "done"), str(link))
    res = scan_folder(str(parent), env=_env(tmp_path / "home"),
                      existing_workspaces=[str(link) + os.sep])
    flags = {c.name: c.already_imported for c in res.rows}
    assert flags == {"done": True, "new": False}


def test_an_unreadable_folder_raises_permission_error(tmp_path):
    locked = tmp_path / "locked"
    _mk(locked, "inside")
    os.chmod(locked, 0)
    try:
        if os.access(str(locked), os.R_OK):
            pytest.skip("running as a user who can read anything")
        with pytest.raises(PermissionError):
            scan_folder(str(locked), env=_env(tmp_path / "home"))
    finally:
        os.chmod(locked, 0o755)


def test_a_missing_folder_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_folder(str(tmp_path / "gone"), env=_env(tmp_path / "home"))


def test_forty_sub_folders(tmp_path):
    parent = tmp_path / "many"
    _mk(parent, *[f"p{i:02d}" for i in range(40)])
    res = scan_folder(str(parent), env=_env(tmp_path / "home"))
    assert len(res.rows) == 40 and res.rows[0].name == "p00"


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


class _Scanner:
    def __init__(self, analysis=None):
        self._analysis = analysis

    def start(self):
        pass

    def analysis(self):
        return self._analysis


class _Store:
    def __init__(self, workspaces=()):
        self._ws = list(workspaces)

    def list_projects(self):
        return [{"workspace": w} for w in self._ws]


def _client(store=None, scanner=None, data_dir=None):
    app = FastAPI()
    onboarding_routes.configure(project_store=store, scanner=scanner or _Scanner(),
                                data_dir=data_dir)
    app.include_router(onboarding_routes.router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture(autouse=True)
def _scratch_home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(tmp_path / "home"))
    yield
    onboarding_routes.configure()


async def test_route_lists_sub_folders_ticked_and_marks_imported(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "a", "b", "c")
    async with _client(store=_Store([str(parent / "b")])) as c:
        r = await c.get("/api/v2/onboarding/folder-candidates", params={"path": str(parent)})
    assert r.status_code == 200
    body = r.json()
    assert body["single"] is False
    assert body["path"] == str(parent) and body["key"] == path_key(str(parent))
    rows = {row["name"]: row for row in body["candidates"]}
    assert list(rows) == ["a", "b", "c"]
    assert rows["b"]["already_imported"] is True and rows["b"]["preticked"] is False
    assert rows["a"]["preticked"] is True and rows["c"]["preticked"] is True


async def test_route_uses_the_history_for_a_folder_with_conversations(tmp_path):
    proj = tmp_path / "chatty"
    _mk(proj, "sub1", "sub2")

    class _Analysis:
        projects = {str(proj): object()}

    async with _client(scanner=_Scanner(_Analysis())) as c:
        r = await c.get("/api/v2/onboarding/folder-candidates", params={"path": str(proj)})
    body = r.json()
    assert body["single"] is True and [x["path"] for x in body["candidates"]] == [str(proj)]


async def test_route_leaves_out_the_daemons_data_dir(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "data", "mine")
    async with _client(data_dir=str(parent / "data")) as c:
        r = await c.get("/api/v2/onboarding/folder-candidates", params={"path": str(parent)})
    assert [x["name"] for x in r.json()["candidates"]] == ["mine"]


async def test_route_refuses_relative_and_missing_paths(tmp_path):
    async with _client() as c:
        rel = await c.get("/api/v2/onboarding/folder-candidates", params={"path": "projects"})
        gone = await c.get("/api/v2/onboarding/folder-candidates",
                           params={"path": str(tmp_path / "gone")})
    assert rel.status_code == 400
    assert gone.status_code == 404


async def test_route_answers_403_for_an_unreadable_folder(tmp_path):
    locked = tmp_path / "locked"
    _mk(locked, "x")
    os.chmod(locked, 0)
    try:
        if os.access(str(locked), os.R_OK):
            pytest.skip("running as a user who can read anything")
        async with _client() as c:
            r = await c.get("/api/v2/onboarding/folder-candidates", params={"path": str(locked)})
        assert r.status_code == 403
    finally:
        os.chmod(locked, 0o755)


async def test_route_writes_nothing(tmp_path):
    parent = tmp_path / "projects"
    _mk(parent, "a", "b")
    before = sorted(os.walk(str(tmp_path)))
    async with _client(store=_Store()) as c:
        await c.get("/api/v2/onboarding/folder-candidates", params={"path": str(parent)})
    assert sorted(os.walk(str(tmp_path))) == before
