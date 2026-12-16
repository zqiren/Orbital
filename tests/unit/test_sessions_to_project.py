# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sessions → a new project (2026-12-17): the files sessions with no project
created, and their add-only copy into the new project's folder.

"Created" is what the scratch project's file history records: a ``create``
version or a ``seen`` line whose attribution names the session. The copy
never overwrites, never deletes the originals, refuses anything resolving
outside either folder, skips files gone since, and is safe to run twice.
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import agents_v2
from agent_os.daemon_v2 import session_move
from agent_os.daemon_v2.session_move import copy_created_files, created_files

S1, S2, OTHER = "quick_tasks_aaaa1111", "quick_tasks_bbbb2222", "quick_tasks_cccc3333"


def _attrib(*sids, kind="tool"):
    return {"kind": kind, "sessions": [{"session_id": s, "agents": ["orbital"]} for s in sids]}


def _history(ws, recs):
    d = os.path.join(ws, "orbital", "history")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "versions.jsonl"), "w", encoding="utf-8") as fh:
        for i, r in enumerate(recs, 1):
            fh.write(json.dumps({"v": i, "ts": "2026-12-17T01:00:00+00:00", **r}) + "\n")
        fh.write('{"v": 99, "kind": "cre')  # a torn last line is ignored


def _write(ws, rel, text="x"):
    p = os.path.join(ws, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture
def scratch(tmp_path):
    ws = str(tmp_path / "scratch")
    os.makedirs(ws)
    for rel in ("发票汇总.xlsx", "notes/plan.md", "edited.txt", "theirs.txt", "chart.png",
                "orbital/PROJECT_STATE.md"):
        _write(ws, rel, f"content of {rel}")
    _history(ws, [
        {"kind": "baseline", "path": "edited.txt", "sha": "b0", "prev_sha": None, "attrib": {"kind": "baseline"}},
        {"kind": "create", "path": "发票汇总.xlsx", "sha": "a1", "prev_sha": None, "attrib": _attrib(S1)},
        {"kind": "create", "path": "notes/plan.md", "sha": "a2", "prev_sha": None,
         "attrib": _attrib(S2, OTHER, kind="running")},
        {"kind": "modify", "path": "edited.txt", "sha": "a3", "prev_sha": "b0", "attrib": _attrib(S1)},
        {"kind": "create", "path": "theirs.txt", "sha": "a4", "prev_sha": None, "attrib": _attrib(OTHER)},
        {"kind": "seen", "path": "chart.png", "sha": "a5", "size": 3, "attrib": _attrib(S1)},
        {"kind": "create", "path": "gone.txt", "sha": "a6", "prev_sha": None, "attrib": _attrib(S1)},
        {"kind": "create", "path": "orbital/PROJECT_STATE.md", "sha": "a7", "prev_sha": None, "attrib": _attrib(S1)},
        {"kind": "create", "path": "../escape.txt", "sha": "a8", "prev_sha": None, "attrib": _attrib(S1)},
        {"kind": "create", "path": "/etc/hosts", "sha": "a9", "prev_sha": None, "attrib": _attrib(S1)},
        {"kind": "delete", "path": "theirs2.txt", "sha": None, "prev_sha": "zz", "attrib": _attrib(S1)},
        # The same file created twice (deleted in between) is listed once.
        {"kind": "create", "path": "发票汇总.xlsx", "sha": "b1", "prev_sha": None, "attrib": _attrib(S1)},
    ])
    return ws


# ── which files ───────────────────────────────────────────────────────────


def test_created_files_lists_creates_and_seen_of_the_sessions_only(scratch):
    assert created_files(scratch, {S1}) == ["发票汇总.xlsx", "chart.png"]
    # Credited to several running sessions: each of them created it.
    assert created_files(scratch, {S2}) == ["notes/plan.md"]
    assert created_files(scratch, {S1, S2}) == ["发票汇总.xlsx", "notes/plan.md", "chart.png"]


def test_created_files_skips_modified_missing_orbital_and_escaping_paths(scratch):
    got = created_files(scratch, {S1})
    assert "edited.txt" not in got          # modified, not created
    assert "gone.txt" not in got            # created, deleted since
    assert "orbital/PROJECT_STATE.md" not in got
    assert not any(".." in p or p.startswith("/") for p in got)


def test_created_files_with_no_history_or_no_ids_is_empty(tmp_path, scratch):
    assert created_files(str(tmp_path / "nowhere"), {S1}) == []
    assert created_files(scratch, set()) == []
    assert created_files(scratch, {"unknown"}) == []


def test_created_files_writes_nothing(scratch):
    hist = os.path.join(scratch, "orbital", "history")
    before = sorted(os.listdir(hist))
    created_files(scratch, {S1})
    assert sorted(os.listdir(hist)) == before  # no index.json written


def test_created_files_skips_a_symlink_escaping_the_scratch(tmp_path, scratch):
    outside = _write(str(tmp_path / "outside"), "secret.txt", "secret")
    os.symlink(outside, os.path.join(scratch, "link.txt"))
    _history(scratch, [{"kind": "create", "path": "link.txt", "sha": "s", "prev_sha": None,
                        "attrib": _attrib(S1)}])
    assert created_files(scratch, {S1}) == []


# ── the copy ──────────────────────────────────────────────────────────────


@pytest.fixture
def dest(tmp_path):
    d = str(tmp_path / "新项目")
    os.makedirs(d)
    return d


def test_copy_keeps_relative_paths_and_leaves_originals(scratch, dest):
    out = copy_created_files(scratch, dest, ["发票汇总.xlsx", "notes/plan.md"])
    assert out == {"copied": ["发票汇总.xlsx", "notes/plan.md"], "kept_existing": [],
                   "missing": [], "refused": []}
    assert _read(os.path.join(dest, "notes", "plan.md")) == "content of notes/plan.md"
    # Originals stay where they were.
    assert _read(os.path.join(scratch, "notes", "plan.md")) == "content of notes/plan.md"
    assert os.path.isfile(os.path.join(scratch, "发票汇总.xlsx"))
    # No temp file left behind.
    assert sorted(os.listdir(dest)) == ["notes", "发票汇总.xlsx"]


def test_copy_keeps_times(scratch, dest):
    src = os.path.join(scratch, "notes", "plan.md")
    os.utime(src, (1_700_000_000, 1_700_000_000))
    copy_created_files(scratch, dest, ["notes/plan.md"])
    assert int(os.path.getmtime(os.path.join(dest, "notes", "plan.md"))) == 1_700_000_000


def test_copy_never_overwrites_an_existing_file(scratch, dest):
    clash = _write(dest, "notes/plan.md", "the user's own plan")
    out = copy_created_files(scratch, dest, ["notes/plan.md", "发票汇总.xlsx"])
    assert out["kept_existing"] == ["notes/plan.md"]
    assert out["copied"] == ["发票汇总.xlsx"]
    assert _read(clash) == "the user's own plan"


def test_copy_never_overwrites_through_a_dangling_symlink(tmp_path, scratch, dest):
    target = str(tmp_path / "not-yet.txt")
    os.symlink(target, os.path.join(dest, "发票汇总.xlsx"))
    out = copy_created_files(scratch, dest, ["发票汇总.xlsx"])
    assert out["copied"] == []
    assert not os.path.exists(target)


def test_copy_refuses_traversal_and_absolute_paths(tmp_path, scratch, dest):
    _write(str(tmp_path), "escape.txt", "outside")
    out = copy_created_files(scratch, dest, ["../escape.txt", "/etc/hosts", "a/../../b",
                                             "orbital/PROJECT_STATE.md"])
    assert out["copied"] == []
    assert sorted(out["refused"]) == sorted(["../escape.txt", "/etc/hosts", "a/../../b",
                                             "orbital/PROJECT_STATE.md"])
    assert os.listdir(dest) == []


def test_copy_refuses_a_source_symlink_leading_outside_the_scratch(tmp_path, scratch, dest):
    outside = _write(str(tmp_path / "outside"), "secret.txt", "secret")
    os.symlink(outside, os.path.join(scratch, "link.txt"))
    out = copy_created_files(scratch, dest, ["link.txt"])
    assert out["refused"] == ["link.txt"]
    assert os.listdir(dest) == []


def test_copy_refuses_a_destination_folder_symlinked_outside(tmp_path, scratch, dest):
    elsewhere = str(tmp_path / "elsewhere")
    os.makedirs(elsewhere)
    os.symlink(elsewhere, os.path.join(dest, "notes"))
    out = copy_created_files(scratch, dest, ["notes/plan.md"])
    assert out["refused"] == ["notes/plan.md"]
    assert os.listdir(elsewhere) == []


def test_copy_skips_files_gone_since(scratch, dest):
    out = copy_created_files(scratch, dest, ["gone.txt", "notes"])
    assert out["missing"] == ["gone.txt", "notes"]  # a folder is not a created file
    assert os.listdir(dest) == []


def test_copy_twice_is_harmless(scratch, dest):
    first = copy_created_files(scratch, dest, ["发票汇总.xlsx", "notes/plan.md"])
    second = copy_created_files(scratch, dest, ["发票汇总.xlsx", "notes/plan.md"])
    assert first["copied"] == ["发票汇总.xlsx", "notes/plan.md"]
    assert second == {"copied": [], "kept_existing": ["发票汇总.xlsx", "notes/plan.md"],
                      "missing": [], "refused": []}


def test_copy_falls_back_when_the_disk_has_no_hard_links(monkeypatch, scratch, dest):
    def no_link(src, dst):
        raise OSError(1, "Operation not permitted")
    monkeypatch.setattr(session_move.os, "link", no_link)
    out = copy_created_files(scratch, dest, ["notes/plan.md"])
    assert out["copied"] == ["notes/plan.md"]
    assert sorted(os.listdir(os.path.join(dest, "notes"))) == ["plan.md"]


# ── routes ────────────────────────────────────────────────────────────────


SCR, REAL, NEW = "proj_scratch", "proj_real", "proj_new"


@pytest.fixture
def client(monkeypatch, tmp_path, scratch, dest):
    real_ws = str(tmp_path / "real")
    os.makedirs(real_ws)
    projects = {
        SCR: {"project_id": SCR, "name": "Quick Tasks", "workspace": scratch, "is_scratch": True},
        REAL: {"project_id": REAL, "name": "Real", "workspace": real_ws, "is_scratch": False},
        NEW: {"project_id": NEW, "name": "新项目", "workspace": dest, "is_scratch": False},
    }
    store = MagicMock()
    store.get_project.side_effect = lambda pid: projects.get(pid)
    store.list_projects.side_effect = lambda: list(projects.values())
    monkeypatch.setattr(agents_v2, "_project_store", store)
    monkeypatch.setattr(agents_v2, "_ws_manager", None)
    app = FastAPI()
    app.include_router(agents_v2.router)
    return TestClient(app), projects


def test_route_count_for_sessions_with_no_project(client):
    c, _ = client
    r = c.get(f"/api/v2/agents/{SCR}/created-files", params=[("session_id", S1), ("session_id", S2)])
    assert r.status_code == 200
    assert r.json() == {"scratch": True, "count": 3,
                        "files": ["发票汇总.xlsx", "notes/plan.md", "chart.png"]}


def test_route_count_is_empty_for_a_real_project_and_404_for_unknown(client):
    c, _ = client
    assert c.get(f"/api/v2/agents/{REAL}/created-files", params={"session_id": S1}).json() == {
        "scratch": False, "count": 0, "files": []}
    assert c.get("/api/v2/agents/nope/created-files").status_code == 404


def test_route_copy_copies_and_reports(client, scratch, dest):
    c, _ = client
    _write(dest, "chart.png", "already here")
    r = c.post(f"/api/v2/agents/{SCR}/created-files/copy",
               json={"session_ids": [S1], "to_project_id": NEW})
    assert r.status_code == 200
    assert r.json() == {"copied": ["发票汇总.xlsx"], "kept_existing": ["chart.png"],
                        "missing": [], "refused": []}
    assert _read(os.path.join(dest, "chart.png")) == "already here"
    assert os.path.isfile(os.path.join(scratch, "发票汇总.xlsx"))


def test_route_copy_refuses_a_real_source_and_bad_destinations(client, tmp_path):
    c, projects = client
    body = {"session_ids": [S1], "to_project_id": NEW}
    r = c.post(f"/api/v2/agents/{REAL}/created-files/copy", json=body)
    assert (r.status_code, r.json()["detail"]) == (400, "not_scratch")
    r = c.post(f"/api/v2/agents/{SCR}/created-files/copy", json={**body, "to_project_id": SCR})
    assert (r.status_code, r.json()["detail"]) == (400, "same_project")
    r = c.post(f"/api/v2/agents/{SCR}/created-files/copy", json={**body, "to_project_id": "nope"})
    assert (r.status_code, r.json()["detail"]) == (400, "destination_missing")
    projects[NEW]["workspace"] = str(tmp_path / "deleted")
    r = c.post(f"/api/v2/agents/{SCR}/created-files/copy", json=body)
    assert (r.status_code, r.json()["detail"]) == (400, "destination_missing")
    assert c.post("/api/v2/agents/nope/created-files/copy", json=body).status_code == 404


def test_route_project_for_folder(client, tmp_path, dest):
    c, _ = client
    r = c.get("/api/v2/project-for-folder", params={"path": dest + os.sep})
    assert r.json()["project"]["project_id"] == NEW
    # Through a symlink to the same folder.
    link = str(tmp_path / "link-to-new")
    os.symlink(dest, link)
    assert c.get("/api/v2/project-for-folder", params={"path": link}).json()["project"]["project_id"] == NEW
    fresh = str(tmp_path / "fresh")
    os.makedirs(fresh)
    assert c.get("/api/v2/project-for-folder", params={"path": fresh}).json() == {"project": None}
    assert c.get("/api/v2/project-for-folder", params={"path": "relative/x"}).json() == {"project": None}
