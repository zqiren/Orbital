# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A new project appears at the top of the project list (2026-12-19).

Owner's call: "projects need to be relatively fixed in position. maybe the
most recently created projects to the top". So:

- a project created (``POST /projects``) or imported (``POST
  /onboarding/import``) lands directly below Quick Tasks, newest first;
- a project the user dragged keeps its place relative to the other dragged
  ones (a drag stamps the whole block; creating never rewrites those keys);
- one import's projects keep the import's own order among themselves, as a
  block at the top;
- nothing moves because of activity;
- a legacy list (no ``sort_key`` anywhere, or keyless projects under placed
  ones) is listed exactly as before: creating a project only ever writes the
  new project's own key.

Mechanism: the new project gets the ``sort_key`` a drag to the top would give
it (one below the smallest placed key), so the list route's sort rule is
unchanged and a v0.28.0 daemon reading the same ``projects.json`` shows the
same order.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import agents_v2
from agent_os.api.routes import onboarding as onboarding_routes
from agent_os.daemon_v2.project_store import ProjectStore
from agent_os.onboarding.history import HistoryScanner
from agent_os.onboarding.history_paths import HistoryEnv


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.delenv("ORBITAL_CODEX_HOME", raising=False)
    store = ProjectStore(str(tmp_path / "data"))
    agents_v2.configure(project_store=store, agent_manager=MagicMock(),
                        ws_manager=MagicMock())
    scanner = HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[],
                             env=HistoryEnv.for_home(str(home)))
    onboarding_routes.configure(project_store=store, scanner=scanner)
    onboarding_routes._reset_repo_walk()
    app = FastAPI()
    app.include_router(agents_v2.router)
    app.include_router(onboarding_routes.router)
    yield SimpleNamespace(client=TestClient(app), store=store, root=tmp_path / "ws")
    onboarding_routes.configure()
    onboarding_routes._reset_repo_walk()


def _folder(env, name: str) -> str:
    path = env.root / name
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _create(env, name: str) -> str:
    r = env.client.post("/api/v2/projects",
                        json={"name": name, "workspace": _folder(env, name)})
    assert r.status_code == 201, r.text
    return r.json()["project_id"]


def _scratch(env) -> str:
    return env.store.create_project({"name": "Quick Tasks", "workspace": _folder(env, "qt"),
                                     "is_scratch": True})


def _legacy(env, name: str) -> str:
    """A project as an older version left it: created with no sort_key."""
    return env.store.create_project({"name": name, "workspace": _folder(env, name)})


def _names(env) -> list[str]:
    r = env.client.get("/api/v2/projects")
    assert r.status_code == 200
    return [p["name"] for p in r.json()]


def _drag(env, names: list[str]) -> None:
    """What the sidebar sends on a drop: the complete regular block."""
    by_name = {p["name"]: p["project_id"] for p in env.store.list_projects()}
    r = env.client.post("/api/v2/projects/reorder",
                        json={"ordered_ids": [by_name[n] for n in names]})
    assert r.status_code == 200


def test_new_projects_list_newest_first_below_quick_tasks(env):
    _scratch(env)
    for name in ("A", "B", "C"):
        _create(env, name)
    assert _names(env) == ["Quick Tasks", "C", "B", "A"]


def test_a_dragged_order_stays_and_the_new_project_goes_on_top(env):
    _scratch(env)
    for name in ("A", "B", "C"):
        _create(env, name)
    # Oldest (A) dragged to the middle.
    _drag(env, ["C", "A", "B"])
    _create(env, "D")
    assert _names(env) == ["Quick Tasks", "D", "C", "A", "B"]
    # Creating wrote only D's key: the dragged keys are untouched.
    keys = {p["name"]: p.get("sort_key") for p in env.store.list_projects()}
    assert (keys["C"], keys["A"], keys["B"]) == (0, 1, 2)


def test_order_survives_a_restart(env, tmp_path):
    for name in ("A", "B", "C"):
        _create(env, name)
    _drag(env, ["C", "A", "B"])
    _create(env, "D")
    reloaded = ProjectStore(env.store._data_dir)
    agents_v2.configure(project_store=reloaded, agent_manager=MagicMock(),
                        ws_manager=MagicMock())
    assert _names(env) == ["D", "C", "A", "B"]


def test_activity_does_not_move_a_project(env):
    ids = {n: _create(env, n) for n in ("A", "B")}
    # A settings save is the kind of write activity produces; position holds.
    r = env.client.put(f"/api/v2/projects/{ids['A']}", json={"instructions": "x"})
    assert r.status_code == 200
    assert _names(env) == ["B", "A"]


def test_legacy_lists_are_not_reshuffled(env):
    # An existing install: two never-dragged projects from an older version.
    _scratch(env)
    _legacy(env, "Old1")
    _legacy(env, "Old2")
    assert _names(env) == ["Quick Tasks", "Old1", "Old2"]
    _create(env, "New")
    # The new one goes on top; the legacy pair keeps its order and place.
    assert _names(env) == ["Quick Tasks", "New", "Old1", "Old2"]
    assert "sort_key" not in env.store.get_project(
        next(p["project_id"] for p in env.store.list_projects() if p["name"] == "Old1"))


def test_mixed_legacy_list_keeps_dragged_then_unplaced(env):
    # v0.28.0 state: A, B dragged (placed); C created later (keyless, bottom).
    _legacy(env, "A")
    _legacy(env, "B")
    _drag(env, ["B", "A"])
    _legacy(env, "C")
    assert _names(env) == ["B", "A", "C"]
    _create(env, "D")
    assert _names(env) == ["D", "B", "A", "C"]


def test_quick_tasks_is_never_given_a_position(env):
    _create(env, "A")
    sid = _scratch(env)
    assert "sort_key" not in env.store.get_project(sid)
    assert _names(env) == ["Quick Tasks", "A"]


def test_import_block_keeps_its_order_on_top(env):
    _scratch(env)
    _create(env, "Existing")
    folders = [_folder(env, n) for n in ("busiest", "middle", "quietest")]
    r = env.client.post("/api/v2/onboarding/import", json={"folders": folders})
    assert r.status_code == 200, r.text
    assert [c["name"] for c in r.json()["created"]] == ["busiest", "middle", "quietest"]
    assert _names(env) == ["Quick Tasks", "busiest", "middle", "quietest", "Existing"]
    # A project created after the import goes above the import block.
    _create(env, "Later")
    assert _names(env) == ["Quick Tasks", "Later", "busiest", "middle", "quietest",
                           "Existing"]


def test_import_with_a_skipped_folder_keeps_the_order(env):
    _create(env, "Existing")
    folders = [_folder(env, "one"), str(env.root / "missing"), _folder(env, "two")]
    r = env.client.post("/api/v2/onboarding/import", json={"folders": folders})
    assert [s["reason"] for s in r.json()["skipped"]] == ["missing"]
    assert _names(env) == ["one", "two", "Existing"]


def test_a_drag_after_creation_renumbers_cleanly(env):
    for name in ("A", "B", "C"):
        _create(env, name)
    _drag(env, ["A", "B", "C"])
    keys = {p["name"]: p.get("sort_key") for p in env.store.list_projects()}
    assert keys == {"A": 0, "B": 1, "C": 2}
    _create(env, "D")
    assert env.store.get_project(
        next(p["project_id"] for p in env.store.list_projects() if p["name"] == "D")
    )["sort_key"] == -1


@pytest.mark.parametrize("junk", [True, "1", None])
def test_a_corrupt_key_never_breaks_creation(env, junk):
    a = _create(env, "A")
    env.store.update_project(a, {"sort_key": junk})
    _create(env, "B")
    names = _names(env)
    assert names[0] == "B"
    assert set(names) == {"A", "B"}


@pytest.mark.parametrize("junk", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_keys_are_ignored_when_placing(env, junk):
    a = _create(env, "A")       # sort_key -1
    b = _create(env, "B")       # sort_key -2
    env.store.update_project(a, {"sort_key": junk})
    assert agents_v2.top_sort_position() == -2
    assert env.store.get_project(b)["sort_key"] == -2
