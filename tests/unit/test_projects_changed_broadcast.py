# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1219 — a project made on the phone shows on the Mac without a reload.

WebSocket events are per project, and a window subscribes to the ids it
already knows, so it can never hear about a project it has not listed yet.
Every change to the project list (create, rename/update, reorder, delete,
bulk delete) therefore goes to EVERY client as ``projects.changed``; the
window refetches the list. A failing broadcast never fails the change.
"""

import os
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import agents_v2
from agent_os.daemon_v2.project_store import ProjectStore

CHANGED = {"type": "projects.changed"}


@pytest.fixture
def store(tmp_path):
    data_dir = str(tmp_path / "data")
    os.makedirs(data_dir, exist_ok=True)
    return ProjectStore(data_dir)


@pytest.fixture
def ws():
    return MagicMock()


@pytest.fixture
def client(store, ws, monkeypatch):
    from agent_os.api.routes import onboarding
    monkeypatch.setattr(onboarding, "get_scanner", lambda: MagicMock())
    manager = MagicMock()
    manager._file_history = None
    manager._job_registry = None
    manager._ensure_dispatcher = AsyncMock()
    manager.stop_all_sessions = AsyncMock()
    manager.shutdown_dispatcher = AsyncMock()
    app = FastAPI()
    agents_v2.configure(project_store=store, agent_manager=manager, ws_manager=ws)
    app.include_router(agents_v2.router)
    return TestClient(app)


def _workspace(tmp_path, name):
    path = str(tmp_path / "ws" / name)
    os.makedirs(path, exist_ok=True)
    return path


def _new_project(store, tmp_path, name):
    return store.create_project({"name": name, "workspace": _workspace(tmp_path, name)})


def _changed_count(ws) -> int:
    return sum(1 for c in ws.broadcast_global.call_args_list if c.args == (CHANGED,))


def test_create_tells_every_client(client, ws, tmp_path):
    r = client.post("/api/v2/projects",
                    json={"name": "Health", "workspace": _workspace(tmp_path, "health")})
    assert r.status_code == 201, r.text
    assert _changed_count(ws) == 1


def test_import_path_creation_tells_every_client(client, ws, tmp_path):
    # The batch import creates through the same function, not the route.
    import asyncio
    req = agents_v2.CreateProjectRequest(name="Imported",
                                         workspace=_workspace(tmp_path, "imp"))
    asyncio.run(agents_v2.create_project_from_request(req, deferred_seed=True))
    assert _changed_count(ws) == 1


def test_rename_tells_every_client(client, ws, store, tmp_path):
    pid = _new_project(store, tmp_path, "A")
    r = client.put(f"/api/v2/projects/{pid}", json={"name": "B"})
    assert r.status_code == 200, r.text
    assert _changed_count(ws) == 1


def test_reorder_tells_every_client(client, ws, store, tmp_path):
    a = _new_project(store, tmp_path, "A")
    b = _new_project(store, tmp_path, "B")
    r = client.post("/api/v2/projects/reorder", json={"ordered_ids": [b, a]})
    assert r.status_code == 200, r.text
    assert _changed_count(ws) == 1


def test_delete_tells_every_client(client, ws, store, tmp_path):
    pid = _new_project(store, tmp_path, "A")
    r = client.delete(f"/api/v2/projects/{pid}")
    assert r.status_code == 200, r.text
    assert _changed_count(ws) == 1


def test_bulk_delete_tells_every_client(client, ws, store, tmp_path):
    a = _new_project(store, tmp_path, "A")
    _new_project(store, tmp_path, "B")
    r = client.request("DELETE", "/api/v2/projects/bulk", json={"project_ids": [a]})
    assert r.status_code == 200, r.text
    assert r.json()["deleted"] == 1
    assert _changed_count(ws) == 1


def test_a_refused_change_tells_nobody(client, ws, store, tmp_path):
    a = _new_project(store, tmp_path, "A")
    assert client.post("/api/v2/projects/reorder",
                       json={"ordered_ids": [a, "proj_ghost"]}).status_code == 404
    assert client.delete("/api/v2/projects/proj_ghost").status_code == 404
    assert client.request("DELETE", "/api/v2/projects/bulk",
                          json={"project_ids": ["proj_ghost"]}).json()["deleted"] == 0
    assert _changed_count(ws) == 0


def test_a_failing_broadcast_never_fails_the_change(client, ws, store, tmp_path):
    ws.broadcast_global.side_effect = RuntimeError("socket gone")
    r = client.post("/api/v2/projects",
                    json={"name": "Health", "workspace": _workspace(tmp_path, "health")})
    assert r.status_code == 201, r.text
    pid = r.json()["project_id"]
    assert client.put(f"/api/v2/projects/{pid}", json={"name": "B"}).status_code == 200
    assert client.post("/api/v2/projects/reorder", json={"ordered_ids": [pid]}).status_code == 200
    assert client.delete(f"/api/v2/projects/{pid}").status_code == 200
    assert store.get_project(pid) is None
