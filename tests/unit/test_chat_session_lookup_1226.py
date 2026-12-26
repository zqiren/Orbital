# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A chat page finds its session without building the project's session list.

``GET /agents/{pid}/chat?session_id=…`` used to call ``list_sessions`` (every
live history walked, every session file listed and stat'ed) only to learn
which file to read. It now asks the live handle, then the session files. Both
must name the file the list-based mapping named, kept here as the reference.
"""

from __future__ import annotations

import asyncio
import json
import os
from unittest.mock import MagicMock

import pytest

from agent_os.agent.project_paths import ProjectPaths
from agent_os.api.routes import agents_v2
from agent_os.daemon_v2.agent_manager import AgentManager, ProjectHandle

PID = "proj"
TS = "2026-12-26T08:00:00+00:00"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    workspace = str(tmp_path / "ws")
    sessions = ProjectPaths(workspace).sessions_dir
    os.makedirs(sessions)
    store = MagicMock()
    store.get_project.return_value = {"workspace": workspace}
    mgr = AgentManager(
        project_store=store, ws_manager=MagicMock(), sub_agent_manager=MagicMock(),
        activity_translator=MagicMock(), process_manager=MagicMock(),
        platform_provider=None, registry=MagicMock(), setup_engine=MagicMock(),
        settings_store=None, credential_store=None,
    )
    mgr._state_file = tmp_path / "daemon-state.json"
    monkeypatch.setattr(agents_v2, "_project_store", store)
    monkeypatch.setattr(agents_v2, "_agent_manager", mgr)
    monkeypatch.setattr(agents_v2, "_sub_agent_manager", None)
    return mgr, sessions


def _write(sessions, stem, f1, *, meta_only=False, mtime=None):
    rows = [{"role": "meta", "event": "session_start", "session_id": f1,
             "session_uuid": stem, "timestamp": TS}]
    if not meta_only:
        rows.append({"role": "user", "content": f"in {stem}", "session_id": f1,
                     "timestamp": TS})
    path = os.path.join(sessions, f"{stem}.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _live(mgr, f1, stem, origin="chat"):
    session = MagicMock()
    session.is_stopped.return_value = False
    session._paused_for_approval = False
    session.session_uuid = stem
    session.origin = origin
    session._messages = [{"role": "user", "content": "hi", "timestamp": TS}]
    mgr._handles[(PID, f1)] = ProjectHandle(
        session=session, loop=MagicMock(), provider=MagicMock(), registry=MagicMock(),
        context_manager=MagicMock(), interceptor=MagicMock(), task=None,
    )


def _by_the_list(mgr, sessions, session_id):
    """The mapping the route used before."""
    session_uuid = None
    for entry in mgr.list_sessions(PID):
        if entry["session_id"] == session_id:
            session_uuid = entry["session_uuid"]
            break
    if session_uuid is None:
        session_uuid = agents_v2._find_session_uuid_on_disk(sessions, session_id)
    return session_uuid


def _by_the_route(mgr, monkeypatch, session_id):
    """The stem of the file the route reads, or None when it reads none."""
    read = []
    real = agents_v2._read_chat_messages_single

    def spy(path, limit, offset):
        read.append(os.path.basename(path)[:-len(".jsonl")])
        return real(path, limit, offset)

    monkeypatch.setattr(agents_v2, "_read_chat_messages_single", spy)
    monkeypatch.setattr(mgr, "list_sessions", MagicMock(
        side_effect=AssertionError("the chat route built the session list")))
    resp = asyncio.run(agents_v2.chat_history(PID, limit=50, offset=0,
                                              session_id=session_id))
    assert resp.status_code == 200
    assert len(read) <= 1
    if not read:
        assert json.loads(resp.body) == [] and resp.headers["X-Total-Count"] == "0"
    return read[0] if read else None


def _live_session(mgr, sessions):
    _write(sessions, "proj_live", "sess_live")
    _live(mgr, "sess_live", "proj_live")
    return "sess_live", "proj_live"


def _live_session_with_no_file_yet(mgr, sessions):
    _live(mgr, "sess_new", "proj_new")
    return "sess_new", "proj_new"


def _live_id_that_is_also_another_file(mgr, sessions):
    _write(sessions, "same", "same")
    _write(sessions, "proj_live", "same")
    _live(mgr, "same", "proj_live")
    return "same", "proj_live"


def _live_session_named_by_its_file(mgr, sessions):
    _write(sessions, "proj_live", "sess_live")
    _live(mgr, "sess_live", "proj_live")
    return "proj_live", "proj_live"


def _live_session_without_a_uuid(mgr, sessions):
    _write(sessions, "proj_x", "sess_x")
    _live(mgr, "sess_x", None)
    return "sess_x", "proj_x"


def _live_memory_session(mgr, sessions):
    # The list leaves it out, so its file is found on disk.
    _write(sessions, "proj_mem", "sess_mem", mtime=1000)
    _write(sessions, "proj_mem_newer", "sess_mem", mtime=2000)
    _live(mgr, "sess_mem", "proj_mem", origin="memory")
    return "sess_mem", "proj_mem_newer"


def _idle_session_on_disk(mgr, sessions):
    _write(sessions, "proj_idle", "sess_idle")
    return "proj_idle", "proj_idle"


def _session_with_no_message(mgr, sessions):
    _write(sessions, "proj_meta", "proj_meta", meta_only=True)
    return "proj_meta", "proj_meta"


def _stopped_session_by_its_old_id(mgr, sessions):
    _write(sessions, "proj_old", "sess_old", mtime=1000)
    _write(sessions, "proj_rotated", "sess_old", mtime=2000)
    _write(sessions, "proj_other", "sess_other", mtime=3000)
    return "sess_old", "proj_rotated"


def _unknown_id(mgr, sessions):
    _write(sessions, "proj_other", "sess_other")
    return "sess_missing", None


def _live_in_another_project(mgr, sessions):
    _live(mgr, "sess_there", "proj_there")
    mgr._handles[("other", "sess_there")] = mgr._handles.pop((PID, "sess_there"))
    return "sess_there", None


@pytest.mark.parametrize("case", [
    _live_session, _live_session_with_no_file_yet, _live_id_that_is_also_another_file,
    _live_session_named_by_its_file, _live_session_without_a_uuid, _live_memory_session,
    _idle_session_on_disk, _session_with_no_message, _stopped_session_by_its_old_id,
    _unknown_id, _live_in_another_project,
], ids=lambda f: f.__name__.strip("_"))
def test_the_route_reads_the_file_the_list_named(rig, monkeypatch, case):
    mgr, sessions = rig
    session_id, expected = case(mgr, sessions)
    assert _by_the_list(mgr, sessions, session_id) == expected
    assert _by_the_route(mgr, monkeypatch, session_id) == expected


@pytest.mark.parametrize("case", [_idle_session_on_disk, _stopped_session_by_its_old_id],
                         ids=lambda f: f.__name__.strip("_"))
def test_the_first_request_after_a_start_finds_the_session(rig, monkeypatch, case):
    """Nothing has listed the project's sessions yet: no session index, no
    disk cache for the lookup to lean on."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    mgr, sessions = rig
    session_id, stem = case(mgr, sessions)
    listed = MagicMock(side_effect=AssertionError("the chat route built the session list"))
    monkeypatch.setattr(mgr, "list_sessions", listed)
    before = sorted(os.listdir(sessions))
    app = FastAPI()
    app.include_router(agents_v2.router)
    resp = TestClient(app).get(f"/api/v2/agents/{PID}/chat",
                               params={"session_id": session_id, "limit": 50})
    assert resp.status_code == 200
    assert [m["content"] for m in resp.json() if m["role"] == "user"] == [f"in {stem}"]
    listed.assert_not_called()
    assert sorted(os.listdir(sessions)) == before       # the lookup built no index
