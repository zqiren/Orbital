# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-15: the ``trigger`` tool reaches what the REST routes already do.

1. ``agent`` on create and update: the project sub-agent that runs the
   automation when it fires (spec 079). Same values as
   ``POST/PATCH /projects/{id}/triggers``: a handle, or a blank/null for
   Orbital's own agent; an update can hand it back to Orbital.
2. update goes through the REST route's own edit path
   (``trigger_manager.edit_trigger``): it announces ``trigger.updated``, not
   ``trigger.created``, and refuses an unknown timezone.
3. ``default_agent``: the seat-holder's copy of the tool (served over the
   ``orbital`` MCP server) assigns a new automation to the caller unless the
   call names an agent.
"""

from __future__ import annotations

import json
import tempfile
from unittest.mock import MagicMock

import pytest

from agent_os.agent.tools.triggers import TriggerTool
from agent_os.daemon_v2.project_store import ProjectStore
from agent_os.daemon_v2.trigger_manager import TriggerManager


def _store(triggers=None):
    tmpdir = tempfile.mkdtemp()
    store = ProjectStore(data_dir=tmpdir)
    pid = store.create_project({"name": "P", "workspace": tmpdir, "model": "m", "api_key": "k"})
    if triggers is not None:
        store.update_project(pid, {"triggers": triggers})
    return store, pid, tmpdir


WEEKLY = dict(name="Weekly digest", type="schedule", task="Summarise notes.md.",
              cron="0 9 * * 1", human="Every Monday at 9:00 AM", timezone="Asia/Shanghai")

SEED = {
    "id": "trg_sched", "name": "Morning", "type": "schedule", "enabled": True,
    "schedule": {"cron": "0 7 * * *", "human": "Every day at 07:00", "timezone": "UTC"},
    "task": "Do morning task", "trigger_count": 0, "last_triggered": None,
    "created_at": "2026-01-01T00:00:00Z", "agent": None,
}


def _create(tool, **extra):
    return tool.execute(action="create", **WEEKLY, **extra).content


# ---------------------------------------------------------------------------
# agent on create
# ---------------------------------------------------------------------------

def test_schema_offers_agent_on_create_and_update_in_one_short_clause():
    store, pid, _ = _store()
    prop = TriggerTool(pid, store).parameters["properties"]["agent"]
    assert prop["type"] == "string"
    assert prop["description"].startswith("create, update:")
    assert len(prop["description"]) <= 120


def test_create_without_agent_is_run_by_orbital_and_writes_the_key_like_rest():
    store, pid, _ = _store()
    out = json.loads(_create(TriggerTool(pid, store)))
    assert out["trigger"]["agent"] is None
    assert store.get_project(pid)["triggers"][0]["agent"] is None
    assert "Orbital" in out["message"]


def test_create_with_agent_assigns_it_and_says_so():
    store, pid, _ = _store()
    out = json.loads(_create(TriggerTool(pid, store), agent=" codex "))
    assert out["trigger"]["agent"] == "codex"
    assert store.get_project(pid)["triggers"][0]["agent"] == "codex"
    assert "codex" in out["message"]


@pytest.mark.parametrize("blank", ["", "   ", None])
def test_blank_agent_on_create_means_orbital(blank):
    store, pid, _ = _store()
    out = json.loads(_create(TriggerTool(pid, store), agent=blank))
    assert out["trigger"]["agent"] is None


def test_non_string_agent_is_refused_and_nothing_is_stored():
    store, pid, _ = _store()
    tm = MagicMock()
    out = _create(TriggerTool(pid, store, tm), agent=7)
    assert out == "Error: agent must be a string"
    assert store.get_project(pid).get("triggers", []) == []
    tm.register_trigger.assert_not_called()


def test_create_refuses_an_unknown_timezone_like_rest():
    store, pid, _ = _store()
    out = TriggerTool(pid, store).execute(action="create", **{**WEEKLY, "timezone": "Asia/Shangai"})
    assert out.content == "Error: Unknown timezone: Asia/Shangai"
    assert store.get_project(pid).get("triggers", []) == []


def test_tool_record_has_the_same_keys_as_a_rest_record():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agent_os.api.routes import agents_v2

    store, pid, _ = _store()
    agents_v2.configure(store, MagicMock(), MagicMock(), trigger_manager=MagicMock())
    app = FastAPI()
    app.include_router(agents_v2.router)
    rest = TestClient(app).post(f"/api/v2/projects/{pid}/triggers", json={
        "name": WEEKLY["name"], "type": "schedule", "task": WEEKLY["task"],
        "schedule": {"cron": WEEKLY["cron"], "human": WEEKLY["human"],
                     "timezone": WEEKLY["timezone"]},
        "agent": "codex"}).json()
    tool = json.loads(_create(TriggerTool(pid, store), agent="codex"))["trigger"]
    assert set(tool) == set(rest)
    for key in set(rest) - {"id", "created_at"}:
        assert tool[key] == rest[key], key


def test_list_shows_the_agent():
    store, pid, _ = _store()
    tool = TriggerTool(pid, store)
    _create(tool, agent="claude-code")
    listed = json.loads(tool.execute(action="list").content)
    assert listed["triggers"][0]["agent"] == "claude-code"


# ---------------------------------------------------------------------------
# default_agent (the seat-holder's copy)
# ---------------------------------------------------------------------------

def test_default_agent_runs_a_create_that_names_none():
    store, pid, _ = _store()
    out = json.loads(_create(TriggerTool(pid, store, default_agent="claude-code")))
    assert out["trigger"]["agent"] == "claude-code"
    assert "claude-code" in out["message"]


@pytest.mark.parametrize("explicit,stored", [("codex", "codex"), ("", None), (None, None)])
def test_an_explicit_agent_beats_the_default(explicit, stored):
    store, pid, _ = _store()
    out = json.loads(_create(TriggerTool(pid, store, default_agent="claude-code"),
                             agent=explicit))
    assert out["trigger"]["agent"] == stored


def test_default_agent_does_not_touch_an_update():
    store, pid, _ = _store([dict(SEED)])
    out = json.loads(TriggerTool(pid, store, default_agent="claude-code").execute(
        action="update", trigger_id="trg_sched", name="Evening").content)
    assert out["trigger"]["agent"] is None


# ---------------------------------------------------------------------------
# update: the REST edit path
# ---------------------------------------------------------------------------

def test_update_can_assign_and_hand_back_the_agent():
    store, pid, _ = _store([dict(SEED)])
    tool = TriggerTool(pid, store)
    out = json.loads(tool.execute(action="update", trigger_id="trg_sched", agent="codex").content)
    assert out["trigger"]["agent"] == "codex"
    assert store.get_project(pid)["triggers"][0]["agent"] == "codex"
    # Omitted keeps it; blank or null hands it back to Orbital.
    tool.execute(action="update", trigger_id="trg_sched", name="Renamed")
    assert store.get_project(pid)["triggers"][0]["agent"] == "codex"
    tool.execute(action="update", trigger_id="trg_sched", agent="")
    assert store.get_project(pid)["triggers"][0]["agent"] is None
    tool.execute(action="update", trigger_id="trg_sched", agent="codex")
    tool.execute(action="update", trigger_id="trg_sched", agent=None)
    assert store.get_project(pid)["triggers"][0]["agent"] is None


def test_update_announces_trigger_updated_not_created():
    store, pid, _ = _store([dict(SEED)])
    ws = MagicMock()
    tm = TriggerManager(store, MagicMock(), ws)
    tm.register_trigger(pid, dict(SEED))
    ws.reset_mock()
    TriggerTool(pid, store, tm).execute(action="update", trigger_id="trg_sched", enabled=False)
    events = [c.args[1]["type"] for c in ws.broadcast.call_args_list]
    assert events == ["trigger.updated"]
    assert ws.broadcast.call_args_list[0].args[1]["trigger"]["enabled"] is False
    assert "trg_sched" not in tm._schedule_ids


def test_update_refuses_an_unknown_timezone_and_changes_nothing():
    store, pid, _ = _store([dict(SEED)])
    tm = MagicMock()
    out = TriggerTool(pid, store, tm).execute(action="update", trigger_id="trg_sched",
                                              timezone="Asia/Shangai", name="X")
    assert out.content == "Error: Unknown timezone: Asia/Shangai"
    assert store.get_project(pid)["triggers"][0] == SEED
    tm.apply_trigger_update.assert_not_called()


def test_update_schedule_merges_like_rest():
    store, pid, _ = _store([dict(SEED)])
    out = json.loads(TriggerTool(pid, store).execute(
        action="update", trigger_id="trg_sched", cron="0 19 * * *").content)
    assert out["trigger"]["schedule"] == {"cron": "0 19 * * *",
                                          "human": "Every day at 07:00", "timezone": "UTC"}


def test_update_drops_schedule_fields_on_a_file_watch_trigger():
    store, pid, tmp = _store()
    import os
    os.makedirs(os.path.join(tmp, "incoming"), exist_ok=True)
    seed = {"id": "trg_watch", "name": "Photos", "type": "file_watch", "enabled": True,
            "watch_path": "incoming", "patterns": [], "recursive": False,
            "debounce_seconds": 5, "task": "Sort", "trigger_count": 0,
            "last_triggered": None, "created_at": "2026-01-01T00:00:00Z", "agent": None}
    store.update_project(pid, {"triggers": [seed]})
    out = json.loads(TriggerTool(pid, store).execute(
        action="update", trigger_id="trg_watch", cron="0 7 * * *", name="Pics").content)
    assert "schedule" not in out["trigger"]
    assert out["trigger"]["name"] == "Pics"


@pytest.mark.parametrize("name", ["orbital", "Orbital", " built-in ", "BUILT-IN"])
def test_orbitals_own_name_is_stored_as_orbitals_own_agent(name):
    """``dispatch`` shows Orbital's own agent as "orbital"; stored as a handle,
    the fire would look for a sub-agent of that name and fail."""
    from agent_os.daemon_v2.trigger_manager import trigger_agent
    assert trigger_agent(name) is None


def test_other_agent_names_are_kept():
    from agent_os.daemon_v2.trigger_manager import trigger_agent
    assert trigger_agent(" claude-code ") == "claude-code"
