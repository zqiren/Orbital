# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-24: the conversation search covers every project.

``list_sessions`` / ``read_session`` used to see only the calling chat's
project, so "What was I working on last week?" asked outside any project
found nothing. Now they cover every project and the chats outside any, for a
caller that was allowed to use them already; the callers and conversations
that were left out before still are.
"""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import MagicMock

import pytest

from agent_os.agent.tools import sessions_tool as st
from agent_os.agent.tools.sessions_tool import NO_PROJECT, session_tools
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.models import AgentConfig, Autonomy, make_session_key


def _log(ws, stem, text, when="2026-12-10T10:00:00+00:00", *, reply="ok", **start):
    folder = ws / "orbital" / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        {"role": "meta", "event": "session_start", "session_uuid": stem, "origin": "chat",
         "timestamp": when, **start},
        {"role": "user", "source": "user", "timestamp": when, "content": text},
        {"role": "assistant", "source": "management", "timestamp": when, "content": reply},
    ]
    (folder / f"{stem}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class _Store:
    def __init__(self, projects):
        self.projects = {p["project_id"]: p for p in projects}

    def list_projects(self):
        return list(self.projects.values())

    def get_project(self, pid):
        return self.projects.get(pid)


@pytest.fixture
def world(tmp_path):
    """Two projects and the no-project workspace, each with a kafka chat."""
    projects = [
        {"project_id": "shop", "name": "Corner Shop", "workspace": str(tmp_path / "shop"),
         "safe_mode": False, "is_scratch": False},
        {"project_id": "trail", "name": "Trail Notes", "workspace": str(tmp_path / "trail"),
         "safe_mode": False, "is_scratch": False},
        {"project_id": "none", "name": "Quick Tasks", "workspace": str(tmp_path / "none"),
         "safe_mode": False, "is_scratch": True},
    ]
    _log(tmp_path / "shop", "shop_1", "kafka in the shop", "2026-12-10T10:00:00+00:00",
         name="Shop chat", pinned_target="codex")
    _log(tmp_path / "shop", "shop_2", "hours", "2026-12-14T10:00:00+00:00")
    _log(tmp_path / "trail", "trail_1", "Kafka on the trail", "2026-12-12T10:00:00+00:00")
    _log(tmp_path / "none", "none_1", "what is KAFKA", "2026-12-11T10:00:00+00:00")
    manager = AgentManager(
        project_store=_Store(projects), ws_manager=MagicMock(), sub_agent_manager=MagicMock(),
        activity_translator=MagicMock(), process_manager=MagicMock(),
        provider_registry=MagicMock())
    manager._platform_provider = None
    manager._user_credential_store = None
    manager._browser_manager = None
    manager._trigger_manager = None
    return manager, tmp_path


def _tools(manager, pid, sid=None):
    return session_tools(scope=lambda: manager.session_search_scope(pid, sid),
                         current_session_id=sid)


def _list(manager, pid, sid=None, **args):
    content = _tools(manager, pid, sid)[0].execute(**args).content
    assert not content.startswith("Error"), content
    return json.loads(content)


def _ids(result):
    return [s["session_uuid"] for s in result["sessions"]]


def _read(manager, pid, sid=None, **args):
    return _tools(manager, pid, sid)[1].execute(**args).content


# -- the listing ------------------------------------------------------------


@pytest.mark.parametrize("pid", ["shop", "trail", "none"])
def test_every_chat_lists_every_project_newest_first(world, pid):
    result = _list(world[0], pid)
    assert _ids(result) == ["shop_2", "trail_1", "none_1", "shop_1"]
    assert result["total_available"] == 4
    assert "scope" not in result
    assert [(s["project"], s["project_id"]) for s in result["sessions"]] == [
        ("Corner Shop", "shop"), ("Trail Notes", "trail"), (NO_PROJECT, "none"),
        ("Corner Shop", "shop")]
    assert [s["agent"] for s in result["sessions"]] == ["orbital", "orbital", "orbital", "codex"]
    assert result["sessions"][1]["first_message"] == "Kafka on the trail"


def test_grep_searches_every_project(world):
    result = _list(world[0], "none", "none_1", grep="kafka")
    assert _ids(result) == ["trail_1", "shop_1"]
    assert result["matched"] == 2
    assert result["sessions"][0]["project"] == "Trail Notes"


@pytest.mark.parametrize("value,expected", [
    ("Trail Notes", ["trail_1"]), ("trail notes", ["trail_1"]), ("trail", ["trail_1"]),
    ("current", ["shop_2", "shop_1"]), (NO_PROJECT, ["none_1"]), ("none", ["none_1"]),
])
def test_project_narrows_to_one(world, value, expected):
    assert _ids(_list(world[0], "shop", project=value)) == expected


def test_two_projects_of_one_name_are_both_meant(world):
    world[0]._project_store.projects["trail"]["name"] = "Corner Shop"
    assert _ids(_list(world[0], "shop", project="corner shop")) == ["shop_2", "trail_1", "shop_1"]


def test_an_unknown_project_is_an_error_that_names_them(world):
    content = _tools(world[0], "shop")[0].execute(project="Trial").content
    assert content.startswith('Error: no project "Trial"')
    assert "Trail Notes" in content and "Corner Shop" in content
    assert _tools(world[0], "shop")[0].execute(project="").content.startswith("Error:")


def test_since_sort_and_limit_run_over_all_projects(world):
    manager = world[0]
    assert _ids(_list(manager, "shop", since="2026-12-12T00:00:00Z")) == ["shop_2", "trail_1"]
    first = _list(manager, "shop", limit=1)
    assert (_ids(first), first["total_available"]) == (["shop_2"], 4)
    names = [s["name"] for s in _list(manager, "shop", sort="name")["sessions"]]
    assert names == sorted(names, key=lambda n: (n is None, (n or "").casefold()))


def test_only_the_callers_own_session_is_left_out(world):
    manager, tmp = world
    _log(tmp / "trail", "shop_1", "a kafka twin", "2026-12-09T10:00:00+00:00")
    result = _list(manager, "shop", "shop_1", grep="kafka")
    assert [(s["session_uuid"], s["project_id"]) for s in result["sessions"]] == [
        ("trail_1", "trail"), ("none_1", "none"), ("shop_1", "trail")]


def test_one_unreadable_project_does_not_cost_the_others(world, monkeypatch):
    manager, _tmp = world
    real = manager.list_sessions

    def listing(pid, **kw):
        if pid == "trail":
            raise OSError("the drive is gone")
        return real(pid, **kw)
    monkeypatch.setattr(manager, "list_sessions", listing)
    assert _ids(_list(manager, "shop", grep="kafka")) == ["none_1", "shop_1"]


# -- reading ----------------------------------------------------------------


def test_any_listed_conversation_opens_and_says_which_it_is(world):
    manager = world[0]
    for row in _list(manager, "none")["sessions"]:
        for args in ({"project_id": row["project_id"]}, {}):
            data = json.loads(_read(manager, "none", session_uuid=row["session_uuid"], **args))
            assert data["total_matches"] == 2
            for field in ("session_id", "session_uuid", "project", "project_id", "agent", "name"):
                assert data[field] == row[field]


def test_the_same_id_in_two_projects_is_never_guessed_at(world):
    manager, tmp = world
    _log(tmp / "shop", "imp_codex_abc", "from the shop")
    _log(tmp / "trail", "imp_codex_abc", "from the trail")

    def first(pid, **args):
        return json.loads(_read(manager, pid, session_uuid="imp_codex_abc", **args))[
            "messages"][0]["content"]
    # A bare id still means the chat's own project, as before.
    assert first("shop") == "from the shop"
    assert first("trail") == "from the trail"
    assert first("shop", project_id="trail") == "from the trail"
    refused = _read(manager, "none", session_uuid="imp_codex_abc")
    assert refused.startswith("Error: more than one project")
    assert "(shop)" in refused and "(trail)" in refused


def test_a_session_that_is_not_in_the_named_project_is_not_read(world):
    assert _read(world[0], "shop", session_uuid="trail_1", project_id="none").startswith("Error:")
    assert _read(world[0], "shop", session_uuid="nope").startswith("Error:")


def test_an_imported_conversation_nobody_opened_is_listed_counted_and_opened(world, monkeypatch):
    """No Orbital log exists until it is opened: a search reads its agent's own
    file and writes nothing, and a read opens it the way the app does."""
    manager, tmp = world
    sid = "imp_claude-code_0123456789abcdef"
    real = manager.list_sessions
    row = {"session_id": sid, "session_uuid": sid, "name": "Old chat", "origin": "imported",
           "status": "idle", "last_activity_at": "2026-12-01T10:00:00Z",
           "imported": {"agent": "claude-code"}}
    monkeypatch.setattr(manager, "list_sessions",
                        lambda pid, **kw: real(pid, **kw) + ([dict(row)] if pid == "trail" else []))
    opened = []
    monkeypatch.setattr(manager, "materialize_imported_session", lambda pid, s: (
        opened.append((pid, s)), _log(tmp / "trail", s, "imported words"))[0])

    assert _list(manager, "shop")["sessions"][-1]["agent"] == "claude-code"
    # Nothing readable behind it: said, not hidden.
    assert _list(manager, "shop", grep="kafka")["imported_not_searched"] == 1

    from agent_os.onboarding import session_import as si
    native_log = tmp / "native.jsonl"
    native_log.write_text("".join(json.dumps(r) + "\n" for r in (
        {"type": "user", "sessionId": "n", "timestamp": "2026-12-13T10:00:00Z",
         "message": {"role": "user", "content": "does Kafka ship"}},
        {"type": "assistant", "sessionId": "n", "timestamp": "2026-12-13T10:01:00Z",
         "message": {"role": "assistant", "content": [
             {"type": "text", "text": "kafka ships"},
             {"type": "tool_use", "name": "Bash", "input": {"command": "zebra"}}]}})),
        encoding="utf-8")
    native = si.NativeSession(
        agent="claude-code", native_id="0123456789abcdef", path=str(native_log),
        title="Old chat", last_activity="2026-12-13T10:01:00+00:00", size_bytes=1)
    monkeypatch.setattr(manager, "list_sessions", real)
    monkeypatch.setattr(si, "list_native_sessions", lambda workspace, **kw: (
        [native] if workspace == str(tmp / "trail") else []))
    found = _list(manager, "shop", grep="kafka")
    assert "imported_not_searched" not in found
    # In its place by last activity, although it is read after Orbital's logs.
    assert _ids(found) == [sid, "trail_1", "none_1", "shop_1"]
    assert found["sessions"][0]["agent"] == "claude-code"
    assert found["sessions"][0]["match_count"] == 2
    assert [s["by"] for s in found["sessions"][0]["snippets"]] == ["user", "claude-code"]
    assert _ids(_list(manager, "shop", grep="zebra")) == []   # what a tool was given
    # One that cannot be read costs only itself.
    native_log.unlink()
    broken = _list(manager, "shop", grep="kafka")
    assert _ids(broken) == ["trail_1", "none_1", "shop_1"]
    assert broken["imported_not_searched"] == 1

    assert opened == []
    assert not (tmp / "trail" / "orbital" / "sessions" / f"{sid}.jsonl").exists()
    data = json.loads(_read(manager, "shop", session_uuid=sid, project_id="trail"))
    assert opened == [("trail", sid)]
    assert data["messages"][0]["content"] == "imported words"


# -- boundaries that did not move -------------------------------------------


def test_safe_mode_keeps_the_agent_inside_the_project(world):
    manager = world[0]
    for value in (True, None):   # an absent switch reads as on
        manager._project_store.projects["shop"]["safe_mode"] = value
        result = _list(manager, "shop", grep="kafka")
        assert _ids(result) == ["shop_1"]
        assert "Safe mode" in result["scope"]
        assert "Safe mode" in _tools(manager, "shop")[0].execute(project="Trail Notes").content
        out = _read(manager, "shop", session_uuid="trail_1", project_id="trail")
        assert out.startswith("Error:") and "Kafka" not in out
        assert _read(manager, "shop", session_uuid="trail_1").startswith("Error:")
    # Its conversations are the user's like any other project's.
    assert "shop_1" in _ids(_list(manager, "trail"))


def test_the_no_project_chats_access_chip_is_honoured(world):
    manager = world[0]
    manager.set_session_scope("none", "chat", "off", [])
    assert _ids(_list(manager, "none", "chat")) == ["none_1"]
    manager.set_session_scope("none", "chat", "selected", ["trail"])
    result = _list(manager, "none", "chat")
    assert _ids(result) == ["trail_1", "none_1"]
    assert "scope" in result
    assert _read(manager, "none", "chat", session_uuid="shop_1").startswith("Error:")
    # Another chat's choice is its own.
    assert len(_ids(_list(manager, "none", "other"))) == 4


def test_the_memory_session_still_covers_its_own_project_only(world):
    manager = world[0]
    manager._register_memory_session("shop", "shop_mem")
    result = _list(manager, "shop", "shop_mem")
    assert _ids(result) == ["shop_2", "shop_1"]
    assert "scope" in result
    assert _read(manager, "shop", "shop_mem", session_uuid="trail_1").startswith("Error:")


def test_hidden_sessions_stay_hidden_in_every_project(world):
    manager, tmp = world
    worker = "worker_worker_deadbeef_0_cafebabe"
    for ws in ("shop", "trail", "none"):
        _log(tmp / ws, f"{ws}_mem", "kafka in memory", origin="memory")
        _log(tmp / ws, worker, "kafka in a worker thread")
    for pid in ("shop", "trail", "none"):
        assert set(_ids(_list(manager, pid, grep="kafka"))) == {"shop_1", "trail_1", "none_1"}
        assert len(_ids(_list(manager, pid))) == 4
        for stem in ("shop_mem", "trail_mem", worker):
            for args in ({}, {"project_id": "trail"}):
                assert _read(manager, pid, session_uuid=stem, **args).startswith("Error:")


def test_a_log_linked_in_from_elsewhere_is_not_read(world):
    manager, tmp = world
    _log(tmp / "outside", "secret", "kafka secret")
    (tmp / "trail" / "orbital" / "sessions" / "link.jsonl").symlink_to(
        tmp / "outside" / "orbital" / "sessions" / "secret.jsonl")
    assert "link" not in _ids(_list(manager, "shop"))
    assert _read(manager, "shop", session_uuid="link", project_id="trail").startswith("Error:")


def test_orbitals_own_agent_gets_the_same_scope_and_its_workers_get_no_search(world):
    from agent_os.agent.tools.registry import ToolRegistry
    manager, tmp = world
    registry = ToolRegistry()
    manager._register_tools(registry, AgentConfig(
        workspace=str(tmp / "shop"), model="gpt-4o", api_key="test",
        autonomy=Autonomy.HANDS_OFF), project_id="shop", session_id="shop_2")
    found = json.loads(registry._tools["list_sessions"].execute(grep="kafka").content)
    assert _ids(found) == ["trail_1", "none_1", "shop_1"]

    manager._handles[make_session_key("shop", "shop_2")] = MagicMock()
    worker = manager.build_worker_deps("shop", "shop_2").make_tool_registry(None, None, "worker:x")
    assert not {"list_sessions", "read_session"} & set(worker.tool_names())


# -- what the agent is told -------------------------------------------------


def test_the_descriptions_say_all_projects_and_how_to_narrow(world):
    listing, reading = _tools(world[0], "shop")
    assert "all projects" in listing.description and "project narrows" in listing.description
    assert "any project" in reading.description and "project_id" in reading.description
    assert "current project" not in listing.description + reading.description
    # The tool list is one cached prefix: the words do not vary with the caller.
    world[0]._project_store.projects["shop"]["safe_mode"] = True
    assert _tools(world[0], "shop")[0].description == listing.description


# -- speed ------------------------------------------------------------------


def test_tool_output_is_passed_over_without_parsing(tmp_path, monkeypatch):
    """The rows a session writes for tool output begin the way the scan
    expects, so the shortcut cannot quietly stop working."""
    from agent_os.agent.session import Session
    session = Session.new("fast", str(tmp_path))
    session.append({"role": "user", "content": "needle", "source": "user"})
    session.append_tool_result("c1", "needle " * 50)
    [path] = tmp_path.rglob("fast.jsonl")
    parsed = []
    real = st._parse_row
    monkeypatch.setattr(st, "_parse_row", lambda raw: parsed.append(raw) or real(raw))
    assert st._scan_conversation(str(path), "needle")[0] == 1
    assert '"tool"' in path.read_text() and not [r for r in parsed if '"tool"' in r]


def test_a_search_that_runs_out_of_time_says_so(world, monkeypatch):
    monkeypatch.setattr(st, "_GREP_SECONDS", -1.0)
    result = _list(world[0], "shop", grep="kafka")
    assert (result["matched"], result["searched"]) == (0, 0)
    assert "4 sessions not searched" in result["note"]


@pytest.mark.asyncio
async def test_the_event_loop_keeps_turning_during_a_search(world):
    """Both callers run the tool in a thread; a search of a few hundred logs
    must leave the loop free."""
    manager, tmp = world
    for i in range(300):
        _log(tmp / "trail", f"many_{i}", "kafka " + "word " * 400)
    tool = _tools(manager, "shop")[0]
    task = asyncio.create_task(asyncio.to_thread(tool.execute, grep="kafka"))
    worst, last = 0.0, time.perf_counter()
    while not task.done():
        await asyncio.sleep(0.001)
        now = time.perf_counter()
        worst, last = max(worst, now - last), now
    assert json.loads((await task).content)["matched"] == 303
    assert worst < 0.5
