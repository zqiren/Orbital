# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Claude Code's task list is the worker's plan (spec 222 follow-up).

Claude Code 2.1.345 in a headless SDK session has no TodoWrite: with
``CLAUDE_CODE_ENABLE_TODO_TOOLS=1`` it gets TaskCreate / TaskUpdate /
TaskList / TaskGet instead (live probe 2026-12-15). Each call carries one
task, never the whole list, so the transport keeps the list itself and emits
the same Plan row every other agent produces after each change. Claude Code
keeps the list for the life of the session (across turns, and across a
``--resume`` in a new process, where it reads it back from
``<config dir>/tasks/<session id>/``), so the transport does too.

Shapes are copied from the live probe (be-todo/probe/out1.jsonl):
  TaskCreate {"subject", "description"} -> "Task #1 created successfully: a",
      tool_use_result {"task": {"id": "1", "subject": "a"}}
  TaskUpdate {"taskId": "1", "status": "completed"} -> "Updated task #1 status",
      tool_use_result {"success": true, "taskId": "1", "updatedFields": ["status"],
                       "statusChange": {"from": "pending", "to": "completed"}}
  TaskUpdate {"taskId": "2", "subject": "beta two"} -> "Updated task #2 subject"
  TaskUpdate {"taskId": "3", "status": "deleted"} -> "Updated task #3 deleted"
  TaskList {} -> "#1 [completed] alpha\\n#2 [pending] beta two",
      tool_use_result {"tasks": [{"id", "subject", "status", "blockedBy"}]}
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from claude_agent_sdk.types import (AssistantMessage, ResultMessage, ToolResultBlock,
                                    ToolUseBlock, UserMessage)

from agent_os.agent.transports.base import transport_event_to_chunk
from agent_os.agent.transports.sdk_transport import SDKTransport
from agent_os.daemon_v2.session_live import plan_of_chunk


def _use(t, tid, name, inp):
    return t._message_to_events(AssistantMessage(
        content=[ToolUseBlock(id=tid, name=name, input=inp)], model="m"))


def _result(t, tid, text, structured=None, is_error=False):
    return t._message_to_events(UserMessage(
        content=[ToolResultBlock(tool_use_id=tid, content=text, is_error=is_error)],
        tool_use_result=structured))


def _create(t, tid, task_id, subject):
    _use(t, tid, "TaskCreate", {"subject": subject, "description": f"Task {subject}"})
    return _result(t, tid, f"Task #{task_id} created successfully: {subject}",
                   {"task": {"id": task_id, "subject": subject}})


def _update(t, tid, task_id, **fields):
    _use(t, tid, "TaskUpdate", {"taskId": task_id, **fields})
    what = "deleted" if fields.get("status") == "deleted" else ",".join(fields)
    structured = {"success": True, "taskId": task_id, "updatedFields": list(fields)}
    return _result(t, tid, f"Updated task #{task_id} {what}", structured)


def _plans(events):
    return [e for e in events if e.data.get("tool_name") == "Plan"]


def _entries(events):
    [row] = _plans(events)
    return [(e["content"], e["status"]) for e in row.data["plan_entries"]]


def _end_turn(t):
    t._message_to_events(ResultMessage(
        subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
        num_turns=1, session_id="sess-1"))


class TestAccumulator:
    def test_create_update_complete_in_order(self):
        t = SDKTransport()
        ev = _create(t, "u1", "1", "Read the code")
        # The call's own result row still shows, then the Plan row.
        assert [e.event_type for e in ev] == ["tool_result", "tool_result"]
        assert ev[0].data["tool_call_id"] == "u1"
        assert _entries(ev) == [("Read the code", "pending")]
        _create(t, "u2", "2", "Write the tests")
        ev = _create(t, "u3", "3", "Run them")
        assert _entries(ev) == [("Read the code", "pending"), ("Write the tests", "pending"),
                                ("Run them", "pending")]
        ev = _update(t, "u4", "1", status="in_progress")
        assert _plans(ev)[0].data["tool_input"] == {"description": "0/3 · Read the code"}
        ev = _update(t, "u5", "1", status="completed")
        assert _entries(ev)[0] == ("Read the code", "completed")
        assert _plans(ev)[0].data["tool_input"] == {"description": "1/3 · Write the tests"}
        # One row per turn, rewritten in place.
        ids = {_plans(e)[0].data["tool_call_id"]
               for e in (_update(t, "u6", "2", status="completed"),
                         _update(t, "u7", "3", status="completed"))}
        assert len(ids) == 1

    def test_the_plan_reaches_the_session_row(self):
        t = SDKTransport()
        _create(t, "u1", "1", "a")
        ev = _create(t, "u2", "2", "b")
        chunk = transport_event_to_chunk(_plans(ev)[0])
        plan = plan_of_chunk(chunk.chunk_type, chunk.metadata)
        assert plan["done"] == 0 and plan["total"] == 2 and plan["current"] == "a"

    def test_calls_answered_together_still_pair_by_id(self):
        # Two calls in one assistant message, both results in one user
        # message: the structured result cannot say whose it is, so each id
        # comes from its own result text.
        t = SDKTransport()
        t._message_to_events(AssistantMessage(content=[
            ToolUseBlock(id="u1", name="TaskCreate", input={"subject": "a", "description": ""}),
            ToolUseBlock(id="u2", name="TaskCreate", input={"subject": "b", "description": ""}),
        ], model="m"))
        ev = t._message_to_events(UserMessage(content=[
            ToolResultBlock(tool_use_id="u2", content="Task #2 created successfully: b"),
            ToolResultBlock(tool_use_id="u1", content="Task #1 created successfully: a"),
        ], tool_use_result={"task": {"id": "1", "subject": "a"}}))
        # Ordered by task id, not by arrival.
        assert [(e["content"]) for e in _plans(ev)[-1].data["plan_entries"]] == ["a", "b"]

    def test_text_only_result_is_enough(self):
        # An SDK without ``tool_use_result`` (CI drift): the text carries the id.
        t = SDKTransport()
        _use(t, "u1", "TaskCreate", {"subject": "a", "description": ""})
        ev = _result(t, "u1", "Task #7 created successfully: a")
        assert _entries(ev) == [("a", "pending")]
        _use(t, "u2", "TaskUpdate", {"taskId": "7", "status": "completed"})
        ev = _result(t, "u2", "Updated task #7 status")
        assert _entries(ev) == [("a", "completed")]

    def test_unknown_id_changes_nothing(self):
        t = SDKTransport()
        _create(t, "u1", "1", "a")
        ev = _update(t, "u2", "99", status="completed")
        # The call's own row only: no Plan row built on a task it never saw.
        assert [e.data["tool_call_id"] for e in ev] == ["u2"]
        ev = _update(t, "u3", "1", status="in_progress")
        assert _entries(ev) == [("a", "in_progress")]

    def test_deleted_task_leaves_the_list(self):
        t = SDKTransport()
        _create(t, "u1", "1", "a")
        _create(t, "u2", "2", "b")
        ev = _update(t, "u3", "2", status="deleted")
        assert _entries(ev) == [("a", "pending")]
        # Deleting the last one: no "0/0" row (the turn's last row stands).
        ev = _update(t, "u4", "1", status="deleted")
        assert _plans(ev) == []

    def test_subject_change(self):
        t = SDKTransport()
        _create(t, "u1", "1", "beta")
        ev = _update(t, "u2", "1", subject="beta two")
        assert _entries(ev) == [("beta two", "pending")]

    def test_a_failed_call_changes_nothing(self):
        t = SDKTransport()
        _create(t, "u1", "1", "a")
        _use(t, "u2", "TaskUpdate", {"taskId": "1", "status": "completed"})
        ev = _result(t, "u2", "<tool_use_error>nope</tool_use_error>", is_error=True)
        assert _plans(ev) == []
        _use(t, "u3", "TaskUpdate", {"taskId": "1", "status": "completed"})
        ev = _result(t, "u3", "nope", {"success": False, "taskId": "1"})
        assert _plans(ev) == []

    def test_task_list_is_the_whole_list(self):
        t = SDKTransport()
        _create(t, "u1", "1", "stale")
        _use(t, "u2", "TaskList", {})
        ev = _result(t, "u2", "#1 [completed] alpha\n#2 [pending] beta two", {"tasks": [
            {"id": "1", "subject": "alpha", "status": "completed", "blockedBy": []},
            {"id": "2", "subject": "beta two", "status": "pending", "blockedBy": []}]})
        assert _entries(ev) == [("alpha", "completed"), ("beta two", "pending")]

    def test_task_list_text_only(self):
        t = SDKTransport()
        _use(t, "u1", "TaskList", {})
        ev = _result(t, "u1", "#1 [completed] alpha\n#4 [in_progress] delta")
        assert _entries(ev) == [("alpha", "completed"), ("delta", "in_progress")]

    def test_the_list_outlives_the_turn(self):
        # Claude Code keeps its tasks across turns (live: turn 2's TaskList
        # returned turn 1's tasks). The session row's plan is dropped at turn
        # end, so the next turn's first change must bring the WHOLE list back.
        t = SDKTransport()
        _create(t, "u1", "1", "a")
        first = _plans(_create(t, "u2", "2", "b"))[0].data["tool_call_id"]
        _end_turn(t)
        ev = _update(t, "u3", "2", status="completed")
        assert _entries(ev) == [("a", "pending"), ("b", "completed")]
        assert _plans(ev)[0].data["tool_call_id"] != first  # a new row this turn

    def test_todowrite_path_unchanged(self):
        t = SDKTransport()
        todos = [{"content": "x", "status": "in_progress", "activeForm": "X"}]
        ev = _use(t, "tw1", "TodoWrite", {"todos": todos})
        assert [e.event_type for e in ev] == ["tool_use"]
        chunk = transport_event_to_chunk(ev[0])
        assert plan_of_chunk(chunk.chunk_type, chunk.metadata)["current"] == "x"
        ev = _result(t, "tw1", "Todos have been modified successfully.")
        assert [e.data["content"] for e in ev] == ["▸ x"]

    def test_other_tools_untouched(self):
        t = SDKTransport()
        _use(t, "b1", "Bash", {"command": "ls"})
        ev = _result(t, "b1", "Task #1 created successfully: fake")
        assert [e.data["content"] for e in ev] == ["Task #1 created successfully: fake"]


class TestResumedSession:
    """A resumed session's tasks live on in Claude Code (live: a new process
    with ``--resume`` listed turn 1's tasks). The transport reads them back
    once, so its first row is not a partial list."""

    def _store(self, root, sid, tasks):
        folder = root / "tasks" / sid
        folder.mkdir(parents=True)
        (folder / ".lock").write_text("", encoding="utf-8")
        (folder / ".highwatermark").write_text("4", encoding="utf-8")
        for task in tasks:
            (folder / f"{task['id']}.json").write_text(json.dumps(task), encoding="utf-8")

    def test_resumed_list_is_read_back(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
        self._store(tmp_path, "sess-1", [
            {"id": "1", "subject": "alpha", "status": "completed"},
            {"id": "2", "subject": "beta", "status": "pending"},
            {"id": "10", "subject": "kappa", "status": "pending"}])
        t = SDKTransport(resume_session_id="sess-1")
        t._session_id = "sess-1"
        ev = _update(t, "u1", "2", status="in_progress")
        assert _entries(ev) == [("alpha", "completed"), ("beta", "in_progress"),
                                ("kappa", "pending")]

    def test_store_of_the_account_folder(self, tmp_path, monkeypatch):
        # An added account runs with its own CLAUDE_CONFIG_DIR (spec 212).
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        self._store(tmp_path, "sess-1", [{"id": "1", "subject": "alpha", "status": "pending"}])
        t = SDKTransport(resume_session_id="sess-1")
        t._session_id = "sess-1"
        t._claude_config_dir = str(tmp_path)
        ev = _create(t, "u1", "2", "beta")
        assert _entries(ev) == [("alpha", "pending"), ("beta", "pending")]

    def test_missing_or_broken_store_is_harmless(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
        folder = tmp_path / "tasks" / "sess-1"
        folder.mkdir(parents=True)
        (folder / "1.json").write_text("{not json", encoding="utf-8")
        t = SDKTransport(resume_session_id="sess-1")
        t._session_id = "sess-1"
        ev = _create(t, "u1", "2", "beta")
        assert _entries(ev) == [("beta", "pending")]


async def _start(transport, env=None):
    with patch("agent_os.agent.transports.sdk_transport.ClaudeSDKClient") as client, \
            patch("agent_os.agent.transports.sdk_transport.ClaudeAgentOptions") as options:
        client.return_value.connect = AsyncMock()
        client.return_value.get_server_info = AsyncMock(return_value={})
        await transport.start("claude", [], "/tmp/ws-none", env)
        return options.call_args[1]


class TestLaunchEnv:
    @pytest.fixture(autouse=True)
    def _no_saved_default(self, monkeypatch):
        monkeypatch.setattr("agent_os.agents.permission_modes.claude_saved_default",
                            lambda workspace: None)
        monkeypatch.delenv("CLAUDE_CODE_ENABLE_TODO_TOOLS", raising=False)

    async def test_workers_get_the_task_tools(self):
        opts = await _start(SDKTransport(), {"X": "1"})
        assert opts["env"]["CLAUDE_CODE_ENABLE_TODO_TOOLS"] == "1"
        assert opts["env"]["X"] == "1" and opts["env"]["CLAUDECODE"] == ""

    async def test_a_one_off_question_does_not(self):
        opts = await _start(SDKTransport(ephemeral=True))
        assert "CLAUDE_CODE_ENABLE_TODO_TOOLS" not in opts["env"]

    async def test_the_users_own_setting_wins(self, monkeypatch):
        opts = await _start(SDKTransport(), {"CLAUDE_CODE_ENABLE_TODO_TOOLS": "0"})
        assert opts["env"]["CLAUDE_CODE_ENABLE_TODO_TOOLS"] == "0"
        monkeypatch.setenv("CLAUDE_CODE_ENABLE_TODO_TOOLS", "0")
        opts = await _start(SDKTransport())
        # Not set by Orbital: the CLI inherits the user's own value.
        assert "CLAUDE_CODE_ENABLE_TODO_TOOLS" not in opts["env"]

    async def test_the_account_folder_is_remembered(self, tmp_path):
        t = SDKTransport()
        await _start(t, {"CLAUDE_CONFIG_DIR": str(tmp_path)})
        assert t._claude_config_dir == str(tmp_path)
