# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 161 §5.1: the one dispatch verb the top-of-session worker gets.

``dispatch`` is a thin wrapper over ``SubAgentManager.send``, the only
dispatch verb, exactly like the manager's ``agent_message``: it refuses the
seat-holder's own slug, sends with ``depth=1`` and ``initiator="worker:<handle>"``
(the routing key that brings the child's result back to the dispatcher), and
passes ``send``'s error strings through unchanged.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.daemon_v2.dispatch_tools import DispatchContext, dispatch

CTX = DispatchContext(project_id="p1", session_id="s1", handle="claude-code")


def _sam(ack="Message sent to codex. Transcript: /ws/t.jsonl"):
    sam = MagicMock()
    sam.send = AsyncMock(return_value=ack)
    # Spec 195: the caller's current turn is a pinned one (top of session).
    sam._lifecycle_observer.initiator_of.return_value = "user_pinned"
    return sam


@pytest.mark.asyncio
async def test_own_slug_is_refused_and_nothing_is_sent():
    sam = _sam()
    out = await dispatch(sam, CTX, "claude-code", "do it")
    assert out == "You are claude-code; do this task yourself."
    sam.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_gets_depth_one_and_the_worker_initiator():
    sam = _sam()
    await dispatch(sam, CTX, "codex", "write hello.txt")
    sam.send.assert_awaited_once_with(
        "p1", "codex", "write hello.txt", session_id="s1", depth=1,
        fresh=False, initiator="worker:claude-code")


@pytest.mark.asyncio
async def test_fresh_is_forwarded():
    sam = _sam()
    await dispatch(sam, CTX, "codex", "start over", fresh=True)
    assert sam.send.call_args.kwargs["fresh"] is True


@pytest.mark.asyncio
async def test_success_text_carries_the_ack_and_tells_the_model_to_end_its_turn():
    sam = _sam("Message sent to codex. Transcript: /ws/t.jsonl")
    out = await dispatch(sam, CTX, "codex", "write hello.txt")
    assert out == (
        "Dispatched to codex. Message sent to codex. Transcript: /ws/t.jsonl "
        "The result will arrive as your next message. End your turn now and wait for it.")


@pytest.mark.asyncio
@pytest.mark.parametrize("err", [
    "Error: unknown agent 'nope'",
    "Error: concurrent sub-agent limit reached (max 5 per project). Stop an existing sub-agent before starting a new one.",
    "Error: project is shutting down, cannot start new agents",
])
async def test_send_errors_pass_through_unchanged(err):
    out = await dispatch(_sam(err), CTX, "codex", "x")
    assert out == err


# Spec 184 §5.3: a seat-holder without a live token is told, once, that it
# cannot hand work on, so it says so instead of improvising (another agent's
# CLI from its shell, computer use on the Orbital window).

def test_no_dispatch_note_names_the_switch_and_bans_the_workarounds():
    from agent_os.daemon_v2.dispatch_tools import no_dispatch_note
    note = no_dispatch_note()
    assert "cannot hand tasks to other agents" in note
    for banned in ("shell", "browser", "computer use"):
        assert banned in note
    assert "agent picker" in note
    # About 50 tokens: once per spawn, in the first-turn note.
    assert len(note.split()) < 60


# ---------------------------------------------------------------------------
# 2026-12-03: the seat-holder also gets the manager's two session tools,
# list_sessions and read_session, on the same endpoint and under the same
# gate as dispatch: same parameters, same output, scoped to its project, its
# own session excluded by default.
# ---------------------------------------------------------------------------

import json  # noqa: E402

import httpx  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from agent_os.agent.tools.sessions_tool import session_tools  # noqa: E402
from agent_os.daemon_v2.dispatch_tools import attach_dispatch_server  # noqa: E402

HEADERS = {"Accept": "application/json, text/event-stream",
           "Content-Type": "application/json"}


def _log(workspace, stem, lines):
    sessions = workspace / "orbital" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    rows = [{"role": "meta", "event": "session_start", "session_uuid": stem}]
    rows += [{"role": role, "source": "user" if role == "user" else "management",
              "timestamp": "2026-11-01T10:00:00+00:00", "content": text}
             for role, text in lines]
    (sessions / f"{stem}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _entry(stem, when):
    return {"session_id": stem, "session_uuid": stem, "name": stem, "origin": "chat",
            "status": "idle", "last_activity_at": when}


@pytest.fixture
def two_projects(tmp_path):
    ws1, ws2 = tmp_path / "ws1", tmp_path / "ws2"
    _log(ws1, "s1", [("user", "the seat-holder's own chat about the 华东 report")])
    _log(ws1, "older", [("user", "draft the 华东 store report"), ("assistant", "华东 has 412 stores")])
    _log(ws1, "plain", [("user", "hello")])
    _log(ws2, "foreign", [("user", "another project's 华东 secret")])
    listed = {
        "p1": [_entry("s1", "2026-11-03T10:00:00Z"), _entry("older", "2026-11-02T10:00:00Z"),
               _entry("plain", "2026-11-01T10:00:00Z")],
        "p2": [_entry("foreign", "2026-11-04T10:00:00Z")],
    }
    am = MagicMock()
    am.list_sessions.side_effect = lambda pid: [dict(r) for r in listed.get(pid, [])]
    store = {"p1": {"workspace": str(ws1)}, "p2": {"workspace": str(ws2)}}
    return am, store, ws1


def _seat_sam(store, initiator="user_pinned"):
    sam = MagicMock()
    sam.send = AsyncMock(return_value="Message sent.")
    tokens = {
        "tok-seat": DispatchContext("p1", "s1", "claude-code", agents=("claude-code", "codex")),
        "tok-below": DispatchContext("p1", "s1", "codex", can_dispatch=False,
                                     connectors=("gmail",)),
    }
    sam.dispatch_context = lambda token: tokens.get(token)
    sam._dispatch_url = None
    sam._project_store.get_project.side_effect = lambda pid: store.get(pid)
    sam._lifecycle_observer.initiator_of.return_value = initiator
    return sam


async def _rpc(client, method, params, token):
    headers = dict(HEADERS)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    resp = await client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture
async def seat_server(monkeypatch, two_projects):
    monkeypatch.setenv("AGENT_OS_PORT", "8541")
    am, store, ws1 = two_projects
    sam = _seat_sam(store)
    # The connectors-only token lists no connector tools here.
    from agent_os.daemon_v2 import connector_sharing
    monkeypatch.setattr(connector_sharing.WorkerConnectorTools, "list",
                        AsyncMock(return_value=[]))
    app = FastAPI()
    server = attach_dispatch_server(app, sam, agent_manager=am)
    await server.start()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://127.0.0.1:8541") as client:
        yield client, sam, am, ws1
    await server.stop()


def _manager_tools(am, ws1):
    return session_tools(list_sessions=lambda: am.list_sessions("p1"),
                         workspace=str(ws1), current_session_id="s1")


@pytest.mark.asyncio
async def test_tools_list_shows_both_session_tools_to_the_seat_holder(seat_server):
    client, _sam, am, ws1 = seat_server
    body = await _rpc(client, "tools/list", {}, "tok-seat")
    tools = {t["name"]: t for t in body["result"]["tools"]}
    assert set(tools) == {"dispatch", "list_sessions", "read_session"}
    list_tool, read_tool = _manager_tools(am, ws1)
    for mine in (list_tool, read_tool):
        assert tools[mine.name]["description"] == mine.description
        assert tools[mine.name]["inputSchema"] == mine.parameters
        assert tools[mine.name]["annotations"]["readOnlyHint"] is True


@pytest.mark.asyncio
async def test_a_worker_below_the_seat_sees_neither(seat_server):
    client, _sam, _am, _ws1 = seat_server
    body = await _rpc(client, "tools/list", {}, "tok-below")
    names = {t["name"] for t in body["result"]["tools"]}
    assert not names & {"dispatch", "list_sessions", "read_session"}
    out = await _rpc(client, "tools/call", {"name": "list_sessions",
                                             "arguments": {"grep": "华东"}}, "tok-below")
    assert out["result"]["isError"] is True
    assert "华东" not in out["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_list_sessions_with_grep_returns_the_managers_result(seat_server):
    client, _sam, am, ws1 = seat_server
    out = await _rpc(client, "tools/call", {"name": "list_sessions",
                                             "arguments": {"grep": "华东"}}, "tok-seat")
    text = out["result"]["content"][0]["text"]
    list_tool, _read = _manager_tools(am, ws1)
    assert text == list_tool.execute(grep="华东").content
    result = json.loads(text)
    # Own session excluded, other project never listed.
    assert [s["session_uuid"] for s in result["sessions"]] == ["older"]
    assert result["sessions"][0]["match_count"] == 2
    assert "foreign" not in text
    am.list_sessions.assert_called_with("p1")


@pytest.mark.asyncio
async def test_read_session_returns_the_managers_result_and_stays_in_the_project(seat_server):
    client, _sam, am, ws1 = seat_server
    args = {"session_uuid": "older", "grep": "华东"}
    out = await _rpc(client, "tools/call", {"name": "read_session", "arguments": args},
                     "tok-seat")
    _list, read_tool = _manager_tools(am, ws1)
    assert out["result"]["content"][0]["text"] == read_tool.execute(**args).content
    assert json.loads(out["result"]["content"][0]["text"])["total_matches"] == 2
    foreign = await _rpc(client, "tools/call", {"name": "read_session", "arguments": {
        "session_uuid": "foreign"}}, "tok-seat")
    assert "not available" in foreign["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_include_self_reaches_the_callers_own_session(seat_server):
    client, _sam, _am, _ws1 = seat_server
    out = await _rpc(client, "tools/call", {"name": "list_sessions", "arguments": {
        "grep": "华东", "include_self": True}}, "tok-seat")
    result = json.loads(out["result"]["content"][0]["text"])
    assert [s["session_uuid"] for s in result["sessions"]] == ["s1", "older"]


@pytest.mark.asyncio
async def test_a_turn_below_the_seat_is_refused_like_dispatch(seat_server):
    client, sam, _am, _ws1 = seat_server
    sam._lifecycle_observer.initiator_of.return_value = "management_agent"
    out = await _rpc(client, "tools/call", {"name": "list_sessions",
                                             "arguments": {"grep": "华东"}}, "tok-seat")
    assert out["result"]["isError"] is True
    assert "older" not in out["result"]["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["tok-unknown", None])
async def test_no_valid_token_reads_nothing(seat_server, token):
    client, _sam, am, _ws1 = seat_server
    body = await _rpc(client, "tools/list", {}, token)
    assert not {"list_sessions", "read_session"} & {t["name"] for t in body["result"]["tools"]}
    out = await _rpc(client, "tools/call", {"name": "list_sessions", "arguments": {}}, token)
    assert out["result"]["content"][0]["text"].startswith("Error:")
    am.list_sessions.assert_not_called()


def test_the_seat_holder_runs_them_without_a_prompt_in_any_mode():
    """2026-12-09: Orbital's own tools are Claude Code allow rules (its own
    permission system, every mode) and one rule in the ACP transport; Codex
    approves the orbital server natively (default_tools_approval_mode)."""
    from agent_os.agents.permission_modes import ORBITAL_SERVER_RULE, ORBITAL_TOOL_NAMES
    assert ORBITAL_SERVER_RULE == "mcp__orbital"   # Claude Code: the whole server
    assert set(ORBITAL_TOOL_NAMES) == {"mcp__orbital__dispatch",
                                       "mcp__orbital__list_sessions",
                                       "mcp__orbital__read_session"}
