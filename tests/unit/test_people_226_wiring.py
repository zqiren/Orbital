"""Spec 226: the tool's two doors and the before-Start lock, in the daemon."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI

from agent_os import people
from agent_os.people import tool
from tests.unit._people_fakes import pair  # noqa: F401
from tests.unit.test_connector_sharing_server import _names, _rpc, served  # noqa: F401
from tests.unit.test_connector_sharing_spawn import URL, _cm, _mgr, _Rig, _spawn, _turn_closed


def fake(*, connected=True, locked=()):
    svc = SimpleNamespace(store=SimpleNamespace(any_connected=lambda: connected))
    svc.is_read_only = lambda sid: sid in locked
    svc.mark_for_session = lambda sid: None
    return svc


# ── the lock ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pick", ["full", None])
def test_codex_is_started_read_only_whatever_the_mode(pick):
    from agent_os.agent.transports.codex_transport import CodexTransport
    for resume in (None, {"session_id": "thr"}):
        t = CodexTransport(permission_mode=pick, resume_record=resume)
        t._resolve_mode(config_sets_mode=pick is None)
        t.set_read_only()
        _, params = t._thread_open_request("/w")
        assert (params["approvalPolicy"], params["sandbox"]) == ("never", "read-only")


async def test_claude_code_is_started_with_reading_tools_only():
    from agent_os.agent.transports import sdk_transport as sdk
    t = sdk.SDKTransport(permission_mode="bypassPermissions", dispatch_mcp={"url": URL, "token": "t"})
    t.set_read_only()
    with patch.object(sdk, "ClaudeSDKClient") as client, patch.object(sdk, "ClaudeAgentOptions") as options:
        client.return_value.connect = AsyncMock()
        await t.start("claude", [], "/ws")
    kw = options.call_args.kwargs
    assert kw["tools"] == ["Read", "Glob", "Grep", "TodoWrite", "ToolSearch"]
    assert kw["strict_mcp_config"] is True and kw["permission_mode"] == "default"
    assert kw["allowed_tools"] == ["mcp__orbital"]
    answer = await t._handle_permission("Read", {"file_path": "/etc/passwd"}, None)
    assert type(answer).__name__ == "PermissionResultDeny"


async def test_start_rebuilds_the_worker_with_resume(tmp_path, monkeypatch):
    locked = {"s1"}
    monkeypatch.setattr(people, "_installed", fake(locked=locked))
    mgr = _mgr(tmp_path, await _cm(tmp_path))
    with _Rig(mgr) as rig:
        await mgr.send("p1", "claude-code", "one", session_id="s1", initiator="user_pinned")
        assert rig.transports[0]._read_only is True
        _turn_closed(mgr)
        await mgr.send("p1", "claude-code", "two", session_id="s1", initiator="user_pinned")
        assert len(rig.adapters) == 1
        locked.clear()                       # Start
        _turn_closed(mgr)
        await mgr.send("p1", "claude-code", "go", session_id="s1", initiator="user_pinned")
        assert len(rig.adapters) == 2 and rig.transports[1]._read_only is False
        assert rig.transports[1]._resume_session_id == "thr-1"


async def test_an_agent_that_cannot_be_held_is_not_started(tmp_path, monkeypatch):
    from agent_os.agent.transports.sdk_transport import SDKTransport
    monkeypatch.setattr(people, "_installed", fake(locked={"s1"}))
    mgr = _mgr(tmp_path, await _cm(tmp_path))
    monkeypatch.delattr(SDKTransport, "set_read_only")
    with _Rig(mgr) as rig:
        out = await mgr.send("p1", "claude-code", "one", session_id="s1", initiator="user_pinned")
        assert out.startswith("Error") and "before Start" in out and rig.adapters == []


# ── /mcp ────────────────────────────────────────────────────────────────────

async def test_mcp_lists_the_tool_only_with_a_person_connected(served, monkeypatch):  # noqa: F811
    client, _ = served
    monkeypatch.setattr(people, "_installed", None)
    assert tool.NAME not in await _names(client, "tok-plain")
    monkeypatch.setattr(people, "_installed", fake(connected=False))
    assert tool.NAME not in await _names(client, "tok-plain")
    monkeypatch.setattr(people, "_installed", fake())
    assert await _names(client, "tok-plain") == ["dispatch", tool.NAME]
    assert tool.NAME not in await _names(client, "tok-low")       # below the seat


async def test_mcp_locked_session_cannot_go_around_the_lock(served, monkeypatch):  # noqa: F811
    client, sam = served
    monkeypatch.setattr(people, "_installed", fake(locked={"s1"}))
    for name, args in (("dispatch", {"agent": "codex", "task": "write"}), ("trigger", {}),
                       ("custom-mock__echo_write", {"text": "x"})):
        body = await _rpc(client, "tools/call", {"name": name, "arguments": args}, "tok-top")
        assert body["result"]["isError"] and "until the user presses Start" in body["result"]["content"][0]["text"]
    sam.send.assert_not_called()


async def test_worker_sends_after_the_card_and_approve_all_does_not_answer_it(
        served, pair, monkeypatch):  # noqa: F811
    client, sam = served
    await pair.connect()
    monkeypatch.setattr(people, "_installed", pair.a)
    pair.a.host.projects["p1"] = pair.a.host.projects["boss"]
    monkeypatch.setattr("agent_os.daemon_v2.dispatch_tools._holds_seat_now", lambda *a: True)
    call = {"name": tool.NAME, "arguments": {"to": "Wang", "message": "hi", "notes_for_my_side": "n"}}
    body = await _rpc(client, "tools/call", call, "tok-plain")
    out = json.loads(body["result"]["content"][0]["text"])
    assert out["request_id"] in pair.a.store.requests
    _ctx, label, card = sam.request_connector_approval.call_args.args
    assert label == tool.NAME and card == {"to": "Wang", "title": "hi", "message": "hi", "files": []}
    assert sam.request_connector_approval.call_args.kwargs == {"always_ask": True}
    sam.request_connector_approval.return_value = False
    body = await _rpc(client, "tools/call", call, "tok-plain")
    assert body["result"]["isError"] and len(pair.a.store.requests) == 1


async def test_worker_with_a_contact_waits_long_and_is_told_once(tmp_path, monkeypatch):
    mgr = _mgr(tmp_path, await _cm(tmp_path), enabled=())
    monkeypatch.setattr(people, "_installed", fake())
    adapter, transport, _ = await _spawn(mgr, "claude-code", "user_pinned")
    assert transport.dispatch_mcp["connectors"] is True
    assert tool.WORKER_NOTE in adapter._orbital_first_turn_note
    monkeypatch.setattr(people, "_installed", fake(connected=False))
    (tmp_path / "2").mkdir()
    mgr2 = _mgr(tmp_path / "2", await _cm(tmp_path / "3"), enabled=())
    adapter, transport, _ = await _spawn(mgr2, "claude-code", "user_pinned")
    assert "connectors" not in transport.dispatch_mcp
    assert tool.WORKER_NOTE not in (adapter._orbital_first_turn_note or "")


# ── the inject route ────────────────────────────────────────────────────────

def test_daemon_rows_are_not_the_person_typing():
    from agent_os.api import daemon_rows
    assert daemon_rows.current() is None
    with daemon_rows.row_meta({"x": 1}):
        assert daemon_rows.current() == {"x": 1}
    assert daemon_rows.current() is None


# ── the user wants it changed first ─────────────────────────────────────────

NO = {"reason": "Denied by user", "session_id": "s1"}


@pytest.fixture
async def routes(monkeypatch):
    """The deny route over a real sub-agent manager and a stand-in for the
    built-in agent's, which refuses an id it does not hold."""
    from agent_os.api.routes import agents_v2
    from tests.unit.test_connector_sharing_approval import _mgr as approvals
    subs, own = approvals(), AsyncMock()

    async def own_deny(_project_id, tool_call_id, _reason, **_kw):
        if tool_call_id in subs._connector_waits():
            raise KeyError(tool_call_id)
    own.deny.side_effect = own_deny
    monkeypatch.setattr(agents_v2, "_sub_agent_manager", subs)
    monkeypatch.setattr(agents_v2, "_agent_manager", own)
    monkeypatch.setattr(agents_v2, "_ws_manager", MagicMock())
    app = FastAPI()
    app.include_router(agents_v2.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
        async def deny(tool_call_id, **body):
            return await http.post("/api/v2/agents/p1/deny", json={"tool_call_id": tool_call_id, **NO, **body})
        yield SimpleNamespace(deny=deny, subs=subs, own=own)


@pytest.mark.parametrize("feedback, said", [
    ("  改成周五  ", tool.revise_text("改成周五")),
    (None, "Error: not sent. The user declined. Do not send it again unless they ask."),
    ("   ", "Error: not sent. The user declined. Do not send it again unless they ask."),
])
async def test_worker_reads_what_to_change(served, routes, pair, monkeypatch, feedback, said):  # noqa: F811
    client, sam = served
    await pair.connect()
    monkeypatch.setattr(people, "_installed", pair.a)
    pair.a.host.projects["p1"] = pair.a.host.projects["boss"]
    monkeypatch.setattr("agent_os.daemon_v2.dispatch_tools._holds_seat_now", lambda *a: True)
    sam.request_connector_approval = routes.subs.request_connector_approval
    call = {"name": tool.NAME, "arguments": {"to": "Wang", "message": "hi", "notes_for_my_side": "n"}}
    for _ in range(2):                         # the revised call asks again
        asked = asyncio.create_task(_rpc(client, "tools/call", call, "tok-plain"))
        async with asyncio.timeout(5):
            while not (card := routes.subs._pending_connector_approval("p1", "s1")):
                await asyncio.sleep(0.01)
        assert "feedback" not in card["tool_args"]
        assert (await routes.deny(card["tool_call_id"], feedback=feedback)).status_code == 200
        body = await asyncio.wait_for(asked, 5)
        assert body["result"]["isError"] and body["result"]["content"][0]["text"] == said
    assert pair.a.store.requests == {}


async def test_a_connector_write_never_sees_feedback(routes):
    from tests.unit.test_connector_sharing_approval import CTX
    args = {"to": "a@b.c"}
    task = asyncio.create_task(routes.subs.request_connector_approval(CTX, "gmail.send_message", args))
    await asyncio.sleep(0)
    [tcid] = routes.subs._connector_waits()
    assert (await routes.deny(tcid, feedback="shorter")).status_code == 200
    routes.own.deny.assert_awaited_once()      # asked first, as before
    assert await task is False and args == {"to": "a@b.c"}


async def test_route_hands_feedback_to_the_built_in_agent_only_when_given(routes):
    await routes.deny("tc", feedback="改成周五")
    assert routes.own.deny.call_args.kwargs == {"session_id": "s1", "feedback": "改成周五"}
    await routes.deny("tc")
    assert routes.own.deny.call_args.kwargs == {"session_id": "s1"}


@pytest.mark.parametrize("name, feedback, said", [
    (tool.NAME, "改成周五", tool.revise_text("改成周五")),
    (tool.NAME, None, "DENIED by user. Reason: no"),
    ("shell", "改成周五", "DENIED by user. Reason: no"),
])
async def test_built_in_agent_reads_what_to_change(name, feedback, said):
    from agent_os.daemon_v2.agent_manager import AgentManager
    session, interceptor = MagicMock(), MagicMock()
    session.has_result_for.return_value = False
    interceptor.get_pending.return_value = {"tool_name": name, "tool_args": {}}
    mgr = AgentManager(project_store=MagicMock(), ws_manager=MagicMock(), sub_agent_manager=MagicMock(),
                       activity_translator=MagicMock(), process_manager=MagicMock())
    mgr._handles[("p1", "s1")] = SimpleNamespace(session=session, interceptor=interceptor, task=None,
                                                 last_activity=0, config_snapshot={})
    with patch.object(mgr, "_start_loop", new_callable=AsyncMock) as go:
        await mgr.deny("p1", "tc", "no", session_id="s1", feedback=feedback)
    session.append_tool_result.assert_called_once_with("tc", said)
    go.assert_awaited_once()
