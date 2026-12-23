"""Spec 226: the tool's two doors and the before-Start lock, in the daemon."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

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
