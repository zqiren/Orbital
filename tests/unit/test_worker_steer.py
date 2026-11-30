# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Steering (2026-11-26): a user's message to a worker that is running goes
into its live turn instead of waiting behind it, for the three transports
whose protocol takes one (Claude Code, Codex, Pi). Every wire shape here was
observed live on 2026-11-26 (``~/orbital-wt/run/1126-steer/PROBES.txt``):

- Claude Code (``--replay-user-messages``): a second ``query()`` mid-turn is
  echoed back (same uuid) when the model takes it. Absorbed: echo before the
  turn's one result. Not absorbed (no tool step left): result, then the CLI
  runs it as its own next turn (echo, second result).
- Codex: ``turn/steer {threadId, expectedTurnId, input}`` -> ``{turnId}``;
  after the turn: error -32600 "no active turn to steer".
- Pi: ``steer`` -> ``{disposition: "queued"}``, delivered as a user
  ``message_start``; a steer after ``agent_settled`` is accepted and left in
  pi's queue with no turn to take it.

Invariants: a steered message starts no dispatch (no new dispatch id, one
turn end per dispatch), carries no recap, writes its chat row once at the
moment it went in; a refusal falls back to the queue (sent as the next turn),
never dropped, never sent twice.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent_os.agent.transports.codex_transport import CodexTransport
from agent_os.agent.transports.pi_rpc_transport import PiRPCTransport
from agent_os.agent.transports.sdk_transport import HAS_SDK, SDKTransport
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.sub_agent_manager import HeldUserRow, SubAgentManager

def _drain(transport):
    events = []
    while not transport._event_queue.empty():
        events.append(transport._event_queue.get_nowait())
    return events


def _turn_completes(events):
    return [e for e in events if e.event_type == "turn_complete"]


async def _settle(n: int = 20) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Claude Code (SDK transport)
# ---------------------------------------------------------------------------

sdk_only = pytest.mark.skipif(not HAS_SDK, reason="claude-agent-sdk not installed")


class _Channel:
    """ClaudeSDKClient over a channel; ``query`` records what was written."""

    _END = object()

    def __init__(self):
        self._chan: asyncio.Queue = asyncio.Queue()
        self.writes: list = []
        self.fail_next = False

    async def query(self, prompt, *a, **k):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("stdin closed")
        if isinstance(prompt, str):
            self.writes.append(prompt)
            return
        async for item in prompt:
            self.writes.append(item)

    def feed(self, *messages):
        for m in messages:
            self._chan.put_nowait(m)

    async def receive_messages(self):
        while True:
            item = await self._chan.get()
            if item is self._END:
                return
            yield item

    async def disconnect(self):
        pass


def _user_echo(text, uuid):
    from claude_agent_sdk.types import UserMessage
    return UserMessage(content=text, uuid=uuid)


def _assistant(text):
    from claude_agent_sdk.types import AssistantMessage, TextBlock
    return AssistantMessage(content=[TextBlock(text=text)], model="claude-x",
                            parent_tool_use_id=None, error=None)


def _result(*, is_error=False):
    from claude_agent_sdk.types import ResultMessage
    return ResultMessage(
        subtype="error" if is_error else "success", duration_ms=1,
        duration_api_ms=1, is_error=is_error, num_turns=1, session_id="sdk-1",
        total_cost_usd=0.0, usage={}, result=None, structured_output=None)


async def _sdk(tmp_path):
    t = SDKTransport()
    client = _Channel()
    t._client = client
    t._alive = True
    t._workspace = str(tmp_path)
    t._ensure_reader()
    return t, client


async def _sdk_stop(t):
    with patch("agent_os.agent.transports.process_kill.kill_process_tree", new=AsyncMock()):
        await t.stop()


@sdk_only
async def test_sdk_steer_needs_a_running_dispatch(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        assert t.supports_steer is True
        assert await t.steer("also BANANA") is False
        assert client.writes == []
    finally:
        await _sdk_stop(t)


@sdk_only
async def test_sdk_absorbed_steer_is_one_dispatch_one_turn_end(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("run sleep four times", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        steer_frame = client.writes[-1]
        assert steer_frame["type"] == "user"
        assert steer_frame["message"] == {"role": "user", "content": "also BANANA"}
        steer_uuid = steer_frame["uuid"]
        assert steer_uuid and steer_uuid != "p-1"
        # The CLI echoes both prompts (replay); neither is transcript content.
        client.feed(_user_echo("run sleep four times", "p-1"),
                    _user_echo("also BANANA", steer_uuid),
                    _assistant("DONE BANANA"), _result())
        await _settle()
        events = _drain(t)
        assert [e.raw_text for e in events if e.event_type == "message"] == ["DONE BANANA"]
        tcs = _turn_completes(events)
        assert [(e.data["origin"], e.data["cause"]) for e in tcs] == [("dispatch", "success")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


@sdk_only
async def test_sdk_steer_not_absorbed_holds_the_dispatch_for_the_next_turn(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("write an essay", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        steer_uuid = client.writes[-1]["uuid"]
        client.feed(_user_echo("write an essay", "p-1"), _assistant("the essay"), _result())
        await _settle()
        # The first result does not end the dispatch: the steer is still waiting.
        assert _turn_completes(_drain(t)) == []
        assert t.dispatch_pending is True
        client.feed(_user_echo("also BANANA", steer_uuid), _assistant("BANANA"), _result())
        await _settle()
        tcs = _turn_completes(_drain(t))
        assert [(e.data["origin"], e.data["cause"]) for e in tcs] == [("dispatch", "success")]
        assert t.dispatch_pending is False
        # Nothing after it reads as a dispatch boundary.
        client.feed(_assistant("own turn"), _result())
        await _settle()
        assert [e.data["origin"] for e in _turn_completes(_drain(t))] == ["self"]
    finally:
        await _sdk_stop(t)


@sdk_only
async def test_sdk_failed_steer_write_returns_false_and_never_holds(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("go", prompt_uuid="p-1")
        client.fail_next = True
        assert await t.steer("also") is False
        client.feed(_assistant("done"), _result())
        await _settle()
        assert len(_turn_completes(_drain(t))) == 1
    finally:
        await _sdk_stop(t)


@sdk_only
async def test_sdk_spawn_asks_the_cli_to_echo_user_messages(tmp_path):
    t = SDKTransport()
    with patch("agent_os.agent.transports.sdk_transport.ClaudeSDKClient") as Client, \
            patch.object(SDKTransport, "_capture_process_handle"), \
            patch.object(SDKTransport, "_ensure_reader"), \
            patch.object(SDKTransport, "_publish_server_commands", new=AsyncMock()):
        Client.return_value.connect = AsyncMock()
        await t.start("claude", [], str(tmp_path))
        options = Client.call_args.kwargs["options"]
    assert "replay-user-messages" in options.extra_args


# ---------------------------------------------------------------------------
# Codex (app-server)
# ---------------------------------------------------------------------------


class _Stdin:
    def __init__(self):
        import json
        self._json = json
        self.frames: list[dict] = []

    def write(self, data: bytes) -> None:
        self.frames.append(self._json.loads(data.decode("utf-8")))

    async def drain(self) -> None:
        pass


def _codex():
    t = CodexTransport()
    t._thread_id = "T1"
    stdin = _Stdin()
    t._popen = SimpleNamespace(pid=1, returncode=None, stdin=stdin, kill=lambda: None)
    t._alive = True
    return t, stdin


async def _answer(t, stdin, *, result=None, error=None):
    await _settle(5)
    frame = stdin.frames[-1]
    reply = {"jsonrpc": "2.0", "id": frame["id"]}
    reply.update({"error": error} if error else {"result": result or {}})
    await t._route_server_message(reply)
    return frame


async def test_codex_steer_sends_turn_steer_with_the_running_turn_id():
    t, stdin = _codex()
    t._turn_open, t._turn_id = True, "U7"
    t._last_input = [{"type": "text", "text": "first"}]
    task = asyncio.create_task(t.steer("also BANANA"))
    frame = await _answer(t, stdin, result={"turnId": "U7"})
    assert await task is True
    assert frame["method"] == "turn/steer"
    assert frame["params"] == {"threadId": "T1", "expectedTurnId": "U7",
                               "input": [{"type": "text", "text": "also BANANA"}]}
    # A model re-pick re-sends the turn's whole input, the steer included.
    assert t._last_input[-1] == {"type": "text", "text": "also BANANA"}
    assert _drain(t) == []  # no turn boundary, no error


async def test_codex_steer_refused_after_the_turn_ended_is_false():
    t, stdin = _codex()
    t._turn_open, t._turn_id = True, "U7"
    task = asyncio.create_task(t.steer("late"))
    await _answer(t, stdin, error={"code": -32600, "message": "no active turn to steer"})
    assert await task is False
    assert _drain(t) == []


async def test_codex_steer_without_an_open_turn_sends_nothing():
    t, stdin = _codex()
    assert await t.steer("x") is False
    t._turn_open, t._turn_id = True, None   # turn/start not answered yet
    assert await t.steer("x") is False
    assert stdin.frames == []


# ---------------------------------------------------------------------------
# Pi (rpc)
# ---------------------------------------------------------------------------


def _pi():
    t = PiRPCTransport()
    t._session_id = "S1"
    stdin = _Stdin()
    t._popen = SimpleNamespace(pid=1, returncode=None, stdin=stdin)
    t._alive = True
    t._begin_turn()
    return t, stdin


async def _pi_answer(t, stdin, data, success=True):
    await _settle(5)
    frame = stdin.frames[-1]
    await t._route_record({"type": "response", "id": frame["id"],
                           "command": frame["type"], "success": success, "data": data})
    return frame


async def test_pi_steer_delivered_in_turn_leaves_nothing_behind():
    t, stdin = _pi()
    task = asyncio.create_task(t.steer("also BANANA"))
    frame = await _pi_answer(t, stdin, {"disposition": "queued"})
    assert await task is True
    assert frame["type"] == "steer" and frame["message"] == "also BANANA"
    await t._route_record({"type": "message_start", "message": {
        "role": "user", "content": [{"type": "text", "text": "also BANANA"}]}})
    await t._route_record({"type": "agent_settled"})
    assert [e.event_type for e in _drain(t)] == ["turn_complete"]
    n = len(stdin.frames)
    assert await t.take_undelivered_steers() == []
    assert len(stdin.frames) == n   # no clear_queue round trip


async def test_pi_steer_left_in_its_queue_is_taken_back_once():
    t, stdin = _pi()
    task = asyncio.create_task(t.steer("say KIWI"))
    await _pi_answer(t, stdin, {"disposition": "queued"})
    assert await task is True
    await t._route_record({"type": "agent_settled"})   # never shown to the model
    take = asyncio.create_task(t.take_undelivered_steers())
    frame = await _pi_answer(t, stdin, {"steering": ["say KIWI"], "followUp": []})
    assert frame["type"] == "clear_queue"
    assert await take == ["say KIWI"]
    assert await t.take_undelivered_steers() == []


async def test_pi_steer_with_no_open_turn_is_false():
    t, stdin = _pi()
    await t._route_record({"type": "agent_settled"})
    assert await t.steer("x") is False
    assert stdin.frames == []


# ---------------------------------------------------------------------------
# SubAgentManager: the busy-branch seam
# ---------------------------------------------------------------------------


class _PM:
    def __init__(self):
        self.turn_closed = None
        self.dispatch_ids: list[str] = []

    def set_turn_closed_callback(self, cb):
        self.turn_closed = cb

    def set_permission_request_callback(self, cb):
        pass

    def set_active_dispatch(self, project_id, handle, dispatch_id, **kw):
        self.dispatch_ids.append(dispatch_id)

    def clear_dispatch(self, *a, **kw):
        pass

    async def stop(self, *a, **kw):
        return None


class _SteerTransport:
    supports_steer = True

    def __init__(self, accept=True):
        self.accept = accept
        self.dispatched: list[str] = []
        self.steered: list[str] = []
        self.undelivered: list[str] = []

    async def dispatch(self, message):
        self.dispatched.append(message)

    async def steer(self, message):
        if not self.accept:
            return False
        self.steered.append(message)
        return True

    async def take_undelivered_steers(self):
        out, self.undelivered = self.undelivered, []
        return out


class _PlainTransport:
    def __init__(self):
        self.dispatched: list[str] = []

    async def dispatch(self, message):
        self.dispatched.append(message)


def _held(text, rows):
    async def persist(row):
        rows.append(dict(row))
    return HeldUserRow(row={"role": "user", "content": text, "nonce": "n-" + text},
                       persist_fn=persist, text=text)


def _manager(transport):
    pm = _PM()
    mgr = SubAgentManager(pm)
    mgr._adapters[make_session_key("p1", "s1")] = {
        "codex": SimpleNamespace(_transport=transport, _broken=False)}
    return mgr, pm


async def _busy(mgr, transport):
    first = await mgr.send("p1", "codex", "first", session_id="s1",
                           dispatch_id="d1", initiator="user_pinned")
    assert first.startswith("Message sent")
    assert transport.dispatched == ["first"]


async def test_user_send_to_a_running_worker_steers_without_a_dispatch():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    held = _held("also BANANA", rows)
    result = await mgr.send("p1", "codex", "also BANANA", session_id="s1",
                            dispatch_id="d2", initiator="user_pinned", held_row=held)
    assert result.startswith("Message steered")
    assert transport.steered == ["also BANANA"]          # no recap/preamble
    assert transport.dispatched == ["first"]
    assert pm.dispatch_ids == ["d1"]                     # no new dispatch id
    assert [r["content"] for r in rows] == ["also BANANA"]  # row written once, now
    assert mgr.queued_position("p1", "s1", "codex", "d2") is None
    assert mgr.was_steered("d2") is True
    assert mgr.was_steered("d2") is False
    assert mgr.list_held_prompts("p1") == []
    # The turn's one end closes the one dispatch; nothing is drained after it.
    await pm.turn_closed("p1", "codex", session_id="s1", cause="success")
    assert transport.dispatched == ["first"]
    assert pm.dispatch_ids == ["d1"]


async def test_refused_steer_falls_back_to_the_queue_and_goes_next():
    transport = _SteerTransport(accept=False)
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    held = _held("late", rows)
    result = await mgr.send("p1", "codex", "late", session_id="s1",
                            dispatch_id="d2", initiator="user_pinned", held_row=held)
    assert "queued" in result
    assert mgr.was_steered("d2") is False
    assert mgr.queued_position("p1", "s1", "codex", "d2") == 1
    assert rows == []                                   # held until it goes out
    [entry] = mgr.list_held_prompts("p1")
    assert entry["steers"] is True
    await pm.turn_closed("p1", "codex", session_id="s1", cause="success")
    assert transport.dispatched == ["first", "late"]
    assert pm.dispatch_ids == ["d1", "d2"]
    assert [r["content"] for r in rows] == ["late"]       # once


async def test_undelivered_steer_is_sent_once_as_the_next_turn():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await mgr.send("p1", "codex", "say KIWI", session_id="s1", dispatch_id="d2",
                   initiator="user_pinned", held_row=_held("say KIWI", rows))
    transport.undelivered = ["say KIWI"]      # the worker kept it past its turn
    await pm.turn_closed("p1", "codex", session_id="s1", cause="success")
    assert len(transport.dispatched) == 2
    assert transport.dispatched[1].endswith("say KIWI")
    assert len(pm.dispatch_ids) == 2 and pm.dispatch_ids[1] != "d2"
    assert [r["content"] for r in rows] == ["say KIWI"]   # no second row
    await pm.turn_closed("p1", "codex", session_id="s1", cause="success")
    assert len(transport.dispatched) == 2


async def test_worker_without_steer_keeps_the_queue_and_stop_and_send_now():
    transport = _PlainTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    result = await mgr.send("p1", "codex", "second", session_id="s1", dispatch_id="d2",
                            initiator="user_pinned", held_row=_held("second", rows))
    assert "queued" in result
    [entry] = mgr.list_held_prompts("p1")
    assert entry["steers"] is False
    assert mgr.worker_steers("p1", "s1", "codex") is False


async def test_manager_dispatch_and_worker_commands_never_steer():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    # The manager's own dispatch needs its own turn end.
    r1 = await mgr.send("p1", "codex", "manager task", session_id="s1",
                        dispatch_id="d2", initiator="management_agent")
    assert "queued" in r1
    # A command must start a prompt.
    rows: list = []
    r2 = await mgr.send("p1", "codex", "/compact", session_id="s1", dispatch_id="d3",
                        initiator="user_pinned", held_row=_held("/compact", rows))
    assert "queued" in r2
    # With others waiting, a message keeps its place behind them.
    r3 = await mgr.send("p1", "codex", "after them", session_id="s1", dispatch_id="d4",
                        initiator="user_pinned", held_row=_held("after them", rows))
    assert "queued" in r3
    assert transport.steered == []


# ---------------------------------------------------------------------------
# Route: the inject response for a steered send
# ---------------------------------------------------------------------------

from unittest.mock import MagicMock  # noqa: E402

from tests.unit.test_spec074_routes import (  # noqa: E402
    _make_project, _make_session, _routes_mod, _session_rows, client,  # noqa: F401
)


def _routes_with_busy_worker(monkeypatch, pid, sid, transport):
    routes = _routes_mod()
    sam = SubAgentManager(_PM())
    sam._adapters[make_session_key(pid, sid)] = {
        "codex": SimpleNamespace(_transport=transport, _broken=False)}
    asyncio.run(sam.send(pid, "codex", "Orbital's task", session_id=sid,
                         dispatch_id="d-orbital"))
    monkeypatch.setattr(routes, "_sub_agent_manager", sam)
    monkeypatch.setattr(routes._agent_manager, "_sub_agent_manager", sam)
    monkeypatch.setattr(routes, "_pinned_consolidation", MagicMock())
    return sam


def test_route_steered_send_is_in_the_chat_with_no_queue_row(client, tmp_path, monkeypatch):
    pid, ws = _make_project(client, tmp_path, "steer")
    sid = _make_session(ws)
    transport = _SteerTransport()
    _routes_with_busy_worker(monkeypatch, pid, sid, transport)
    body = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "also BANANA", "target": "codex", "session_id": sid,
        "nonce": "n-steer"}).json()
    assert body == {"status": "steered", "handle": "codex"}
    rows = [r for r in _session_rows(ws, sid) if r.get("content") == "also BANANA"]
    assert len(rows) == 1 and rows[0]["role"] == "user" and rows[0]["nonce"] == "n-steer"
    assert transport.steered == ["also BANANA"]
    assert [p for p in client.get(f"/api/v2/agents/{pid}/pending").json()["pending"]
            if p["kind"] == "worker"] == []


def test_route_queued_row_of_a_steering_worker_says_so(client, tmp_path, monkeypatch):
    pid, ws = _make_project(client, tmp_path, "steer-q")
    sid = _make_session(ws)
    _routes_with_busy_worker(monkeypatch, pid, sid, _SteerTransport(accept=False))
    body = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "late", "target": "codex", "session_id": sid}).json()
    assert body["status"] == "queued_behind" and body["held"] is True
    assert body["steers"] is True
    (row,) = [p for p in client.get(f"/api/v2/agents/{pid}/pending").json()["pending"]
              if p["kind"] == "worker"]
    assert row["steers"] is True
