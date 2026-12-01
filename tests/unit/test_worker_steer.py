# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Steering: a user's message to a worker that is running waits in the queue
first, shown as a row above the composer (owner, 2026-12-01: "queue first
and then ... user can choose to send directly to steer it"). The row's "send
now" puts it into the live turn, without stopping it, for the three
transports whose protocol takes one (Claude Code, Codex, Pi), and only when
that turn is the user's own. Every wire shape here was observed live on
2026-11-26 (``~/orbital-wt/run/1126-steer/PROBES.txt``):

- Claude Code (``--replay-user-messages``): a second ``query()`` mid-turn is
  echoed back (same uuid) when the model takes it. Absorbed: echo before the
  turn's one result. Not absorbed (no tool step left): result, then the CLI
  runs it as its own next turn (echo, second result).
- Codex: ``turn/steer {threadId, expectedTurnId, input}`` -> ``{turnId}``;
  after the turn: error -32600 "no active turn to steer".
- Pi: ``steer`` -> ``{disposition: "queued"}``, delivered as a user
  ``message_start``; a steer after ``agent_settled`` is accepted and left in
  pi's queue with no turn to take it.

Invariants: a plain send to a busy worker queues; a steered message starts no
dispatch (no new dispatch id, one turn end per dispatch), carries no recap,
writes its chat row once at the moment it went in, stamped with the dispatch
it went into (``_meta.steered_into``); a refusal leaves it queued (sent as the
next turn), never dropped, never sent twice.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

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
# SubAgentManager: queue first, "send now" steers
# ---------------------------------------------------------------------------


class _PM:
    """ProcessManager's dispatch FIFO, enough for the manager's seams."""

    def __init__(self):
        self.turn_closed = None
        self.dispatch_ids: list[str] = []
        self.active: dict[tuple, list[str]] = {}

    def set_turn_closed_callback(self, cb):
        self.turn_closed = cb

    def set_permission_request_callback(self, cb):
        pass

    def set_active_dispatch(self, project_id, handle, dispatch_id, *, session_id=None):
        self.dispatch_ids.append(dispatch_id)
        self.active.setdefault((project_id, session_id, handle), []).append(dispatch_id)

    def current_dispatch(self, project_id, handle, *, session_id=None):
        ids = self.active.get((project_id, session_id, handle))
        return ids[0] if ids else None

    def clear_dispatch(self, *a, **kw):
        pass

    async def stop(self, *a, **kw):
        return None

    async def close_turn(self, project_id="p1", handle="codex", session_id="s1"):
        """A boundary: pop the turn's id, then tell the manager."""
        ids = self.active.get((project_id, session_id, handle))
        if ids:
            ids.pop(0)
        await self.turn_closed(project_id, handle, session_id=session_id, cause="success")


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
    mgr._ws_manager = MagicMock()
    mgr.stop_for_user = AsyncMock(return_value={})
    return mgr, pm


async def _busy(mgr, transport, *, initiator="user_pinned", daemon_turn=False,
                message="first"):
    first = await mgr.send("p1", "codex", message, session_id="s1",
                           dispatch_id="d1", initiator=initiator,
                           daemon_turn=daemon_turn)
    assert first.startswith("Message sent")
    assert transport.dispatched == [message]


async def _queue(mgr, text, dispatch_id, rows):
    result = await mgr.send("p1", "codex", text, session_id="s1",
                            dispatch_id=dispatch_id, initiator="user_pinned",
                            held_row=_held(text, rows))
    assert "queued" in result
    return result


def _queued_ids(mgr):
    return [p.dispatch_id for p in mgr._prompt_queues.get(("p1", "s1", "codex"), ())]


def _dispatched_events(mgr):
    return [c.args[1] for c in mgr._ws_manager.broadcast.call_args_list
            if c.args[1].get("type") == "sub_agent.dispatched"]


async def test_plain_send_to_a_busy_steering_worker_queues_first():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "also BANANA", "d2", rows)
    assert transport.steered == []                       # not into the turn
    assert rows == []                                    # no bubble yet
    assert mgr.queued_position("p1", "s1", "codex", "d2") == 1
    [entry] = mgr.list_held_prompts("p1")
    assert entry["dispatch_id"] == "d2"
    assert entry["steers"] is True                       # its send-now steers
    assert mgr.steers_now("p1", "s1", "codex") is True
    # Left alone, it goes out when the turn ends, through the existing flow.
    await pm.close_turn()
    assert transport.dispatched[0] == "first" and transport.dispatched[1].endswith("also BANANA")
    assert pm.dispatch_ids == ["d1", "d2"]
    assert [r["content"] for r in rows] == ["also BANANA"]
    assert "steered_into" not in (rows[0].get("_meta") or {})


async def test_send_now_steers_into_the_users_turn_without_stopping_it():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "also BANANA", "d2", rows)
    assert await mgr.send_queued_now("p1", "s1", "d2") is True
    mgr.stop_for_user.assert_not_awaited()               # the turn keeps running
    assert transport.steered == ["also BANANA"]          # no recap/preamble
    assert transport.dispatched == ["first"]
    assert pm.dispatch_ids == ["d1"]                     # no new dispatch id
    assert [r["content"] for r in rows] == ["also BANANA"]  # row written once, now
    assert rows[0]["_meta"]["steered_into"] == "d1"      # the turn it went into
    assert mgr.queued_position("p1", "s1", "codex", "d2") is None
    assert mgr.list_held_prompts("p1") == []
    # Every open chat draws its bubble and drops its row (the dispatched event).
    [event] = _dispatched_events(mgr)
    assert event["dispatch_id"] == "d2" and event["steered"] is True
    assert "initiator" not in event                      # opens no card
    # The turn's one end closes the one dispatch; nothing is drained after it.
    await pm.close_turn()
    assert transport.dispatched == ["first"]
    assert pm.dispatch_ids == ["d1"]
    assert await mgr.send_queued_now("p1", "s1", "d2") is False   # gone


async def test_refused_steer_stays_queued_and_goes_next_with_no_stop():
    transport = _SteerTransport(accept=False)
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "late", "d2", rows)
    assert await mgr.send_queued_now("p1", "s1", "d2") is True
    mgr.stop_for_user.assert_not_awaited()
    assert rows == []                                   # held until it goes out
    assert _queued_ids(mgr) == ["d2"]
    assert _dispatched_events(mgr) == []
    await pm.close_turn()
    assert transport.dispatched[1].endswith("late")
    assert pm.dispatch_ids == ["d1", "d2"]
    assert [r["content"] for r in rows] == ["late"]       # once


async def test_send_now_on_one_of_several_rows_steers_that_one_only():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "one", "d2", rows)
    await _queue(mgr, "two", "d3", rows)
    await _queue(mgr, "three", "d4", rows)
    assert await mgr.send_queued_now("p1", "s1", "d3") is True
    assert transport.steered == ["two"]
    assert _queued_ids(mgr) == ["d2", "d4"]              # the others keep order
    assert [r["content"] for r in rows] == ["two"]
    await pm.close_turn()
    assert transport.dispatched[1].endswith("one")
    await pm.close_turn()
    assert transport.dispatched[2].endswith("three")
    assert [r["content"] for r in rows] == ["two", "one", "three"]


async def test_undelivered_steer_is_sent_once_as_the_next_turn():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "say KIWI", "d2", rows)
    assert await mgr.send_queued_now("p1", "s1", "d2") is True
    transport.undelivered = ["say KIWI"]      # the worker kept it past its turn
    await pm.close_turn()
    assert len(transport.dispatched) == 2
    assert transport.dispatched[1].endswith("say KIWI")
    assert len(pm.dispatch_ids) == 2 and pm.dispatch_ids[1] != "d2"
    assert [r["content"] for r in rows] == ["say KIWI"]   # no second row
    await pm.close_turn()
    assert len(transport.dispatched) == 2


@pytest.mark.parametrize("busy", [
    {"initiator": "management_agent"},                      # Orbital's task
    {"initiator": "worker:claude-code"},                    # another worker's
    {"initiator": "user_pinned", "daemon_turn": True},      # memory record turn
    {"initiator": "user_pinned", "message": "/compact"},    # a worker command
])
async def test_a_turn_the_user_did_not_start_takes_no_steer(busy):
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport, **busy)
    rows: list = []
    await _queue(mgr, "mine", "d2", rows)
    [entry] = mgr.list_held_prompts("p1")
    assert entry["steers"] is False                     # row says stop-and-send
    assert mgr.steers_now("p1", "s1", "codex") is False
    # Its send-now is the one every other worker has: stop, then send.
    assert await mgr.send_queued_now("p1", "s1", "d2") is True
    assert transport.steered == []
    mgr.stop_for_user.assert_awaited_once()


async def test_worker_without_steer_keeps_stop_and_send_now():
    transport = _PlainTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "second", "d2", rows)
    [entry] = mgr.list_held_prompts("p1")
    assert entry["steers"] is False
    assert mgr.worker_steers("p1", "s1", "codex") is False
    assert await mgr.send_queued_now("p1", "s1", "d2") is True
    mgr.stop_for_user.assert_awaited_once()


async def test_manager_dispatch_and_worker_commands_never_steer():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    # The manager's own dispatch needs its own turn end (and is no row).
    r1 = await mgr.send("p1", "codex", "manager task", session_id="s1",
                        dispatch_id="d2", initiator="management_agent")
    assert "queued" in r1
    # A command must start a prompt: its send-now leaves it queued.
    rows: list = []
    await _queue(mgr, "/compact", "d3", rows)
    assert await mgr.send_queued_now("p1", "s1", "d3") is True
    assert transport.steered == []
    mgr.stop_for_user.assert_not_awaited()
    assert _queued_ids(mgr) == ["d2", "d3"]


# ---------------------------------------------------------------------------
# Route: inject queues, send-now steers
# ---------------------------------------------------------------------------

from tests.unit.test_spec074_routes import (  # noqa: E402
    _make_project, _make_session, _routes_mod, _session_rows, client,  # noqa: F401
)


def _routes_with_busy_worker(monkeypatch, pid, sid, transport, *,
                             initiator="management_agent"):
    routes = _routes_mod()
    sam = SubAgentManager(_PM())
    sam._adapters[make_session_key(pid, sid)] = {
        "codex": SimpleNamespace(_transport=transport, _broken=False)}
    asyncio.run(sam.send(pid, "codex", "the running task", session_id=sid,
                         dispatch_id="d-running", initiator=initiator))
    monkeypatch.setattr(routes, "_sub_agent_manager", sam)
    monkeypatch.setattr(routes._agent_manager, "_sub_agent_manager", sam)
    monkeypatch.setattr(routes, "_pinned_consolidation", MagicMock())
    return sam


def _worker_pending(client, pid):
    return [p for p in client.get(f"/api/v2/agents/{pid}/pending").json()["pending"]
            if p["kind"] == "worker"]


def test_route_send_to_a_busy_steering_worker_is_a_queue_row(client, tmp_path, monkeypatch):
    pid, ws = _make_project(client, tmp_path, "steer")
    sid = _make_session(ws)
    transport = _SteerTransport()
    _routes_with_busy_worker(monkeypatch, pid, sid, transport, initiator="user_pinned")
    body = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "also BANANA", "target": "codex", "session_id": sid,
        "nonce": "n-steer"}).json()
    assert body["status"] == "queued_behind" and body["held"] is True
    assert body["steers"] is True
    assert transport.steered == []
    assert [r for r in _session_rows(ws, sid) if r.get("content") == "also BANANA"] == []
    (row,) = _worker_pending(client, pid)
    assert row["steers"] is True
    # The row's send-now: into the running turn, the row written once.
    res = client.post(f"/api/v2/agents/{pid}/pending/send-now", json={
        "session_id": sid, "dispatch_id": body["dispatch_id"]}).json()
    assert res["sent"] is True
    assert transport.steered == ["also BANANA"]
    rows = [r for r in _session_rows(ws, sid) if r.get("content") == "also BANANA"]
    assert len(rows) == 1 and rows[0]["role"] == "user" and rows[0]["nonce"] == "n-steer"
    assert rows[0]["_meta"]["steered_into"] == "d-running"
    assert _worker_pending(client, pid) == []


def test_route_queued_row_behind_orbitals_task_does_not_steer(client, tmp_path, monkeypatch):
    pid, ws = _make_project(client, tmp_path, "steer-q")
    sid = _make_session(ws)
    _routes_with_busy_worker(monkeypatch, pid, sid, _SteerTransport())
    body = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "late", "target": "codex", "session_id": sid}).json()
    assert body["status"] == "queued_behind" and body["held"] is True
    assert "steers" not in body
    (row,) = _worker_pending(client, pid)
    assert row["steers"] is False
