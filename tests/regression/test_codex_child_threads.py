# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Codex's own sub-agents do not end, or speak for, the worker's turn.

``spawn_agent`` runs each child as another thread on the same app-server
connection, and the app-server sends that thread's notifications too, each
with the child's ``threadId``. Live run 2026-12-27 13:32 UTC (codex 0.157.1):
the first child's ``turn/completed`` closed the turn, its last message became
the answer, and the worker's own report never reached the user.
"""

import asyncio
import json

import pytest

from agent_os.agent.transports.codex_transport import CodexTransport

PARENT, CHILD = "T-parent", "T-child"


def _line(method: str, thread: str, **params) -> bytes:
    return (json.dumps({"jsonrpc": "2.0", "method": method,
                        "params": {"threadId": thread, **params}}) + "\n").encode()


def _turn(method: str, thread: str, turn_id: str, status: str) -> bytes:
    return _line(method, thread, turn={"id": turn_id, "status": status})


def _item(thread: str, turn_id: str, item: dict, method: str = "item/completed") -> bytes:
    return _line(method, thread, turnId=turn_id, item=item)


def _usage(thread: str, turn_id: str, tokens_in: int, tokens_out: int) -> bytes:
    last = {"totalTokens": tokens_in + tokens_out, "inputTokens": tokens_in,
            "cachedInputTokens": 0, "outputTokens": tokens_out,
            "reasoningOutputTokens": 0}
    return _line("thread/tokenUsage/updated", thread, turnId=turn_id, tokenUsage={
        "last": last, "total": last, "modelContextWindow": 258400})


def _activity(kind: str, item_id: str) -> dict:
    """The parent thread's own item about a child (its shape in that run)."""
    return {"type": "subAgentActivity", "id": item_id, "kind": kind,
            "agentThreadId": CHILD, "agentPath": "/root/reverse_list"}


CHILD_STREAM = [
    _turn("turn/started", CHILD, "U-child", "inProgress"),
    _line("item/reasoning/summaryTextDelta", CHILD, turnId="U-child", itemId="r1",
          delta="child thinking"),
    _line("turn/plan/updated", CHILD, turnId="U-child",
          plan=[{"step": "child step", "status": "inProgress"}]),
    _item(CHILD, "U-child", {"type": "commandExecution", "id": "c1",
                             "command": "pytest d.py", "status": "completed",
                             "exitCode": 0, "aggregatedOutput": "1 passed"}),
    _line("item/agentMessage/delta", CHILD, turnId="U-child", itemId="m1", delta="half a chi"),
    _line("error", CHILD, turnId="U-child", willRetry=True,
          error={"message": "child stream dropped"}),
    _item(CHILD, "U-child", {"type": "agentMessage", "id": "m2",
                             "text": "Created d.py", "phase": "final_answer"}),
    _usage(CHILD, "U-child", 700, 70),
]


class _Process:
    pid, returncode, stdin = 4242, None, None

    def __init__(self):
        self.stdout = asyncio.StreamReader()

    def kill(self):
        pass


async def _run(lines: list[bytes], workspace="") -> tuple[CodexTransport, list]:
    """The lines through the real read loop, inside one open turn."""
    t = CodexTransport()
    t._thread_id, t._effective_model, t._workspace = PARENT, "gpt-6-astra", str(workspace)
    t._popen, t._alive = _Process(), True
    t._begin_turn()
    for line in lines:
        t._popen.stdout.feed_data(line)
    reading = asyncio.create_task(t._read_loop())
    await asyncio.sleep(0.05)
    t._stopping = True  # the test's own end of stream is not a dead worker
    reading.cancel()
    await asyncio.gather(reading, return_exceptions=True)
    events = []
    while not t._event_queue.empty():
        events.append(t._event_queue.get_nowait())
    return t, events


START = _turn("turn/started", PARENT, "U-parent", "inProgress")
CHILD_END = _turn("turn/completed", CHILD, "U-child", "completed")


@pytest.mark.asyncio
async def test_only_the_workers_own_turn_end_closes_the_turn(tmp_path):
    t, events = await _run([
        START, *CHILD_STREAM, CHILD_END,
        _item(PARENT, "U-parent", {"type": "agentMessage", "id": "m9",
                                   "text": "All three files pass.", "phase": "final_answer"}),
        _turn("turn/completed", PARENT, "U-parent", "completed"),
    ], tmp_path)
    assert [(e.event_type, e.raw_text) for e in events[:-1]] == [
        ("message", "All three files pass.")]
    assert events[-1].event_type == "turn_complete"
    assert events[-1].data["cause"] == "success"
    assert t._final_texts == ["All three files pass."]
    assert t.record_cut == "U-parent"


@pytest.mark.asyncio
async def test_turn_stays_open_and_stoppable_when_a_child_finishes(tmp_path):
    """Stop interrupts, and steer addresses, the worker's own turn id."""
    t, events = await _run([START, *CHILD_STREAM, CHILD_END], tmp_path)
    assert events == []
    assert t._turn_open and not t._turn_done.is_set()
    assert t._turn_id == "U-parent"


@pytest.mark.asyncio
async def test_a_childs_tokens_are_ledgered_once_beside_the_workers(tmp_path):
    t, _ = await _run([
        START, _usage(PARENT, "U-parent", 1000, 100), *CHILD_STREAM, CHILD_END, CHILD_END,
        _turn("turn/completed", PARENT, "U-parent", "completed"),
    ], tmp_path)
    from agent_os.budget.ledger import ledger_path
    with open(ledger_path(str(tmp_path)), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert [(r["session_id"], r["uncached_input"], r["output"]) for r in rows] == [
        (PARENT, 700, 70), (PARENT, 1000, 100)]
    # The context gauge is the worker's own window, not the child's.
    assert t.reported_context == (258400, 1100)


@pytest.mark.asyncio
@pytest.mark.parametrize("method,params,event_type", [
    ("item/commandExecution/requestApproval",
     {"itemId": "c1", "command": "rm x", "availableDecisions": ["accept", "decline"]},
     "permission_request"),
    ("item/fileChange/requestApproval", {"itemId": "f1", "reason": "outside"},
     "permission_request"),
    ("item/tool/requestUserInput",
     {"itemId": "q1", "questions": [{"id": "q", "question": "Which?"}]},
     "interaction_required"),
])
async def test_a_childs_ask_still_reaches_the_user(method, params, event_type):
    """A child waiting on an ask nobody sees would hang the turn."""
    ask = (json.dumps({"jsonrpc": "2.0", "id": 7, "method": method, "params": {
        "threadId": CHILD, "turnId": "U-child", **params}}) + "\n").encode()
    t, events = await _run([START, _turn("turn/started", CHILD, "U-child", "inProgress"), ask])
    assert [e.event_type for e in events] == [event_type]
    sent = []

    async def capture(msg):
        sent.append(msg)
    t._send_raw = capture
    if event_type == "permission_request":
        await t.respond_to_permission(events[0].data["request_id"], True)
        assert sent == [{"jsonrpc": "2.0", "id": 7, "result": {"decision": "accept"}}]
    else:
        await t.respond_to_interaction(events[0].data["interaction_id"], text="this one")
        assert sent[0]["id"] == 7 and "result" in sent[0]


@pytest.mark.asyncio
async def test_a_child_is_one_agent_row_of_the_worker():
    """One row per child, opened by ``started``, finished by ``completed``."""
    _, events = await _run([
        START,
        _item(PARENT, "U-parent", _activity("started", "call_1"), "item/started"),
        _item(PARENT, "U-parent", _activity("started", "call_1")),
        *CHILD_STREAM, CHILD_END,
        _item(PARENT, "U-parent", _activity("completed", "subagent-completed-U-child")),
    ])
    assert {(e.event_type, e.data["tool_name"], e.data["tool_id"]) for e in events} == {
        ("tool_use", "Agent", CHILD)}
    assert events[0].data["tool_input"] == {"description": "reverse_list"}
    assert ["result" in e.data for e in events] == [False, False, True]
