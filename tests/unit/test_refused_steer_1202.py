# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A queue row's "send now" answers honestly when the steer did not happen
(release verification 2026-12-01, area A defect 2).

It used to answer ``{"status": "sent", "sent": true}`` whenever the row was
still waiting, also when the worker refused the steer: the row stayed, nothing
was sent, and the button did nothing however often it was pressed.

Now:

- the turn had just ended (the transport says so, or says nothing): the
  message stays queued and goes out as the next turn, as before; the answer
  is ``{"status": "refused", "sent": false, "queued": true,
  "reason": "turn_ended"}``;
- the transport cannot steer at all while its turn runs (an RPC error, a CLI
  without ``turn/steer``, a steer that raised): send now falls back to the
  stop-and-send every other worker has, and says so
  (``"fallback": "stop_and_send"``);
- a steer that timed out is not known to have failed: it stays queued, never
  stopped (``"reason": "timeout"``);
- a worker command row never steers and the user's turn is not stopped for
  it: it stays queued (``"reason": "not_steerable"``).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agent_os.daemon_v2.agent_manager import AgentManager
from tests.unit.test_worker_steer import (
    _SteerTransport, _answer, _busy, _codex, _manager, _queue, _queued_ids,
)

KEY = ("p1", "s1", "codex")


class _Refusing(_SteerTransport):
    """A transport that refuses every steer and says why."""

    def __init__(self, reason=None, raises=False):
        super().__init__(accept=False)
        self._reason = reason
        self._raises = raises
        self.steer_refusal = None

    async def steer(self, message):
        if self._raises:
            raise RuntimeError("pipe closed")
        self.steer_refusal = self._reason
        return False


def _real_stop(mgr):
    """``stop_for_user`` as the manager's own does for this test's purpose:
    the turn is over and nothing is active for the worker any more."""
    async def stop(project_id, handle, *, session_id=None):
        mgr._prompt_active.discard((project_id, session_id, handle))
        return {}
    mgr.stop_for_user = AsyncMock(side_effect=stop)


# ---------------------------------------------------------------------------
# SubAgentManager.send_queued_now_outcome
# ---------------------------------------------------------------------------


async def test_steered_row_answers_sent_and_steered():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "also BANANA", "d2", rows)
    out = await mgr.send_queued_now_outcome("p1", "s1", "d2")
    assert out == {"status": "sent", "sent": True, "steered": True}
    assert transport.steered == ["also BANANA"]


async def test_row_no_longer_waiting_answers_gone():
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    assert await mgr.send_queued_now_outcome("p1", "s1", "nope") == {
        "status": "gone", "sent": False}
    assert await mgr.send_queued_now("p1", "s1", "nope") is False


async def test_refusal_because_the_turn_ended_is_honest_and_stays_queued():
    for transport in (_SteerTransport(accept=False), _Refusing("no_turn")):
        mgr, pm = _manager(transport)
        await _busy(mgr, transport)
        rows: list = []
        await _queue(mgr, "late", "d2", rows)
        out = await mgr.send_queued_now_outcome("p1", "s1", "d2")
        assert out == {"status": "refused", "sent": False, "queued": True,
                       "reason": "turn_ended"}
        mgr.stop_for_user.assert_not_awaited()
        assert rows == [] and _queued_ids(mgr) == ["d2"]
        # It goes out as the next turn, once, as before.
        await pm.close_turn()
        assert transport.dispatched[1].endswith("late")
        assert [r["content"] for r in rows] == ["late"]
        assert "steered_into" not in (rows[0].get("_meta") or {})


async def test_steer_timeout_stays_queued_and_is_never_stopped():
    transport = _Refusing("timeout")
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "slow", "d2", rows)
    out = await mgr.send_queued_now_outcome("p1", "s1", "d2")
    assert out == {"status": "refused", "sent": False, "queued": True,
                   "reason": "timeout"}
    mgr.stop_for_user.assert_not_awaited()
    assert _queued_ids(mgr) == ["d2"]


async def _assert_falls_back(transport, text="please"):
    mgr, pm = _manager(transport)
    _real_stop(mgr)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "other", "d2", rows)
    await _queue(mgr, text, "d3", rows)
    out = await mgr.send_queued_now_outcome("p1", "s1", "d3")
    assert out == {"status": "sent", "sent": True, "fallback": "stop_and_send"}
    mgr.stop_for_user.assert_awaited_once()
    # This one went out first, as its own dispatch; the other waits behind it.
    assert transport.dispatched[1].endswith(text)
    assert pm.dispatch_ids == ["d1", "d3"]
    assert [r["content"] for r in rows] == [text]
    assert "steered_into" not in (rows[0].get("_meta") or {})
    assert _queued_ids(mgr) == ["d2"]
    return mgr


async def test_transport_that_cannot_steer_falls_back_to_stop_and_send():
    await _assert_falls_back(_Refusing("failed"))


async def test_steer_that_raises_falls_back_to_stop_and_send():
    await _assert_falls_back(_Refusing(raises=True))


async def test_worker_command_row_behind_the_users_turn_says_it_waits():
    """A command must start a prompt of its own: it never steers, and the
    user's turn is not stopped for it (test_worker_steer pins that). The
    answer says so instead of claiming it was sent."""
    transport = _SteerTransport()
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "/compact", "d2", rows)
    out = await mgr.send_queued_now_outcome("p1", "s1", "d2")
    assert out == {"status": "refused", "sent": False, "queued": True,
                   "reason": "not_steerable"}
    mgr.stop_for_user.assert_not_awaited()
    assert transport.steered == [] and _queued_ids(mgr) == ["d2"]
    await pm.close_turn()
    assert transport.dispatched[1] == "/compact"


async def test_bool_form_is_unchanged_for_its_callers():
    transport = _SteerTransport(accept=False)
    mgr, pm = _manager(transport)
    await _busy(mgr, transport)
    await _queue(mgr, "late", "d2", [])
    assert await mgr.send_queued_now("p1", "s1", "d2") is True   # still waiting


# ---------------------------------------------------------------------------
# AgentManager.send_queued_now (the route's answer)
# ---------------------------------------------------------------------------


async def _route_answer(sub):
    return await AgentManager.send_queued_now(
        SimpleNamespace(_sub_agent_manager=sub), "p1", "s1", dispatch_id="d2")


async def test_route_answer_is_the_outcome():
    for outcome in (
        {"status": "refused", "sent": False, "queued": True, "reason": "turn_ended"},
        {"status": "sent", "sent": True, "fallback": "stop_and_send"},
        {"status": "sent", "sent": True, "steered": True},
        {"status": "gone", "sent": False},
    ):
        sub = SimpleNamespace(send_queued_now_outcome=AsyncMock(return_value=outcome))
        assert await _route_answer(sub) == outcome


async def test_route_answer_with_a_manager_that_only_has_the_bool_form():
    assert await _route_answer(SimpleNamespace(
        send_queued_now=AsyncMock(return_value=True))) == {"status": "sent", "sent": True}
    assert await _route_answer(SimpleNamespace(
        send_queued_now=AsyncMock(return_value=False))) == {"status": "gone", "sent": False}
    assert await _route_answer(SimpleNamespace()) == {"status": "gone", "sent": False}


# ---------------------------------------------------------------------------
# Codex: why a steer was refused
# ---------------------------------------------------------------------------


async def test_codex_says_no_turn_when_nothing_is_running():
    t, stdin = _codex()
    assert await t.steer("x") is False
    assert t.steer_refusal == "no_turn"
    assert stdin.frames == []


async def test_codex_says_no_turn_when_codex_reports_the_turn_over():
    t, stdin = _codex()
    t._turn_open, t._turn_id = True, "U7"
    task = asyncio.create_task(t.steer("late"))
    await _answer(t, stdin, error={"code": -32600, "message": "no active turn to steer"})
    assert await task is False
    assert t.steer_refusal == "no_turn"


async def test_codex_says_failed_when_the_cli_has_no_turn_steer():
    t, stdin = _codex()
    t._turn_open, t._turn_id = True, "U7"
    task = asyncio.create_task(t.steer("x"))
    await _answer(t, stdin, error={"code": -32601, "message": "Method not found: turn/steer"})
    assert await task is False
    assert t.steer_refusal == "failed"


async def test_codex_says_timeout_when_no_answer_came(monkeypatch):
    t, stdin = _codex()
    monkeypatch.setattr(type(t), "STEER_TIMEOUT_S", 0.05)
    t._turn_open, t._turn_id = True, "U7"
    assert await t.steer("x") is False
    assert t.steer_refusal == "timeout"


async def test_codex_accepted_steer_clears_the_reason():
    t, stdin = _codex()
    assert await t.steer("x") is False and t.steer_refusal == "no_turn"
    t._turn_open, t._turn_id = True, "U7"
    task = asyncio.create_task(t.steer("also"))
    await _answer(t, stdin, result={"turnId": "U7"})
    assert await task is True
    assert t.steer_refusal is None


# ---------------------------------------------------------------------------
# A stop that raises must not lose the queue (live 2026-12-02, Windows: the
# process-tree reap raised psutil.AccessDenied; send-now answered 500 and
# every queued message of that worker vanished with no row and no marker)
# ---------------------------------------------------------------------------


async def test_stop_that_raises_does_not_lose_the_queued_messages():
    transport = _Refusing("failed")
    mgr, pm = _manager(transport)

    async def stop(project_id, handle, *, session_id=None):
        mgr._prompt_active.discard((project_id, session_id, handle))
        raise PermissionError("psutil.AccessDenied (pid=1)")
    mgr.stop_for_user = AsyncMock(side_effect=stop)
    await _busy(mgr, transport)
    rows: list = []
    await _queue(mgr, "other", "d2", rows)
    await _queue(mgr, "please", "d3", rows)
    out = await mgr.send_queued_now_outcome("p1", "s1", "d3")
    assert out == {"status": "sent", "sent": True, "fallback": "stop_and_send"}
    assert transport.dispatched[1].endswith("please")       # sent, this one first
    assert [r["content"] for r in rows] == ["please"]
    assert _queued_ids(mgr) == ["d2"]                        # the other still waits
