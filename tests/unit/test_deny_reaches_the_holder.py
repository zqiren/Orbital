# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Approve and Deny are answered by whoever holds the card.

A session can hold a live built-in agent and a worker at once (Orbital
dispatched the worker, or the user pinned one in a chat Orbital had already
answered). ``AgentManager.deny`` used to accept any id as long as the session
had a handle: denying a worker's card wrote a stray tool result into Orbital's
chat, dropped Orbital's own open card, started an Orbital turn, and never told
the worker, which kept waiting. It now refuses an id it does not hold, as
``approve`` always has, and the route goes on to the worker.

Driven through the real routes, managers, Session and AutonomyInterceptor;
only the built-in loop is a stand-in.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent.prompt_builder import Autonomy
from agent_os.agent.session import Session
from agent_os.agent.transports.sdk_transport import SDKTransport
from agent_os.daemon_v2.autonomy import AutonomyInterceptor
from agent_os.daemon_v2.dispatch_tools import DispatchContext
from agent_os.daemon_v2.models import make_session_key
from tests.unit.test_spec195_user_answers_worker_question import (  # noqa: F401
    _until, env)

WORKER = "claude-code"
OWN_CALL = "call_own"


@pytest.fixture
def builtin(env):  # noqa: F811
    """A live, idle built-in handle in the session the worker runs in."""
    handle = MagicMock()
    handle.session = Session.load(f"{env.ws}/orbital/sessions/{env.sid}.jsonl")
    handle.interceptor = AutonomyInterceptor(
        Autonomy.CHECK_IN, MagicMock(), env.pid, session_id=env.sid)
    handle.task = None
    handle.registry.is_async.return_value = True
    handle.registry.execute_async = AsyncMock(
        return_value=MagicMock(content="ran", meta=None))
    env.am._handles[make_session_key(env.pid, env.sid)] = handle
    yield handle
    env.am._handles.pop(make_session_key(env.pid, env.sid), None)


def _own_card(handle):
    """Orbital's own tool call, paused on its approval card."""
    call = {"id": OWN_CALL, "type": "function",
            "function": {"name": "write", "arguments": "{}"}}
    handle.session.append({"role": "assistant", "content": None,
                           "tool_calls": [call], "source": "management"})
    handle.interceptor.on_intercept(
        {"id": OWN_CALL, "name": "write", "arguments": {}}, [])
    handle.session._paused_for_approval = True
    handle.session.pause()


async def _connector_card(env):  # noqa: F811
    ctx = DispatchContext(env.pid, env.sid, WORKER, can_dispatch=False,
                          connectors=("gmail",))
    wait = asyncio.create_task(env.sam.request_connector_approval(
        ctx, "gmail.send_message", {"to": "a@b.c"}))
    await _until(lambda: env.sam._connector_waits())
    return wait, next(iter(env.sam._connector_waits())), lambda r: r


async def _permission_card(env):  # noqa: F811
    transport = SDKTransport()
    adapter = MagicMock(_transport=transport)
    env.sam._adapters.setdefault(
        make_session_key(env.pid, env.sid), {})[WORKER] = adapter
    wait = asyncio.create_task(transport._handle_permission(
        "Bash", {"command": "ls"}, None))
    await _until(lambda: transport._pending_approvals)
    return (wait, next(iter(transport._pending_approvals)),
            lambda r: r.behavior == "allow")


CARDS = pytest.mark.parametrize("card", [_connector_card, _permission_card])


async def _answer(env, verb, tool_call_id):  # noqa: F811
    body = {"tool_call_id": tool_call_id, "session_id": env.sid}
    if verb == "deny":
        body["reason"] = "no"
    return await env.client.post(f"/api/v2/agents/{env.pid}/{verb}", json=body)


def _tool_rows(env, tool_call_id):  # noqa: F811
    return [r for r in env.rows()
            if r.get("role") == "tool" and r.get("tool_call_id") == tool_call_id]


def _resolved(env, tool_call_id):  # noqa: F811
    return [e["resolution"] for e in env.events
            if e.get("type") == "approval.resolved"
            and e.get("tool_call_id") == tool_call_id]


@CARDS
@pytest.mark.parametrize("verb", ["deny", "approve"])
async def test_a_workers_card_is_answered_to_the_worker(env, builtin, card, verb):  # noqa: F811
    wait, card_id, allowed = await card(env)

    r = await _answer(env, verb, card_id)

    assert r.status_code == 200, r.text
    assert allowed(await asyncio.wait_for(wait, 2)) is (verb == "approve")
    assert _resolved(env, card_id) == ["denied" if verb == "deny" else "approved"]
    # Orbital was not part of it: no row in its chat, no turn.
    assert _tool_rows(env, card_id) == []
    env.am._start_loop.assert_not_awaited()


async def test_a_denied_worker_question_is_cancelled(env, builtin):  # noqa: F811
    worker, qid = await env.ask("user_pinned")
    r = await _answer(env, "deny", qid)
    assert r.status_code == 200, r.text
    await _until(lambda: worker.answers)
    assert worker.answers == [{"outcome": {"outcome": "cancelled"}}]
    assert _tool_rows(env, qid) == []


@CARDS
@pytest.mark.parametrize("verb", ["deny", "approve"])
async def test_a_workers_card_leaves_orbitals_own_card_open(env, builtin, card, verb):  # noqa: F811
    _own_card(builtin)
    wait, card_id, allowed = await card(env)

    r = await _answer(env, verb, card_id)

    assert r.status_code == 200, r.text
    assert allowed(await asyncio.wait_for(wait, 2)) is (verb == "approve")
    pending = env.am.get_pending_approval(env.pid, session_id=env.sid)
    assert pending is not None and pending["tool_call_id"] == OWN_CALL
    env.am._start_loop.assert_not_awaited()


@CARDS
@pytest.mark.parametrize("verb", ["deny", "approve"])
async def test_orbitals_own_card_leaves_the_workers_open(env, builtin, card, verb):  # noqa: F811
    _own_card(builtin)
    wait, card_id, _ = await card(env)

    r = await _answer(env, verb, OWN_CALL)

    assert r.status_code == 200, r.text
    [row] = _tool_rows(env, OWN_CALL)
    assert row["content"] == ("DENIED by user. Reason: no" if verb == "deny" else "ran")
    env.am._start_loop.assert_awaited_once()
    assert not wait.done()
    assert env.sam.get_pending_sub_agent_approval(
        env.pid, session_id=env.sid)["tool_call_id"] == card_id
    wait.cancel()


@pytest.mark.parametrize("verb", ["deny", "approve"])
async def test_a_card_nobody_holds_is_not_found_and_changes_nothing(env, builtin, verb):  # noqa: F811
    _own_card(builtin)
    before = env.rows()

    r = await _answer(env, verb, "gone")

    assert r.status_code == 404
    assert env.rows() == before
    assert _resolved(env, "gone") == []
    assert env.am.get_pending_approval(
        env.pid, session_id=env.sid)["tool_call_id"] == OWN_CALL
    env.am._start_loop.assert_not_awaited()


async def test_denying_orbitals_card_twice_answers_once(env, builtin):  # noqa: F811
    _own_card(builtin)
    assert (await _answer(env, "deny", OWN_CALL)).status_code == 200
    assert (await _answer(env, "deny", OWN_CALL)).status_code == 404
    assert len(_tool_rows(env, OWN_CALL)) == 1
    env.am._start_loop.assert_awaited_once()
