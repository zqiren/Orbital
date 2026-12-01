# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Claude Code steering: a steer whose echo is not recognised must not leave
the worker busy for ever (release verification 2026-12-01, area A defect 1).

The transport holds a turn's result while a steered message has not been
echoed back (``--replay-user-messages``): the CLI runs that message as its
next turn, and that turn's result ends the dispatch. Two ways the echo could
fail to be recognised left every later result held, with no way out but Stop:

- the echo carries its text as a list of content blocks, not a string;
- the echo never arrives.

Now the echo is matched by uuid whatever its content shape, and the hold is
bounded: the next result with no echo in between ends the dispatch, and so
does ``STEER_ECHO_TIMEOUT_S`` of silence after a held result. The happy path
(echo arrives, the result after it ends the dispatch) is unchanged.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from agent_os.agent.transports.sdk_transport import HAS_SDK, SDKTransport
from tests.unit.test_worker_steer import (
    _assistant, _drain, _result, _sdk, _sdk_stop, _settle, _turn_completes,
    _user_echo,
)

pytestmark = pytest.mark.skipif(not HAS_SDK, reason="claude-agent-sdk not installed")


def _block_echo(text, uuid):
    from claude_agent_sdk.types import TextBlock, UserMessage
    return UserMessage(content=[TextBlock(text=text)], uuid=uuid)


def _ends(events):
    return [(e.data["origin"], e.data["cause"]) for e in _turn_completes(events)]


async def test_absorbed_steer_echoed_as_content_blocks_ends_the_dispatch_once(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("run sleep four times", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        steer_uuid = client.writes[-1]["uuid"]
        client.feed(_user_echo("run sleep four times", "p-1"),
                    _block_echo("also BANANA", steer_uuid),
                    _assistant("DONE BANANA"), _result())
        await _settle()
        events = _drain(t)
        # The echo is ours: no transcript value, whatever its shape.
        assert [e.raw_text for e in events if e.event_type == "message"] == ["DONE BANANA"]
        assert _ends(events) == [("dispatch", "success")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


async def test_unabsorbed_steer_echoed_as_content_blocks_ends_after_its_turn(tmp_path):
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("write an essay", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        steer_uuid = client.writes[-1]["uuid"]
        client.feed(_user_echo("write an essay", "p-1"), _assistant("the essay"), _result())
        await _settle()
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        client.feed(_block_echo("also BANANA", steer_uuid), _assistant("BANANA"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
        assert t.dispatch_pending is False
    finally:
        await _sdk_stop(t)


async def test_steer_never_echoed_ends_with_the_next_result(tmp_path, caplog):
    """The CLI ran the steered message as its next turn but echoed nothing:
    that turn's result ends the dispatch (it used to be held too)."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("task", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        client.feed(_user_echo("task", "p-1"), _assistant("done"), _result())
        await _settle()
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        with caplog.at_level(logging.WARNING, logger="agent_os.agent.transports.sdk_transport"):
            client.feed(_assistant("BANANA"), _result())
            await _settle()
        events = _drain(t)
        assert [e.raw_text for e in events if e.event_type == "message"] == ["BANANA"]
        assert _ends(events) == [("dispatch", "success")]
        assert t.dispatch_pending is False
        assert any("echo" in r.getMessage() for r in caplog.records)
        # Later turns are the worker's own again.
        client.feed(_assistant("own turn"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("self", "success")]
    finally:
        await _sdk_stop(t)


async def test_steer_never_echoed_and_silence_ends_after_the_timeout(tmp_path, monkeypatch, caplog):
    """Nothing follows the held result: the hold is released after
    ``STEER_ECHO_TIMEOUT_S`` with the held result's own cause."""
    monkeypatch.setattr(SDKTransport, "STEER_ECHO_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("task", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        with caplog.at_level(logging.WARNING, logger="agent_os.agent.transports.sdk_transport"):
            client.feed(_user_echo("task", "p-1"), _assistant("done"), _result(is_error=True))
            await _settle()
            assert _ends(_drain(t)) == [] and t.dispatch_pending is True
            await asyncio.sleep(0.2)
        assert _ends(_drain(t)) == [("dispatch", "error")]
        assert t.dispatch_pending is False
        assert any("echo" in r.getMessage() for r in caplog.records)
        # Once only: nothing fires again later.
        await asyncio.sleep(0.15)
        assert _ends(_drain(t)) == []
    finally:
        await _sdk_stop(t)


async def test_activity_during_the_hold_restarts_the_timeout(tmp_path, monkeypatch):
    """The CLI is visibly running the next turn (no echo): silence is counted
    from its last message, and its result ends the dispatch."""
    monkeypatch.setattr(SDKTransport, "STEER_ECHO_TIMEOUT_S", 0.2)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("task", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        client.feed(_user_echo("task", "p-1"), _assistant("done"), _result())
        await _settle()
        for _ in range(3):
            await asyncio.sleep(0.12)
            client.feed(_assistant("working"))
            await _settle()
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True   # 0.36 s in
        client.feed(_result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


def _init():
    from claude_agent_sdk.types import SystemMessage
    return SystemMessage(subtype="init", data={"type": "system", "subtype": "init"})


async def test_init_after_the_held_result_stops_the_clock(tmp_path, monkeypatch):
    """Live shape (Claude Code 2.1.303, 2026-12-02): the CLI opens the steered
    message's turn with ``init`` milliseconds after the held result, and
    echoes the message only with that turn's first output, which a long
    think can delay past any timeout. The turn is known to be running, so
    only its result ends the dispatch."""
    monkeypatch.setattr(SDKTransport, "STEER_ECHO_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("write an essay", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        steer_uuid = client.writes[-1]["uuid"]
        client.feed(_user_echo("write an essay", "p-1"), _assistant("the essay"), _result(),
                    _init())
        await _settle()
        await asyncio.sleep(0.2)                    # a long think: no echo yet
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        client.feed(_user_echo("also BANANA", steer_uuid), _assistant("BANANA"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


async def test_init_then_a_result_with_no_echo_still_ends_the_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(SDKTransport, "STEER_ECHO_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("task", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        client.feed(_user_echo("task", "p-1"), _assistant("done"), _result(), _init())
        await _settle()
        await asyncio.sleep(0.2)
        assert t.dispatch_pending is True
        client.feed(_assistant("BANANA"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


async def test_echo_during_the_hold_cancels_the_timeout(tmp_path, monkeypatch):
    """Happy path: the echo arrived, so the steered turn may take as long as
    it takes; only its result ends the dispatch."""
    monkeypatch.setattr(SDKTransport, "STEER_ECHO_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("write an essay", prompt_uuid="p-1")
        assert await t.steer("also BANANA") is True
        steer_uuid = client.writes[-1]["uuid"]
        client.feed(_user_echo("write an essay", "p-1"), _assistant("the essay"), _result(),
                    _user_echo("also BANANA", steer_uuid))
        await _settle()
        await asyncio.sleep(0.2)
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        client.feed(_assistant("BANANA"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


async def test_two_unabsorbed_steers_each_echoed_end_after_the_last(tmp_path):
    """Happy path kept: each steered message runs as a turn of its own; a
    result with an echo since the last held one is held again."""
    t, client = await _sdk(tmp_path)
    try:
        await t.dispatch("write an essay", prompt_uuid="p-1")
        assert await t.steer("also A") is True
        a = client.writes[-1]["uuid"]
        assert await t.steer("also B") is True
        b = client.writes[-1]["uuid"]
        client.feed(_user_echo("write an essay", "p-1"), _assistant("the essay"), _result(),
                    _user_echo("also A", a), _assistant("A"), _result())
        await _settle()
        assert _ends(_drain(t)) == [] and t.dispatch_pending is True
        client.feed(_user_echo("also B", b), _assistant("B"), _result())
        await _settle()
        assert _ends(_drain(t)) == [("dispatch", "success")]
    finally:
        await _sdk_stop(t)


async def test_stop_during_the_hold_ends_once_as_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(SDKTransport, "STEER_ECHO_TIMEOUT_S", 0.05)
    t, client = await _sdk(tmp_path)
    await t.dispatch("task", prompt_uuid="p-1")
    assert await t.steer("also BANANA") is True
    client.feed(_user_echo("task", "p-1"), _assistant("done"), _result())
    await _settle()
    assert t.dispatch_pending is True
    await _sdk_stop(t)
    await asyncio.sleep(0.2)                       # the timeout must not fire after it
    assert _ends(_drain(t)) == [("dispatch", "stopped")]
    assert t.dispatch_pending is False
