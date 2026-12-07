# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 207: a sub-agent reply that completes is a counted turn.

Only the management loop counted ``turns``; Claude Code / Codex replies
counted tokens only, and agents on ACP or Pi counted nothing at all, so an
install that only used them never reached ``first_turn``. Every structured
transport's ``turn_complete`` crosses ``ProcessManager.consume()``, so one
``subagent_turn`` spool event there covers them all:

- ``success`` counts and latches ``first_turn`` / ``first_session``;
- ``error`` / ``interrupted`` count as failed and latch nothing;
- ``stopped`` (the user stopped it) is not a reply and emits nothing;
- a telemetry failure never touches the turn's lifecycle routing.

ACP and Pi hand their own token counts on ``turn_complete`` as
``usage = {"in", "out"}``; the rollup publishes them per allowlisted agent
slug and never in ``tokens_by_provider`` (no provider, no cost).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from acp.schema import PromptResponse, Usage

from agent_os import telemetry
from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
from agent_os.agent.transports.pi_rpc_transport import PiRPCTransport
from agent_os.daemon_v2.process_manager import ProcessManager
from agent_os.telemetry.identity import InstallIdentity
from agent_os.telemetry.rollup import build_ping
from agent_os.telemetry.spool import Spool

DAY = "2026-12-07"


# ---------------------------------------------------------------------------
# consume() harness (same shape as test_process_manager_turn_boundary.py)
# ---------------------------------------------------------------------------

class _Chunk:
    def __init__(self, text, chunk_type, metadata=None):
        self.text = text
        self.chunk_type = chunk_type
        self.timestamp = "2026-12-07T10:00:00+00:00"
        self.metadata = metadata or {}


class _Adapter:
    def __init__(self, script):
        self._script = script
        self._transport = None

    async def read_stream(self):
        for c in self._script:
            yield c


class _Transcript:
    def __init__(self):
        self.entries = []
        self.filepath = "/tmp/_pm_subagent_turn_test.jsonl"

    def append(self, entry):
        self.entries.append(entry)


class _Lifecycle:
    def __init__(self):
        self.completed, self.errors, self.interrupted, self.continued = [], [], [], []

    async def on_completed(self, p, h, summary, transcript_path, *, session_id=None):
        self.completed.append(summary)

    async def on_error(self, *a, **k):
        self.errors.append(a)

    async def on_turn_interrupted(self, *a, **k):
        self.interrupted.append(a)

    async def on_continued(self, *a, **k):
        self.continued.append(k)

    async def on_thread_update(self, *a, **k):
        pass


class _WS:
    def broadcast(self, *a, **k):
        pass


class _Activity:
    def on_message(self, *a, **k):
        pass


def _done(cause, **meta):
    return _Chunk("", "turn_complete", {"cause": cause, "session_id": "s1", **meta})


async def _run(handle, script):
    lifecycle = _Lifecycle()
    pm = ProcessManager(_WS(), _Activity(), lifecycle)
    tx = _Transcript()
    await pm.start("proj", handle, _Adapter(script), transcript=tx, session_id="sess")
    await pm._tasks[pm._key("proj", "sess", handle)]
    return lifecycle, tx


@pytest.fixture
def tel(tmp_path):
    telemetry.reset_for_tests()
    telemetry.configure(tmp_path, is_enabled=lambda: True)

    class _Tel:
        def rows(self, event="subagent_turn"):
            path = tmp_path / "telemetry" / "events.jsonl"
            if not path.exists():
                return []
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            return [r for r in rows if r["event"] == event]

        def milestones(self):
            return InstallIdentity(tmp_path).milestones

    yield _Tel()
    telemetry.reset_for_tests()


# Each transport family: ACP (dsh), Pi, Claude Code (SDK), Codex.
HANDLES = ["dsh", "pi", "claude-code", "codex"]


@pytest.mark.parametrize("handle", HANDLES)
def test_success_counts_one_turn_and_latches_first_turn(tel, handle):
    lifecycle, _ = asyncio.run(_run(handle, [
        _Chunk("done", "response"), _done("success")]))

    rows = tel.rows()
    assert [(r["agent"], r["cause"]) for r in rows] == [(handle, "success")]
    # Counts and the handle only — no session id, model or text rides along.
    assert set(rows[0]) == {"event", "ts", "agent", "cause"}
    assert tel.milestones().get("first_turn") is True
    assert tel.milestones().get("first_session") is True
    assert lifecycle.completed == ["done"]


@pytest.mark.parametrize("handle", HANDLES)
def test_error_counts_failed_and_does_not_latch(tel, handle):
    lifecycle, _ = asyncio.run(_run(handle, [
        _Chunk("boom", "error"), _done("error")]))

    assert [(r["agent"], r["cause"]) for r in tel.rows()] == [(handle, "error")]
    assert not tel.milestones().get("first_turn")
    assert len(lifecycle.errors) == 1


def test_interrupted_counts_failed_and_does_not_latch(tel):
    asyncio.run(_run("codex", [_done("interrupted")]))
    assert [r["cause"] for r in tel.rows()] == ["interrupted"]
    assert not tel.milestones().get("first_turn")


def test_stopped_emits_nothing(tel):
    _, tx = asyncio.run(_run("dsh", [_Chunk("partial", "response"), _done("stopped")]))
    assert tel.rows() == []
    assert not tel.milestones().get("first_turn")
    # The boundary row is still written (stopped keeps its marker pairing).
    assert [e["chunk_type"] for e in tx.entries] == ["response", "turn_complete"]


def test_missing_cause_counts_as_the_error_consume_routes_it_as(tel):
    lifecycle, _ = asyncio.run(_run("pi", [
        _Chunk("", "turn_complete", {"session_id": "s1"})]))
    assert [r["cause"] for r in tel.rows()] == ["error"]
    assert len(lifecycle.errors) == 1


def test_self_initiated_turn_counts_as_usual(tel):
    lifecycle, _ = asyncio.run(_run("claude-code", [
        _Chunk("bg done", "response"), _done("success", origin="self")]))
    assert [r["cause"] for r in tel.rows()] == ["success"]
    assert tel.milestones().get("first_turn") is True
    assert len(lifecycle.continued) == 1


def test_usage_rides_on_the_event_when_the_transport_reports_it(tel):
    asyncio.run(_run("pi", [
        _done("success", usage={"in": 4836, "out": 246}),
        _done("success"),
    ]))
    rows = tel.rows()
    assert rows[0]["usage"] == {"in": 4836, "out": 246}
    assert "usage" not in rows[1]


def test_malformed_usage_is_dropped_not_forwarded(tel):
    asyncio.run(_run("dsh", [
        _done("success", usage={"in": "lots", "out": 3, "model": "secret"}),
        _done("success", usage="nonsense"),
    ]))
    rows = tel.rows()
    assert "usage" not in rows[0]
    assert "usage" not in rows[1]


def test_usage_never_reaches_the_transcript(tel):
    _, tx = asyncio.run(_run("pi", [
        _Chunk("hi", "response"), _done("success", usage={"in": 10, "out": 2})]))
    assert all("usage" not in e for e in tx.entries)


def test_telemetry_failure_never_breaks_lifecycle_routing(tel, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("spool exploded")

    monkeypatch.setattr(telemetry, "emit", boom)
    monkeypatch.setattr(telemetry, "latch", boom)
    lifecycle, tx = asyncio.run(_run("dsh", [
        _Chunk("turn one", "response"), _done("success"),
        _Chunk("turn two", "response"), _done("error"),
    ]))
    assert lifecycle.completed == ["turn one"]
    assert len(lifecycle.errors) == 1
    assert [e["chunk_type"] for e in tx.entries].count("turn_complete") == 2


def test_disabled_telemetry_records_nothing(tmp_path):
    telemetry.reset_for_tests()
    telemetry.configure(tmp_path, is_enabled=lambda: False)
    try:
        asyncio.run(_run("dsh", [_done("success")]))
        assert not (tmp_path / "telemetry" / "events.jsonl").exists()
        assert not InstallIdentity(tmp_path).milestones.get("first_turn")
    finally:
        telemetry.reset_for_tests()


# ---------------------------------------------------------------------------
# Rollup
# ---------------------------------------------------------------------------

def _ping(tmp_path, rows):
    path = tmp_path / "telemetry" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamped = [{"ts": f"{DAY}T10:00:00+00:00", **r} for r in rows]
    path.write_text("".join(json.dumps(r) + "\n" for r in stamped), encoding="utf-8")
    return build_ping(InstallIdentity(tmp_path), Spool(tmp_path), DAY,
                      version="0.27.0", os_name="darwin")


def test_rollup_counts_ok_and_failed_per_agent(tmp_path):
    c = _ping(tmp_path, [
        {"event": "subagent_turn", "agent": "dsh", "cause": "success"},
        {"event": "subagent_turn", "agent": "dsh", "cause": "success"},
        {"event": "subagent_turn", "agent": "pi", "cause": "error"},
        {"event": "subagent_turn", "agent": "codex", "cause": "interrupted"},
        {"event": "subagent_turn", "agent": "codex", "cause": "success"},
    ])["counters"]
    assert c["subagent_turns"] == 3
    assert c["subagent_turns_failed"] == 2
    assert c["subagent_turns_by_agent"] == {
        "dsh": {"ok": 2, "failed": 0},
        "pi": {"ok": 0, "failed": 1},
        "codex": {"ok": 1, "failed": 1},
    }
    # ``turns`` keeps its meaning: the management loop only.
    assert c["turns"] == 0


def test_rollup_ignores_causes_outside_the_enum(tmp_path):
    c = _ping(tmp_path, [
        {"event": "subagent_turn", "agent": "dsh", "cause": "stopped"},
        {"event": "subagent_turn", "agent": "dsh", "cause": "whatever"},
    ])["counters"]
    assert c["subagent_turns"] == 0
    assert c["subagent_turns_failed"] == 0
    assert c["subagent_turns_by_agent"] == {}


def test_rollup_buckets_unknown_handles_and_never_sends_them(tmp_path):
    ping = _ping(tmp_path, [
        {"event": "subagent_turn", "agent": "my-secret-helper", "cause": "success",
         "usage": {"in": 5, "out": 1}},
        {"event": "subagent_turn", "agent": "worker:abc-1", "cause": "error"},
        {"event": "subagent_turn", "cause": "success"},
    ])
    c = ping["counters"]
    assert c["subagent_turns_by_agent"] == {
        "other": {"ok": 2, "failed": 0},
        "native": {"ok": 0, "failed": 1},
    }
    assert c["subagent_tokens_by_agent"] == {"other": {"in": 5, "out": 1}}
    blob = json.dumps(ping)
    assert "my-secret-helper" not in blob
    assert "worker:abc-1" not in blob


def test_claude_code_turn_is_not_double_counted(tmp_path):
    """The ledger's ``turn_completed`` (source ``subagent:claude-code``) keeps
    counting tokens under the provider; the turn itself is counted once, by
    ``subagent_turn``; ``turns`` stays the management loop's."""
    c = _ping(tmp_path, [
        {"event": "turn_completed", "provider": "anthropic",
         "source": "subagent:claude-code", "uncached_input": 10,
         "cache_read": 90, "cache_write": 0, "output": 7},
        {"event": "subagent_turn", "agent": "claude-code", "cause": "success"},
    ])["counters"]
    assert c["turns"] == 0
    assert c["subagent_turns"] == 1
    assert c["subagent_turns_by_agent"] == {"claude-code": {"ok": 1, "failed": 0}}
    assert c["tokens_by_provider"] == {"anthropic": {"in": 100, "out": 7}}
    # Claude Code's tokens live in tokens_by_provider only.
    assert c["subagent_tokens_by_agent"] == {}


def test_rollup_sums_reported_tokens_per_agent_and_skips_absent(tmp_path):
    c = _ping(tmp_path, [
        {"event": "subagent_turn", "agent": "pi", "cause": "success",
         "usage": {"in": 4836, "out": 246}},
        {"event": "subagent_turn", "agent": "pi", "cause": "error",
         "usage": {"in": 100, "out": 0}},
        {"event": "subagent_turn", "agent": "pi", "cause": "success"},
        {"event": "subagent_turn", "agent": "dsh", "cause": "success"},
        {"event": "subagent_turn", "agent": "kimi-code", "cause": "success",
         "usage": {"in": -5, "out": "x"}},
    ])["counters"]
    assert c["subagent_tokens_by_agent"] == {
        "pi": {"in": 4936, "out": 246},
        "kimi-code": {"in": 0, "out": 0},
    }
    # Sub-agent tokens never enter the provider series.
    assert c["tokens_by_provider"] == {}


def test_rollup_does_not_cap_a_long_turn_at_a_million_tokens(tmp_path):
    c = _ping(tmp_path, [
        {"event": "subagent_turn", "agent": "pi", "cause": "success",
         "usage": {"in": 3_500_000, "out": 20_000}},
    ])["counters"]
    assert c["subagent_tokens_by_agent"]["pi"] == {"in": 3_500_000, "out": 20_000}


def test_empty_day_has_zeroed_subagent_turn_fields(tmp_path):
    c = _ping(tmp_path, [])["counters"]
    assert c["subagent_turns"] == 0
    assert c["subagent_turns_failed"] == 0
    assert c["subagent_turns_by_agent"] == {}
    assert c["subagent_tokens_by_agent"] == {}


def test_end_to_end_consume_to_rollup(tel, tmp_path):
    """Spec §4 case 2: an install that only ever used an ACP agent is
    activated and its replies counted."""
    asyncio.run(_run("dsh", [
        _done("success", usage={"in": 1200, "out": 80}),
        _done("error"),
        _done("stopped"),
    ]))
    ping = build_ping(InstallIdentity(tmp_path), Spool(tmp_path),
                      tel.rows()[0]["ts"][:10], version="0.27.0", os_name="darwin")
    c = ping["counters"]
    assert ping["milestones"]["first_turn"] is True
    assert c["subagent_turns"] == 1
    assert c["subagent_turns_failed"] == 1
    assert c["subagent_turns_by_agent"] == {"dsh": {"ok": 1, "failed": 1}}
    assert c["subagent_tokens_by_agent"] == {"dsh": {"in": 1200, "out": 80}}
    assert c["turns"] == 0


# ---------------------------------------------------------------------------
# ACP: PromptResponse.usage → turn_complete data["usage"]
# ---------------------------------------------------------------------------

async def _acp_turn(response):
    transport = ACPSDKTransport()
    transport._session_id = "session-1"
    transport._connection = AsyncMock()
    transport._connection.prompt.return_value = response
    await transport._run_prompt("hello")
    events = []
    while not transport._event_queue.empty():
        events.append(transport._event_queue.get_nowait())
    return [e for e in events if e.event_type == "turn_complete"][-1]


@pytest.mark.asyncio
async def test_acp_disjoint_cache_fields_fold_into_in():
    # Anthropic-shaped: input excludes the cache, total is the sum of all.
    boundary = await _acp_turn(PromptResponse(
        stop_reason="end_turn",
        usage=Usage(input_tokens=12, output_tokens=40, cached_read_tokens=900,
                    cached_write_tokens=100, total_tokens=1052)))
    assert boundary.data["cause"] == "success"
    assert boundary.data["usage"] == {"in": 1012, "out": 40}


@pytest.mark.asyncio
async def test_acp_cache_already_inside_input_is_not_counted_twice():
    # OpenAI/Gemini-shaped: input already includes the cached part, so the
    # agent's own total is input + output; adding the cache would overcount.
    boundary = await _acp_turn(PromptResponse(
        stop_reason="end_turn",
        usage=Usage(input_tokens=1000, output_tokens=50, cached_read_tokens=800,
                    total_tokens=1050)))
    assert boundary.data["usage"] == {"in": 1000, "out": 50}


@pytest.mark.asyncio
async def test_acp_without_usage_has_no_usage_key():
    boundary = await _acp_turn(PromptResponse(stop_reason="end_turn"))
    assert boundary.data["cause"] == "success"
    assert "usage" not in boundary.data


@pytest.mark.asyncio
async def test_acp_weird_usage_object_never_fails_the_turn():
    class _Odd:
        stop_reason = "end_turn"
        usage = object()

    boundary = await _acp_turn(_Odd())
    assert boundary.data["cause"] == "success"
    assert "usage" not in boundary.data


# ---------------------------------------------------------------------------
# Pi: assistant message_end usage, summed over the turn
# ---------------------------------------------------------------------------

def _pi():
    t = PiRPCTransport()
    t._session_id = "S1"
    t._model = "opencode-go/deepseek-v4-flash"
    t._session_file = "/tmp/pi-sessions/S1.jsonl"
    t._begin_turn()
    return t


def _assistant_end(usage=None, stop="stop", text="ok"):
    message = {"role": "assistant", "content": [{"type": "text", "text": text}],
               "stopReason": stop}
    if usage is not None:
        message["usage"] = usage
    return {"type": "message_end", "message": message}


def _pi_boundary(t):
    events = []
    while not t._event_queue.empty():
        events.append(t._event_queue.get_nowait())
    return [e for e in events if e.event_type == "turn_complete"][-1]


@pytest.mark.asyncio
async def test_pi_sums_assistant_usage_over_the_turn():
    # Field names as observed in a real pi session file (pi 1.5.0):
    # input/output/cacheRead/cacheWrite are disjoint; totalTokens is their sum
    # and ``reasoning`` is already inside ``output``.
    t = _pi()
    await t._route_record(_assistant_end(
        {"input": 4224, "output": 101, "cacheRead": 256, "cacheWrite": 0,
         "reasoning": 44, "totalTokens": 4581,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}},
        stop="toolUse"))
    await t._route_record({"type": "message_end",
                           "message": {"role": "toolResult", "content": [],
                                       "usage": {"input": 999, "output": 999}}})
    await t._route_record(_assistant_end(
        {"input": 257, "output": 145, "cacheRead": 4352, "cacheWrite": 10,
         "reasoning": 88, "totalTokens": 4764}))
    await t._route_record({"type": "agent_settled"})
    boundary = _pi_boundary(t)
    assert boundary.data["cause"] == "success"
    assert boundary.data["usage"] == {"in": 4224 + 256 + 257 + 4352 + 10,
                                      "out": 101 + 145}


@pytest.mark.asyncio
async def test_pi_turn_without_usage_has_no_usage_key():
    t = _pi()
    await t._route_record(_assistant_end())
    await t._route_record({"type": "agent_settled"})
    assert "usage" not in _pi_boundary(t).data


@pytest.mark.asyncio
async def test_pi_usage_resets_between_turns():
    t = _pi()
    await t._route_record(_assistant_end({"input": 10, "output": 2}))
    await t._route_record({"type": "agent_settled"})
    assert _pi_boundary(t).data["usage"] == {"in": 10, "out": 2}
    t._begin_turn()
    await t._route_record(_assistant_end())
    await t._route_record({"type": "agent_settled"})
    assert "usage" not in _pi_boundary(t).data


@pytest.mark.asyncio
async def test_pi_error_turn_still_carries_the_tokens_it_spent():
    t = _pi()
    await t._route_record(_assistant_end(
        {"input": 30, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        stop="error", text=""))
    await t._route_record({"type": "agent_settled"})
    boundary = _pi_boundary(t)
    assert boundary.data["cause"] == "error"
    assert boundary.data["usage"] == {"in": 30, "out": 0}


@pytest.mark.asyncio
async def test_pi_malformed_usage_is_ignored():
    t = _pi()
    await t._route_record(_assistant_end({"input": "many", "output": None}))
    await t._route_record(_assistant_end("not a dict"))
    await t._route_record({"type": "agent_settled"})
    boundary = _pi_boundary(t)
    assert boundary.data["cause"] == "success"
    assert "usage" not in boundary.data


def test_docs_publish_the_four_new_fields():
    doc = (Path(__file__).resolve().parents[2] / "docs" / "TELEMETRY.md").read_text(
        encoding="utf-8")
    for field in ("subagent_turns", "subagent_turns_failed",
                  "subagent_turns_by_agent", "subagent_tokens_by_agent"):
        assert f"`counters.{field}`" in doc
