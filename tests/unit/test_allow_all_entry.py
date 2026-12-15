"""Orbital's own "Allow all" pill entry (2026-12-09 follow-up).

An ACP agent whose own mode list has no never-ask mode (Antigravity: Default /
Accept edits / Plan), or that has no mode list at all but still sends
permission requests (Cursor, CodeBuddy), gets one extra pill entry at the
bottom, in Orbital's words: "Allow all". It is the ONLY state in which
Orbital answers the agent's permission requests ("allow once"); while it is
selected the agent stays in its own default mode. Picking one of the agent's
own modes means exactly what it means in the agent: every request reaches
the user's card. An agent without a list gets "Ask" (its own asking) and
"Allow all". Agents with a never-ask mode of their own get no extra entry.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
from agent_os.agents import permission_modes as pm
from agent_os.agents.permission_modes import ALLOW_ALL, ASK, parse_spec

FIXTURE = Path(__file__).parents[1] / "fixtures" / "dummy_acp_sdk_agent.py"
NEVER_ASK = parse_spec({"option": "approvals", "unattended": "yolo", "risky": "yolo",
                        "factory": "ask"})
NO_NEVER_ASK = parse_spec({"option": "approvals", "factory": "ask"})


def _registry():
    import agent_os.agents as pkg
    from agent_os.agents.registry import AgentRegistry
    reg = AgentRegistry()
    reg.load_directory(os.path.join(os.path.dirname(pkg.__file__), "manifests"))
    return reg


AGY_SEEN = {"modes": [{"id": "default", "name": "Default"},
                      {"id": "accept-edits", "name": "Accept edits"},
                      {"id": "plan", "name": "Plan"}],
            "fresh_mode": "default"}


# ---------------------------------------------------------------------------
# The pill before a worker runs (settings entry)
# ---------------------------------------------------------------------------

class TestPillEntry:
    def test_agent_without_a_never_ask_mode_gets_allow_all_last_and_starts_on_it(self):
        agy = pm.pill_entry(_registry().get("antigravity"), remembered=AGY_SEEN)
        assert [m["id"] for m in agy["modes"]] == ["default", "accept-edits", "plan", ALLOW_ALL]
        assert agy["modes"][-1] == {"id": ALLOW_ALL, "name": "Allow all", "risky": True}
        assert agy["default"] == ALLOW_ALL

    def test_the_users_pick_of_an_own_mode_wins(self):
        agy = pm.pill_entry(_registry().get("antigravity"), user_default="default",
                            remembered=AGY_SEEN)
        assert agy["default"] == "default"

    def test_the_agents_own_saved_default_wins_over_allow_all(self):
        agy = pm.pill_entry(_registry().get("antigravity"),
                            remembered={**AGY_SEEN, "fresh_mode": "accept-edits"})
        assert agy["default"] == "accept-edits"

    def test_agent_with_no_mode_list_gets_ask_and_allow_all(self):
        for slug in ("cursor", "codebuddy"):
            entry = pm.pill_entry(_registry().get(slug))
            assert entry == {"modes": [{"id": ASK, "name": "Ask"},
                                       {"id": ALLOW_ALL, "name": "Allow all", "risky": True}],
                             "default": ALLOW_ALL}, slug
        assert pm.pill_entry(_registry().get("cursor"), user_default=ASK)["default"] == ASK

    def test_agents_with_their_own_never_ask_mode_get_no_extra_entry(self):
        reg = _registry()
        seen = {"modes": [{"id": "off", "name": "Manual"}, {"id": "auto", "name": "Assisted"},
                          {"id": "on", "name": "Allow All"}], "fresh_mode": "off"}
        copilot = pm.pill_entry(reg.get("copilot-cli"), remembered=seen)
        assert [m["id"] for m in copilot["modes"]] == ["off", "auto", "on"]
        claude = pm.pill_entry(reg.get("claude-code"))
        assert ALLOW_ALL not in [m["id"] for m in claude["modes"]]

    def test_an_agent_that_never_asks_and_has_no_modes_shows_no_pill(self):
        assert pm.pill_entry(_registry().get("pi")) is None

    def test_an_acp_list_not_seen_yet_still_shows_no_pill(self):
        assert pm.pill_entry(_registry().get("antigravity")) is None


# ---------------------------------------------------------------------------
# Upgrade: a saved "ask" lands on the agent's own asking mode
# ---------------------------------------------------------------------------

class TestUpgrade:
    def _store(self, tmp_path, data):
        from agent_os.daemon_v2.sub_agent_config_store import SubAgentConfigStore
        path = tmp_path / "sub_agent_config.json"
        path.write_text(json.dumps(data))
        return SubAgentConfigStore(str(path)), path

    def test_saved_ask_lands_on_the_agents_default_or_ask(self, tmp_path):
        store, _ = self._store(tmp_path, {
            "antigravity": {"permission-mode": "ask"},
            "cursor": {"permission-mode": "ask", "model": "auto"},
            "codebuddy": {"permission-mode": "auto"},
        })
        assert store.migrate_retired_permission_modes(_registry().get)
        assert store.get_mode("antigravity") == "default"
        assert store.get_mode("cursor") == ASK
        assert store.all()["cursor"]["model"] == "auto"
        # auto (what ran before) or nothing saved: no pick, so Allow all.
        assert store.get_mode("codebuddy") is None
        for slug in ("antigravity", "cursor", "codebuddy"):
            assert "permission-mode" not in store.all().get(slug, {})

    def test_an_older_build_reads_the_new_values(self, tmp_path):
        """v0.27.0 reads ``permission-mode`` only; ``mode`` is a key it skips
        (no schema row), so the new values never reach its argv."""
        store, path = self._store(tmp_path, {})
        store.set_mode("antigravity", ALLOW_ALL)
        store.set_mode("cursor", ASK)
        raw = json.loads(path.read_text())
        assert raw == {"antigravity": {"mode": ALLOW_ALL}, "cursor": {"mode": ASK}}


# ---------------------------------------------------------------------------
# The transport: Orbital answers only under Allow all
# ---------------------------------------------------------------------------

async def _start(tmp_path, monkeypatch=None, approvals=None, **kwargs) -> ACPSDKTransport:
    if monkeypatch is not None and approvals is not None:
        monkeypatch.setenv("DUMMY_APPROVALS", approvals)
    transport = ACPSDKTransport(**kwargs)
    await transport.start(sys.executable, [str(FIXTURE)], str(tmp_path))
    while not transport._event_queue.empty():
        transport._event_queue.get_nowait()
    return transport


async def _next(transport, event_type):
    while True:
        event = await asyncio.wait_for(transport._event_queue.get(), timeout=5)
        if event.event_type == event_type:
            return event


async def _asks(transport) -> bool:
    """True when a permission request reached the card (then answered)."""
    while not transport._event_queue.empty():
        transport._event_queue.get_nowait()
    await transport.dispatch("permission")
    while True:
        event = await asyncio.wait_for(transport._event_queue.get(), timeout=5)
        if event.event_type == "permission_request":
            await transport.respond_to_permission(event.data["request_id"], True)
            await _next(transport, "turn_complete")
            return True
        if event.event_type == "turn_complete":
            return False


async def _native(transport) -> str:
    reply = await transport.send("hello")
    return reply.rsplit("approvals=", 1)[1]


@pytest.mark.asyncio
async def test_no_pick_is_allow_all_in_the_agents_own_default(tmp_path):
    t = await _start(tmp_path, mode_spec=NO_NEVER_ASK)
    try:
        assert t.permission_mode == ALLOW_ALL
        assert await _native(t) == "ask"
        assert await _asks(t) is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_an_own_mode_means_what_it_means_in_the_agent(tmp_path):
    t = await _start(tmp_path, permission_mode="ask", mode_spec=NO_NEVER_ASK)
    try:
        assert t.permission_mode == "ask"
        assert await _asks(t) is True
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_the_agents_own_saved_default_asks(tmp_path, monkeypatch):
    t = await _start(tmp_path, monkeypatch, approvals="edits", mode_spec=NO_NEVER_ASK)
    try:
        assert t.permission_mode == "edits"
        assert await _asks(t) is True
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_switching_to_an_own_mode_and_back(tmp_path):
    t = await _start(tmp_path, mode_spec=NO_NEVER_ASK)
    try:
        assert await t.set_permission_mode("edits") is True
        assert t.permission_mode == "edits"
        assert await _native(t) == "edits"
        assert await _asks(t) is True
        assert await t.set_permission_mode(ALLOW_ALL) is True
        assert t.permission_mode == ALLOW_ALL
        # Back in the agent's own default, and silent again.
        assert await _native(t) == "ask"
        assert await _asks(t) is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_a_picked_allow_all_on_a_session_left_in_another_mode(tmp_path, monkeypatch):
    """The conversation's pick is Allow all but the agent opens in another
    mode: Orbital answers and keeps the agent's own default."""
    t = await _start(tmp_path, monkeypatch, approvals="edits", permission_mode=ALLOW_ALL,
                     mode_spec=NO_NEVER_ASK)
    try:
        assert t.permission_mode == ALLOW_ALL
        assert await _asks(t) is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_the_agent_moving_its_own_mode_under_allow_all_keeps_allow_all(tmp_path):
    t = await _start(tmp_path, mode_spec=NO_NEVER_ASK)
    seen = []
    t.set_mode_sink(seen.append)
    try:
        await t.send("leave-yolo")          # the agent announces a config change
        assert t.permission_mode == ALLOW_ALL
        assert seen == []
        assert await _asks(t) is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_agent_without_a_list_asks_under_ask_and_is_silent_under_allow_all(tmp_path):
    t = await _start(tmp_path, permission_mode=ASK)
    try:
        assert t.permission_mode == ASK
        assert await _asks(t) is True
        assert await t.set_permission_mode(ALLOW_ALL) is True
        assert t.permission_mode == ALLOW_ALL
        assert await _asks(t) is False
        assert await t.set_permission_mode(ASK) is True
        assert await _asks(t) is True
        assert await t.set_permission_mode("plan") is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_agent_without_a_list_and_no_pick_is_allow_all(tmp_path):
    t = await _start(tmp_path)
    try:
        assert t.permission_mode == ALLOW_ALL
        assert await _asks(t) is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_an_agent_with_its_own_never_ask_mode_has_no_allow_all(tmp_path):
    t = await _start(tmp_path, permission_mode="ask", mode_spec=NEVER_ASK)
    try:
        assert await t.set_permission_mode(ALLOW_ALL) is False
        assert t.permission_mode == "ask"
        assert await _asks(t) is True
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_a_stale_allow_all_pick_on_an_agent_that_gained_a_never_ask_mode(tmp_path):
    t = await _start(tmp_path, permission_mode=ALLOW_ALL, mode_spec=NEVER_ASK)
    try:
        assert t.permission_mode == "yolo"
    finally:
        await t.stop()


# ---------------------------------------------------------------------------
# Fix 2: Orbital's whole tool server (connectors included) never asks twice
# ---------------------------------------------------------------------------

def _opts():
    from acp.schema import PermissionOption
    return [PermissionOption(option_id="allow-once", name="Allow", kind="allow_once"),
            PermissionOption(option_id="reject-once", name="Reject", kind="reject_once")]


@pytest.mark.asyncio
@pytest.mark.parametrize("title", [
    "mcp__orbital__github__create_issue",
    "orbital/github__create_issue",
    "orbital: linear__save_issue",
    "mcp__orbital__dispatch",
    "orbital/read_session",
    "mcp__orbital__trigger",
    "orbital/trigger",
    "orbital: trigger",
])
async def test_a_connector_tool_from_orbitals_server_needs_no_agent_prompt(title):
    from acp.schema import ToolCallUpdate
    t = ACPSDKTransport(permission_mode="ask", mode_spec=NEVER_ASK)
    call = ToolCallUpdate(tool_call_id="c", title=title, kind="other", raw_input={"title": "x"})
    res = await asyncio.wait_for(t.request_permission("s", call, _opts()), 2)
    assert res.outcome.option_id == "allow-once"


@pytest.mark.asyncio
@pytest.mark.parametrize("title,kind", [
    ("orbital/notes__draft.md", "edit"),       # a file path, not a tool
    ("orbital/PROJECT_STATE.md", "read"),
    ("github__create_issue", "other"),           # no server prefix: someone else's
    ("mcp__orbitalx__thing", "other"),
])
async def test_other_tools_still_reach_the_card(title, kind):
    from acp.schema import ToolCallUpdate
    t = ACPSDKTransport(permission_mode="ask", mode_spec=NEVER_ASK)
    call = ToolCallUpdate(tool_call_id="c", title=title, kind=kind)
    task = asyncio.create_task(t.request_permission("s", call, _opts()))
    event = await _next(t, "permission_request")
    await t.respond_to_permission(event.data["request_id"], False)
    await task


@pytest.mark.asyncio
async def test_claude_code_allows_orbitals_whole_server_natively(monkeypatch):
    from unittest.mock import AsyncMock, patch
    from agent_os.agent.transports.sdk_transport import SDKTransport
    monkeypatch.setattr(pm, "claude_saved_default", lambda workspace: None)
    t = SDKTransport(permission_mode="default",
                     mode_spec=parse_spec({"modes": [{"id": "default", "name": "Manual"}]}),
                     dispatch_mcp={"url": "http://x/mcp", "token": "t", "connectors": True})
    with patch("agent_os.agent.transports.sdk_transport.ClaudeSDKClient") as client, \
            patch("agent_os.agent.transports.sdk_transport.ClaudeAgentOptions") as options:
        client.return_value.connect = AsyncMock()
        client.return_value.get_server_info = AsyncMock(return_value={})
        await t.start("claude", [], "/tmp/ws-none")
    allowed = options.call_args[1]["allowed_tools"]
    assert pm.ORBITAL_SERVER_RULE == "mcp__orbital"
    assert pm.ORBITAL_SERVER_RULE in allowed


def test_codex_approves_orbitals_server_natively():
    from agent_os.agent.transports import codex_transport
    src = Path(codex_transport.__file__).read_text()
    assert 'mcp_servers.orbital.default_tools_approval_mode="approve"' in src


@pytest.mark.asyncio
async def test_copilot_names_the_server_on_the_tool_call_not_on_the_request():
    """Live 2026-12-09 (GitHub Copilot CLI, Manual): the tool call opens as
    "orbital-list_sessions", then its permission request is titled bare
    "list_sessions". The request belongs to the call it names by id, so the
    server comes from the call's own title."""
    from acp.schema import ToolCallStart, ToolCallUpdate
    t = ACPSDKTransport(permission_mode="ask", mode_spec=NEVER_ASK)
    for call_id, title in (("call-1", "orbital-list_sessions"),
                           ("call-2", "orbital-github__create_issue"),
                           ("call-4", "orbital-trigger")):
        t._session_update_to_event(ToolCallStart(
            session_update="tool_call", tool_call_id=call_id, title=title, kind="other",
            status="pending"))
        bare = title.split("-", 1)[1]
        res = await asyncio.wait_for(t.request_permission(
            "s", ToolCallUpdate(tool_call_id=call_id, title=bare, raw_input={"limit": 20}),
            _opts()), 2)
        assert res.outcome.option_id == "allow-once"
    # A bare name on a call that was never opened as Orbital's still asks.
    task = asyncio.create_task(t.request_permission(
        "s", ToolCallUpdate(tool_call_id="call-3", title="list_sessions"), _opts()))
    event = await _next(t, "permission_request")
    await t.respond_to_permission(event.data["request_id"], False)
    await task
