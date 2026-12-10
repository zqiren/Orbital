"""ACP workers run on the agent's own permission mode (2026-12-09).

The mode is the agent's own session config option (Kimi's ``mode``, Copilot's
``allow_all``, MiniMax's ``permissionMode``), set with the same
``session/set_config_option`` path the model uses. Starting mode: the user's
pick, else what the agent reports when that is not its factory mode (the user
set it up so), else the agent's never-ask mode. An agent whose own list has no
never-ask mode (Antigravity), or no list, also has Orbital's "Allow all",
the only state Orbital answers permission requests in ("allow once");
everything else reaches the card.
Orbital's own MCP tools are allowed for the seat-holder in every mode.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
from agent_os.agents.permission_modes import ALLOW_ALL, parse_spec

FIXTURE = Path(__file__).parents[1] / "fixtures" / "dummy_acp_sdk_agent.py"
NEVER_ASK = parse_spec({"option": "approvals", "unattended": "yolo", "risky": "yolo",
                        "factory": "ask"})
NO_NEVER_ASK = parse_spec({"option": "approvals", "factory": "ask"})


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


async def _approvals(transport) -> str:
    reply = await transport.send("hello")
    return reply.rsplit("approvals=", 1)[1]


@pytest.mark.asyncio
async def test_no_pick_starts_on_the_never_ask_mode(tmp_path):
    t = await _start(tmp_path, mode_spec=NEVER_ASK)
    try:
        assert t.permission_mode == "yolo"
        assert await _approvals(t) == "yolo"
        assert [m["id"] for m in t.advertised_modes] == ["ask", "edits", "yolo"]
        assert t.advertised_modes[2].get("risky") is True
        assert t.advertised_modes[0]["hint"] == "Asks first."
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_users_pick_is_set_and_what_it_asks_reaches_the_card(tmp_path):
    t = await _start(tmp_path, permission_mode="ask", mode_spec=NEVER_ASK)
    try:
        assert t.permission_mode == "ask"
        await t.dispatch("permission")
        event = await _next(t, "permission_request")
        await t.respond_to_permission(event.data["request_id"], True)
        await _next(t, "turn_complete")
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_orbital_never_answers_for_an_agent_with_a_never_ask_mode(tmp_path):
    """Even in the never-ask mode: if the agent asks anyway, it is the
    agent's decision and the user sees it."""
    t = await _start(tmp_path, mode_spec=NEVER_ASK)
    try:
        await t.dispatch("permission")
        event = await _next(t, "permission_request")
        await t.respond_to_permission(event.data["request_id"], False)
        await _next(t, "turn_complete")
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_the_agents_own_default_is_left_alone(tmp_path, monkeypatch):
    t = await _start(tmp_path, monkeypatch, approvals="edits", mode_spec=NEVER_ASK)
    try:
        assert t.permission_mode == "edits"
        assert await _approvals(t) == "edits"
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_no_never_ask_mode_starts_on_orbitals_allow_all(tmp_path):
    """No never-ask mode of its own: Orbital's "Allow all" entry is the
    never-ask mode (test_allow_all_entry.py has the rest)."""
    t = await _start(tmp_path, mode_spec=NO_NEVER_ASK)
    try:
        assert t.permission_mode == ALLOW_ALL
        outcome = json.loads(await t.send("permission"))
        assert outcome == {"outcome": {"optionId": "allow-once", "outcome": "selected"}}
        assert not t._pending_approvals
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_an_agent_without_modes_starts_on_orbitals_allow_all(tmp_path):
    t = await _start(tmp_path)
    try:
        assert t.permission_mode == ALLOW_ALL
        outcome = json.loads(await t.send("permission"))
        assert outcome["outcome"]["optionId"] == "allow-once"
    finally:
        await t.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["orbital-tool", "orbital-tool-title"])
async def test_orbitals_own_tool_needs_no_prompt_in_an_asking_mode(tmp_path, prompt):
    t = await _start(tmp_path, permission_mode="ask", mode_spec=NEVER_ASK)
    try:
        outcome = json.loads(await t.send(prompt))
        assert outcome == {"outcome": {"optionId": "allow-once", "outcome": "selected"}}
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_live_switch_reaches_the_agent(tmp_path):
    t = await _start(tmp_path, permission_mode="ask", mode_spec=NEVER_ASK)
    try:
        assert await t.set_permission_mode("edits") is True
        assert t.permission_mode == "edits"
        assert await _approvals(t) == "edits"
        assert await t.set_permission_mode("not-a-mode") is False
    finally:
        await t.stop()


@pytest.mark.asyncio
async def test_the_agent_changing_its_own_mode_is_followed(tmp_path):
    t = await _start(tmp_path, mode_spec=NEVER_ASK)
    seen = []
    t.set_mode_sink(seen.append)
    try:
        assert t.permission_mode == "yolo"
        await t.send("leave-yolo")
        assert t.permission_mode == "ask"
        assert seen == ["ask"]
        # Now in an asking mode with a never-ask mode on the list: cards.
        await t.dispatch("permission")
        event = await _next(t, "permission_request")
        await t.respond_to_permission(event.data["request_id"], True)
        await _next(t, "turn_complete")
    finally:
        await t.stop()


def test_orbital_permission_flag_from_an_old_argv_is_dropped():
    args, model = ACPSDKTransport._extract_internal_args(
        ["acp", "--orbital-permission-mode", "ask", "--model", "m"])
    assert args == ["--model", "m", "acp"]
    assert model == "m"


@pytest.mark.asyncio
async def test_an_edit_in_the_projects_orbital_folder_needs_no_prompt(tmp_path):
    from acp.schema import PermissionOption, ToolCallLocation, ToolCallUpdate
    orbital = tmp_path / "proj" / "orbital"
    orbital.mkdir(parents=True)
    t = ACPSDKTransport(permission_mode="ask", mode_spec=NEVER_ASK, orbital_dir=str(orbital))
    opts = [PermissionOption(option_id="allow-once", name="Allow", kind="allow_once"),
            PermissionOption(option_id="reject-once", name="Reject", kind="reject_once")]
    inside = ToolCallUpdate(tool_call_id="1", title="Edit", kind="edit",
                            locations=[ToolCallLocation(path=str(orbital / "PROJECT_STATE.md"))])
    res = await asyncio.wait_for(t.request_permission("s", inside, opts), 2)
    assert res.outcome.option_id == "allow-once"
    outside = ToolCallUpdate(tool_call_id="2", title="Edit", kind="edit",
                             locations=[ToolCallLocation(path=str(tmp_path / "proj" / "orbital-x.md"))])
    task = asyncio.create_task(t.request_permission("s", outside, opts))
    event = await _next(t, "permission_request")
    await t.respond_to_permission(event.data["request_id"], False)
    await task


@pytest.mark.asyncio
async def test_what_the_agent_announces_while_starting_is_not_its_own_change():
    """Copilot announces its config while Orbital sets the mode (live
    2026-12-09): that crossing is not the agent changing on its own, so the
    conversation records nothing and the worker is not rebuilt for it."""
    from acp.schema import SessionConfigOptionSelect, SessionConfigSelectOption
    t = ACPSDKTransport(mode_spec=NEVER_ASK)
    seen = []
    t.set_mode_sink(seen.append)

    def opts(value):
        return {"approvals": SessionConfigOptionSelect(
            type="select", id="approvals", name="Permissions", current_value=value,
            options=[SessionConfigSelectOption(value=v, name=v) for v in ("ask", "edits", "yolo")],
        ).model_dump(by_alias=True, exclude_none=True)}
    t._session_config_options = opts("ask")
    t._on_config_update()          # before rule 4 ran: ignored
    t._mode_requested = "yolo"
    t._mode_settled = True
    t._session_config_options = opts("ask")
    t._on_config_update()          # an old announcement crossing Orbital's set
    t._session_config_options = opts("yolo")
    t._on_config_update()          # Orbital's own echo
    assert t.permission_mode == "yolo" and seen == []
    t._session_config_options = opts("edits")
    t._on_config_update()          # now the agent moved by itself
    assert seen == ["edits"]
