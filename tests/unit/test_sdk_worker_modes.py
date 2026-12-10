"""Claude Code workers run on Claude Code's own permission mode (2026-12-09).

Orbital passes the mode natively (``ClaudeAgentOptions.permission_mode``,
``set_permission_mode`` live) and never answers a permission request for the
user: what the mode asks reaches the permission card. Starting mode: the
user's pick, else the user's own ``permissions.defaultMode`` (the CLI honours
it when no flag is passed: verified live with CLI 2.1.337), else Auto. When
the CLI refuses Auto (it reports ``default`` in a ``status`` message right
after init: haiku, live 2026-12-09) Bypass Permissions runs instead, which is
what workers ran as before.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agents.permission_modes import ORBITAL_SERVER_RULE, ORBITAL_TOOL_NAMES, parse_spec
from agent_os.agent.transports.sdk_transport import SDKTransport

SPEC = parse_spec({
    "modes": [{"id": "default", "name": "Manual"}, {"id": "acceptEdits", "name": "Accept edits"},
              {"id": "plan", "name": "Plan"}, {"id": "auto", "name": "Auto"},
              {"id": "bypassPermissions", "name": "Bypass Permissions"}],
    "unattended": "auto", "fallback": "bypassPermissions", "risky": "bypassPermissions",
})


async def _start(transport, workspace="/tmp/ws-none", home=None):
    with patch("agent_os.agent.transports.sdk_transport.ClaudeSDKClient") as client, \
            patch("agent_os.agent.transports.sdk_transport.ClaudeAgentOptions") as options:
        client.return_value.connect = AsyncMock()
        client.return_value.get_server_info = AsyncMock(return_value={})
        await transport.start("claude", [], workspace)
        return options.call_args[1], client.return_value


@pytest.fixture
def no_saved_default(monkeypatch):
    monkeypatch.setattr("agent_os.agents.permission_modes.claude_saved_default",
                        lambda workspace: None)


class TestStartingMode:
    @pytest.mark.asyncio
    async def test_users_pick_is_passed_natively(self, no_saved_default):
        kwargs, _ = await _start(SDKTransport(permission_mode="default", mode_spec=SPEC))
        assert kwargs["permission_mode"] == "default"

    @pytest.mark.asyncio
    async def test_no_pick_no_saved_default_starts_in_auto(self, no_saved_default):
        kwargs, _ = await _start(SDKTransport(mode_spec=SPEC))
        assert kwargs["permission_mode"] == "auto"

    @pytest.mark.asyncio
    async def test_the_users_own_default_mode_is_left_to_the_cli(self, tmp_path):
        ws = tmp_path / "ws"
        (ws / ".claude").mkdir(parents=True)
        (ws / ".claude" / "settings.json").write_text(
            json.dumps({"permissions": {"defaultMode": "acceptEdits"}}))
        kwargs, _ = await _start(SDKTransport(mode_spec=SPEC), workspace=str(ws))
        # No flag: the CLI applies the user's defaultMode itself.
        assert kwargs.get("permission_mode") is None

    @pytest.mark.asyncio
    async def test_the_seat_holder_may_call_orbitals_tools_in_any_mode(self, no_saved_default):
        t = SDKTransport(permission_mode="default", mode_spec=SPEC,
                         dispatch_mcp={"url": "http://x/mcp", "token": "t"})
        kwargs, _ = await _start(t)
        # The whole server (dispatch, session reads, connectors): Claude
        # Code's server-wide rule, so a connector write asks only in
        # Orbital's own connector card.
        assert ORBITAL_SERVER_RULE in kwargs["allowed_tools"]
        assert not set(ORBITAL_TOOL_NAMES) & set(kwargs["allowed_tools"])

    @pytest.mark.asyncio
    async def test_no_seat_no_allow_rules(self, no_saved_default):
        kwargs, _ = await _start(SDKTransport(mode_spec=SPEC))
        assert not kwargs.get("allowed_tools")


def _sys(subtype, mode):
    from claude_agent_sdk.types import SystemMessage
    return SystemMessage(subtype=subtype, data={"type": "system", "subtype": subtype,
                                                 "permissionMode": mode})


class TestReportedMode:
    @pytest.mark.asyncio
    async def test_init_and_status_are_the_reported_mode(self, no_saved_default):
        t = SDKTransport(permission_mode="plan", mode_spec=SPEC)
        await _start(t)
        seen = []
        t.set_mode_sink(seen.append)
        await t._handle_message(_sys("init", "plan"))
        assert t.permission_mode == "plan"
        # ExitPlanMode: the CLI itself moves to default (live 2026-12-09).
        await t._handle_message(_sys("status", "default"))
        assert t.permission_mode == "default"
        assert seen == ["default"]
        await t.stop()

    @pytest.mark.asyncio
    async def test_live_switch_uses_set_permission_mode(self, no_saved_default):
        t = SDKTransport(permission_mode="default", mode_spec=SPEC)
        _, client = await _start(t)
        client.set_permission_mode = AsyncMock()
        seen = []
        t.set_mode_sink(seen.append)
        assert await t.set_permission_mode("bypassPermissions") is True
        client.set_permission_mode.assert_awaited_once_with("bypassPermissions")
        assert t.permission_mode == "bypassPermissions"
        # Its own echo is not the agent changing on its own.
        await t._handle_message(_sys("status", "bypassPermissions"))
        assert seen == []
        await t.stop()

    @pytest.mark.asyncio
    async def test_refused_auto_falls_back_to_bypass(self, no_saved_default):
        t = SDKTransport(mode_spec=SPEC)
        _, client = await _start(t)
        client.set_permission_mode = AsyncMock()
        await t._handle_message(_sys("init", "auto"))
        await t._handle_message(_sys("status", "default"))
        await t._mode_fallback
        client.set_permission_mode.assert_awaited_once_with("bypassPermissions")
        assert t.permission_mode == "bypassPermissions"
        await t.stop()

    @pytest.mark.asyncio
    async def test_a_users_auto_is_not_overridden(self, no_saved_default):
        """Only Orbital's own default falls back; the user's pick is the
        user's, and the pill shows what the agent reports."""
        t = SDKTransport(permission_mode="auto", mode_spec=SPEC)
        _, client = await _start(t)
        client.set_permission_mode = AsyncMock()
        await t._handle_message(_sys("init", "auto"))
        await t._handle_message(_sys("status", "default"))
        assert t._mode_fallback is None
        client.set_permission_mode.assert_not_awaited()
        assert t.permission_mode == "default"
        await t.stop()


class TestNoAnswerForTheUser:
    @pytest.mark.asyncio
    async def test_every_request_reaches_the_card(self, no_saved_default):
        t = SDKTransport(mode_spec=SPEC)
        task = asyncio.create_task(t._handle_permission("Bash", {"command": "ls"}, None))
        event = await asyncio.wait_for(t._event_queue.get(), 1)
        assert event.event_type == "permission_request"
        await t.respond_to_permission(event.data["request_id"], True)
        result = await task
        assert type(result).__name__ == "PermissionResultAllow"

    @pytest.mark.asyncio
    async def test_a_request_during_the_fallback_switch_is_allowed_as_bypass_would(
            self, no_saved_default):
        t = SDKTransport(mode_spec=SPEC)
        _, client = await _start(t)
        gate = asyncio.Event()

        async def slow_switch(mode):
            await gate.wait()
        client.set_permission_mode = slow_switch
        await t._handle_message(_sys("init", "auto"))
        await t._handle_message(_sys("status", "default"))
        task = asyncio.create_task(t._handle_permission("Write", {"file_path": "x"}, None))
        await asyncio.sleep(0)
        gate.set()
        result = await asyncio.wait_for(task, 1)
        assert type(result).__name__ == "PermissionResultAllow"
        assert t._event_queue.empty()
        await t.stop()


class TestOrbitalsOwnFolder:
    """The end-of-turn record writes the project's orbital/ files (Orbital's
    own memory, spec 124): Claude Code's own allow rule for that folder, so
    an asking mode does not put a card up after every turn. Verified live
    2026-12-09: ``Edit(//<abs>/orbital/**)`` lets Write there through and
    still asks for a file outside it."""

    @pytest.mark.asyncio
    async def test_edits_in_the_projects_orbital_folder_are_allowed(self, no_saved_default):
        t = SDKTransport(permission_mode="default", mode_spec=SPEC,
                         orbital_dir="/Users/me/proj/orbital")
        kwargs, _ = await _start(t)
        assert "Edit(//Users/me/proj/orbital/**)" in kwargs["allowed_tools"]

    def test_windows_path_form(self):
        from agent_os.agent.transports.sdk_transport import orbital_folder_rule
        assert orbital_folder_rule("C:\\Users\\me\\proj\\orbital") == "Edit(//C:/Users/me/proj/orbital/**)"


@pytest.mark.asyncio
async def test_bypass_is_offered_so_a_live_switch_to_it_works(no_saved_default):
    """CLI 2.1.337 refuses set_permission_mode("bypassPermissions") unless the
    process was launched with bypass available (live 2026-12-09)."""
    kwargs, _ = await _start(SDKTransport(permission_mode="default", mode_spec=SPEC))
    assert "allow-dangerously-skip-permissions" in kwargs["extra_args"]
    assert kwargs["permission_mode"] == "default"
