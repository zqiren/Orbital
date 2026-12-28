# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for CodexTransport (codex app-server JSON-RPC, pinned 0.162.1).

All payloads are verbatim from the probe traces in
artifacts-2026-06-06-codex-lifecycle/codex_appserver/traces/. No codex
process is spawned — _route_server_message is fed directly.
"""

import asyncio
import json
import os

import psutil
import pytest

from agent_os.agent.transports.base import TransportEvent
from agent_os.agent.transports.codex_transport import CodexTransport
from agent_os.agents.permission_modes import parse_spec

_CODEX_SPEC = parse_spec({"modes": [{"id": "read-only", "name": "Read Only"},
                                    {"id": "workspace", "name": "Default"},
                                    {"id": "auto-review", "name": "Approve for me"},
                                    {"id": "full", "name": "Full Access"}],
                          "unattended": "auto-review", "risky": "full"})


def _drain(transport) -> list[TransportEvent]:
    events = []
    while not transport._event_queue.empty():
        events.append(transport._event_queue.get_nowait())
    return events


def _transport(**kwargs) -> CodexTransport:
    t = CodexTransport(**kwargs)
    t._thread_id = "T1"
    t._effective_model = "gpt-5.4-mini"
    t._rollout_path = "/tmp/rollout-T1.jsonl"
    return t


class TestPermissionModes:
    """Codex workers run on Codex's own presets (2026-12-09). Orbital sends
    the preset's approval/sandbox/reviewer, or nothing when the user set
    Codex's own in its config (rule 4b), and never answers an approval for
    the user. Replaces the autonomy mapping (and its Windows hands-off
    special case: Approve for me routes escalations to Codex's own reviewer,
    so an unsandboxed Windows Codex still runs without a card)."""

    def test_presets_never_use_untrusted(self):
        # FINDINGS A4a: `untrusted` silently auto-rejects ALL escalation.
        from agent_os.agents.permission_modes import CODEX_PRESETS
        for preset in CODEX_PRESETS.values():
            assert preset["approvalPolicy"] != "untrusted"

    def test_users_pick_is_sent(self):
        t = _transport(permission_mode="read-only")
        t._resolve_mode(config_sets_mode=False)
        _method, params = t._thread_open_request("/w")
        assert params["approvalPolicy"] == "on-request"
        assert params["sandbox"] == "read-only"
        assert params["approvalsReviewer"] == "user"

    def test_no_pick_starts_on_approve_for_me(self):
        t = _transport(mode_spec=_CODEX_SPEC)
        t._resolve_mode(config_sets_mode=False)
        _method, params = t._thread_open_request("/w")
        assert (params["approvalPolicy"], params["sandbox"], params["approvalsReviewer"]) == (
            "on-request", "workspace-write", "auto_review")

    def test_codex_own_config_is_left_to_codex(self):
        t = _transport(mode_spec=_CODEX_SPEC)
        t._resolve_mode(config_sets_mode=True)
        for resume in (None, "R1"):
            t._resume_session_id = resume
            _method, params = t._thread_open_request("/w")
            assert "approvalPolicy" not in params and "sandbox" not in params
            assert "approvalsReviewer" not in params

    def test_ephemeral_question_stays_read_only(self):
        t = _transport(ephemeral=True)
        t._resolve_mode(config_sets_mode=False)
        _method, params = t._thread_open_request("/w")
        assert params["approvalPolicy"] == "never" and params["sandbox"] == "read-only"

    @pytest.mark.asyncio
    async def test_opened_thread_reports_its_preset(self):
        t = _transport(mode_spec=_CODEX_SPEC)

        async def fake_request(method, params=None, timeout=30.0):
            if method == "config/read":
                return {"config": {"approval_policy": "never", "sandbox_mode": "danger-full-access"}}
            return {"thread": {"id": "T2", "path": "/tmp/r"}, "model": "m",
                    "approvalPolicy": "never", "approvalsReviewer": "user",
                    "sandbox": {"type": "dangerFullAccess"}}
        t._request = fake_request
        t._model = "m"
        await t._read_config_mode("/w")
        await t._open_thread("/w")
        assert t.permission_mode == "full"

    @pytest.mark.asyncio
    async def test_refused_reviewer_falls_back_to_what_ran_before(self, monkeypatch):
        import agent_os.agent.transports.codex_transport as mod
        from agent_os.agent.transports.codex_transport import CodexRpcError
        monkeypatch.setattr(mod, "detect_os", lambda: "macos")
        t = _transport(mode_spec=_CODEX_SPEC)
        t._model = "m"
        t._resolve_mode(config_sets_mode=False)
        sent = []

        async def fake_request(method, params=None, timeout=30.0):
            sent.append(dict(params or {}))
            if params.get("approvalsReviewer") == "auto_review":
                raise CodexRpcError(method, {"code": -32602, "message": "unknown variant auto_review"})
            return {"thread": {"id": "T3"}, "model": "m", "approvalPolicy": params["approvalPolicy"],
                    "sandbox": {"type": "workspaceWrite"}}
        t._request = fake_request
        await t._open_thread("/w")
        assert sent[-1]["approvalPolicy"] == "never"
        assert sent[-1]["sandbox"] == "workspace-write"
        assert "approvalsReviewer" not in sent[-1]

    @pytest.mark.asyncio
    async def test_windows_fallback_is_full_access_not_a_refusing_never(self, monkeypatch):
        # `never` with workspace-write REJECTS every command on a Windows
        # Codex whose sandbox is not set up; Full Access runs them.
        import agent_os.agent.transports.codex_transport as mod
        from agent_os.agent.transports.codex_transport import CodexRpcError
        monkeypatch.setattr(mod, "detect_os", lambda: "windows")
        t = _transport(mode_spec=_CODEX_SPEC)
        t._model = "m"
        t._resolve_mode(config_sets_mode=False)
        sent = []

        async def fake_request(method, params=None, timeout=30.0):
            sent.append(dict(params or {}))
            if params.get("approvalsReviewer") == "auto_review":
                raise CodexRpcError(method, {"code": -32602, "message": "bad reviewer"})
            return {"thread": {"id": "T3"}, "model": "m"}
        t._request = fake_request
        await t._open_thread("/w")
        assert (sent[-1]["approvalPolicy"], sent[-1]["sandbox"]) == ("never", "danger-full-access")

    @pytest.mark.asyncio
    async def test_a_mode_change_rebuilds_on_the_next_message(self):
        t = _transport(mode_spec=_CODEX_SPEC)
        assert await t.set_permission_mode("full") is False


class TestCapability:
    def test_two_state_only(self):
        # LOCKED: truthful two-state — never flip this for UI parity.
        assert getattr(CodexTransport, "supports_background_status", False) is False


class TestNotificationRouting:
    @pytest.mark.asyncio
    async def test_turn_started_captures_turn_id_and_emits_nothing(self):
        t = _transport()
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/started", "params": {
            "threadId": "T1", "turn": {"id": "U1", "status": "inProgress"}}})
        assert t._turn_id == "U1"
        assert _drain(t) == []

    @pytest.mark.asyncio
    async def test_supplementary_status_never_emits(self):
        # TEST RULE 1 ingredient: these must not produce ANY event (and
        # therefore can never flip idle).
        t = _transport()
        for method in ("thread/status/changed", "thread/tokenUsage/updated",
                       "account/rateLimits/updated", "mcpServer/startupStatus/updated"):
            await t._route_server_message({"jsonrpc": "2.0", "method": method, "params": {}})
        assert _drain(t) == []

    @pytest.mark.asyncio
    async def test_turn_completed_emits_turn_complete_with_resume_identity(self):
        t = _transport()
        t._begin_turn()
        t._turn_id = "U1"
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed", "params": {
            "threadId": "T1",
            "turn": {"id": "U1", "status": "completed", "durationMs": 9841}}})
        events = _drain(t)
        assert [e.event_type for e in events] == ["turn_complete"]
        assert events[0].data == {
            "cause": "success", "session_id": "T1",
            "model": "gpt-5.4-mini", "rollout_path": "/tmp/rollout-T1.jsonl",
        }
        assert t._turn_id is None  # cleared — interrupt now impossible

    @pytest.mark.asyncio
    async def test_turn_interrupted_while_alive_maps_to_interrupted(self):
        # Review correction: a cancel decision ends the turn `interrupted`
        # with NO teardown — the management session may be awaiting, and
        # cause="stopped" routes to silence (the Part-C hang class).
        t = _transport()
        t._begin_turn()
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed", "params": {
            "turn": {"id": "U1", "status": "interrupted", "durationMs": 11489}}})
        [event] = _drain(t)
        assert event.data["cause"] == "interrupted"

    @pytest.mark.asyncio
    async def test_turn_interrupted_during_teardown_maps_to_stopped(self):
        # Teardown interruptions stay silent on this channel: stop_for_user's
        # on_user_stopped speaks there — a second notice would double-report.
        t = _transport()
        t._begin_turn()
        t._stopping = True
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed", "params": {
            "turn": {"id": "U1", "status": "interrupted"}}})
        [event] = _drain(t)
        assert event.data["cause"] == "stopped"

    @pytest.mark.asyncio
    async def test_turn_failed_maps_to_error(self):
        t = _transport()
        t._begin_turn()
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed", "params": {
            "turn": {"id": "U1", "status": "failed"}}})
        [event] = _drain(t)
        assert event.data["cause"] == "error"


class TestItemRouting:
    @pytest.mark.asyncio
    async def test_command_execution_items_map_to_tool_use(self):
        t = _transport()
        item = {"type": "commandExecution", "id": "call_6MP",
                "command": "/bin/zsh -lc \"python3 -c 'print(6*7)'\"",
                "cwd": "/tmp/ws", "processId": "29276",
                "source": "unifiedExecStartup", "status": "completed",
                "aggregatedOutput": "42\n", "exitCode": 0, "durationMs": 0}
        await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
                                       "params": {"item": item}})
        [event] = _drain(t)
        assert event.event_type == "tool_use"
        assert event.data["tool_name"] == "commandExecution"
        assert event.data["tool_input"]["command"] == item["command"]
        assert "run_in_background" not in event.data["tool_input"]  # provenance inert

    @pytest.mark.asyncio
    async def test_file_change_items_map_to_tool_use_with_diff(self):
        t = _transport()
        item = {"type": "fileChange", "id": "call_Fbr", "status": "completed",
                "changes": [{"path": "/tmp/ws/hello.txt",
                             "kind": {"type": "add"},
                             "diff": "hello from codex probe\n"}]}
        await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
                                       "params": {"item": item}})
        [event] = _drain(t)
        assert event.event_type == "tool_use"
        assert event.data["tool_name"] == "fileChange"
        assert event.data["tool_input"]["changes"][0]["diff"] == "hello from codex probe\n"

    @pytest.mark.asyncio
    async def test_agent_message_deltas_accumulate_full_text_emits_once(self):
        # ProcessManager treats every "message" chunk as a complete message
        # (broadcast + summary) — per-token events would corrupt summaries.
        t = _transport()
        for delta in ("I", "'ll", " run"):
            await t._route_server_message({"jsonrpc": "2.0",
                "method": "item/agentMessage/delta",
                "params": {"threadId": "T1", "turnId": "U1",
                           "itemId": "msg_1", "delta": delta}})
        assert _drain(t) == []  # nothing emitted yet
        await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
            "params": {"item": {"type": "agentMessage", "id": "msg_1",
                                "text": "I'll run", "phase": "commentary"}}})
        [event] = _drain(t)
        assert event.event_type == "message"
        assert event.raw_text == "I'll run"  # item.text authoritative

    @pytest.mark.asyncio
    async def test_final_answer_is_a_message_event(self):
        t = _transport()
        await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
            "params": {"item": {"type": "agentMessage", "id": "msg_2",
                                "text": "Done.", "phase": "final_answer"}}})
        [event] = _drain(t)
        assert (event.event_type, event.raw_text) == ("message", "Done.")
        assert event.data["phase"] == "final_answer"

    @pytest.mark.asyncio
    async def test_interrupted_mid_message_flushes_partial_text(self):
        t = _transport()
        t._begin_turn()
        await t._route_server_message({"jsonrpc": "2.0",
            "method": "item/agentMessage/delta",
            "params": {"itemId": "msg_3", "delta": "partial answe"}})
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"turn": {"id": "U1", "status": "interrupted"}}})
        events = _drain(t)
        assert [e.event_type for e in events] == ["message", "turn_complete"]
        assert events[0].raw_text == "partial answe"


class TestErrors:
    @pytest.mark.asyncio
    async def test_error_notification_maps_to_error_event(self):
        t = _transport()
        await t._route_server_message({"jsonrpc": "2.0", "method": "error",
                                       "params": {"message": "boom"}})
        [event] = _drain(t)
        assert event.event_type == "error"

    @pytest.mark.asyncio
    async def test_usage_limit_says_the_message_and_closes_the_turn(self):
        """The real ErrorNotification nests the text under ``error``. Out of
        quota is a failed turn, which is what wakes the waiting manager."""
        t = _transport()
        await t._route_server_message({"jsonrpc": "2.0", "method": "error", "params": {
            "error": {"message": "You've hit your usage limit.",
                      "codexErrorInfo": "usageLimitExceeded"},
            "willRetry": False, "threadId": "T1", "turnId": "u"}})
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed", "params": {
            "threadId": "T1", "turn": {"id": "u", "status": "failed"}}})
        error, done = _drain(t)
        assert error.event_type == "error"
        assert error.raw_text == "Error: You've hit your usage limit."
        assert done.event_type == "turn_complete" and done.data["cause"] == "error"


class _FakeStdin:
    """Captures JSON-RPC frames written by the transport."""
    def __init__(self):
        self.frames: list[dict] = []
    def write(self, data: bytes) -> None:
        self.frames.append(json.loads(data.decode("utf-8")))
    async def drain(self) -> None:
        pass
    def close(self) -> None:
        pass


def _wired(**kwargs) -> tuple[CodexTransport, _FakeStdin]:
    t = _transport(**kwargs)
    stdin = _FakeStdin()

    class _P:  # minimal Popen stand-in
        pid = 4242
        returncode = None
        def kill(self):  # real asyncio.subprocess.Process has this
            pass
    p = _P()
    p.stdin = stdin
    t._popen = p
    t._alive = True
    return t, stdin


class TestDispatch:
    @pytest.mark.asyncio
    async def test_dispatch_sends_turn_start_and_captures_turn_id(self):
        t, stdin = _wired()

        async def run():
            await t.dispatch("do the thing")
        task = asyncio.create_task(run())
        await asyncio.sleep(0.05)
        [frame] = stdin.frames
        assert frame["method"] == "turn/start"
        assert frame["params"] == {
            "threadId": "T1",
            "input": [{"type": "text", "text": "do the thing"}],
        }
        # turn/start response carries the ack + turn id (FINDINGS A1)
        await t._route_server_message({"jsonrpc": "2.0", "id": frame["id"],
            "result": {"turn": {"id": "U7", "status": "inProgress"}}})
        await asyncio.wait_for(task, timeout=2.0)
        assert t._turn_id == "U7"

    @pytest.mark.asyncio
    async def test_dispatch_error_response_closes_turn_honestly(self):
        t, stdin = _wired()
        task = asyncio.create_task(t.dispatch("x"))
        await asyncio.sleep(0.05)
        await t._route_server_message({"jsonrpc": "2.0", "id": stdin.frames[0]["id"],
            "error": {"code": -32600, "message": "Invalid request: missing field `x`"}})
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(task, timeout=2.0)
        events = _drain(t)
        assert [e.event_type for e in events] == ["error", "turn_complete"]
        assert events[1].data["cause"] == "error"

    @pytest.mark.asyncio
    async def test_external_sandbox_adds_turn_sandbox_policy(self):
        # Constraint 7: the tagged object exists ONLY on turn/start.
        t, stdin = _wired(external_sandbox=True)
        task = asyncio.create_task(t.dispatch("x"))
        await asyncio.sleep(0.05)
        assert stdin.frames[0]["params"]["sandboxPolicy"] == {"type": "externalSandbox"}
        await t._route_server_message({"jsonrpc": "2.0", "id": stdin.frames[0]["id"],
            "result": {"turn": {"id": "U1"}}})
        await asyncio.wait_for(task, timeout=2.0)


class TestApprovals:
    REQUEST = {"jsonrpc": "2.0", "id": 0,
               "method": "item/commandExecution/requestApproval",
               "params": {"threadId": "T1", "turnId": "U1", "itemId": "call_B",
                          "reason": "Do you want to allow creating the file?",
                          "command": "/bin/zsh -lc 'touch marker.txt'",
                          "cwd": "/tmp/ws",
                          "availableDecisions": [
                              "accept",
                              {"acceptWithExecpolicyAmendment": {
                                  "execpolicy_amendment": ["touch", "marker.txt"]}},
                              "cancel"]}}

    @pytest.mark.asyncio
    async def test_request_surfaces_permission_event_with_card_payload(self):
        t, stdin = _wired()  # not auto-approved
        await t._route_server_message(dict(self.REQUEST))
        [event] = _drain(t)
        assert event.event_type == "permission_request"
        rid = event.data["request_id"]
        assert rid in t._pending_approvals
        assert t._pending_approval_data[rid]["tool_name"] == "commandExecution"
        ti = t._pending_approval_data[rid]["tool_input"]
        assert ti["command"] == "/bin/zsh -lc 'touch marker.txt'"
        assert ti["reason"].startswith("Do you want")
        # non-string decision variants (amendment objects) are filtered
        assert ti["availableDecisions"] == ["accept", "cancel"]
        assert stdin.frames == []  # no response until the user decides

    @pytest.mark.asyncio
    async def test_bool_deny_maps_to_decline_turn_continues(self):
        # FINDINGS A4d: decline -> item declined, turn CONTINUES.
        t, stdin = _wired()
        await t._route_server_message(dict(self.REQUEST))
        rid = _drain(t)[0].data["request_id"]
        await t.respond_to_permission(rid, approved=False)
        assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 0,
                                    "result": {"decision": "decline"}}
        assert rid not in t._pending_approvals

    @pytest.mark.asyncio
    async def test_bool_approve_maps_to_accept(self):
        t, stdin = _wired()
        await t._route_server_message(dict(self.REQUEST))
        rid = _drain(t)[0].data["request_id"]
        await t.respond_to_permission(rid, approved=True)
        assert stdin.frames[-1]["result"] == {"decision": "accept"}

    @pytest.mark.asyncio
    async def test_explicit_cancel_decision(self):
        t, stdin = _wired()
        await t._route_server_message(dict(self.REQUEST))
        rid = _drain(t)[0].data["request_id"]
        await t.respond_to_permission_decision(rid, "cancel")
        assert stdin.frames[-1]["result"] == {"decision": "cancel"}

    @pytest.mark.asyncio
    async def test_no_mode_is_answered_by_orbital(self):
        # Whatever Codex's own mode asks reaches the card; Orbital never
        # accepts for the user (the old hands-off auto-accept is gone).
        t, stdin = _wired(mode_spec=_CODEX_SPEC)
        await t._route_server_message(dict(self.REQUEST))
        [event] = _drain(t)
        assert event.event_type == "permission_request"
        assert stdin.frames == []

    @pytest.mark.asyncio
    async def test_file_change_surface_handled(self):
        t, stdin = _wired()
        await t._route_server_message({"jsonrpc": "2.0", "id": 5,
            "method": "item/fileChange/requestApproval",
            "params": {"threadId": "T1", "turnId": "U1", "itemId": "call_F",
                       "reason": "write outside workspace", "grantRoot": "/etc"}})
        [event] = _drain(t)
        rid = event.data["request_id"]
        assert t._pending_approval_data[rid]["tool_name"] == "fileChange"
        await t.respond_to_permission(rid, approved=False)
        assert stdin.frames[-1] == {"jsonrpc": "2.0", "id": 5,
                                    "result": {"decision": "decline"}}

    @pytest.mark.asyncio
    async def test_unknown_surface_answered_with_error_never_hangs(self):
        # item/permissions/requestApproval has a non-decision response shape;
        # an unanswered server request blocks codex forever.
        t, stdin = _wired()
        await t._route_server_message({"jsonrpc": "2.0", "id": 9,
            "method": "item/permissions/requestApproval",
            "params": {"threadId": "T1", "turnId": "U1"}})
        [event] = _drain(t)
        assert event.event_type == "error"
        assert stdin.frames[-1]["id"] == 9
        assert "error" in stdin.frames[-1]


class TestStop:
    @pytest.mark.asyncio
    async def test_stop_cancels_pending_approvals_then_interrupts(self, monkeypatch):
        # Stop while a question is open == "Deny & stop": cancel, then
        # turn/interrupt (threadId AND turnId), then unsubscribe, then
        # tree-kill. We assert frame ORDER; the kill is patched out.
        t, stdin = _wired()
        t._turn_id = "U1"
        await t._route_server_message(dict(TestApprovals.REQUEST))
        _drain(t)

        async def fake_kill(proc, **kw):
            from agent_os.agent.transports.process_kill import KillOutcome
            return KillOutcome(parent_dead=True)
        monkeypatch.setattr(
            "agent_os.agent.transports.process_kill.kill_process_tree", fake_kill)
        t._proc = psutil.Process()  # self — never signalled (kill patched)

        async def answer_requests():
            # resolve interrupt + unsubscribe requests as the reader would
            for _ in range(40):
                await asyncio.sleep(0.05)
                for f in list(stdin.frames):
                    rid = f.get("id")
                    if f.get("method") in ("turn/interrupt", "thread/unsubscribe") \
                            and rid in t._response_futures \
                            and not t._response_futures[rid].done():
                        await t._route_server_message(
                            {"jsonrpc": "2.0", "id": rid, "result": {}})
        answer = asyncio.create_task(answer_requests())
        try:
            await asyncio.wait_for(t.stop(), timeout=10.0)
        finally:
            answer.cancel()
            await asyncio.gather(answer, return_exceptions=True)

        methods = [f.get("method") or ("response" if "result" in f else "?")
                   for f in stdin.frames]
        # 1st frame: cancel response to the pending approval
        assert stdin.frames[0] == {"jsonrpc": "2.0", "id": 0,
                                   "result": {"decision": "cancel"}}
        assert "turn/interrupt" in methods and "thread/unsubscribe" in methods
        assert methods.index("turn/interrupt") < methods.index("thread/unsubscribe")
        interrupt = next(f for f in stdin.frames if f.get("method") == "turn/interrupt")
        assert interrupt["params"] == {"threadId": "T1", "turnId": "U1"}
        assert t.is_alive() is False

    @pytest.mark.asyncio
    async def test_stop_without_open_turn_skips_interrupt(self, monkeypatch):
        t, stdin = _wired()
        t._turn_id = None

        async def fake_kill(proc, **kw):
            from agent_os.agent.transports.process_kill import KillOutcome
            return KillOutcome(parent_dead=True)
        monkeypatch.setattr(
            "agent_os.agent.transports.process_kill.kill_process_tree", fake_kill)

        async def answer():
            for _ in range(40):
                await asyncio.sleep(0.05)
                for f in list(stdin.frames):
                    rid = f.get("id")
                    if f.get("method") == "thread/unsubscribe" \
                            and rid in t._response_futures \
                            and not t._response_futures[rid].done():
                        await t._route_server_message(
                            {"jsonrpc": "2.0", "id": rid, "result": {}})
        ans = asyncio.create_task(answer())
        try:
            await asyncio.wait_for(t.stop(), timeout=10.0)
        finally:
            ans.cancel()
            await asyncio.gather(ans, return_exceptions=True)
        assert all(f.get("method") != "turn/interrupt" for f in stdin.frames)


class TestManagerResolution:
    def _manager(self):
        from unittest.mock import MagicMock
        from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
        return SubAgentManager(
            process_manager=MagicMock(), registry=MagicMock(),
            setup_engine=MagicMock(), project_store=MagicMock(),
        )

    def test_resolve_transport_codex_appserver(self):
        from unittest.mock import MagicMock
        mgr = self._manager()
        manifest = MagicMock()
        manifest.runtime.transport = "codex-appserver"
        manifest.runtime.mode = "interactive"
        manifest.runtime.command = "codex"
        transport = mgr._resolve_transport(
            manifest, {},
            resume_record={"session_id": "T9", "model": "gpt-5.4-mini"},
        )
        assert isinstance(transport, CodexTransport)
        # the manager's honesty downgrade reads this attribute by name
        assert transport._resume_session_id == "T9"
        # Model is config (AMENDS piece 2): the record's model must NOT be
        # consulted — it resolves from argv at start().
        assert transport._model is None

    def test_codex_manifest_declares_appserver_transport(self):
        import os
        from agent_os.agents.registry import AgentRegistry
        manifests = os.path.join(os.path.dirname(__file__), "..", "..",
                                 "agent_os", "agents", "manifests")
        registry = AgentRegistry()
        registry.load_directory(manifests)
        manifest = registry.get("codex")
        assert manifest is not None
        assert manifest.runtime.transport == "codex-appserver"


class TestResumePreCheck:
    def test_rollout_path_hit(self, tmp_path):
        rollout = tmp_path / "rollout-2026-06-06T21-19-11-T9.jsonl"
        rollout.write_text("{}\n")
        assert CodexTransport.resume_source_exists(
            {"session_id": "T9", "rollout_path": str(rollout)}) is True

    def test_rollout_path_pruned_falls_to_glob_then_false(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CODEX_HOME", str(tmp_path))  # empty sessions dir
        assert CodexTransport.resume_source_exists(
            {"session_id": "T9", "rollout_path": str(tmp_path / "gone.jsonl")}) is False

    def test_glob_fallback_finds_by_thread_id(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        d = tmp_path / "sessions" / "2026" / "06" / "06"
        d.mkdir(parents=True)
        (d / "rollout-2026-06-06T21-19-11-T9.jsonl").write_text("{}\n")
        assert CodexTransport.resume_source_exists({"session_id": "T9"}) is True


class TestRolloutPersistenceChain:
    def test_set_sub_agent_thread_accepts_rollout_path(self, tmp_path):
        from agent_os.agent.session import Session
        s = Session.new(
            "sess_x_ab12cd34", str(tmp_path), "proj_test"
        )
        s.append({"role": "user", "content": "hi", "source": "user"})
        s.set_sub_agent_thread("codex", session_id="T9",
                               model="gpt-5.4-mini",
                               rollout_path="/x/rollout-T9.jsonl")
        rec = s.get_sub_agent_thread("codex")
        assert rec["rollout_path"] == "/x/rollout-T9.jsonl"
        assert rec["session_id"] == "T9"

    def test_determine_resume_dispatches_codex_pre_check(self, tmp_path, monkeypatch):
        """codex-appserver manifests pre-check the ROLLOUT file, not the
        claude store. A live rollout -> ('resumed'); a pruned one -> fresh."""
        from unittest.mock import MagicMock
        from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
        mgr = SubAgentManager(
            process_manager=MagicMock(), registry=MagicMock(),
            setup_engine=MagicMock(), project_store=MagicMock(),
        )
        rollout = tmp_path / "rollout-2026-06-06T21-19-11-T9.jsonl"
        rollout.write_text("{}\n")
        record = {"session_id": "T9", "model": "gpt-5.4-mini",
                  "rollout_path": str(rollout)}
        session = MagicMock()
        session.get_sub_agent_thread.return_value = record
        mgr._session_resolver = lambda pid, sid: session
        manifest = MagicMock()
        manifest.runtime.transport = "codex-appserver"
        mgr._registry.get.return_value = manifest
        # Part-F backstop: no live attachment recorded -> safe to resume
        monkeypatch.setattr(mgr, "_ensure_no_live_attachment",
                            lambda *a, **k: True)
        rec, status, reason = mgr._determine_resume(
            str(tmp_path), "proj_x", "codex", "sess_1")
        assert (status, reason) == ("resumed", None)
        assert rec is record
        # pruned rollout (and no glob fallback hit) -> honest fresh
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "empty"))
        rollout.unlink()
        rec2, status2, reason2 = mgr._determine_resume(
            str(tmp_path), "proj_x", "codex", "sess_1")
        assert (rec2, status2, reason2) == (None, "fresh", "resume_failed")


class TestDenyAndStopWire:
    @pytest.mark.asyncio
    async def test_decision_pass_through_reaches_transport(self):
        from unittest.mock import AsyncMock, MagicMock
        from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
        mgr = SubAgentManager(
            process_manager=MagicMock(), registry=MagicMock(),
            setup_engine=MagicMock(), project_store=MagicMock(),
        )
        transport = MagicMock()
        transport._pending_approvals = {"req-1": {"rpc_id": 0}}
        transport.respond_to_permission = AsyncMock()
        transport.respond_to_permission_decision = AsyncMock()
        adapter = MagicMock()
        adapter._transport = transport
        mgr._adapters[("p1", "s1")] = {"codex": adapter}

        routed = await mgr.resolve_sub_agent_approval(
            "p1", "req-1", approved=False, session_id="s1", decision="cancel")
        assert routed is True
        transport.respond_to_permission_decision.assert_awaited_once_with(
            "req-1", "cancel")
        transport.respond_to_permission.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_decision_keeps_bool_path(self):
        from unittest.mock import AsyncMock, MagicMock
        from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
        mgr = SubAgentManager(
            process_manager=MagicMock(), registry=MagicMock(),
            setup_engine=MagicMock(), project_store=MagicMock(),
        )
        transport = MagicMock()
        transport._pending_approvals = {"req-1": {}}
        transport.respond_to_permission = AsyncMock()
        adapter = MagicMock()
        adapter._transport = transport
        mgr._adapters[("p1", "s1")] = {"codex": adapter}
        await mgr.resolve_sub_agent_approval("p1", "req-1", approved=False,
                                             session_id="s1")
        transport.respond_to_permission.assert_awaited_once_with("req-1", False)


class TestStartupModelResolution:
    """Cold-start 400 killed at the source (TASK-codex-startup-model):
    a FRESH thread never opens on the unqualified server default. The
    preference order over the live model/list is the point — a hardcoded
    single model would re-plant the trap on the next OpenAI model churn."""

    def _stub_list(self, t, ids):
        async def fake_request(method, params=None, timeout=30.0):
            assert method == "model/list"
            return {"data": [{"id": i} for i in ids]}
        t._request = fake_request

    @pytest.mark.asyncio
    async def test_picks_first_preference_when_present(self):
        t = _transport()
        self._stub_list(t, ["gpt-5.3-codex", "gpt-5.5", "gpt-5.2",
                            "gpt-5.4", "gpt-5.4-mini"])
        assert await t._resolve_startup_model() == "gpt-5.4-mini"

    @pytest.mark.asyncio
    async def test_skips_to_next_available_on_churn(self):
        # THE churn-robustness case — the reason for querying vs hardcoding.
        t = _transport()
        self._stub_list(t, ["gpt-5.3-codex", "gpt-5.5", "gpt-5.4"])
        assert await t._resolve_startup_model() == "gpt-5.4"
        self._stub_list(t, ["gpt-5.3-codex", "gpt-5.5"])
        assert await t._resolve_startup_model() == "gpt-5.5"

    @pytest.mark.asyncio
    async def test_non_codex_fallback_when_preferences_all_retired(self):
        # codex-class ids are the known-rejected class on ChatGPT auth.
        t = _transport()
        self._stub_list(t, ["gpt-9.9-codex", "gpt-9.9"])
        assert await t._resolve_startup_model() == "gpt-9.9"

    @pytest.mark.asyncio
    async def test_hard_fallback_when_list_empty(self):
        t = _transport()
        self._stub_list(t, [])
        assert await t._resolve_startup_model() == "gpt-5.4-mini"

    @pytest.mark.asyncio
    async def test_model_list_failure_degrades_loudly_never_blocks(self, caplog):
        import logging as _logging
        t = _transport()
        async def boom(method, params=None, timeout=30.0):
            raise RuntimeError("network down")
        t._request = boom
        with caplog.at_level(_logging.WARNING):
            assert await t._resolve_startup_model() == "gpt-5.4-mini"
        assert any("model/list" in r.message for r in caplog.records), \
            "degradation must be surfaced, not silent"

    def _stub_entries(self, t, entries):
        async def fake_request(method, params=None, timeout=30.0):
            assert method == "model/list"
            return {"data": entries}
        t._request = fake_request

    @pytest.mark.asyncio
    async def test_follows_the_lists_default_entry(self):
        # Codex 0.162.1 (2026-11): the catalog moved to gpt-6.x and none of the
        # preference names were listed; Codex marks its own pick isDefault.
        t = _transport()
        self._stub_entries(t, [{"id": "gpt-5.4-mini"},
                               {"id": "gpt-6.1-sol", "isDefault": True}])
        assert await t._resolve_startup_model() == "gpt-6.1-sol"

    @pytest.mark.asyncio
    async def test_a_rejected_model_is_never_picked_again(self):
        t = _transport()
        self._stub_entries(t, [{"id": "gpt-5.5", "isDefault": True},
                               {"id": "gpt-6-luna"}])
        assert await t._resolve_startup_model(exclude={"gpt-5.5"}) == "gpt-6-luna"


MODEL_NOT_FOUND = {"jsonrpc": "2.0", "method": "error", "params": {
    "error": {"message": '{"type":"error","status":400,"error":{"type":'
                         '"invalid_request_error","message":"The \'gpt-5.5\' model is '
                         'not supported when using Codex with a ChatGPT account.",'
                         '"code":"model_not_found"}}'},
    "willRetry": False, "threadId": "T1", "turnId": "U1"}}
TURN_FAILED = {"jsonrpc": "2.0", "method": "turn/completed", "params": {
    "threadId": "T1", "turn": {"id": "U1", "status": "failed"}}}


class TestRejectedStartupModel:
    """Codex serves model/list from ~/.codex/models_cache.json; a stale cache
    offered gpt-5.5, which the server had retired (Windows check 2026-11-05).
    A model Orbital picked itself is re-picked once and the same input
    re-sent; a model the user chose is the user's to change."""

    async def _frame(self, stdin, n, timeout=2.0):
        for _ in range(int(timeout / 0.01)):
            if len(stdin.frames) >= n:
                return stdin.frames[n - 1]
            await asyncio.sleep(0.01)
        raise AssertionError(f"no frame {n}: {stdin.frames}")

    async def _start_turn(self, t, stdin):
        task = asyncio.create_task(t.dispatch("do it"))
        start = await self._frame(stdin, 1)
        await t._route_server_message({"jsonrpc": "2.0", "id": start["id"],
                                       "result": {"turn": {"id": "U1"}}})
        await asyncio.wait_for(task, timeout=2.0)

    @pytest.mark.asyncio
    async def test_an_auto_picked_model_is_repicked_and_the_turn_resent(self):
        t, stdin = _wired()
        t._model, t._model_auto = "gpt-5.5", True
        await self._start_turn(t, stdin)
        await t._route_server_message(MODEL_NOT_FOUND)
        await t._route_server_message(TURN_FAILED)
        listing = await self._frame(stdin, 2)
        assert listing["method"] == "model/list"
        await t._route_server_message({"jsonrpc": "2.0", "id": listing["id"], "result": {
            "data": [{"id": "gpt-5.5"}, {"id": "gpt-6.1-sol", "isDefault": True}]}})
        resend = await self._frame(stdin, 3)
        assert resend["method"] == "turn/start"
        assert resend["params"]["model"] == "gpt-6.1-sol"
        assert resend["params"]["input"] == [{"type": "text", "text": "do it"}]
        assert _drain(t) == []  # the rejection never reached the transcript
        await t._route_server_message({"jsonrpc": "2.0", "id": resend["id"],
                                       "result": {"turn": {"id": "U2"}}})
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1", "turn": {"id": "U2", "status": "completed"}}})
        [done] = _drain(t)
        assert done.event_type == "turn_complete" and done.data["cause"] == "success"
        assert t._model == "gpt-6.1-sol"

    @pytest.mark.asyncio
    async def test_a_model_the_user_chose_fails_as_before(self):
        t, stdin = _wired()
        t._model, t._model_auto = "gpt-5.5", False
        await self._start_turn(t, stdin)
        await t._route_server_message(MODEL_NOT_FOUND)
        await t._route_server_message(TURN_FAILED)
        error, done = _drain(t)
        assert error.event_type == "error" and "model_not_found" in error.raw_text
        assert done.data["cause"] == "error"
        assert len(stdin.frames) == 1

    @pytest.mark.asyncio
    async def test_the_repick_is_tried_once(self):
        t, stdin = _wired()
        t._model, t._model_auto = "gpt-5.5", True
        t._model_repicked = True
        await self._start_turn(t, stdin)
        await t._route_server_message(MODEL_NOT_FOUND)
        await t._route_server_message(TURN_FAILED)
        error, done = _drain(t)
        assert error.event_type == "error" and done.data["cause"] == "error"


class TestOrbitalEnvThroughConfig:
    """A user's ``shell_environment_policy.inherit = "core"`` keeps the
    process env's ORBITAL_* away from every command Codex runs, so the job
    launcher saw no session. The thread's own config sets them per key and
    leaves the user's policy otherwise alone."""

    def test_fresh_and_resumed_threads_carry_the_orbital_env(self):
        t = _transport()
        t._orbital_env = {"ORBITAL_SESSION_ID": "后台任务_b7aacb56", "ORBITAL_AGENT": "codex"}
        expected = {"shell_environment_policy.set.ORBITAL_SESSION_ID": "后台任务_b7aacb56",
                    "shell_environment_policy.set.ORBITAL_AGENT": "codex"}
        method, params = t._thread_open_request("/w")
        assert method == "thread/start" and params["config"] == expected
        t._resume_session_id = "R1"
        method, params = t._thread_open_request("/w")
        assert method == "thread/resume" and params["config"] == expected

    def test_no_orbital_env_sends_no_config(self):
        t = _transport()
        _method, params = t._thread_open_request("/w")
        assert "config" not in params

    def test_start_keeps_only_orbitals_own_variables(self):
        assert CodexTransport._orbital_env_of(
            {"ORBITAL_SESSION_ID": "s", "OPENAI_API_KEY": "sk-x", "PATH": "p"}
        ) == {"ORBITAL_SESSION_ID": "s"}


# ---------------------------------------------------------------------------
# P3-B: display-only sub-agent usage capture (thread/tokenUsage/updated)
# ---------------------------------------------------------------------------

def _token_usage_notif(thread_id, turn_id, *, last, total=None):
    """A verbatim-shaped thread/tokenUsage/updated notification.

    Schema [OBSERVED] in artifacts-2026-06-06-codex-lifecycle/.../traces:
    params = {threadId, turnId, tokenUsage: {last, total, modelContextWindow?}}.
    """
    return {
        "jsonrpc": "2.0",
        "method": "thread/tokenUsage/updated",
        "params": {
            "threadId": thread_id,
            "turnId": turn_id,
            "tokenUsage": {
                "last": last,
                "total": total if total is not None else last,
                "modelContextWindow": 258400,
            },
        },
    }


def _ledger_lines(workspace):
    from agent_os.budget.ledger import ledger_path
    path = ledger_path(workspace)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _capturing_transport(workspace):
    """A transport wired to a real workspace so append_event lands on disk."""
    t = _transport()
    t._workspace = str(workspace)
    return t


class TestCodexUsageCapture:
    @pytest.mark.asyncio
    async def test_repeated_notifications_one_event_with_the_turn_s_requests(self, tmp_path):
        """The notification fires once per model request with the thread's
        cumulative `total` and that request's `last`; a turn of several
        requests is their sum. We ledger exactly ONE event for the turn (emit
        on the turn boundary), the sum of each request's `last`; a request
        reported twice (the same `total`) counts once. Codex's own rollout
        counts the same way (and the plugin's reader, tokens.read_codex)."""
        t = _capturing_transport(tmp_path)
        t._begin_turn()
        t._turn_id = "U1"
        # First request of the turn: last == total.
        await t._route_server_message(_token_usage_notif(
            "T1", "U1",
            last={"totalTokens": 12189, "inputTokens": 11914,
                  "cachedInputTokens": 9088, "outputTokens": 275,
                  "reasoningOutputTokens": 137}))
        second = _token_usage_notif(
            "T1", "U1",
            last={"totalTokens": 12308, "inputTokens": 12223,
                  "cachedInputTokens": 11648, "outputTokens": 85,
                  "reasoningOutputTokens": 56},
            total={"totalTokens": 24497, "inputTokens": 24137,
                   "cachedInputTokens": 20736, "outputTokens": 360,
                   "reasoningOutputTokens": 193})
        # Second request (the cumulative total is the two requests' sum),
        # reported twice.
        await t._route_server_message(second)
        await t._route_server_message(second)
        # No ledger line until the turn boundary.
        assert _ledger_lines(tmp_path) == []
        # Turn completes → exactly one event: both requests, once each.
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1",
                       "turn": {"id": "U1", "status": "completed"}}})
        lines = _ledger_lines(tmp_path)
        assert len(lines) == 1
        ev = lines[0]
        assert ev["source"] == "subagent:codex"
        assert ev["provider"] == "openai"
        assert ev["session_id"] == "T1"
        # Subset semantics per request, summed: uncached = (11914 - 9088) +
        # (12223 - 11648) = 3401; cache_read = 9088 + 11648; out = 275 + 85.
        assert ev["uncached_input"] == 3401
        assert ev["cache_read"] == 20736
        assert ev["cache_write"] == 0
        assert ev["output"] == 360
        # Disjoint sum reconstructs the turn's growth of the thread's total.
        assert (ev["uncached_input"] + ev["cache_read"]
                + ev["cache_write"] + ev["output"]) == 24497
        # Codex emits no cost.
        assert "reported_cost" not in ev

    @pytest.mark.asyncio
    async def test_multi_turn_one_event_per_turn(self, tmp_path):
        """Two turns in one thread → one ledger event per (threadId, turnId)."""
        t = _capturing_transport(tmp_path)
        # Turn 1.
        t._begin_turn()
        t._turn_id = "U1"
        await t._route_server_message(_token_usage_notif(
            "T1", "U1",
            last={"totalTokens": 12104, "inputTokens": 11989,
                  "cachedInputTokens": 9088, "outputTokens": 115,
                  "reasoningOutputTokens": 0}))
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1",
                       "turn": {"id": "U1", "status": "completed"}}})
        # Turn 2.
        t._begin_turn()
        t._turn_id = "U2"
        await t._route_server_message(_token_usage_notif(
            "T1", "U2",
            last={"totalTokens": 12257, "inputTokens": 12251,
                  "cachedInputTokens": 12160, "outputTokens": 6,
                  "reasoningOutputTokens": 0}))
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1",
                       "turn": {"id": "U2", "status": "completed"}}})
        lines = _ledger_lines(tmp_path)
        assert len(lines) == 2
        # Turn 1: uncached = 11989 - 9088 = 2901, out 115.
        assert lines[0]["uncached_input"] == 2901
        assert lines[0]["output"] == 115
        # Turn 2: uncached = 12251 - 12160 = 91, out 6.
        assert lines[1]["uncached_input"] == 91
        assert lines[1]["output"] == 6

    @pytest.mark.asyncio
    async def test_turn_with_no_usage_emits_no_ledger_line(self, tmp_path):
        """A turn that never received a tokenUsage notification ledgers nothing
        (and still completes cleanly)."""
        t = _capturing_transport(tmp_path)
        t._begin_turn()
        t._turn_id = "U1"
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1",
                       "turn": {"id": "U1", "status": "completed"}}})
        assert _ledger_lines(tmp_path) == []
        # turn_complete still flowed.
        assert any(e.event_type == "turn_complete" for e in _drain(t))

    @pytest.mark.asyncio
    async def test_malformed_notification_skipped_turn_unaffected(self, tmp_path):
        """A tokenUsage notification missing the `last` breakdown is skipped;
        the turn is unaffected and ledgers nothing."""
        t = _capturing_transport(tmp_path)
        t._begin_turn()
        t._turn_id = "U1"
        # Missing tokenUsage.last entirely.
        await t._route_server_message({"jsonrpc": "2.0",
            "method": "thread/tokenUsage/updated",
            "params": {"threadId": "T1", "turnId": "U1",
                       "tokenUsage": {"total": {"totalTokens": 5}}}})
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1",
                       "turn": {"id": "U1", "status": "completed"}}})
        assert _ledger_lines(tmp_path) == []

    @pytest.mark.asyncio
    async def test_tokenusage_notification_emits_no_transport_event(self, tmp_path):
        """The notification must NEVER produce a transport event (it cannot
        drive idle) — only the deferred ledger write happens on turn boundary."""
        t = _capturing_transport(tmp_path)
        t._begin_turn()
        t._turn_id = "U1"
        await t._route_server_message(_token_usage_notif(
            "T1", "U1",
            last={"totalTokens": 12104, "inputTokens": 11989,
                  "cachedInputTokens": 9088, "outputTokens": 115,
                  "reasoningOutputTokens": 0}))
        assert _drain(t) == []  # no event queued by the notification itself

    @pytest.mark.asyncio
    async def test_capture_never_raises_on_bad_workspace(self):
        """An unwritable workspace must not propagate out of capture."""
        t = _transport()
        t._workspace = ""  # ledger_path("") unwritable; swallowed
        t._begin_turn()
        t._turn_id = "U1"
        await t._route_server_message(_token_usage_notif(
            "T1", "U1",
            last={"totalTokens": 100, "inputTokens": 90,
                  "cachedInputTokens": 10, "outputTokens": 10,
                  "reasoningOutputTokens": 0}))
        # Must NOT raise.
        await t._route_server_message({"jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": "T1",
                       "turn": {"id": "U1", "status": "completed"}}})


class _FakePopen:
    """Popen stand-in with a real StreamReader stdout and a kill recorder."""
    pid = 4242
    returncode = None

    def __init__(self, stdout=None, stderr=None):
        self.stdout = stdout
        self.stderr = stderr
        self.kill_calls = 0

    def kill(self):
        self.kill_calls += 1


def _default_limit_reader() -> asyncio.StreamReader:
    # Mirror the asyncio default limit (2**16) that create_subprocess_exec
    # applies when no explicit limit is passed — the regression trigger.
    return asyncio.StreamReader(limit=2**16)


def _notif(method: str, params: dict) -> bytes:
    return (json.dumps({"jsonrpc": "2.0", "method": method,
                        "params": params}) + "\n").encode("utf-8")


class TestReadLoopResilience:
    """Regression: incidents 2026-07-02 / 2026-07-17 — a codex app-server
    event line >64 KiB (broad `rg` output) killed _read_loop with
    ValueError('Separator is not found, and chunk exceed the limit'),
    closing the turn as an error while codex kept running orphaned."""

    @pytest.mark.asyncio
    async def test_read_loop_survives_oversized_event_line(self):
        t = _transport()
        reader = _default_limit_reader()
        # A commandExecution completion whose aggregatedOutput pushes the
        # JSON-RPC line well past the 64 KiB reader limit (the 15:40
        # incident's rg output, to scale).
        big_item = {"type": "commandExecution", "id": "call_big",
                    "command": "rg -n -i \"orbital|pitch\" .",
                    "status": "completed", "exitCode": 0,
                    "aggregatedOutput": "match\n" * 20000}  # ~120 KiB
        reader.feed_data(_notif("item/completed", {"item": big_item}))
        reader.feed_data(_notif("item/completed", {"item": {
            "type": "agentMessage", "id": "msg_1", "text": "Take.",
            "phase": "final_answer"}}))
        reader.feed_data(_notif("turn/completed", {"threadId": "T1", "turn": {
            "id": "U1", "status": "completed", "durationMs": 100}}))
        reader.feed_eof()

        popen = _FakePopen(stdout=reader)
        t._popen = popen
        t._alive = True
        t._begin_turn()
        t._turn_id = "U1"

        await t._read_loop()

        events = _drain(t)
        kinds = [e.event_type for e in events]
        # The oversized line is PARSED (tool_use present), the message and
        # the SUCCESS turn_complete follow — no error close, no kill.
        assert kinds == ["tool_use", "message", "turn_complete"]
        assert events[0].data["tool_input"]["command"].startswith("rg ")
        assert events[2].data["cause"] == "success"
        assert popen.kill_calls == 0

    @pytest.mark.asyncio
    async def test_read_loop_kills_process_and_logs_on_fatal_error(self, caplog):
        # Any non-cancel reader death must (a) be logged NOW (not at GC as
        # "Task exception was never retrieved"), (b) kill the codex process
        # so it cannot run on orphaned (the 13:21 zombie, pid 75807), and
        # (c) still close the turn honestly. The coroutine must not raise.
        t = _transport()

        class _ExplodingStream:
            def readuntil(self, *_a, **_k):
                raise RuntimeError("wire torn")

        popen = _FakePopen(stdout=_ExplodingStream())
        t._popen = popen
        t._alive = True
        t._begin_turn()

        import logging as _logging
        with caplog.at_level(_logging.ERROR):
            await t._read_loop()  # must NOT raise

        [event] = _drain(t)
        assert event.event_type == "turn_complete"
        assert event.data["cause"] == "error"
        assert popen.kill_calls == 1
        assert any("read" in r.message.lower() for r in caplog.records)
        assert t._alive is False

    @pytest.mark.asyncio
    async def test_drain_stderr_survives_oversized_line(self):
        # Same defect class on the stderr drain: stopping the drain on an
        # oversized line lets the OS pipe buffer fill and block the child.
        t = _transport()
        reader = _default_limit_reader()
        reader.feed_data(b"E" * (2**17) + b"\n")   # 128 KiB stderr line
        reader.feed_data(b"normal stderr line\n")
        reader.feed_eof()
        t._popen = _FakePopen(stderr=reader)
        await t._drain_stderr()
        assert reader.at_eof()  # drained to completion, not aborted mid-way


class TestWindowsSandboxNote:
    """Windows smoke 2026-11-03, decision 1: Codex's own Windows sandbox
    failing to provision is Codex's access control, which Orbital inherits.
    The transport queues one plain note per worker; ProcessManager puts it
    on the turn's result so the manager tells the user where the fix is."""

    _FAILED = {"type": "commandExecution", "id": "call_1", "command": "dir",
               "cwd": "C:\\ws", "status": "failed", "exitCode": None,
               "aggregatedOutput": "Failed to create unified exec process: "
                                   "helper_unknown_error: setup refresh had errors"}

    @pytest.mark.asyncio
    async def test_failed_command_with_the_signature_queues_the_note_once(self):
        from agent_os.agent.transports.codex_transport import WINDOWS_SANDBOX_NOTE
        t = _transport()
        for _ in range(2):
            await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
                                           "params": {"item": dict(self._FAILED)}})
        events = _drain(t)
        assert [e.event_type for e in events] == ["tool_use", "tool_use"]
        assert events[0].data["is_error"] is True
        assert t.take_notes() == [WINDOWS_SANDBOX_NOTE]
        assert t.take_notes() == []  # taken once, said once
        assert "codex doctor" in WINDOWS_SANDBOX_NOTE
        assert "~/.codex/config.toml" in WINDOWS_SANDBOX_NOTE

    @pytest.mark.asyncio
    async def test_error_notification_with_the_signature_queues_the_note(self):
        from agent_os.agent.transports.codex_transport import WINDOWS_SANDBOX_NOTE
        t = _transport()
        await t._route_server_message({"jsonrpc": "2.0", "method": "error", "params": {
            "error": {"message": "helper_unknown_error: setup refresh had errors"},
            "willRetry": False}})
        [event] = _drain(t)
        assert event.event_type == "error"
        assert t.take_notes() == [WINDOWS_SANDBOX_NOTE]

    @pytest.mark.asyncio
    async def test_an_ordinary_failure_queues_nothing(self):
        t = _transport()
        item = dict(self._FAILED, aggregatedOutput="ls: cannot access 'x': No such file", exitCode=2)
        await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
                                       "params": {"item": item}})
        _drain(t)
        assert t.take_notes() == []

    @pytest.mark.asyncio
    async def test_codex_quoting_the_error_in_its_answer_queues_the_note(self):
        # Where Codex puts the text depends on its version: the spawn failure
        # may reach Orbital only as Codex's own explanation.
        from agent_os.agent.transports.codex_transport import WINDOWS_SANDBOX_NOTE
        t = _transport()
        await t._route_server_message({"jsonrpc": "2.0", "method": "item/completed",
            "params": {"item": {"type": "agentMessage", "id": "msg_1", "phase": "final_answer",
                                "text": "I can't run commands here: every call fails with "
                                        "`helper_unknown_error: setup refresh had errors`."}}})
        [event] = _drain(t)
        assert event.event_type == "message"
        assert t.take_notes() == [WINDOWS_SANDBOX_NOTE]


# ---------------------------------------------------------------------------
# Spec 184 §5.3: Codex reports whether the dispatch tool mounted, with one
# mcpServerStatus/list under one explicit budget, decided from `tools` only.
# ---------------------------------------------------------------------------


def _status_entry(name="orbital", tools=("dispatch",), runtime="connected"):
    return {"name": name, "tools": {t: {"name": t} for t in tools},
            "runtimeStatus": runtime, "authStatus": "bearerToken"}


class TestDispatchMountCheck:
    def _t(self):
        t = _transport(dispatch_url="http://127.0.0.1:8541/mcp")
        calls = []
        return t, calls

    def _answer(self, t, calls, result=None, exc=None):
        async def fake_request(method, params=None, timeout=30.0):
            calls.append((method, params, timeout))
            if exc is not None:
                raise exc
            return result
        t._request = fake_request

    def test_a_seat_holder_starts_out_mounted_and_a_plain_worker_does_not(self):
        assert CodexTransport(dispatch_url="http://127.0.0.1:1/mcp").dispatch_mounted is True
        assert CodexTransport().dispatch_mounted is False

    @pytest.mark.asyncio
    async def test_orbital_with_dispatch_is_mounted(self):
        t, calls = self._t()
        self._answer(t, calls, {"data": [_status_entry("computer-use", ("click",)),
                                         _status_entry()]})
        await t._check_dispatch_mount()
        assert t.dispatch_mounted is True
        from agent_os.agent.transports.codex_transport import DISPATCH_CHECK_BUDGET_S
        assert calls == [("mcpServerStatus/list",
                          {"threadId": "T1", "detail": "toolsAndAuthOnly"},
                          DISPATCH_CHECK_BUDGET_S)]
        assert DISPATCH_CHECK_BUDGET_S == 6.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("runtime", ["connected", "starting", "failed", None])
    async def test_orbital_without_dispatch_is_not_mounted_whatever_runtime_says(self, runtime):
        t, calls = self._t()
        self._answer(t, calls, {"data": [_status_entry(tools=(), runtime=runtime)]})
        await t._check_dispatch_mount()
        assert t.dispatch_mounted is False
        assert len(calls) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("result", [
        {"data": []},                                    # no orbital entry
        {"data": [_status_entry("other", ())]},
        {},
    ])
    async def test_no_orbital_entry_stays_mounted(self, result):
        t, calls = self._t()
        self._answer(t, calls, result)
        await t._check_dispatch_mount()
        assert t.dispatch_mounted is True

    @pytest.mark.asyncio
    async def test_a_failed_request_stays_mounted(self):
        from agent_os.agent.transports.codex_transport import CodexRpcError
        t, calls = self._t()
        self._answer(t, calls, exc=CodexRpcError("mcpServerStatus/list",
                                                 {"code": -32601, "message": "no method"}))
        await t._check_dispatch_mount()
        assert t.dispatch_mounted is True
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_a_timeout_stays_mounted_and_returns_within_the_budget(self, monkeypatch):
        import time
        from agent_os.agent.transports import codex_transport as ct
        monkeypatch.setattr(ct, "DISPATCH_CHECK_BUDGET_S", 0.2)
        t, stdin = _wired(dispatch_url="http://127.0.0.1:8541/mcp")
        started = time.monotonic()
        await t._check_dispatch_mount()          # nobody ever answers
        assert time.monotonic() - started < 1.0
        assert t.dispatch_mounted is True
        assert [f["method"] for f in stdin.frames] == ["mcpServerStatus/list"]
        assert t._response_futures == {}

    @pytest.mark.asyncio
    async def test_start_runs_the_check_once_after_the_thread_opens_for_a_seat_holder(
            self, monkeypatch):
        t = CodexTransport(dispatch_url="http://127.0.0.1:8541/mcp")
        order = []
        await self._start(t, monkeypatch, order)
        assert order == ["open", "check"]

    @pytest.mark.asyncio
    async def test_start_skips_the_check_without_a_dispatch_url(self, monkeypatch):
        t = CodexTransport()
        order = []
        await self._start(t, monkeypatch, order)
        assert order == ["open"]

    async def _start(self, t, monkeypatch, order):
        from agent_os.agent.transports import codex_transport as ct

        class _P:
            pid = os.getpid()
            stdin = _FakeStdin()
            returncode = None

        async def fake_exec(*a, **kw):
            return _P()

        async def nothing(*a, **kw):
            return None

        async def fake_request(method, params=None, timeout=30.0):
            return {}

        async def open_thread(workspace):
            order.append("open")

        async def check():
            order.append("check")

        monkeypatch.setattr(ct.asyncio, "create_subprocess_exec", fake_exec)
        monkeypatch.setattr(t, "_read_loop", nothing)
        monkeypatch.setattr(t, "_drain_stderr", nothing)
        monkeypatch.setattr(t, "_publish_rate_limits", nothing)
        monkeypatch.setattr(t, "_publish_skills", nothing)
        monkeypatch.setattr(t, "_request", fake_request)
        monkeypatch.setattr(t, "_notify", nothing)
        monkeypatch.setattr(t, "_open_thread", open_thread)
        monkeypatch.setattr(t, "_check_dispatch_mount", check)
        monkeypatch.setattr("agent_os.utils.windows_job.assign_worker", lambda pid: None)
        await t.start("/fake/codex", [], "/ws", {})

    @pytest.mark.asyncio
    async def test_a_failed_startup_notification_for_orbital_logs_one_warning(self, caplog):
        t, _ = self._t()
        with caplog.at_level("WARNING", logger="agent_os.agent.transports.codex_transport"):
            await t._route_server_message({"jsonrpc": "2.0",
                "method": "mcpServer/startupStatus/updated",
                "params": {"name": "orbital", "status": "failed", "threadId": "T1",
                           "error": "MCP client for `orbital` failed to start: refused"}})
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "failed to start: refused" in warnings[0].getMessage()
        assert t.dispatch_mounted is True      # logging only, no state
        assert _drain(t) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("params", [
        {"name": "computer-use", "status": "failed", "error": "nope"},
        {"name": "orbital", "status": "starting"},
        {"name": "orbital", "status": "ready"},
    ])
    async def test_other_startup_notifications_say_nothing(self, caplog, params):
        t, _ = self._t()
        with caplog.at_level("WARNING", logger="agent_os.agent.transports.codex_transport"):
            await t._route_server_message({"jsonrpc": "2.0",
                "method": "mcpServer/startupStatus/updated", "params": params})
        assert [r for r in caplog.records if r.levelname == "WARNING"] == []
        assert _drain(t) == []
