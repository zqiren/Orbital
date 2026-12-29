# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Ask an agent ONE question, outside the user's chats.

Two callers. The Workbench (2026-11-23) asks with every message sent and
keeps to Claude Code (``--no-session-persistence``, no tools, no MCP servers,
one turn) and Codex (an ``ephemeral`` thread: no rollout file, read-only
sandbox, no plugins, connectors, hooks or MCP servers), which leave nothing
in the user's tool. A question about a project's memory (spec 236) goes to
every agent that returns an answer: also Pi and the ACP agents. A terminal
agent is refused without spawning anything. The transports are the ones
workers already run on, in an ``ephemeral`` mode; the CLIs are faked here.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent.transports import codex_transport
from agent_os.agent.transports.codex_transport import CodexTransport
from agent_os.agent.transports.sdk_transport import SDKTransport
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager


# ── SDKTransport ephemeral mode ─────────────────────────────────────────

async def _sdk_options(transport) -> dict:
    with patch("agent_os.agent.transports.sdk_transport.ClaudeSDKClient") as client, \
         patch("agent_os.agent.transports.sdk_transport.ClaudeAgentOptions") as options:
        client.return_value.connect = AsyncMock()
        client.return_value.get_server_info = AsyncMock(return_value={})
        await transport.start("claude", [], "/neutral")
        return options.call_args[1]


@pytest.mark.asyncio
async def test_sdk_ephemeral_leaves_no_session_and_has_no_tools():
    opts = await _sdk_options(SDKTransport(ephemeral=True))
    assert opts["extra_args"] == {"no-session-persistence": None}
    assert opts["tools"] == []
    assert opts["strict_mcp_config"] is True
    assert opts["max_turns"] == 1
    assert opts["cwd"] == "/neutral"


@pytest.mark.asyncio
async def test_sdk_worker_mode_is_unchanged():
    opts = await _sdk_options(SDKTransport())
    for key in ("tools", "strict_mcp_config", "max_turns"):
        assert key not in opts
    # Steering (2026-11-26): a worker asks the CLI to echo the user messages
    # it writes, and keeps persisting its session. 2026-12-09: Bypass
    # Permissions is offered (not on) so the mode pill can switch to it live.
    assert opts["extra_args"] == {"replay-user-messages": None,
                                  "allow-dangerously-skip-permissions": None}


def test_sdk_options_know_every_ephemeral_field():
    """The installed SDK must render each option, or a session would be
    written (``extra_args`` carries the flag the CLI itself documents)."""
    from claude_agent_sdk import ClaudeAgentOptions
    fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", {})
    assert {"extra_args", "tools", "strict_mcp_config", "max_turns"} <= set(fields)


# ── CodexTransport ephemeral mode ───────────────────────────────────────

def test_codex_ephemeral_thread_writes_no_rollout_and_runs_nothing():
    t = CodexTransport(ephemeral=True)
    method, params = t._thread_open_request("/neutral")
    assert method == "thread/start"
    assert params["ephemeral"] is True
    assert params["approvalPolicy"] == "never"
    assert params["sandbox"] == "read-only"
    # Read of the config failed (or none was made): the switches alone.
    assert params["config"] == SWITCHES
    assert params["cwd"] == "/neutral"


SWITCHES = {"features.plugins": False, "features.apps": False, "features.hooks": False}
SOL = "gpt-6.2-sol"


async def _codex_open(config, *, model=None, **kwargs):
    """The requests a Codex transport sends to open its thread, with
    ``config/read`` answering ``config`` (or failing with it)."""
    t, calls = CodexTransport(**kwargs), []
    t._model, t._model_auto = model, bool(model)      # as ask_once and start() leave them

    async def request(method, params=None, timeout=30.0):
        calls.append((method, params))
        answer = {"config/read": config if isinstance(config, Exception) else {"config": config},
                  "model/list": {"data": [{"id": "listed", "isDefault": True}]},
                  "thread/start": {"thread": {"id": "T1"}}}[method]
        if isinstance(answer, Exception):
            raise answer
        return answer
    t._request = request
    await t._open_thread("/neutral")
    return t, calls, dict(calls)["thread/start"]


@pytest.mark.asyncio
async def test_codex_question_switches_off_each_server_of_the_users_config():
    config = {"model": "m", "mcp_servers": {"node_repl": {"command": "x"}, "a.b": {"url": "u"}}}
    _t, calls, params = await _codex_open(config, ephemeral=True)
    assert params["config"] == {**SWITCHES, "mcp_servers": {
        "node_repl": {"enabled": False}, "a.b": {"enabled": False}}}
    # One read serves the servers and the model.
    assert [c[0] for c in calls] == ["config/read", "thread/start"]
    # A chat's thread is as before.
    _t, _calls, params = await _codex_open(config)
    assert "config" not in params


@pytest.mark.asyncio
async def test_codex_question_goes_on_when_the_config_cannot_be_read():
    _t, calls, params = await _codex_open(RuntimeError("old CLI"), ephemeral=True, model=SOL)
    assert params["config"] == SWITCHES and params["model"] == SOL
    assert [c[0] for c in calls] == ["config/read", "thread/start"]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, model, sent", [
    (None, "gpt-6-luna", SOL), ("openai", "gpt-6-luna", SOL),
    ("my-gateway", "gateway-model", None),     # Codex uses what its config names
])
async def test_codex_question_model_is_only_for_openais_own_provider(provider, model, sent):
    t, _calls, params = await _codex_open(
        {"model": model, "model_provider": provider}, ephemeral=True, model=SOL)
    assert params.get("model") == sent
    assert t._model_auto is (sent is not None)


@pytest.mark.asyncio
async def test_a_model_from_orbitals_settings_is_the_users_on_any_provider():
    """The Workbench gives no model: what the user set stays."""
    t = CodexTransport(ephemeral=True)
    t._model = "users-pick"
    t._request = AsyncMock(side_effect=[
        {"config": {"model_provider": "my-gateway"}}, {"thread": {"id": "T1"}}])
    await t._open_thread("/neutral")
    assert t._request.await_args.args[1]["model"] == "users-pick"


def test_codex_worker_thread_is_unchanged():
    t = CodexTransport()
    _method, params = t._thread_open_request("/ws")
    assert "ephemeral" not in params
    assert "mcp_servers" not in (params.get("config") or {})


def test_codex_ephemeral_skips_the_worker_side_reads():
    t = CodexTransport(ephemeral=True)
    assert t._background_reads is False
    assert CodexTransport()._background_reads is True


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral, then, reply", [
    (True, None, "Error: codex is waiting to try again: Reconnecting... 1/5"),
    (True, "item/started", "done"),     # the connection came back
    (False, None, "done"),              # a chat waits as Codex does
])
async def test_codex_one_off_question_does_not_wait_out_a_refusal(monkeypatch, ephemeral, then, reply):
    """A refused request (HTTP 429) can make Codex wait for minutes and ask
    again next to the user's own message. A one-off question gives up."""
    monkeypatch.setattr(codex_transport, "ONE_OFF_RETRY_WAIT_S", 0.05)
    t = CodexTransport(ephemeral=ephemeral)

    async def dispatch(_message):
        t._turn_done = asyncio.Event()
        await t._on_notification({"method": "error", "params": {
            "willRetry": True, "error": {"message": "Reconnecting... 1/5"}}})
        if then:
            await t._on_notification({"method": then, "params": {"item": {"type": "reasoning"}}})

        async def end():
            await asyncio.sleep(0.3)
            t._final_texts = ["done"]
            t.last_turn_cause = "success"
            t._turn_done.set()
        dispatch.task = asyncio.ensure_future(end())
    monkeypatch.setattr(t, "dispatch", dispatch)
    assert await t.send("q") == reply
    await dispatch.task


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral, reply", [
    (True, "Error: the turn did not complete (error)"), (False, '{"half": 1}')])
async def test_codex_half_an_answer_of_a_failed_turn_is_no_answer(monkeypatch, ephemeral, reply):
    t = CodexTransport(ephemeral=ephemeral)

    async def dispatch(_message):
        t._turn_done = asyncio.Event()
        t._final_texts = ['{"half": 1}']
        await t._on_notification({"method": "turn/completed", "params": {
            "turn": {"id": "U1", "status": "failed"}}})
    monkeypatch.setattr(t, "dispatch", dispatch)
    assert await t.send("q") == reply


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral, cause, reply", [
    (True, "success", '{"a": 1}'), (True, "error", "Error: the turn did not complete (error)"),
    (False, "error", '{"a": 1}')])
async def test_sdk_half_an_answer_of_a_failed_turn_is_no_answer(monkeypatch, ephemeral, cause, reply):
    t = SDKTransport(ephemeral=ephemeral)
    t._client = object()

    async def dispatch(_message):
        t._dispatch_text = ['{"a": 1}']
        t._dispatch_done = asyncio.get_running_loop().create_future()
        t._dispatch_done.set_result(cause)
    monkeypatch.setattr(t, "dispatch", dispatch)
    assert await t.send("q") == reply


# ── SubAgentManager.can_ask_once / ask_once ─────────────────────────────

def _bundled_registry():
    from agent_os.agents.registry import AgentRegistry
    registry = AgentRegistry()
    registry.load_directory(os.path.normpath(os.path.join(
        os.path.dirname(__file__), os.pardir, os.pardir, "agent_os", "agents", "manifests")))
    return registry


def _bundled_manager(tmp_path, *, args=(), statuses=()):
    """The real manifests and the real settings store, on a scratch folder."""
    from agent_os.daemon_v2.sub_agent_config_store import SubAgentConfigStore
    registry = _bundled_registry()
    setup = MagicMock()
    store = setup.sub_agent_config_store = SubAgentConfigStore(str(tmp_path / "sub_agents.json"))
    setup.data_dir = str(tmp_path / "data")
    setup.get_adapter_config.side_effect = lambda slug, project_workspace: {
        "command": f"/bin/{slug}", "env": {"X": "1"}, "workspace": project_workspace,
        "args": [*args, *registry.get(slug).runtime.args, *store.build_extra_args(slug)],
        "acp_config_options": store.build_acp_config_options(slug)}
    setup.check_all_cached.return_value = list(statuses)
    return SubAgentManager(process_manager=MagicMock(), registry=registry, setup_engine=setup), store


def _manager(transport_by_slug: dict[str, str], *, statuses=None):
    registry = MagicMock()
    registry.get.side_effect = lambda slug: (
        SimpleNamespace(slug=slug, name=slug, runtime=SimpleNamespace(
            transport=transport_by_slug[slug], mode="pipe", config_template=None))
        if slug in transport_by_slug else None)
    setup = MagicMock()
    setup.get_adapter_config.side_effect = lambda slug, project_workspace: {
        "command": f"/bin/{slug}", "args": ["--model", "m-1"], "env": {"X": "1"},
        "workspace": project_workspace}
    setup.check_all_cached.return_value = statuses or []
    return SubAgentManager(process_manager=MagicMock(), registry=registry, setup_engine=setup)


def test_only_sdk_and_codex_app_server_can_ask_once():
    mgr = _manager({"claude-code": "sdk", "codex": "codex-appserver",
                    "kimi-code": "acp-sdk", "aider": "pty", "pi": "pi-rpc"})
    assert mgr.can_ask_once("claude-code") is True
    assert mgr.can_ask_once("codex") is True
    for slug in ("kimi-code", "aider", "pi", "nope"):
        assert mgr.can_ask_once(slug) is False


def test_every_listed_agent_can_answer_a_question_about_memory():
    """Spec 236: no list of agents. Read from the transport."""
    registry = _bundled_registry()
    setup = MagicMock()
    setup.check_all_cached.return_value = []
    mgr = SubAgentManager(process_manager=MagicMock(), registry=registry, setup_engine=setup)
    can = {m.slug for m in registry.list_all() if mgr.can_ask_once(m.slug, memory=True)}
    everyone = {m.slug for m in registry.list_all()}
    assert everyone - can == {"built-in", "aider", "continue-cli"}
    assert len(can) == 20                      # Claude Code, Codex, Pi, 17 over ACP
    assert mgr.can_ask_once("nope", memory=True) is False


def test_the_bundled_registry_never_lets_antigravity_route():
    """Merge check (Welcome × Antigravity, 2026-11-24): with the real
    manifests, keyless routing can still only ask Claude Code or Codex.
    Antigravity runs on ACP (session/new writes into agy's own history), so
    it is skipped wherever it sits in the registry order."""
    registry = _bundled_registry()
    setup = MagicMock()
    setup.check_all_cached.return_value = []
    mgr = SubAgentManager(process_manager=MagicMock(), registry=registry, setup_engine=setup)
    assert registry.get("antigravity") is not None
    assert registry.get("gemini-cli") is None
    assert mgr.can_ask_once("antigravity") is False
    assert mgr.can_ask_once("claude-code") is True
    assert mgr.can_ask_once("codex") is True


def test_an_agent_whose_login_expired_cannot_ask_once():
    expired = SimpleNamespace(slug="claude-code", auth_expired=True)
    fine = SimpleNamespace(slug="codex", auth_expired=False)
    mgr = _manager({"claude-code": "sdk", "codex": "codex-appserver"},
                   statuses=[expired, fine])
    assert mgr.can_ask_once("claude-code") is False
    assert mgr.can_ask_once("claude-code", memory=True) is False
    assert mgr.can_ask_once("codex") is True


class FakeTransport:
    instances: list = []
    ledger_workspace = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = None
        self.sent = []
        self.stopped = False
        self.fail = None
        FakeTransport.instances.append(self)

    async def start(self, command, args, workspace, env=None):
        self.started = (command, list(args), workspace, dict(env or {}))

    async def send(self, message):
        self.sent.append(message)
        if FakeTransport.fail:
            raise FakeTransport.fail
        return '{"project": "p1"}'

    async def stop(self):
        self.stopped = True


@pytest.fixture
def fake_transports(monkeypatch):
    import agent_os.agent.transports.acp_sdk_transport as ax
    import agent_os.agent.transports.codex_transport as cx
    import agent_os.agent.transports.pi_rpc_transport as px
    import agent_os.agent.transports.sdk_transport as sx
    FakeTransport.instances = []
    FakeTransport.fail = None
    monkeypatch.setattr(sx, "SDKTransport", FakeTransport)
    monkeypatch.setattr(cx, "CodexTransport", FakeTransport)
    monkeypatch.setattr(ax, "ACPSDKTransport", FakeTransport)
    monkeypatch.setattr(px, "PiRPCTransport", FakeTransport)
    return FakeTransport


@pytest.mark.asyncio
async def test_ask_once_runs_one_ephemeral_turn_and_stops(fake_transports):
    mgr = _manager({"claude-code": "sdk", "codex": "codex-appserver"})
    assert await mgr.ask_once("claude-code", "route this", cwd="/neutral") == '{"project": "p1"}'
    assert await mgr.ask_once("codex", "route this", cwd="/neutral") == '{"project": "p1"}'
    sdk, codex = fake_transports.instances
    assert sdk.kwargs["ephemeral"] is True and codex.kwargs["ephemeral"] is True
    # The worker's own model setting rides along, as on a dispatch.
    assert sdk.kwargs["model"] == "m-1"
    for t, slug in ((sdk, "claude-code"), (codex, "codex")):
        command, args, workspace, env = t.started
        assert command == f"/bin/{slug}" and workspace == "/neutral"
        assert env["X"] == "1" and "CLAUDECODE" not in env
        assert t.sent == ["route this"] and t.stopped is True
    # The config is resolved for the neutral folder, never a project.
    calls = mgr._setup_engine.get_adapter_config.call_args_list
    assert all(c.kwargs["project_workspace"] == "/neutral" for c in calls)


@pytest.mark.asyncio
async def test_ask_once_stops_the_process_when_the_turn_fails(fake_transports):
    mgr = _manager({"claude-code": "sdk"})
    fake_transports.fail = RuntimeError("signed out")
    with pytest.raises(RuntimeError):
        await mgr.ask_once("claude-code", "route this", cwd="/neutral")
    assert fake_transports.instances[0].stopped is True


@pytest.mark.asyncio
async def test_ask_once_refuses_a_terminal_agent_without_spawning(fake_transports):
    mgr = _manager({"aider": "pty"})
    with pytest.raises(ValueError):
        await mgr.ask_once("aider", "sort this", cwd="/neutral")
    assert fake_transports.instances == []
    mgr._setup_engine.get_adapter_config.assert_not_called()


@pytest.mark.asyncio
async def test_an_error_text_from_send_is_a_failure(fake_transports, monkeypatch):
    """``send()`` reports an SDK failure as ``"Error: …"`` text; the route
    must see a failure, not a reply to parse."""
    async def error_text(self, message):
        return "Error: SDK query failed: boom"
    monkeypatch.setattr(FakeTransport, "send", error_text)
    mgr = _manager({"claude-code": "sdk"})
    with pytest.raises(RuntimeError):
        await mgr.ask_once("claude-code", "route this", cwd="/neutral")
    assert fake_transports.instances[0].stopped is True


# ── Every agent that returns an answer (spec 236) ───────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("slug", ["claude-code", "codex", "pi", "kimi-code"])
async def test_a_question_runs_in_the_mode_the_user_picked_for_the_agent(
        fake_transports, tmp_path, slug):
    mgr, store = _bundled_manager(tmp_path)
    await mgr.ask_once(slug, "sort this", cwd=str(tmp_path / "q"))
    store.set_mode(slug, "plan")
    await mgr.ask_once(slug, "sort this", cwd=str(tmp_path / "q"))
    first, second = fake_transports.instances
    assert first.kwargs["ephemeral"] is second.kwargs["ephemeral"] is True
    if slug != "pi":                           # pi has no permission modes
        assert first.kwargs["permission_mode"] is None      # starts as a chat does
        assert second.kwargs["permission_mode"] == "plan"
    assert first.stopped and second.stopped


@pytest.mark.asyncio
async def test_a_question_model_wins_over_orbitals_settings(fake_transports, tmp_path):
    mgr, store = _bundled_manager(tmp_path)
    store.set("claude-code", {"model": "opus", "effort": "low"})
    store.set("codex", {"model": "gpt-other", "effort": "low"})
    await mgr.ask_once("claude-code", "q", cwd="/neutral", model="sonnet")
    await mgr.ask_once("codex", "q", cwd="/neutral", model=SOL)
    await mgr.ask_once("codex", "q", cwd="/neutral")
    claude, codex, plain = fake_transports.instances
    assert claude.kwargs["model"] == "sonnet" and claude.kwargs["effort"] == "low"
    args = codex.started[1]
    assert CodexTransport._argv_model(args) == SOL and args.count("-m") == 1
    assert CodexTransport._argv_effort(args) == "low"      # the thinking level stays
    assert codex._model_auto is True           # refused: once more on Codex's default
    # Without one, the user's own setting, which is the user's to change.
    assert CodexTransport._argv_model(plain.started[1]) == "gpt-other"
    assert not hasattr(plain, "_model_auto")
    assert store.get("codex")["model"] == "gpt-other"


@pytest.mark.asyncio
async def test_an_acp_agent_keeps_its_own_model(fake_transports, tmp_path):
    mgr, _store = _bundled_manager(tmp_path)
    await mgr.ask_once("kimi-code", "q", cwd="/neutral")
    [t] = fake_transports.instances
    assert "--model" not in t.started[1] and not t.kwargs["config_options"]


@pytest.mark.asyncio
async def test_the_project_that_pays_is_named_on_the_transport(fake_transports, tmp_path):
    mgr, _store = _bundled_manager(tmp_path)
    await mgr.ask_once("codex", "q", cwd="/neutral", ledger_workspace="/project")
    await mgr.ask_once("codex", "q", cwd="/neutral")
    assert [t.ledger_workspace for t in fake_transports.instances] == ["/project", None]


@pytest.mark.asyncio
async def test_no_pipe_fallback_for_a_question(monkeypatch, tmp_path):
    """Without the Claude SDK a chat falls back to ``claude -p``; a question
    would run there with tools and leave a session, so it fails."""
    import agent_os.agent.transports.pipe_transport as pipe
    import agent_os.agent.transports.sdk_transport as sx
    monkeypatch.setattr(sx, "HAS_SDK", False)
    made = []
    monkeypatch.setattr(pipe, "PipeTransport", lambda **k: made.append(k) or "pipe")
    mgr, _store = _bundled_manager(tmp_path)
    with pytest.raises(RuntimeError, match="SDK"):
        await mgr.ask_once("claude-code", "q", cwd="/neutral")
    assert made == []
    manifest = mgr._registry.get("claude-code")
    assert mgr._resolve_transport(manifest, {"args": []}) == "pipe"


@pytest.mark.asyncio
async def test_a_question_to_deepseek_harness_gets_its_settings_file(fake_transports, tmp_path):
    """The same step as a chat's start: rendered into the question's own
    folder and passed with ``--patch``, sessions included."""
    mgr, _store = _bundled_manager(tmp_path)
    folder = tmp_path / "question"
    folder.mkdir()
    await mgr.ask_once("dsh", "q", cwd=str(folder))
    [t] = fake_transports.instances
    args = t.started[1]
    patch_file = Path(args[args.index("--patch") + 1])
    assert patch_file.is_file() and folder in patch_file.parents
    assert str(folder) in patch_file.read_text(encoding="utf-8")     # the session store
    manifest = mgr._registry.get("dsh")
    chat_args, rendered = mgr._with_composition(manifest, "dsh", str(tmp_path / "ws"), ["acp"])
    assert chat_args == ["acp", "--patch", rendered] and Path(rendered).is_file()


FAKE_ACP = str(Path(__file__).parents[1] / "fixtures" / "dummy_acp_sdk_agent.py")


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt, answer", [
    ('say:{"notes": []}', '{"notes": []}'), ('stop:max_tokens:{"notes": []}', None)])
async def test_one_question_over_the_real_acp_transport(tmp_path, prompt, answer):
    mgr, _store = _bundled_manager(tmp_path)
    mgr._setup_engine.get_adapter_config.side_effect = lambda slug, project_workspace: {
        "command": sys.executable, "args": [FAKE_ACP], "env": {}}
    if answer is None:
        with pytest.raises(RuntimeError, match="max_tokens"):
            await mgr.ask_once("kimi-code", prompt, cwd=str(tmp_path))
    else:
        assert await mgr.ask_once("kimi-code", prompt, cwd=str(tmp_path)) == answer


# ── The cost view (live finding 2026-11-23, spec 236) ───────────────────

def _ledger_rows(folder) -> list[dict]:
    return [json.loads(line) for p in Path(folder).rglob("usage*.jsonl")
            for line in p.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("project", [True, False])
@pytest.mark.parametrize("source", ["subagent:claude-code", "subagent:codex"])
def test_a_question_is_counted_in_the_project_it_is_for(tmp_path, source, project):
    folder, ws = tmp_path / "question", tmp_path / "project"
    folder.mkdir()
    ws.mkdir()
    t = (SDKTransport if source.endswith("claude-code") else CodexTransport)(ephemeral=True)
    t._workspace = str(folder)
    if project:
        t.ledger_workspace = str(ws)
    if source.endswith("claude-code"):
        t._capture_usage(SimpleNamespace(
            usage={"input_tokens": 10, "output_tokens": 2}, total_cost_usd=0.01))
    else:
        t._thread_id = "T1"
        t._codex_last_usage[("T1", "U1")] = {"inputTokens": 10, "outputTokens": 2}
        t._emit_token_usage("U1")
    assert _ledger_rows(folder) == []
    assert [r["source"] for r in _ledger_rows(ws)] == ([source] if project else [])


# ── Nothing written in the neutral folder (live finding 2026-11-23) ─────

def test_sdk_ephemeral_writes_no_usage_ledger(tmp_path):
    """A worker's usage goes to its project's ledger; a routing question has
    no project, so nothing is written (the first live run left
    ``<tmp>/orbital-route/orbital/ledger/usage.jsonl``)."""
    usage = SimpleNamespace(usage={"input_tokens": 10, "output_tokens": 2},
                            total_cost_usd=0.01)
    t = SDKTransport(ephemeral=True)
    t._workspace = str(tmp_path)
    t._capture_usage(usage)
    assert not (tmp_path / "orbital").exists()
    worker = SDKTransport()
    worker._workspace = str(tmp_path)
    worker._capture_usage(usage)
    assert (tmp_path / "orbital" / "ledger").is_dir()   # the worker path is unchanged


def test_codex_ephemeral_writes_no_usage_ledger(tmp_path):
    last = {"totalTokens": 12, "inputTokens": 10, "cachedInputTokens": 0,
            "outputTokens": 2, "reasoningOutputTokens": 0}
    for ephemeral, written in ((True, False), (False, True)):
        ws = tmp_path / f"e{ephemeral}"
        ws.mkdir()
        t = CodexTransport(ephemeral=ephemeral)
        t._workspace = str(ws)
        t._thread_id = "T1"
        t._codex_last_usage[("T1", "U1")] = last
        t._emit_token_usage("U1")
        assert (ws / "orbital" / "ledger").is_dir() is written
