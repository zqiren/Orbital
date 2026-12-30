# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Batch 1214: the seat-holder can hand work to Orbital's own agent.

A pinned worker (Claude Code, Codex, ... at the top of the session) gets the
built-in agent on its one ``dispatch`` tool, next to the CLI agents. Each
call naming it starts ONE one-shot native worker (the worker fanout uses,
same restricted tools), several calls run in parallel up to
``MAX_CONCURRENT_SUBAGENTS``, and each result comes back to the dispatcher on
its own as it lands, through spec 161's worker-result path (never a fanout
join, never a wake of the Orbital loop). An optional ``model`` picks one of
the user's saved credential cards by name; a keyless project does not list
the built-in agent at all.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent.providers.types import StreamChunk, TokenUsage
from agent_os.agent.tools.base import ToolResult
from agent_os.daemon_v2.dispatch_tools import (
    ORBITAL_AGENT,
    DispatchContext,
    dispatch,
    seat_note,
    tool_description,
)
from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
from agent_os.daemon_v2.native_worker import WorkerDeps
from agent_os.daemon_v2.sub_agent_manager import (
    MAX_CONCURRENT_SUBAGENTS,
    SubAgentManager,
)

PID, SID, PARENT = "p1", "s1", "claude-code"
MODELS = ("OpenCode Go · deepseek-v4.1-flash", "Kimi · k2")


def test_the_shown_id_is_orbital_and_built_in_stays_an_alias():
    """Round 2: the model sees ``orbital`` (a pinned Claude Code told the user
    it "started three built-in workers"); ``built-in``, the manifest slug and
    the round-1 id, is still accepted."""
    import os

    import agent_os.agents as agents_pkg
    from agent_os.agents.registry import AgentRegistry
    from agent_os.daemon_v2.dispatch_tools import is_orbital_agent
    assert ORBITAL_AGENT == "orbital"
    for name in ("orbital", "Orbital", "built-in", "Built-In", " orbital "):
        assert is_orbital_agent(name), name
    assert not is_orbital_agent("codex")
    # The alias is the built-in manifest's slug.
    registry = AgentRegistry()
    registry.load_directory(os.path.join(os.path.dirname(agents_pkg.__file__), "manifests"))
    manifest = registry.get("built-in")
    assert manifest is not None and manifest.runtime.adapter == "built_in"


def test_no_text_the_model_reads_says_built_in():
    ctx = DispatchContext(PID, SID, PARENT, agents=(PARENT, "codex", "built-in"),
                          orbital_models=MODELS)
    from agent_os.daemon_v2.dispatch_tools import _MODEL_PARAM
    for text in (tool_description(ctx), seat_note(ctx), _MODEL_PARAM):
        assert "built-in" not in text.lower(), text
        assert "orbital" in text
    # A peer slug spelled either way is never listed as a CLI agent.
    assert tool_description(ctx).count("orbital (") == 1


def test_the_orbital_entry_is_short():
    from agent_os.daemon_v2.dispatch_tools import _orbital_text
    entry = _orbital_text(())
    assert entry.startswith("orbital (")
    # Says each call is a new one-shot worker, calls run in parallel, and a
    # follow-up is a new call with the full brief, in few words.
    assert "one-shot" in entry and "parallel" in entry and "full brief" in entry
    assert len(entry.split()) <= 26, entry


# ---------------------------------------------------------------------------
# The tool text: listed only when a model resolves, card names after it.
# ---------------------------------------------------------------------------

def test_description_lists_the_built_in_agent_and_its_model_names():
    ctx = DispatchContext(PID, SID, PARENT, agents=(PARENT, "codex"),
                          orbital_models=MODELS)
    desc = tool_description(ctx)
    assert "codex" in desc and ORBITAL_AGENT in desc
    for name in MODELS:
        assert name in desc
    # Every call is a new worker, so a follow-up is a new call.
    assert "new one-shot worker" in desc
    assert "parallel" in desc


def test_a_keyless_project_does_not_list_the_built_in_agent():
    ctx = DispatchContext(PID, SID, PARENT, agents=(PARENT, "codex"),
                          orbital_models=None)
    # (The bare word is also the MCP server's name, so look for the entry.)
    assert f"{ORBITAL_AGENT} (" not in tool_description(ctx)
    assert f"{ORBITAL_AGENT} (" not in (seat_note(ctx) or "")


def test_seat_note_names_the_built_in_agent_even_with_no_other_cli_agent():
    ctx = DispatchContext(PID, SID, PARENT, agents=(PARENT,), orbital_models=MODELS)
    note = seat_note(ctx)
    assert note is not None and f"{ORBITAL_AGENT} (" in note
    # Prompt text paid on every turn: keep it short.
    assert len(note.split()) < 110


# ---------------------------------------------------------------------------
# dispatch(): the built-in agent goes to dispatch_orbital_worker, never send.
# ---------------------------------------------------------------------------

def _sam():
    sam = MagicMock()
    sam.send = AsyncMock(return_value="Message sent to codex. Transcript: t")
    sam.dispatch_orbital_worker = AsyncMock(
        return_value="Started worker:abcd1234-0 on deepseek-v4.1-flash.")
    sam._lifecycle_observer.initiator_of.return_value = "user_pinned"
    return sam


CTX = DispatchContext(PID, SID, PARENT, agents=(PARENT, "codex"), orbital_models=MODELS)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [ORBITAL_AGENT, "Orbital", "built-in"])
async def test_naming_the_built_in_agent_starts_an_orbital_worker(name):
    sam = _sam()
    out = await dispatch(sam, CTX, name, "write a.txt", fresh=True, model="Kimi · k2")
    sam.send.assert_not_awaited()
    sam.dispatch_orbital_worker.assert_awaited_once_with(
        PID, "write a.txt", session_id=SID, parent=PARENT, model="Kimi · k2")
    assert not out.startswith("Error")
    assert "End your turn" in out


@pytest.mark.asyncio
async def test_an_orbital_worker_error_passes_through_unchanged():
    sam = _sam()
    sam.dispatch_orbital_worker.return_value = "Error: nope"
    assert await dispatch(sam, CTX, ORBITAL_AGENT, "x") == "Error: nope"


@pytest.mark.asyncio
async def test_a_turn_below_the_seat_cannot_start_an_orbital_worker():
    from agent_os.daemon_v2.dispatch_tools import NO_DISPATCH_TEXT
    sam = _sam()
    sam._lifecycle_observer.initiator_of.return_value = "management_agent"
    assert await dispatch(sam, CTX, ORBITAL_AGENT, "x") == NO_DISPATCH_TEXT
    sam.dispatch_orbital_worker.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_cli_dispatch_is_unchanged_and_ignores_model():
    sam = _sam()
    await dispatch(sam, CTX, "codex", "write hello.txt", model="Kimi · k2")
    sam.send.assert_awaited_once_with(
        PID, "codex", "write hello.txt", session_id=SID, depth=1,
        fresh=False, initiator=f"worker:{PARENT}")


# ---------------------------------------------------------------------------
# SubAgentManager.dispatch_orbital_worker
# ---------------------------------------------------------------------------

class _Provider:
    def __init__(self, text, model="flash-model", delay=0.0):
        self.provider, self.model, self.sdk = "stub", model, "stub-sdk"
        self._text, self._delay = text, delay

    async def stream(self, messages, tools=None):
        if self._delay:
            await asyncio.sleep(self._delay)
        yield StreamChunk(text=self._text)
        yield StreamChunk(is_final=True, usage=TokenUsage(input_tokens=3, output_tokens=2))


class _Registry:
    def schemas(self):
        return []

    def is_async(self, name):
        return False

    def execute(self, name, arguments):
        return ToolResult(content="ok")

    async def execute_async(self, name, arguments):
        return ToolResult(content="ok")

    def tool_names(self):
        return []

    def reset_run_state(self):
        pass


class _Store:
    def __init__(self, ws):
        self._ws = ws

    def get_project(self, pid):
        return {"workspace": self._ws}


class _Rec:
    def __init__(self):
        self.injected: list[tuple] = []
        self.broadcasts: list[dict] = []

    async def inject_system_message(self, project_id, content, *, session_id=None, meta=None):
        self.injected.append((content, meta or {}))
        return "suppressed" if (meta or {}).get("suppress_wake") else "delivered"

    def broadcast(self, project_id, payload):
        self.broadcasts.append(payload)


def _manager(tmp_path, *, models=MODELS, provider_for=None):
    pm = MagicMock()
    pm.start, pm.stop = AsyncMock(), AsyncMock()
    rec = _Rec()
    mgr = SubAgentManager(process_manager=pm, project_store=_Store(str(tmp_path)),
                          ws_manager=rec)
    calls: list[dict] = []

    def factory(project_id, session_id, *, card=None):
        calls.append({"card": card})
        provider = (provider_for or (lambda c: _Provider(f"done by {c or 'default'}",
                                                         model=c or "flash-model")))(card)
        return WorkerDeps(provider=provider, workspace=str(tmp_path), project_id=project_id,
                          parent_session_id=session_id,
                          make_tool_registry=lambda a, f, h=None: _Registry())

    mgr._worker_deps_factory = factory
    mgr._orbital_worker_models = lambda project_id: (list(models) if models is not None else None)
    observer = LifecycleObserver(rec, rec)
    observer.worker_terminal_hook = MagicMock()
    mgr._lifecycle_observer = observer
    return mgr, rec, observer, calls


async def _until(cond, timeout=3.0):
    loop = asyncio.get_event_loop()
    start = loop.time()
    while not cond():
        if loop.time() - start > timeout:
            raise AssertionError("condition not met")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_three_calls_run_three_workers_and_each_result_returns_on_its_own(tmp_path):
    delays = {"a": 0.15, "b": 0.02, "c": 0.08}
    mgr, rec, obs, _ = _manager(
        tmp_path, provider_for=lambda card: _Provider("ok", model="flash-model"))

    # Each worker answers after its own delay, so they finish out of order.
    def factory(project_id, session_id, *, card=None):
        return WorkerDeps(provider=None, workspace=str(tmp_path), project_id=project_id,
                          parent_session_id=session_id,
                          make_tool_registry=lambda a, f, h=None: _Registry())
    briefs = iter(["a", "b", "c"])

    def factory_with_delay(project_id, session_id, *, card=None):
        key = next(briefs)
        deps = factory(project_id, session_id, card=card)
        deps.provider = _Provider(f"result {key}", delay=delays[key])
        return deps
    mgr._worker_deps_factory = factory_with_delay

    acks = await asyncio.gather(*[
        mgr.dispatch_orbital_worker(PID, f"task {k}", session_id=SID, parent=PARENT)
        for k in ("a", "b", "c")])
    assert all(not a.startswith("Error") for a in acks), acks
    # Three workers registered at once (they overlap in time).
    workers = [h for h in mgr._adapters.get((PID, SID), {}) if h.startswith("worker:")]
    assert len(workers) == 3

    hook = obs.worker_terminal_hook
    await _until(lambda: hook.call_count == 3)
    # One delivery per worker, each to the dispatcher, in finish order.
    parents = [c.args[2] for c in hook.call_args_list]
    assert parents == [PARENT] * 3
    children = [c.kwargs["child"] for c in hook.call_args_list]
    assert len(set(children)) == 3
    terminals = [m for (_, m) in rec.injected if m.get("event") == "sub_agent_terminal"]
    replies = [m["reply"] for m in terminals]
    assert replies == ["result b", "result c", "result a"]
    # Never a wake of the Orbital loop: every row it writes is suppress_wake.
    assert all(m.get("suppress_wake") is True for (_, m) in rec.injected)
    # Never a fanout join.
    assert not [b for b in rec.broadcasts if b.get("type", "").startswith("fanout.")]
    assert not any(m.get("kind") == "fanout_join" for (_, m) in rec.injected)
    # Finished workers leave the slate (no cap slot held after the result).
    await _until(lambda: not [h for h in mgr._adapters.get((PID, SID), {})
                              if h.startswith("worker:")])


@pytest.mark.asyncio
async def test_each_worker_gets_a_dispatch_card_marker_naming_its_model(tmp_path):
    mgr, rec, obs, _ = _manager(tmp_path)
    await mgr.dispatch_orbital_worker(PID, "write a.txt\nmore", session_id=SID, parent=PARENT)
    markers = [m for (_, m) in rec.injected if m.get("dispatch_id")]
    assert len(markers) == 1
    meta = markers[0]
    assert meta["initiator"] == f"worker:{PARENT}"
    assert meta["handle"].startswith("worker:")
    assert meta["model"] == "flash-model"
    assert meta["suppress_wake"] is True
    dispatched = [b for b in rec.broadcasts if b.get("type") == "sub_agent.dispatched"]
    assert dispatched and dispatched[0]["model"] == "flash-model"
    assert dispatched[0]["initiator"] == f"worker:{PARENT}"


@pytest.mark.asyncio
async def test_a_named_card_runs_the_worker_on_that_card(tmp_path):
    mgr, rec, obs, calls = _manager(tmp_path)
    out = await mgr.dispatch_orbital_worker(PID, "x", session_id=SID, parent=PARENT,
                                            model="kimi · K2")
    assert not out.startswith("Error"), out
    # Matched case-insensitively, passed on by its saved name.
    assert calls == [{"card": "Kimi · k2"}]
    assert "Kimi · k2" in out


@pytest.mark.asyncio
async def test_no_card_named_uses_the_default_worker_model(tmp_path):
    mgr, rec, obs, calls = _manager(tmp_path)
    await mgr.dispatch_orbital_worker(PID, "x", session_id=SID, parent=PARENT)
    assert calls == [{"card": None}]


@pytest.mark.asyncio
async def test_an_unknown_card_name_is_an_error_listing_the_names(tmp_path):
    mgr, rec, obs, calls = _manager(tmp_path)
    out = await mgr.dispatch_orbital_worker(PID, "x", session_id=SID, parent=PARENT,
                                            model="gpt-9")
    assert out.startswith("Error")
    for name in MODELS:
        assert name in out
    assert calls == []
    assert not mgr._adapters.get((PID, SID))


@pytest.mark.asyncio
async def test_a_keyless_project_gets_a_clear_error(tmp_path):
    mgr, rec, obs, calls = _manager(tmp_path, models=None)
    out = await mgr.dispatch_orbital_worker(PID, "x", session_id=SID, parent=PARENT)
    assert out.startswith("Error")
    assert "model" in out.lower()
    assert calls == []


@pytest.mark.asyncio
async def test_over_the_cap_is_an_error_string(tmp_path):
    mgr, rec, obs, _ = _manager(
        tmp_path, provider_for=lambda c: _Provider("slow", delay=5))
    # The seat-holder itself holds a slot in this session's slate.
    seat = MagicMock(is_alive=lambda: True, is_idle=lambda: False)
    mgr._adapters[(PID, SID)] = {PARENT: seat}
    outs = [await mgr.dispatch_orbital_worker(PID, f"t{i}", session_id=SID, parent=PARENT)
            for i in range(MAX_CONCURRENT_SUBAGENTS)]
    assert all(not o.startswith("Error") for o in outs[:-1]), outs
    assert outs[-1].startswith("Error")
    assert str(MAX_CONCURRENT_SUBAGENTS) in outs[-1]
    assert len(mgr._adapters[(PID, SID)]) == MAX_CONCURRENT_SUBAGENTS
    await mgr.stop_all(PID, session_id=SID)


@pytest.mark.asyncio
async def test_a_deps_build_failure_is_an_error_string(tmp_path):
    mgr, rec, obs, _ = _manager(tmp_path)

    def broken(project_id, session_id, *, card=None):
        raise RuntimeError("no key")
    mgr._worker_deps_factory = broken
    out = await mgr.dispatch_orbital_worker(PID, "x", session_id=SID, parent=PARENT)
    assert out.startswith("Error")
    assert not mgr._adapters.get((PID, SID))


@pytest.mark.asyncio
async def test_the_orbital_management_fanout_is_untouched(tmp_path):
    """The Orbital agent's own fanout still joins and wakes once."""
    from agent_os.daemon_v2.fanout import FanoutRegistry
    mgr, rec, obs, _ = _manager(tmp_path)
    mgr._fanout_registry = FanoutRegistry(inject=rec.inject_system_message,
                                          broadcast=rec.broadcast, stop_worker=mgr.stop)
    obs.fanout_registry = mgr._fanout_registry
    real_factory = mgr._worker_deps_factory
    mgr._worker_deps_factory = lambda p, s: real_factory(p, s)
    await mgr.dispatch_fanout(PID, [{"brief": "a", "label": "a"}, {"brief": "b", "label": "b"}],
                              session_id=SID)
    await _until(lambda: any(m.get("kind") == "fanout_join" for (_, m) in rec.injected))
    joins = [m for (_, m) in rec.injected if m.get("kind") == "fanout_join"]
    assert len(joins) == 1 and not joins[0].get("suppress_wake")
    obs.worker_terminal_hook.assert_not_called()


# ---------------------------------------------------------------------------
# AgentManager: the card list and the per-card worker provider.
# ---------------------------------------------------------------------------

def _agent_manager(store, handles=None):
    from agent_os.config.provider_registry import ModelInfo
    from agent_os.daemon_v2.agent_manager import AgentManager
    project_store = MagicMock()
    project_store.get_project = MagicMock(return_value={"workspace": "/tmp/ws-x"})
    project_store.list_projects = MagicMock(return_value=[])
    registry = MagicMock()
    registry.get_model_info.return_value = ModelInfo(max_output=1024, capabilities=None,
                                                     reasoning=None)
    registry.get_provider_data.return_value = {}
    return AgentManager(project_store=project_store, ws_manager=MagicMock(),
                        sub_agent_manager=MagicMock(), activity_translator=MagicMock(),
                        process_manager=MagicMock(), provider_registry=registry,
                        settings_store=store)


def _two_card_store():
    from tests.card_doubles import FakeCardStore
    store = FakeCardStore.with_default(provider="openai", model="gpt-4o", key="k1",
                                       name="Main")
    store.add(card_id="card_cheap", provider="openai", model="cheap-model", key="k2",
              name="Cheap")
    store.add(card_id="card_nokey", provider="openai", model="other", key="",
              name="No key")
    return store


def test_orbital_worker_models_lists_cards_that_can_run():
    am = _agent_manager(_two_card_store())
    assert am.orbital_worker_models("p1") == ["Main", "Cheap"]


def test_orbital_worker_models_is_none_for_a_keyless_project():
    from tests.card_doubles import FakeCardStore
    am = _agent_manager(FakeCardStore())
    assert am.orbital_worker_models("p1") is None


def test_build_worker_deps_with_a_card_uses_that_cards_model():
    am = _agent_manager(_two_card_store())
    deps = am.build_worker_deps("p1", "s1", card="Cheap")
    assert deps.provider.model == "cheap-model"


def test_a_named_card_wins_over_a_live_orbital_handle():
    from agent_os.daemon_v2.models import make_session_key
    am = _agent_manager(_two_card_store())
    handle = MagicMock()
    handle.loop._utility_provider = MagicMock(model="live-model")
    am._handles[make_session_key("p1", "s1")] = handle
    assert am.build_worker_deps("p1", "s1").provider.model == "live-model"
    assert am.build_worker_deps("p1", "s1", card="Cheap").provider.model == "cheap-model"


def test_build_worker_deps_with_an_unknown_card_raises_lookup_error():
    am = _agent_manager(_two_card_store())
    with pytest.raises(LookupError):
        am.build_worker_deps("p1", "s1", card="nope")


# ---------------------------------------------------------------------------
# Spawn wiring: the seat-holder's token carries the model names; a worker
# below the seat never gets them.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_top_spawn_records_the_orbital_models_on_its_context(tmp_path):
    from tests.unit.test_dispatch_attach_rule import _mgr, _spawn
    mgr = _mgr(tmp_path)
    mgr._orbital_worker_models = lambda pid: list(MODELS)
    adapter, transport, _ = await _spawn(mgr, "claude-code", "user_pinned")
    ctx = mgr.dispatch_context(transport.dispatch_mcp["token"])
    assert ctx.orbital_models == MODELS
    # The first-turn note names it.
    assert f"{ORBITAL_AGENT} (" in adapter._orbital_first_turn_note


@pytest.mark.asyncio
async def test_a_keyless_top_spawn_has_no_orbital_models(tmp_path):
    from tests.unit.test_dispatch_attach_rule import _mgr, _spawn
    mgr = _mgr(tmp_path)
    mgr._orbital_worker_models = lambda pid: None
    adapter, transport, _ = await _spawn(mgr, "claude-code", "user_pinned")
    ctx = mgr.dispatch_context(transport.dispatch_mcp["token"])
    assert ctx.orbital_models is None
    assert f"{ORBITAL_AGENT} (" not in (adapter._orbital_first_turn_note or "")


# ---------------------------------------------------------------------------
# The MCP schema: `model` is offered only where an Orbital worker can run.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_model_argument_is_listed_only_with_orbital_models(monkeypatch):
    import httpx
    from fastapi import FastAPI

    from agent_os.daemon_v2.dispatch_tools import attach_dispatch_server
    monkeypatch.setenv("AGENT_OS_PORT", "8541")
    sam = _sam()
    tokens = {
        "with": DispatchContext(PID, SID, PARENT, agents=(PARENT, "codex"), orbital_models=MODELS),
        "without": DispatchContext(PID, SID, PARENT, agents=(PARENT, "codex")),
    }
    sam.dispatch_context = lambda token: tokens.get(token)
    app = FastAPI()
    server = attach_dispatch_server(app, sam)
    await server.start()
    headers = {"Accept": "application/json, text/event-stream",
               "Content-Type": "application/json"}

    async def props_for(client, token):
        resp = await client.post("/mcp", headers={**headers, "Authorization": f"Bearer {token}"},
                                 json={"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                                       "params": {}})
        [tool] = [t for t in resp.json()["result"]["tools"] if t["name"] == "dispatch"]
        return tool["inputSchema"]["properties"], tool["description"]

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://127.0.0.1:8541") as client:
            props, desc = await props_for(client, "with")
            assert set(props) == {"agent", "task", "fresh", "model"}
            assert props["model"].get("description")
            assert "orbital" in props["model"]["description"]
            assert "built-in" not in props["model"]["description"]
            assert MODELS[0] in desc
            props, desc = await props_for(client, "without")
            assert set(props) == {"agent", "task", "fresh"}
            assert f"{ORBITAL_AGENT} (" not in desc
            # A call through the endpoint reaches dispatch_orbital_worker.
            resp = await client.post(
                "/mcp", headers={**headers, "Authorization": "Bearer with"},
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                      "params": {"name": "dispatch", "arguments": {
                          "agent": ORBITAL_AGENT, "task": "x", "model": MODELS[1]}}})
            assert "End your turn" in resp.json()["result"]["content"][0]["text"]
            sam.dispatch_orbital_worker.assert_awaited_once_with(
                PID, "x", session_id=SID, parent=PARENT, model=MODELS[1])
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Round 2: the fanout watchdog's limits apply to every Orbital worker. A cut-off
# worker's result says so (with its partial text), its card ends in error, and
# its slot is freed. Short timings through the class-level seam.
# ---------------------------------------------------------------------------

class _HangingToolProvider:
    """Says something, then calls a tool that never returns: the worst hang,
    since cancelling the turn cannot interrupt a running tool."""

    def __init__(self, text="Found alpha so far."):
        self.provider, self.model, self.sdk = "stub", "flash-model", "stub-sdk"
        self._text = text

    async def stream(self, messages, tools=None):
        yield StreamChunk(text=self._text, tool_calls_delta=[{
            "index": 0, "id": "tc1", "type": "function",
            "function": {"name": "slow_tool", "arguments": "{}"}}])
        yield StreamChunk(is_final=True, usage=TokenUsage(input_tokens=3, output_tokens=2))


class _HangingRegistry(_Registry):
    def schemas(self):
        return [{"type": "function", "function": {
            "name": "slow_tool", "description": "x",
            "parameters": {"type": "object", "properties": {}}}}]

    def is_async(self, name):
        return True

    async def execute_async(self, name, arguments):
        await asyncio.sleep(3600)
        return ToolResult(content="never")

    def tool_names(self):
        return ["slow_tool"]


def _limited(tmp_path, *, max_runtime_s=60.0, stall_s=60.0, provider=None, registry=None):
    mgr, rec, obs, _ = _manager(tmp_path)
    mgr.ORBITAL_WORKER_MAX_RUNTIME_S = max_runtime_s
    mgr.ORBITAL_WORKER_STALL_S = stall_s

    def factory(project_id, session_id, *, card=None):
        return WorkerDeps(provider=provider, workspace=str(tmp_path), project_id=project_id,
                          parent_session_id=session_id,
                          make_tool_registry=lambda a, f, h=None: registry or _Registry())
    mgr._worker_deps_factory = factory
    return mgr, rec, obs


def _workers(mgr):
    return [h for h in mgr._adapters.get((PID, SID), {}) if h.startswith("worker:")]


def test_orbital_workers_get_the_fanout_limits_by_default():
    from agent_os.daemon_v2.fanout import FanoutGroup
    group = FanoutGroup(fanout_id="f", project_id=PID, session_id=SID, tasks={})
    assert SubAgentManager.ORBITAL_WORKER_MAX_RUNTIME_S == group.max_runtime_s == 3600
    assert SubAgentManager.ORBITAL_WORKER_STALL_S == group.stall_after_s == 600


@pytest.mark.asyncio
async def test_a_worker_past_the_time_limit_is_stopped_and_the_seat_holder_is_told(tmp_path):
    mgr, rec, obs = _limited(tmp_path, max_runtime_s=0.3,
                             provider=_HangingToolProvider(), registry=_HangingRegistry())
    out = await mgr.dispatch_orbital_worker(PID, "dig", session_id=SID, parent=PARENT)
    assert not out.startswith("Error"), out
    [handle] = _workers(mgr)
    hook = obs.worker_terminal_hook
    await _until(lambda: hook.call_count >= 1, timeout=5)
    call = hook.call_args
    assert call.args[2] == PARENT and call.kwargs["child"] == handle
    assert call.kwargs["kind"] == "error"
    text = call.kwargs["content"]
    assert "time limit" in text
    assert "Found alpha so far." in text        # whatever partial text exists
    # The card ends in the error state; the Orbital loop is never woken.
    errors = [b for b in rec.broadcasts
              if b.get("type") == "sub_agent.error" and b.get("handle") == handle]
    assert len(errors) == 1 and "time limit" in errors[0]["error"]
    terminals = [m for (_, m) in rec.injected if m.get("event") == "sub_agent_terminal"]
    assert [m["kind"] for m in terminals] == ["error"]
    assert terminals[0]["suppress_wake"] is True
    # Its slot is freed.
    await _until(lambda: not _workers(mgr), timeout=5)
    # Told exactly once, even after the cancelled turn winds down.
    await asyncio.sleep(0.4)
    assert hook.call_count == 1
    assert len([m for (_, m) in rec.injected if m.get("event") == "sub_agent_terminal"]) == 1


@pytest.mark.asyncio
async def test_a_silent_worker_is_stopped_as_stalled(tmp_path):
    mgr, rec, obs = _limited(tmp_path, stall_s=0.3, provider=_Provider("late", delay=3600))
    await mgr.dispatch_orbital_worker(PID, "think", session_id=SID, parent=PARENT)
    hook = obs.worker_terminal_hook
    await _until(lambda: hook.call_count >= 1, timeout=5)
    text = hook.call_args.kwargs["content"]
    assert hook.call_args.kwargs["kind"] == "error"
    assert "no progress" in text
    assert "no output" in text
    await _until(lambda: not _workers(mgr), timeout=5)
    await asyncio.sleep(0.3)
    assert hook.call_count == 1


@pytest.mark.asyncio
async def test_a_worker_that_finishes_in_time_is_never_cut_off(tmp_path):
    mgr, rec, obs = _limited(tmp_path, max_runtime_s=0.4, stall_s=0.4,
                             provider=_Provider("all done", delay=0.05))
    await mgr.dispatch_orbital_worker(PID, "quick", session_id=SID, parent=PARENT)
    hook = obs.worker_terminal_hook
    await _until(lambda: hook.call_count >= 1)
    await asyncio.sleep(0.8)      # past both limits
    assert hook.call_count == 1 and hook.call_args.kwargs["kind"] == "completed"
    assert not [b for b in rec.broadcasts if b.get("type") == "sub_agent.error"]
    # Nothing is left watching.
    assert not mgr._orbital_watch


@pytest.mark.asyncio
async def test_a_user_stop_tells_the_seat_holder_once_like_a_cli_child(tmp_path):
    mgr, rec, obs = _limited(tmp_path, provider=_Provider("late", delay=3600))
    await mgr.dispatch_orbital_worker(PID, "long", session_id=SID, parent=PARENT)
    [handle] = _workers(mgr)
    await asyncio.sleep(0.05)
    await mgr.stop_for_user(PID, handle, session_id=SID)
    await asyncio.sleep(0.3)
    hook = obs.worker_terminal_hook
    assert hook.call_count == 1, hook.call_args_list
    assert hook.call_args.kwargs["kind"] == "stopped"
    assert "stopped by user" in hook.call_args.kwargs["content"]
    assert not _workers(mgr)
    assert not mgr._orbital_watch


class _TickingProvider:
    """Calls a quick tool ``n`` times (each call is activity), then answers."""

    def __init__(self, n):
        self.provider, self.model, self.sdk = "stub", "flash-model", "stub-sdk"
        self._n, self._i = n, 0

    async def stream(self, messages, tools=None):
        self._i += 1
        if self._i <= self._n:
            yield StreamChunk(tool_calls_delta=[{
                "index": 0, "id": f"tc{self._i}", "type": "function",
                # Distinct arguments: the loop's repetition guard ends a turn
                # that repeats one identical call.
                "function": {"name": "slow_tool", "arguments": f'{{"i": {self._i}}}'}}])
        else:
            yield StreamChunk(text="ticked")
        yield StreamChunk(is_final=True, usage=TokenUsage(input_tokens=3, output_tokens=2))


class _QuickToolRegistry(_HangingRegistry):
    async def execute_async(self, name, arguments):
        await asyncio.sleep(0.1)
        return ToolResult(content="tick")


@pytest.mark.asyncio
async def test_a_cut_off_worker_leaves_the_others_running(tmp_path):
    mgr, rec, obs = _limited(tmp_path, stall_s=0.3)
    deps_for = iter([(_Provider("late", delay=3600), _Registry()),
                     (_TickingProvider(8), _QuickToolRegistry())])

    def factory(project_id, session_id, *, card=None):
        provider, registry = next(deps_for)
        return WorkerDeps(provider=provider, workspace=str(tmp_path),
                          project_id=project_id, parent_session_id=session_id,
                          make_tool_registry=lambda a, f, h=None: registry)
    mgr._worker_deps_factory = factory
    await mgr.dispatch_orbital_worker(PID, "hang", session_id=SID, parent=PARENT)
    await mgr.dispatch_orbital_worker(PID, "tick", session_id=SID, parent=PARENT)
    hung, busy = _workers(mgr)
    hook = obs.worker_terminal_hook
    await _until(lambda: hook.call_count >= 1, timeout=5)
    assert hook.call_args.kwargs["child"] == hung
    assert hook.call_args.kwargs["kind"] == "error"
    # The busy one is still working (its own clock keeps moving).
    assert _workers(mgr) == [busy]
    await _until(lambda: hook.call_count >= 2, timeout=5)
    assert hook.call_args.kwargs["child"] == busy
    assert hook.call_args.kwargs["kind"] == "completed"
    await _until(lambda: not _workers(mgr))


# ---------------------------------------------------------------------------
# Round 2: the card's stop button reaches an Orbital worker. The route used to
# answer 400 for every ``worker:`` handle (found live), so no worker could be
# stopped from its card.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_stop_route_accepts_an_orbital_worker_handle(monkeypatch):
    from fastapi import HTTPException

    from agent_os.api.routes import agents_v2
    sam = MagicMock()
    sam.stop_for_user = AsyncMock(return_value={"handle": "worker:abcd1234-0",
                                                "status": "stopped"})
    monkeypatch.setattr(agents_v2, "_sub_agent_manager", sam)
    out = await agents_v2.stop_sub_agent(PID, "worker:abcd1234-0", session_id=SID)
    sam.stop_for_user.assert_awaited_once_with(PID, "worker:abcd1234-0", session_id=SID)
    assert out["status"] == "stopped"
    # Still a path guard: no dots or slashes, one colon at most (a worker's own
    # agent, spec 241), and ``worker:`` keeps its own shape.
    for bad in ("worker:../x", "../claude-code", "foo:b.r", "worker:bar", "worker:ab/cd-0"):
        with pytest.raises(HTTPException) as exc:
            await agents_v2.stop_sub_agent(PID, bad, session_id=SID)
        assert exc.value.status_code == 400
