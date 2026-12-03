# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-03 prompt audit: what the management agent is offered and told.

1. The task-signal tools (mark_task_complete / mark_task_blocked) reach the
   model, and are honoured, only in a session that runs a queue item.
2. checkpoint_state is gone; a call to it in old history does not break a
   resumed session.
3. Safe mode off: no permission tools, no network-restriction text, and the
   path rule says which tools take absolute paths. The switch is followed
   from the next model call, both ways, prompt and tools together.
"""

from __future__ import annotations

import hashlib
import json
from unittest.mock import MagicMock

import pytest

from agent_os.agent.loop import AgentLoop
from agent_os.agent.prompt_builder import Autonomy, PromptBuilder, PromptContext
from agent_os.agent.providers.types import StreamChunk, TokenUsage
from agent_os.agent.session import Session, persist_user_row
from agent_os.agent.tools.base import Tool, ToolResult
from agent_os.agent.tools.queue_signals import MarkTaskBlockedTool, MarkTaskCompleteTool
from agent_os.agent.tools.registry import ToolRegistry

SIGNALS = {"mark_task_complete", "mark_task_blocked"}


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------

class _EchoTool(Tool):
    def __init__(self, name="echo"):
        self.name = name
        self.description = "echo"
        self.parameters = {"type": "object", "properties": {}}

    def execute(self, **arguments) -> ToolResult:
        return ToolResult(content=f"{self.name} ran")


class _Ctx:
    def __init__(self, session):
        self._session = session
        self.model_context_limit = 200_000

    def prepare(self):
        return list(self._session.get_messages())

    def should_compact(self):
        return False


class _ScriptedProvider:
    """Plays a list of responses; records the tool names of every call."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.tool_names_per_call: list[list[str]] = []

    @property
    def model(self):
        return "fake-model"

    async def stream(self, context, tools=None):
        self.tool_names_per_call.append(
            [t["function"]["name"] for t in (tools or [])])
        chunks = self._responses.pop(0) if self._responses else [StreamChunk(text="done")]
        for ch in chunks:
            yield ch
        yield StreamChunk(is_final=True, usage=TokenUsage(1, 1))


def _call(name, args, call_id="call_1"):
    return [StreamChunk(tool_calls_delta=[{
        "index": 0, "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }])]


def _registry():
    reg = ToolRegistry()
    reg.register(MarkTaskCompleteTool())
    reg.register(MarkTaskBlockedTool())
    reg.register(_EchoTool())
    return reg


def _loop(tmp_path, *, origin="chat", responses=(), registry=None, interceptor=None):
    session = Session.new(f"s_{origin}", str(tmp_path), origin=origin)
    provider = _ScriptedProvider(responses)
    loop = AgentLoop(session=session, provider=provider,
                     tool_registry=registry or _registry(),
                     context_manager=_Ctx(session), interceptor=interceptor)
    persist_user_row(session, "hello")
    return loop, provider, session


def _rows(session):
    return list(session.get_messages())


# ---------------------------------------------------------------------------
# 1. Task signals only for queue runs
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_chat_session_is_not_offered_the_signal_tools(tmp_path):
    loop, provider, _ = _loop(tmp_path, origin="chat", responses=[[StreamChunk(text="hi")]])
    await loop.run()
    assert provider.tool_names_per_call == [["echo"]]


@pytest.mark.asyncio
async def test_queue_session_is_offered_the_signal_tools(tmp_path):
    loop, provider, _ = _loop(tmp_path, origin="queue", responses=[
        _call("mark_task_complete", {"summary": "did it"})])
    await loop.run()
    assert set(provider.tool_names_per_call[0]) == SIGNALS | {"echo"}
    assert loop.get_completion_state() == ("complete", "did it", None)


@pytest.mark.asyncio
async def test_a_loop_the_dispatcher_marked_running_is_offered_them(tmp_path):
    """A session the dispatcher runs an item in without the queue origin
    (an attempt started before origins existed) still gets the tools while
    the dispatcher waits for a signal."""
    loop, provider, _ = _loop(tmp_path, origin="chat", responses=[
        _call("mark_task_blocked", {"reason": "need a key"})])
    loop._queue_state = "running"
    await loop.run()
    assert SIGNALS <= set(provider.tool_names_per_call[0])
    assert loop.get_completion_state() == ("blocked", None, "need a key")


@pytest.mark.asyncio
async def test_signal_call_in_chat_is_an_unknown_tool_and_the_run_continues(tmp_path):
    loop, provider, session = _loop(tmp_path, origin="chat", responses=[
        _call("mark_task_complete", {"summary": "all done"}),
        [StreamChunk(text="Here is the answer.")],
    ])
    await loop.run()
    rows = _rows(session)
    results = [r for r in rows if r.get("role") == "tool"]
    assert results and results[0]["content"] == "Error: unknown tool 'mark_task_complete'"
    assert not any(r.get("source") == "queue_signal" for r in rows)
    assert loop.get_completion_state()[0] == "text"
    assert rows[-1]["role"] == "assistant" and rows[-1]["content"] == "Here is the answer."
    assert len(provider.tool_names_per_call) == 2


@pytest.mark.asyncio
async def test_signal_call_in_chat_never_raises_an_approval_card(tmp_path):
    """Supervised intercepts every tool but read/glob/grep; a tool that is not
    offered must not produce an approval card for something that does not
    exist."""
    interceptor = MagicMock()
    interceptor.should_intercept.return_value = True
    loop, _, session = _loop(tmp_path, origin="chat", interceptor=interceptor, responses=[
        _call("mark_task_blocked", {"reason": "?"}),
        [StreamChunk(text="ok")],
    ])
    await loop.run()
    interceptor.on_intercept.assert_not_called()
    assert not session.is_paused()


def test_onboarding_scan_no_longer_mentions_the_signal_tool():
    from agent_os.agent.onboarding_prompts import guess_first_instruction
    for lang in ("en", "zh"):
        text = guess_first_instruction("/tmp/ws", lang=lang)
        assert "mark_task_complete" not in text
        assert "That summary is your final message, as plain text." in text


# ---------------------------------------------------------------------------
# 2. checkpoint_state is gone
# ---------------------------------------------------------------------------

def test_checkpoint_state_tool_module_is_deleted():
    import importlib.util
    assert importlib.util.find_spec("agent_os.agent.tools.checkpoint_state") is None


def test_checkpoint_status_line_never_names_checkpoint_state():
    pb = PromptBuilder(workspace=None)
    base = dict(workspace="/tmp/ws", model="m", autonomy=Autonomy.HANDS_OFF,
                enabled_agents=[], tool_names=[], os_type="macos",
                datetime_now="2026-01-01T00:00")
    inflight = pb._state_checkpoint_status(PromptContext(
        **base, refresh_in_flight=True, refresh_in_flight_since_turn=3))
    assert "checkpoint_state" not in inflight
    assert "Do not trim memory files by hand" in inflight
    failed = pb._state_checkpoint_status(PromptContext(
        **base, last_state_update_turn=4, last_state_update_ts="t",
        last_state_update_outcome="failed"))
    assert "checkpoint_state" not in failed


def test_loop_and_scheduler_texts_never_name_checkpoint_state():
    import inspect
    import agent_os.agent.loop as loop_mod
    assert "checkpoint_state" not in "".join(
        line for line in inspect.getsource(loop_mod).splitlines(True)
        if '"' in line and not line.lstrip().startswith("#"))
    assert not hasattr(AgentLoop, "trigger_checkpoint")


@pytest.mark.asyncio
async def test_checkpoint_state_in_old_history_does_not_break_a_resumed_session(tmp_path):
    session = Session.new("s_old", str(tmp_path))
    persist_user_row(session, "earlier")
    session.append({"role": "assistant", "content": "", "tool_calls": [{
        "id": "old1", "type": "function",
        "function": {"name": "checkpoint_state", "arguments": '{"reason": "tidy"}'}}]})
    session.append_tool_result("old1", "Consolidation scheduled in background.")
    session.append({"role": "assistant", "content": "done earlier"})
    resumed = Session.load(session._filepath)
    provider = _ScriptedProvider([
        _call("checkpoint_state", {"reason": "again"}, call_id="new1"),
        [StreamChunk(text="fine")],
    ])
    loop = AgentLoop(session=resumed, provider=provider, tool_registry=_registry(),
                     context_manager=_Ctx(resumed))
    persist_user_row(resumed, "carry on")
    await loop.run()
    rows = _rows(resumed)
    assert any(r.get("role") == "tool" and r.get("tool_call_id") == "new1"
               and "unknown tool 'checkpoint_state'" in r["content"] for r in rows)
    assert rows[-1]["content"] == "fine"
    assert "checkpoint_state" not in provider.tool_names_per_call[0]


# ---------------------------------------------------------------------------
# 3. Safe mode: tools follow the switch
# ---------------------------------------------------------------------------

def test_registry_withholds_an_unavailable_tool():
    state = {"on": False}
    reg = ToolRegistry()
    reg.register(_EchoTool("gated"), available=lambda: state["on"])
    reg.register(_EchoTool("plain"))
    assert [s["function"]["name"] for s in reg.schemas()] == ["plain"]
    assert reg.withheld() == {"gated"}
    assert reg.execute("gated", {}).content == "Error: unknown tool 'gated'"
    assert "gated" in reg.tool_names()  # registered all along
    state["on"] = True
    assert [s["function"]["name"] for s in reg.schemas()] == ["gated", "plain"]
    assert reg.withheld() == set()
    assert reg.execute("gated", {}).content == "gated ran"


def test_registry_availability_that_raises_keeps_the_tool():
    def boom():
        raise RuntimeError("x")
    reg = ToolRegistry()
    reg.register(_EchoTool("gated"), available=boom)
    assert [s["function"]["name"] for s in reg.schemas()] == ["gated"]


@pytest.mark.asyncio
async def test_withheld_tool_call_is_unknown_and_not_intercepted(tmp_path):
    state = {"safe": False}
    reg = _registry()
    reg.register(_EchoTool("request_access"), available=lambda: state["safe"])
    interceptor = MagicMock()
    interceptor.should_intercept.side_effect = lambda tc: tc["name"] == "request_access"
    loop, provider, session = _loop(tmp_path, registry=reg, interceptor=interceptor, responses=[
        _call("request_access", {"path": "/x"}),
        [StreamChunk(text="ok")],
    ])
    await loop.run()
    interceptor.on_intercept.assert_not_called()
    assert "request_access" not in provider.tool_names_per_call[0]
    assert any(r.get("content") == "Error: unknown tool 'request_access'"
               for r in _rows(session) if r.get("role") == "tool")


def _manager(tmp_path, project):
    from unittest.mock import AsyncMock
    from agent_os.daemon_v2.agent_manager import AgentManager
    store = MagicMock()
    store.get_project = MagicMock(side_effect=lambda pid: project if pid == "p1" else None)
    store.list_projects = MagicMock(return_value=[project])
    sub = MagicMock()
    sub.list_active = MagicMock(return_value=[])
    sub.stop = AsyncMock()
    sub.stop_all = AsyncMock()
    return AgentManager(project_store=store, ws_manager=MagicMock(), sub_agent_manager=sub,
                        activity_translator=MagicMock(), process_manager=MagicMock())


def test_permission_tools_follow_the_safe_mode_switch(tmp_path):
    from agent_os.daemon_v2.models import AgentConfig
    project = {"project_id": "p1", "name": "P", "workspace": str(tmp_path), "safe_mode": False}
    mgr = _manager(tmp_path, project)
    reg = ToolRegistry()
    mgr._register_tools(reg, AgentConfig(workspace=str(tmp_path), model="m", api_key="k"),
                        "p1", session_id="s1")
    names = lambda: {s["function"]["name"] for s in reg.schemas()}
    perm = {"request_access", "request_network_access"}
    assert perm <= set(reg.tool_names())
    assert not perm & names()
    project["safe_mode"] = True
    assert perm <= names()
    project["safe_mode"] = False
    assert not perm & names()


def test_no_checkpoint_state_registered_for_a_project(tmp_path):
    from agent_os.daemon_v2.models import AgentConfig
    project = {"project_id": "p1", "name": "P", "workspace": str(tmp_path)}
    mgr = _manager(tmp_path, project)
    reg = ToolRegistry()
    mgr._register_tools(reg, AgentConfig(workspace=str(tmp_path), model="m", api_key="k"),
                        "p1", session_id="s1")
    assert "checkpoint_state" not in reg.tool_names()


def _pctx(**kw):
    base = dict(workspace="/tmp/ws-golden", model="m", autonomy=Autonomy.HANDS_OFF,
                enabled_agents=[], tool_names=["read", "write", "edit", "glob", "grep", "shell",
                                                "request_access", "request_network_access",
                                                "browser", "request_credential"],
                os_type="macos", datetime_now="2026-01-01T00:00", safe_mode=True)
    base.update(kw)
    return PromptContext(**base)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


_DROPPED_OUTSIDE_RULE = ("If you need access to files outside your workspace, use the "
                         "request_access tool to ask the user. Never try to access them "
                         "directly.\n\n")


def test_safe_mode_on_prompt_bytes_are_pinned():
    """The safe-mode-on safety text is d004ffc3's minus one sentence (batch 2:
    request_access is explained once, in FOCUS); the network section is
    d004ffc3's byte for byte. Cached-prefix hashes taken at batch 2 (no Web
    Access block, no identity clauses that a later rule contradicts)."""
    pb = PromptBuilder(workspace=None)
    for autonomy, cached_sha in (
        (Autonomy.HANDS_OFF, "fc29d1f7bfd1c7b6188119aa09bc948a8c0eb554cb03169fc9f6342b231e69d6"),
        (Autonomy.CHECK_IN, "abe924aa239d10eda2284b46c053ae1736b5903c78be4e98d04cf335091de53c"),
    ):
        ctx = _pctx(autonomy=autonomy)
        safety = pb._safety(ctx)
        assert _sha(safety.replace("CREDENTIALS:", _DROPPED_OUTSIDE_RULE + "CREDENTIALS:", 1)) == (
            "e0f00ae2767a9aeba71a51d22117556fc0ce2415a2fd65f3cc9106af1fd6875c")
        assert _sha(pb._network_access_section(ctx)) == (
            "885629935539b21e78de4b1a61ef795acc94cb5a0477396fa44512aff6fe12df")
        assert _sha(pb.build(ctx)[0]) == cached_sha


def test_safe_mode_off_prompt_tells_the_truth():
    pb = PromptBuilder(workspace=None)
    ctx = _pctx(safe_mode=False)
    cached, semi, _ = pb.build(ctx)
    whole = cached + semi
    assert "request_access" not in whole
    assert "request_network_access" not in whole
    assert "approved domains" not in whole
    assert pb._network_access_section(ctx) is None
    safety = pb._safety(ctx)
    assert "read, glob and grep take its absolute path" in safety
    assert "use shell" in safety
    # write/edit refuse paths outside the workspace (write.py / edit.py)
    assert "pass its absolute path" not in safety


class _SessionStub:
    origin = "chat"

    def __init__(self):
        self._messages = []

    def get_recent(self, *a, **k):
        return []

    def get_messages(self):
        return []


def test_context_follows_the_switch_from_the_next_call(tmp_path):
    from agent_os.agent.context import ContextManager
    state = {"safe": False}
    ctx = _pctx(workspace=str(tmp_path), safe_mode=True)
    cm = ContextManager(_SessionStub(), PromptBuilder(str(tmp_path)), ctx,
                        safe_mode_provider=lambda: state["safe"])
    cm._recovery_injected = True

    def prompt():
        return "\n".join(m["content"] for m in cm.prepare() if m["role"] == "system")

    off = prompt()
    assert "request_access" not in off and "request_network_access" not in off
    state["safe"] = True
    on = prompt()
    assert "request_access" in on and "request_network_access" in on
    state["safe"] = False
    assert "request_network_access" not in prompt()


# ---------------------------------------------------------------------------
# 1 (continued). The worker-dispatch marker names the signal tools only where
# they are offered: a queue item, not an automation assigned to a worker.
# ---------------------------------------------------------------------------

class _ObsManager:
    def __init__(self, running_item):
        self.injections = []
        self._dispatcher = MagicMock()
        self._dispatcher._running_item_by_session = MagicMock(return_value=running_item)

    def get_dispatcher(self, project_id):
        return self._dispatcher

    async def inject_system_message(self, project_id, content, **kwargs):
        self.injections.append((project_id, content, kwargs))


async def _route(mgr):
    from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
    obs = LifecycleObserver(mgr, MagicMock())
    await obs.on_message_routed(
        "proj", "codex", initiator="queue_item", message_preview="run the report",
        transcript_path="/t/x.jsonl", session_id="sess1", dispatch_id="sess1:abcd")
    return mgr.injections[0][1], mgr.injections[0][2]["meta"]


@pytest.mark.asyncio
async def test_queue_item_marker_keeps_the_signal_instruction():
    content, meta = await _route(_ObsManager(running_item=object()))
    assert "mark_task_complete or mark_task_blocked" in content
    assert meta["suppress_wake"] is True


@pytest.mark.asyncio
async def test_automation_marker_does_not_ask_for_a_signal_tool():
    content, meta = await _route(_ObsManager(running_item=None))
    assert "mark_task" not in content
    assert "do NOT do the task yourself" in content
    assert "queue item" not in content
    assert meta["suppress_wake"] is True


# ---------------------------------------------------------------------------
# 4. Wording and routing
# ---------------------------------------------------------------------------

def test_supervised_mode_says_orbital_asks_for_approval():
    pb = PromptBuilder(workspace=None)
    text = pb._autonomy_directive(_pctx(autonomy=Autonomy.SUPERVISED))
    assert "Wait for user confirmation" not in text
    assert "say in one line what you are about to do, then make the call" in text
    assert "Orbital asks the user to approve it before it runs" in text
    assert "read, glob and grep" in text
    assert "intent is unclear" in text


def _memory_text(tmp_path, *, user_memory=True):
    pb = PromptBuilder(workspace=str(tmp_path))
    ctx = _pctx(workspace=str(tmp_path),
                user_memory_path=str(tmp_path / "um.md") if user_memory else "")
    return pb._memory(ctx)


@pytest.mark.parametrize("user_memory", [True, False])
def test_forget_routes_personal_facts_to_global_settings(tmp_path, user_memory):
    text = _memory_text(tmp_path, user_memory=user_memory)
    forget = text.split('When the user says "forget X"', 1)[1].split("Keep each directive", 1)[0]
    assert "instructions/user_directives.md" in forget
    assert "Global Settings → About You" in forget
    assert "Remove the matching line from the appropriate file" not in forget


def test_credentials_line_names_the_tool_only_when_it_exists():
    pb = PromptBuilder(workspace=None)
    with_tool = pb._safety(_pctx())
    assert "use request_credential" in with_tool
    names = [n for n in _pctx().tool_names if n != "request_credential"]
    without = pb._safety(_pctx(tool_names=names))
    assert "request_credential" not in without
    assert "NEVER ask users to type passwords in chat" in without
    assert "Settings → Browser Sign-In" in without


def _worker_prompt(tmp_path, *, pinned, single_line=False, monkeypatch=None):
    from agent_os.agent import sub_agent_prompt as sap
    if monkeypatch is not None:
        monkeypatch.setattr(sap, "_single_line_prompt", lambda: single_line)
    return sap.render_sub_agent_prompt(str(tmp_path), None, "codex", ["codex"], pinned=pinned)


def test_pinned_worker_may_draft_the_goals_file(tmp_path):
    text = _worker_prompt(tmp_path, pinned=True)
    # One sentence, found in the text itself: on Windows the prompt is a
    # single line, so there is no line that starts with it.
    assert ('instructions/project_goals.md when an "[Orbital memory]" message asks '
            'you to draft or revise it') in " ".join(text.split())


# ---------------------------------------------------------------------------
# 5. A clear new request wins over stored files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("single_line", [False, True])
def test_worker_prompt_lets_a_clear_request_change_the_files(tmp_path, monkeypatch,
                                                             pinned, single_line):
    text = _worker_prompt(tmp_path, pinned=pinned, single_line=single_line,
                          monkeypatch=monkeypatch)
    assert "authoritative" not in text
    assert "ask for clarification rather than proceeding" not in text
    assert "They guide your work" in text
    assert "clearly changes something they say, do what is asked" in text
    assert "consequential and unresolved" in text
    if single_line:
        assert "\n" not in text
