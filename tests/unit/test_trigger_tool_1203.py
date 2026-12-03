# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-03 prompt audit, second batch (part B): one ``trigger`` tool
instead of create_trigger / list_triggers / update_trigger / delete_trigger.

Same behaviour, validation and results as the four tools (their classes are
the action implementations); a call to an old name is an ordinary unknown
tool; old sessions holding calls to the old names still load and resume.
"""

from __future__ import annotations

import json
import tempfile
from unittest.mock import MagicMock

import pytest

from agent_os.agent.tools.triggers import (
    CreateTriggerTool, DeleteTriggerTool, ListTriggersTool, TriggerTool, UpdateTriggerTool,
)
from agent_os.daemon_v2.project_store import ProjectStore

OLD_NAMES = ("create_trigger", "list_triggers", "update_trigger", "delete_trigger")


def _store(triggers=None):
    tmpdir = tempfile.mkdtemp()
    store = ProjectStore(data_dir=tmpdir)
    pid = store.create_project({"name": "P", "workspace": tmpdir, "model": "m", "api_key": "k"})
    if triggers is not None:
        store.update_project(pid, {"triggers": triggers})
    return store, pid, tmpdir


def _tool(store, pid, tm=None):
    return TriggerTool(project_id=pid, project_store=store, trigger_manager=tm)


SCHEDULE = dict(name="Morning summary", type="schedule", task="Summarise the inbox.",
                cron="0 7 * * *", human="Every day at 7:00 AM", timezone="Asia/Shanghai")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_one_tool_with_four_actions():
    store, pid, _ = _store()
    t = _tool(store, pid)
    assert t.name == "trigger"
    params = t.parameters
    assert params["required"] == ["action"]
    assert params["properties"]["action"]["enum"] == ["create", "list", "update", "delete"]
    # Every parameter the four tools took is here, under the same name.
    old = set()
    for cls in (CreateTriggerTool, ListTriggersTool, UpdateTriggerTool, DeleteTriggerTool):
        kw = dict(project_id=pid, project_store=store)
        old |= set(cls(**kw).parameters["properties"])
    assert set(params["properties"]) == old | {"action"}


def test_every_parameter_says_which_action_it_is_for():
    store, pid, _ = _store()
    props = _tool(store, pid).parameters["properties"]
    actions = {"create", "list", "update", "delete"}
    for name, prop in props.items():
        if name == "action":
            continue
        head = prop["description"].split(":", 1)[0]
        assert actions & set(head.replace(",", " ").replace("(", " ").split()), (name, head)
    assert "required" in props["trigger_id"]["description"]
    for name in ("name", "type", "task"):
        assert "create: required" in props[name]["description"], name
    for name in ("cron", "human"):
        assert "required" in props[name]["description"] and "schedule" in props[name]["description"]
    assert "required" in props["watch_path"]["description"]


def test_description_does_not_promise_an_autonomy_setting():
    store, pid, _ = _store()
    t = _tool(store, pid)
    text = t.description + json.dumps(t.parameters)
    assert "autonomy" not in text


# ---------------------------------------------------------------------------
# Behaviour: the four code paths, unchanged
# ---------------------------------------------------------------------------

def test_create_list_update_delete_round_trip():
    store, pid, _ = _store()
    tm = MagicMock()
    t = _tool(store, pid, tm)

    created = json.loads(t.execute(action="create", **SCHEDULE).content)
    assert created["status"] == "created"
    trg = created["trigger"]
    assert trg["schedule"] == {"cron": "0 7 * * *", "human": "Every day at 7:00 AM",
                               "timezone": "Asia/Shanghai"}
    assert "action" not in trg
    tm.register_trigger.assert_called_once()

    listed = json.loads(t.execute(action="list").content)
    assert [x["id"] for x in listed["triggers"]] == [trg["id"]]

    updated = json.loads(t.execute(action="update", trigger_id=trg["id"], cron="30 8 * * *",
                                   human="Every day at 8:30 AM").content)
    assert updated["status"] == "updated"
    assert store.get_project(pid)["triggers"][0]["schedule"]["cron"] == "30 8 * * *"

    deleted = json.loads(t.execute(action="delete", trigger_id=trg["id"]).content)
    assert deleted["status"] == "deleted"
    assert store.get_project(pid)["triggers"] == []
    tm.unregister_trigger.assert_called_once_with(trg["id"])


def test_results_match_the_old_tools_byte_for_byte():
    store_a, pid_a, _ = _store([{"id": "trg_00000001", "name": "a", "type": "schedule",
                                 "task": "t", "schedule": {"cron": "0 7 * * *"}}])
    store_b, pid_b, _ = _store([{"id": "trg_00000001", "name": "a", "type": "schedule",
                                 "task": "t", "schedule": {"cron": "0 7 * * *"}}])
    new, old = _tool(store_a, pid_a), ListTriggersTool(project_id=pid_b, project_store=store_b)
    assert new.execute(action="list").content == old.execute().content
    upd_new = new.execute(action="update", trigger_id="trg_00000001", enabled=False).content
    upd_old = UpdateTriggerTool(project_id=pid_b, project_store=store_b).execute(
        trigger_id="trg_00000001", enabled=False).content
    assert upd_new == upd_old
    assert (new.execute(action="delete", trigger_id="trg_nope").content
            == DeleteTriggerTool(project_id=pid_b, project_store=store_b).execute(
                trigger_id="trg_nope").content)


@pytest.mark.parametrize("args,error", [
    ({"name": "x", "type": "schedule", "task": "t"}, "Error: Schedule trigger requires schedule.cron"),
    ({"name": "x", "type": "schedule", "task": "t", "cron": "nope"}, "Error: Invalid cron expression: nope"),
    ({"type": "schedule", "task": "t", "cron": "0 7 * * *"}, "Error: Trigger name is required"),
    ({"name": "x", "type": "file_watch", "task": "t"}, "Error: file_watch trigger requires watch_path"),
    ({"name": "x", "type": "file_watch", "task": "t", "watch_path": "../outside"}, None),
])
def test_create_validation_is_the_old_validation(args, error):
    store, pid, _ = _store()
    got = _tool(store, pid).execute(action="create", **args).content
    store2, pid2, _ = _store()
    want = CreateTriggerTool(project_id=pid2, project_store=store2).execute(**args).content
    assert got == want
    if error is not None:
        assert got == error
    assert got.startswith("Error")


def test_update_and_delete_need_a_trigger_id():
    store, pid, _ = _store()
    t = _tool(store, pid)
    assert t.execute(action="update", name="x").content == "Error: trigger_id is required"
    assert t.execute(action="delete").content == "Error: trigger_id is required"


@pytest.mark.parametrize("action", [None, "", "remove", "create_trigger"])
def test_missing_or_unknown_action_is_an_error_that_lists_the_actions(action):
    store, pid, _ = _store()
    args = {} if action is None else {"action": action}
    content = _tool(store, pid).execute(**args).content
    assert content.startswith("Error:")
    for a in ("create", "list", "update", "delete"):
        assert a in content
    assert store.get_project(pid).get("triggers", []) == []


def test_file_watch_create_keeps_its_defaults():
    store, pid, ws = _store()
    import os
    os.makedirs(os.path.join(ws, "inbox"))
    out = json.loads(_tool(store, pid).execute(
        action="create", name="w", type="file_watch", task="t", watch_path="inbox").content)
    trg = out["trigger"]
    assert (trg["watch_path"], trg["patterns"], trg["recursive"], trg["debounce_seconds"]) == (
        "inbox", [], False, 5)


# ---------------------------------------------------------------------------
# Registration, old names, texts
# ---------------------------------------------------------------------------

def _registered(config_ws="/tmp/test"):
    from agent_os.agent.tools.registry import ToolRegistry
    from agent_os.daemon_v2.agent_manager import AgentManager
    from agent_os.daemon_v2.models import AgentConfig
    registry = ToolRegistry()
    mgr = AgentManager.__new__(AgentManager)
    mgr._platform_provider = MagicMock()
    mgr._sub_agent_manager = MagicMock()
    mgr._user_credential_store = None
    mgr._browser_manager = None
    mgr._project_store = MagicMock()
    mgr._trigger_manager = MagicMock()
    mgr._register_tools(registry, AgentConfig(workspace=config_ws, model="m", api_key="k"))
    return registry


def test_manager_registers_trigger_and_none_of_the_old_names():
    registry = _registered()
    names = registry.tool_names()
    assert "trigger" in names
    for old in OLD_NAMES:
        assert old not in names
    schemas = {s["function"]["name"] for s in registry.schemas()}
    assert "trigger" in schemas and not (schemas & set(OLD_NAMES))


@pytest.mark.parametrize("old", OLD_NAMES)
def test_an_old_name_is_an_ordinary_unknown_tool(old):
    registry = _registered()
    result = registry.execute(old, {})
    assert result.content == f"Error: unknown tool '{old}'"


def test_run_note_names_the_one_tool():
    from agent_os.daemon_v2.trigger_manager import TRIGGER_RUN_NOTE
    assert "trigger tool" in TRIGGER_RUN_NOTE
    for old in OLD_NAMES:
        assert old not in TRIGGER_RUN_NOTE


def test_no_model_facing_text_names_an_old_tool():
    import pathlib
    import agent_os
    root = pathlib.Path(agent_os.__file__).parent
    hits = []
    for path in root.rglob("*"):
        if path.suffix not in (".py", ".md", ".yaml", ".yml", ".json", ".txt"):
            continue
        if path.name == "triggers.py" or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for old in OLD_NAMES:
            if old in text:
                hits.append((path.relative_to(root).as_posix(), old))
    # The REST route functions keep their own names (not model-facing).
    hits = [h for h in hits if h[0] != "api/routes/agents_v2.py"]
    assert hits == []


def test_trigger_results_are_compacted_like_the_old_tools():
    from agent_os.agent.tool_result_filters import dispatch_prefilter
    pretty = '{\n  "status": "created",\n  "trigger": {"id": "trg_1"}\n}'
    out = dispatch_prefilter("trigger", {"action": "create"}, pretty)
    assert "\n" not in out and json.loads(out) == json.loads(pretty)


class _ScriptedProvider:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    @property
    def model(self):
        return "fake-model"

    async def stream(self, context, tools=None):
        self.calls.append((list(context), [t["function"]["name"] for t in (tools or [])]))
        from agent_os.agent.providers.types import StreamChunk, TokenUsage
        chunks = self._responses.pop(0) if self._responses else [StreamChunk(text="done")]
        for ch in chunks:
            yield ch
        yield StreamChunk(is_final=True, usage=TokenUsage(1, 1))


def _call(name, args, call_id):
    from agent_os.agent.providers.types import StreamChunk
    return [StreamChunk(tool_calls_delta=[{
        "index": 0, "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }])]


class _Ctx:
    def __init__(self, session):
        self._session = session
        self.model_context_limit = 200_000

    def prepare(self):
        return list(self._session.get_messages())

    def should_compact(self):
        return False


@pytest.mark.asyncio
async def test_old_session_with_old_trigger_calls_resumes(tmp_path):
    """A session on disk holding create_trigger / list_triggers calls loads
    and resumes: the history goes to the model as it is, a new call to an
    old name is an unknown tool and the run goes on, and the one tool works."""
    from agent_os.agent.loop import AgentLoop
    from agent_os.agent.providers.types import StreamChunk
    from agent_os.agent.session import Session, persist_user_row
    from agent_os.agent.tools.registry import ToolRegistry

    session = Session.new("s_old_trig", str(tmp_path))
    persist_user_row(session, "every morning summarise my inbox")
    session.append({"role": "assistant", "content": "", "tool_calls": [{
        "id": "old1", "type": "function",
        "function": {"name": "create_trigger", "arguments": json.dumps(SCHEDULE)}}]})
    session.append_tool_result("old1", '{"status": "created"}')
    session.append({"role": "assistant", "content": "", "tool_calls": [{
        "id": "old2", "type": "function",
        "function": {"name": "list_triggers", "arguments": "{}"}}]})
    session.append_tool_result("old2", '{"triggers": []}')
    session.append({"role": "assistant", "content": "Done earlier."})
    resumed = Session.load(session._filepath)

    store, pid, _ = _store()
    registry = ToolRegistry()
    registry.register(_tool(store, pid))
    provider = _ScriptedProvider([
        _call("delete_trigger", {"trigger_id": "trg_x"}, "new1"),
        _call("trigger", {"action": "list"}, "new2"),
        [StreamChunk(text="Nothing scheduled.")],
    ])
    loop = AgentLoop(session=resumed, provider=provider, tool_registry=registry,
                     context_manager=_Ctx(resumed), memory_record_enabled=False)
    persist_user_row(resumed, "what is scheduled?")
    await loop.run()

    first_context, first_tools = provider.calls[0]
    history_names = [tc["function"]["name"] for m in first_context
                     for tc in (m.get("tool_calls") or [])]
    assert history_names == ["create_trigger", "list_triggers"]
    assert first_tools == ["trigger"]
    rows = list(resumed.get_messages())
    assert any(r.get("role") == "tool" and r.get("tool_call_id") == "new1"
               and "unknown tool 'delete_trigger'" in r["content"] for r in rows)
    assert any(r.get("role") == "tool" and r.get("tool_call_id") == "new2"
               and "No triggers configured" in r["content"] for r in rows)
    assert rows[-1]["content"] == "Nothing scheduled."
