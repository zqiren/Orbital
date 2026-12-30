# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Supervisor mode ("Delegate only"): the composer toggle that makes a session's
agent hand the work to its own sub-agents, or to Orbital's workers. The inject
route adds one line to the end of the message as the model receives it; the state lives on the session_start meta."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from agent_os.agent import supervisor as sup
from agent_os.agent.session import Session, _derive_name, read_session_start

SEAT = "claude-code"
OTHER = "codex"
SID = "sup_sess_0001"


class _Sub:
    def __init__(self):
        self.sent: list[str] = []

    async def send(self, project_id, handle, message, **kwargs):
        self.sent.append(message)
        return f"Message sent to {handle}"

    def last_start_failure_meta(self, project_id, handle):
        return {}

    def running_session_ids(self, project_id, **kw):
        return set()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Real app and agent manager; the loop start and the worker send are
    captured."""
    home = tmp_path / "home"
    home.mkdir()
    for var in ("HOME", "USERPROFILE", "ORBITAL_SKILLS_HOME"):
        monkeypatch.setenv(var, str(home))
    from agent_os.api.app import create_app
    from agent_os.api.routes import agents_v2 as routes

    client = TestClient(create_app(data_dir=str(tmp_path / "data")))
    sub = _Sub()
    monkeypatch.setattr(routes, "_sub_agent_manager", sub)
    monkeypatch.setattr(routes, "_pinned_consolidation", MagicMock())
    monkeypatch.setattr(routes._ws_manager, "broadcast", lambda *a, **k: None)
    mgr = routes._agent_manager

    async def _start(*a, **k):
        return None

    monkeypatch.setattr(mgr, "start_agent", _start)
    monkeypatch.setattr(mgr, "_preflight_provider", lambda *a: None)
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    pid = client.post("/api/v2/projects", json={
        "name": "sup", "workspace": ws, "model": "gpt-4", "api_key": "k"}).json()["project_id"]

    class Env:
        pass

    e = Env()
    e.client, e.pid, e.ws, e.sub, e.mgr = client, pid, ws, sub, mgr
    e.path = os.path.join(ws, "orbital", "sessions", f"{SID}.jsonl")

    def send(content, **body):
        r = client.post(f"/api/v2/agents/{pid}/inject",
                        json={"content": content, "session_id": SID, **body})
        assert r.status_code == 200, r.text
        return r.json()

    def rows():
        with open(e.path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    e.send, e.rows = send, rows
    e.users = lambda: [r["content"] for r in rows() if r.get("role") == "user"]
    e.state = lambda: (read_session_start(e.path) or {}).get("supervisor")
    e.listed = lambda: next(s for s in client.get(
        f"/api/v2/projects/{pid}/sessions").json()["sessions"] if s["session_id"] == SID)
    return e


# ── the manager seat ────────────────────────────────────────────────────


def test_the_manager_reads_the_line_at_the_tail_and_the_chat_does_not(env):
    env.send("split this", supervisor=True)
    (row,) = env.users()
    assert row == "split this" + sup.on_block(sup.MANAGER_SEAT)
    assert sup.strip_supervisor(row) == "split this"
    assert env.state() == {"on": True, "told": ["orbital"]}
    assert env.listed()["supervisor"] is True
    assert env.listed()["name"] == "split this"


def test_off_by_default_nothing_is_added_or_stored(env):
    env.send("hello", supervisor=False)
    env.send("again")
    assert env.users() == ["hello", "again"]
    assert env.state() is None
    assert "supervisor" not in env.listed()


def test_a_send_without_the_field_keeps_the_stored_state(env):
    env.send("one", supervisor=True)
    env.send("two")
    assert env.users()[1] == "two" + sup.on_block(sup.MANAGER_SEAT)
    assert env.state()["on"] is True


def test_flipping_off_leaves_sent_messages_byte_identical(env):
    env.send("one", supervisor=True)
    with open(env.path, "rb") as fh:
        before = [ln for ln in fh.read().splitlines() if b'"role": "user"' in ln]
    env.send("two", supervisor=False)
    env.send("three")
    with open(env.path, "rb") as fh:
        after = [ln for ln in fh.read().splitlines() if b'"role": "user"' in ln]
    assert after[:1] == before
    # The off line rides the first message after the flip, and only that one.
    assert env.users()[1:] == ["two" + sup.off_block(), "three"]
    assert env.state() == {"on": False, "told": []}
    assert "supervisor" not in env.listed()


def test_the_window_the_model_gets_keeps_old_lines(env):
    """Unlike the one-turn note, no later turn removes the block."""
    from agent_os.agent.context import strip_turn_notes
    msgs = [{"role": "user", "content": "one" + sup.on_block(sup.MANAGER_SEAT)},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "two"}]
    assert strip_turn_notes(msgs) == msgs


def test_state_survives_a_reload_and_a_fork(env):
    env.send("one", supervisor=True)
    loaded = Session.load(env.path)
    assert loaded.supervisor == {"on": True, "told": ["orbital"]}
    from agent_os.agent.session import cut_for_fork, fork_session_lines
    env.send("two")
    at = [r["timestamp"] for r in env.rows() if r.get("role") == "user"][1]
    with open(env.path, encoding="utf-8") as fh:
        cut = cut_for_fork(fh.read(), at)
    meta = json.loads(fork_session_lines(
        cut, session_uuid="f_1", name="f", parent_session_id=SID, at=at)[0])
    assert meta["supervisor"] == {"on": True, "told": ["orbital"]}


def test_a_live_session_is_stamped_in_memory_and_on_disk(env):
    env.send("one")
    live = Session.load(env.path)
    handle = MagicMock()
    handle.session = live
    env.mgr._handles[(env.pid, SID)] = handle
    try:
        import asyncio
        block, new = asyncio.run(env.mgr.supervise_message(env.pid, SID, None, True))
        assert live.supervisor is None
        asyncio.run(env.mgr.store_supervisor(env.pid, SID, new))
    finally:
        env.mgr._handles.pop((env.pid, SID))
    assert block == sup.on_block(sup.MANAGER_SEAT)
    assert live.supervisor["on"] is True and env.state()["on"] is True


def test_a_refused_send_keeps_the_off_line_for_the_next_one(env, monkeypatch):
    from agent_os.daemon_v2.provider_errors import ProviderConfigError
    env.send("one", supervisor=True)
    env.send("two", target=SEAT)

    def _refuse(*a):
        raise ProviderConfigError("missing_api_key", "no key")

    with monkeypatch.context() as m:
        m.setattr(env.mgr, "_preflight_provider", _refuse)
        r = env.client.post(f"/api/v2/agents/{env.pid}/inject", json={
            "content": "off", "session_id": SID, "supervisor": False})
        assert r.status_code == 400
    env.send("off", supervisor=False)
    assert env.users()[-1] == "off" + sup.off_block()


def test_a_retried_message_does_not_carry_two_lines(env):
    env.send("one", supervisor=True)
    env.send(env.users()[0])
    assert env.users()[1] == env.users()[0]


# ── the pinned seat ─────────────────────────────────────────────────────


def test_a_pinned_worker_gets_the_same_line_and_its_row_stays_clean(env):
    env.send("split this", target=SEAT, supervisor=True)
    assert env.sub.sent == ["split this" + sup.on_block(SEAT)]
    assert env.users() == ["split this"]
    assert env.state() == {"on": True, "told": [SEAT]}
    env.send("next", target=SEAT, supervisor=False)
    env.send("last", target=SEAT)
    assert env.sub.sent[1:] == ["next" + sup.off_block(), "last"]


def test_the_off_line_goes_only_to_a_seat_that_was_told(env):
    env.send("one", target=SEAT, supervisor=True)
    env.send("two", target=OTHER, supervisor=False)
    env.send("three", target=SEAT)
    assert env.sub.sent[1:] == ["two", "three" + sup.off_block()]


def test_a_workers_own_command_goes_out_alone(env):
    env.send("one", target=SEAT, supervisor=True)
    env.send("/compact", target=SEAT)
    env.send("/compact", target=SEAT, supervisor=False)
    assert env.sub.sent[1:] == ["/compact", "/compact"]
    assert env.state() == {"on": False, "told": [SEAT]}
    env.send("next", target=SEAT)
    assert env.sub.sent[-1] == "next" + sup.off_block()


# ── an edited message, a retry, a fork (spec 230) ───────────────────────


def _cut(env, n, **body):
    """Cut before the ``n``-th user message: in place, or into a new session
    (``in_place=False``)."""
    at = [r["timestamp"] for r in env.rows() if r.get("role") == "user"][n]
    r = env.client.post(f"/api/v2/agents/{env.pid}/sessions/{SID}/fork",
                        json={"at": at, "in_place": True, **body})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


@pytest.mark.parametrize("in_place", [True, False])
def test_editing_the_message_with_the_off_line_puts_it_back(env, in_place):
    env.send("one", supervisor=True)
    env.send("two", supervisor=False)
    sid = _cut(env, 1, in_place=in_place)
    env.send("two, edited", session_id=sid)
    env.send("three", session_id=sid)
    env.path = os.path.join(os.path.dirname(env.path), f"{sid}.jsonl")
    assert env.users() == ["one" + sup.on_block(sup.MANAGER_SEAT),
                           "two, edited" + sup.off_block(), "three"]


def test_editing_the_only_message_with_the_on_line(env):
    """Still on: the line comes back. Off since: nothing kept says on, so
    there is nothing to take back."""
    env.send("one", supervisor=True)
    _cut(env, 0)
    env.send("one, edited")
    assert env.users() == ["one, edited" + sup.on_block(sup.MANAGER_SEAT)]
    _cut(env, 0)
    env.send("one, edited again", supervisor=False)
    assert env.users() == ["one, edited again"]


def test_a_retry_after_the_off_line_needs_no_second_one(env):
    """A retry cuts nothing: the row with the off line stays before it."""
    env.send("one", supervisor=True)
    env.send("two", supervisor=False)
    env.send(env.users()[1], retry=True)
    assert env.users()[1:] == ["two" + sup.off_block(), "two"]


@pytest.mark.parametrize("cut, want", [
    (1, "edited" + sup.off_block()),    # its thread keeps the on line
    (2, "edited"),                      # and the off line after it
])
def test_an_edit_reads_what_a_pinned_claude_code_was_told_from_its_own_log(
        env, tmp_path, monkeypatch, cut, want):
    from agent_os.agent.transports.sdk_transport import SDKTransport, prompt_uuid_for
    env.send("one", target=SEAT, supervisor=True)
    env.send("two", target=SEAT, supervisor=False)
    env.send("three", target=SEAT)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    native = "11111111-aaaa-4bbb-8ccc-000000000001"
    folder = tmp_path / "claude" / "projects" / SDKTransport.claude_project_slug(env.ws)
    folder.mkdir(parents=True)
    with open(folder / f"{native}.jsonl", "w", encoding="utf-8") as fh:
        for i, text in enumerate(env.sub.sent):
            fh.write(json.dumps({"type": "user", "uuid": prompt_uuid_for(f"d{i}"),
                                 "parentUuid": f"a{i - 1}" if i else None,
                                 "message": {"role": "user", "content": text}}) + "\n")
            fh.write(json.dumps({"type": "assistant", "uuid": f"a{i}",
                                 "message": {"role": "assistant", "content": []}}) + "\n")
    # The dispatch marker each prompt gets, right after its row.
    log = []
    for row in env.rows():
        log.append(row)
        if row.get("role") == "user":
            n = sum(r.get("role") == "user" for r in log) - 1
            log.append({"role": "system", "content": "[Sub-agent] dispatched",
                        "timestamp": row["timestamp"],
                        "_meta": {"handle": SEAT, "dispatch_id": f"d{n}"}})
    log.append({"role": "meta", "event": "sub_agent_thread", "handle": SEAT,
                "thread": {"session_id": native}})
    with open(env.path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in log)
    _cut(env, cut)
    assert [r["at_uuid"] for r in env.rows() if r.get("event") == "sub_agent_fork"] == [f"a{cut - 1}"]
    env.send("edited", target=SEAT)
    assert env.sub.sent[-1] == want


# ── who does the work ───────────────────────────────────────────────────


def _in_order(text, *parts):
    at = [text.index(part) for part in parts]
    return at == sorted(at)


def test_the_order_is_own_sub_agents_then_orbitals_workers_then_another_agent():
    """2026-12-27: naming `dispatch` as the way makes Claude Code use it
    instead of its own sub-agents, so it is named once, after the condition."""
    text = sup.ON_TEXT
    assert "do not edit files yourself" in text
    assert _in_order(text, "a sub-agent you start with your own built-in tool",
                     "Only if you have no such tool", "`dispatch`", "agent `orbital`",
                     "another agent on that list only if", "do the work yourself.")
    assert text.count("`dispatch`") == 1
    assert "`fanout`" not in text


def test_orbitals_own_agent_is_sent_to_its_workers():
    """Its prompt calls the CLI agents "sub-agents", so its line never says
    "your own sub-agents"."""
    text = sup.MANAGER_ON_TEXT
    assert "do not edit files yourself" in text
    assert _in_order(text, "one `fanout` call", "not to other agents with `agent_message`",
                     "Only if there is a single part", "use another agent",
                     "do the work yourself.")
    assert "sub-agent" not in text and "`dispatch`" not in text


def test_each_seat_gets_its_own_line(env):
    assert sup.ON_TEXT in sup.on_block(SEAT) and sup.ON_TEXT in sup.on_block(OTHER)
    assert sup.MANAGER_ON_TEXT in sup.on_block(sup.seat_of(None))
    env.send("one", target=SEAT, supervisor=True)
    env.send("two", target="")
    assert env.sub.sent == ["one" + sup.on_block(SEAT)]
    assert env.users()[-1] == "two" + sup.on_block(sup.MANAGER_SEAT)


def test_the_names_in_the_lines_are_the_ones_the_seats_are_offered():
    from agent_os.agent.tools.agent_message import AgentMessageTool
    from agent_os.agent.tools.fanout import FanoutTool
    from agent_os.daemon_v2 import dispatch_tools as dt
    ctx = dt.DispatchContext("p", "s", SEAT, (SEAT,), orbital_models=("m",))
    assert f"Agents: {dt.ORBITAL_AGENT} (each call starts" in dt.tool_description(ctx)
    assert f"`{dt.TOOL_NAME}` call per part with agent `{dt.ORBITAL_AGENT}`" in sup.ON_TEXT
    for tool in (FanoutTool(), AgentMessageTool(sub_agent_manager=None, project_id="p")):
        assert f"`{tool.name}`" in sup.MANAGER_ON_TEXT


def test_it_needs_no_other_agent(env, monkeypatch):
    """A lone Claude Code has its own sub-agents to hand work to."""
    from agent_os.daemon_v2 import agent_manager as am_mod
    monkeypatch.setattr(am_mod, "resolve_visible_sub_agent_slugs", lambda **k: [SEAT])
    monkeypatch.setattr(env.mgr, "manager_ready", lambda pid: False)
    env.send("one", target=SEAT, supervisor=True)
    assert env.sub.sent == ["one" + sup.on_block(SEAT)]


# ── where a message is shown or handed on ───────────────────────────────


def test_a_worker_is_never_handed_the_seats_line():
    from agent_os.daemon_v2.recap import build_recap
    msgs = [{"role": "user", "content": "split this" + sup.on_block(SEAT)}]
    block = build_recap(msgs, SEAT, fresh=True)
    assert "user: split this" in block and "Delegate only" not in block


def test_names_and_search_read_the_users_words():
    from agent_os.agent.tools.sessions_tool import conversation_text
    text = "fix it" + sup.on_block(SEAT)
    assert _derive_name(text) == "fix it"
    assert conversation_text({"role": "user", "content": text}) == ("user", "fix it")


def test_the_system_prompt_and_tools_do_not_know_the_mode():
    import inspect
    from agent_os.agent import prompt_builder, sub_agent_prompt
    from agent_os.agent.tools import registry
    for mod in (prompt_builder, sub_agent_prompt, registry):
        assert "upervisor" not in inspect.getsource(mod)


@pytest.mark.asyncio
async def test_the_seat_gets_the_line_without_the_dispatch_tool_too():
    """Its own sub-agents need no Orbital tool (Antigravity takes no HTTP MCP)."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager, _QueuedPrompt
    observer = MagicMock(on_message_routed=AsyncMock())
    mgr = SubAgentManager(process_manager=MagicMock(), lifecycle_observer=observer)
    mgr._dispatch_async = AsyncMock()
    mgr._session_resolver = lambda pid, sid: None
    await mgr._dispatch_prompt_locked(
        SimpleNamespace(_resume_status=("resumed", None), _dispatch_token=None),
        _QueuedPrompt(message="go" + sup.on_block(SEAT), dispatch_id="d1", transcript_path="/t",
                      initiator="user_pinned"), "p", SID, SEAT)
    assert mgr._dispatch_async.await_args.args[3].endswith("go" + sup.on_block(SEAT))
    # The chat's dispatch marker quotes the user's words only.
    assert observer.on_message_routed.await_args.kwargs["message_preview"] == "go"
