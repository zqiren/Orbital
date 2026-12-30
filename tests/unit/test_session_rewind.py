# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 230: edit a sent message in place, and retry.

An edit cuts the session's own log before the edited row: a whole copy is
kept under ``sessions/.rewound/``, kept rows stay byte for byte, the session
leaves memory first, and no worker resumes a native thread that remembers the
removed turns. It is refused while anything the user can see runs, while a
send is in flight, and when a worker's stop is not confirmed. A retry is a
stored row marked ``_meta.retry``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os import telemetry
from agent_os.agent import session as session_mod
from agent_os.agent.providers.openai_compat import ORBITAL_INTERNAL_FIELDS
from agent_os.agent.session import (
    ForkMessageNotEditable, ForkMessageNotFound, ForkSessionRunning, Session,
    persist_user_row, read_session_start,
)
from agent_os.agent.transports.sdk_transport import SDKTransport, prompt_uuid_for
from agent_os.api.routes import agents_v2
from agent_os.daemon_v2 import session_move
from agent_os.daemon_v2.activity_translator import ActivityTranslator
from agent_os.daemon_v2.agent_manager import AgentManager, ProjectHandle
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
from agent_os.onboarding.session_import import orbital_thread_ids
from agent_os.telemetry.rollup import build_ping

PID = "proj230"
SID = "proj230_aaaa1111"
KEY = make_session_key(PID, SID)


def _dir(ws):
    return os.path.join(ws, "orbital", "sessions")


def _path(ws):
    return os.path.join(_dir(ws), f"{SID}.jsonl")


def _bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def _lines(path):
    return _bytes(path).decode("utf-8").splitlines()


def _backups(ws):
    d = os.path.join(_dir(ws), ".rewound")
    return sorted(os.path.join(d, n) for n in os.listdir(d)) if os.path.isdir(d) else []


def _ts(i, s=0):
    return f"2026-12-28T10:{i:02d}:{s:02d}.000001+00:00"


def _marker(i, handle="codex", **extra):
    return {"role": "system", "content": f"[Sub-agent] {handle} dispatched",
            "timestamp": _ts(i, 5), "_meta": {"dispatch_id": f"d{i}", "handle": handle}, **extra}


def _build(ws, *, turns=4, target=None, markers=None):
    """``turns`` user messages with a reply each, and meta rows in between."""
    s = Session.new(SID, ws, session_id=SID, provider="deepseek", model="v4")
    s.set_name("My chat")
    for i in range(1, turns + 1):
        s.append({"role": "user", "content": f"message {i}", "source": "user",
                  "timestamp": _ts(i), **({"target": target} if target else {})})
        if markers:
            s.append(_marker(i, markers))
        if i == 1:
            s.set_sub_agent_thread("codex", session_id="thr-old", model="m")
        s.append({"role": "assistant", "content": f"reply {i}", "timestamp": _ts(i, 30)})
    s.append_meta("model_swap", old="a", new="b")
    return s


def _sub(**kw):
    sub = MagicMock()
    sub.list_active = MagicMock(return_value=[])
    sub.running_session_ids = MagicMock(return_value=set())
    sub.stop_all = AsyncMock(return_value=[])
    sub.claude_fork_rows = MagicMock(return_value=[])
    for k, v in kw.items():
        setattr(sub, k, v)
    return sub


def _manager(ws, sub=None):
    mgr = AgentManager(project_store=MagicMock(), ws_manager=MagicMock(),
                       sub_agent_manager=sub or _sub(), activity_translator=MagicMock(),
                       process_manager=MagicMock())
    mgr._ws.broadcast = MagicMock()
    mgr._project_store.get_project.return_value = {
        "project_id": PID, "name": "p", "workspace": ws}
    mgr._platform_provider = None
    return mgr


def _handle(session, task=None):
    return ProjectHandle(session=session, loop=MagicMock(), provider=None, registry=None,
                         context_manager=None, interceptor=None, task=task)


@pytest.fixture(autouse=True)
def emitted(monkeypatch):
    sent = []
    monkeypatch.setattr(telemetry, "emit", lambda event, fields=None, **k: sent.append(event))
    monkeypatch.setattr(telemetry, "latch", lambda *a, **k: None)
    return sent


# ── the cut ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_log_is_cut_in_place_and_copied_whole(tmp_path, emitted):
    ws = str(tmp_path)
    _build(ws, turns=12)     # session_start must stay in the head read_session_start scans
    before = _bytes(_path(ws))
    old = _lines(_path(ws))
    mgr = _manager(ws)

    result = await mgr.rewind_session(PID, SID, at=_ts(11))

    assert result == {"session_id": SID, "session_uuid": SID, "target": None}
    assert [n for n in os.listdir(_dir(ws)) if n.endswith(".jsonl")] == [f"{SID}.jsonl"]
    new = _lines(_path(ws))
    cut = next(i for i, line in enumerate(old) if '"message 11"' in line)
    # Every kept line is the stored one, in order; the meta row after the cut survives.
    assert new[:cut] == old[:cut]
    assert [json.loads(line).get("event") for line in new[cut:]] == [
        "model_swap", "sub_agent_thread"]
    assert new[cut] == old[-1]
    assert read_session_start(_path(ws))["name"] == "My chat"
    backup, = _backups(ws)
    assert _bytes(backup) == before
    seen = mgr.resolve_session_for_read(PID, SID)
    assert [m["content"] for m in seen.get_messages() if m["role"] == "user"] == [
        f"message {i}" for i in range(1, 11)]
    assert seen.name == "My chat"
    assert emitted.count("message_edited") == 1 and "session_created" not in emitted
    event = next(c.args[1] for c in mgr._ws.broadcast.call_args_list
                 if c.args[1]["type"] == "chat.rewound")
    assert event == {"type": "chat.rewound", "project_id": PID, "session_id": SID, "at": _ts(11)}


@pytest.mark.asyncio
async def test_only_the_pin_changes_on_session_start(tmp_path):
    ws = str(tmp_path)
    s = _build(ws)      # typed to Orbital, then the chat was pinned
    s.set_pinned_target("codex")
    before = read_session_start(_path(ws))
    await _manager(ws).rewind_session(PID, SID, at=_ts(3))
    after = read_session_start(_path(ws))
    assert before["pinned_target"] == "codex"
    assert after == {**before, "pinned_target": None}


@pytest.mark.asyncio
async def test_the_edited_rows_target_becomes_the_pin(tmp_path):
    ws = str(tmp_path)
    _build(ws, target="claude-code")
    result = await _manager(ws).rewind_session(PID, SID, at=_ts(3))
    assert result["target"] == "claude-code"
    assert Session.load(_path(ws)).pinned_target == "claude-code"


@pytest.mark.asyncio
async def test_editing_the_first_message_leaves_only_meta_rows(tmp_path):
    ws = str(tmp_path)
    _build(ws)
    mgr = _manager(ws)
    await mgr.rewind_session(PID, SID, at=_ts(1))
    rows = [json.loads(line) for line in _lines(_path(ws))]
    assert rows[0]["event"] == "session_start" and {r["role"] for r in rows} == {"meta"}
    # What is sent next goes into the same file.
    assert await mgr.persist_mention_message(
        PID, SID, {"role": "user", "content": "edited", "target": "codex"}) == SID
    assert [m["content"] for m in Session.load(_path(ws)).get_messages()] == ["edited"]


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["_copy_add_only", "fsync"])
async def test_a_failed_copy_or_write_leaves_the_log_untouched(tmp_path, monkeypatch, broken):
    ws = str(tmp_path)
    _build(ws)
    before = _bytes(_path(ws))

    def boom(*a):
        raise OSError("disk full")
    if broken == "fsync":
        monkeypatch.setattr(session_mod, "replace_session_file", boom)
    else:
        monkeypatch.setattr(session_move, broken, boom)
    mgr = _manager(ws)
    with pytest.raises(OSError):
        await mgr.rewind_session(PID, SID, at=_ts(3))
    assert _bytes(_path(ws)) == before
    assert mgr._move_gates() == {}


@pytest.mark.asyncio
async def test_the_session_leaves_memory_before_the_cut(tmp_path):
    ws = str(tmp_path)
    s = _build(ws)
    mgr = _manager(ws)
    mgr._browser_manager = MagicMock(close_session_pages=AsyncMock())
    mgr._handles[KEY] = _handle(s)
    await mgr.rewind_session(PID, SID, at=_ts(3))
    assert KEY not in mgr._handles
    mgr._browser_manager.close_session_pages.assert_not_awaited()
    assert len([m for m in mgr.resolve_session_for_read(PID, SID).get_messages()
                if m["role"] == "user"]) == 2


@pytest.mark.asyncio
async def test_deleting_the_session_deletes_its_copies_only(tmp_path):
    ws = str(tmp_path)
    _build(ws)
    mgr = _manager(ws)
    await mgr.rewind_session(PID, SID, at=_ts(3))
    other = os.path.join(_dir(ws), ".rewound", "proj230_bbbb2222.20261228T000000Z.jsonl")
    with open(other, "w") as fh:
        fh.write("x\n")
    assert len(_backups(ws)) == 2
    await mgr.delete_session(PID, SID)
    assert _backups(ws) == [other]


# ── refusals ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unknown_and_not_editable_stop_nothing(tmp_path):
    ws = str(tmp_path)
    s = _build(ws)
    s.append({"role": "user", "content": "[Triggered by schedule 'daily']\ndo it", "timestamp": "T8"})
    s.append({"role": "user", "content": "[QUEUE ITEM | id: q1 | attempt 1]\nwork", "timestamp": "T9"})
    before = _bytes(_path(ws))
    mgr = _manager(ws)
    with pytest.raises(FileNotFoundError):
        await mgr.rewind_session(PID, "proj230_nope0000", at=_ts(1))
    with pytest.raises(ForkMessageNotFound):
        await mgr.rewind_session(PID, SID, at="nope")
    for at in ("T8", "T9"):
        with pytest.raises(ForkMessageNotEditable):
            await mgr.rewind_session(PID, SID, at=at)
    mgr._sub_agent_manager.stop_all.assert_not_awaited()
    assert _bytes(_path(ws)) == before and _backups(ws) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [
    "manager", "approval", "waiting", "starting", "worker or background work",
    "send in flight", "another cut", "unconfirmed stop"])
async def test_refused_with_nothing_changed(tmp_path, busy):
    ws = str(tmp_path)
    s = _build(ws)
    before = _bytes(_path(ws))
    mgr = _manager(ws)
    loop = asyncio.get_running_loop()
    forever = loop.create_task(asyncio.sleep(3600))
    if busy == "manager":
        mgr._handles[KEY] = _handle(s, forever)
    elif busy == "approval":
        s._paused_for_approval = True
        mgr._handles[KEY] = _handle(s)
    elif busy == "waiting":
        mgr._handles[KEY] = _handle(s)
        mgr._idle_poll_tasks[KEY] = forever
    elif busy == "starting":
        mgr._start_reservations()[KEY] = asyncio.Event()
    elif busy == "worker or background work":
        mgr._sub_agent_manager.running_session_ids.side_effect = (
            lambda pid, published=False: {SID} if published else set())
    elif busy == "send in flight":
        mgr.begin_send(PID, SID)
        mgr.begin_send(PID, SID)
        mgr.end_send(PID, SID)
    elif busy == "another cut":
        mgr._move_gates()[(PID, SID)] = {"event": asyncio.Event(), "gated": True, "dest": PID}
    else:
        # The worker's main process is gone, so it is not listed any more.
        mgr._sub_agent_manager.stop_all.return_value = ["codex"]
    try:
        with pytest.raises(ForkSessionRunning):
            await mgr.rewind_session(PID, SID, at=_ts(3))
    finally:
        forever.cancel()
    if busy != "unconfirmed stop":
        mgr._sub_agent_manager.stop_all.assert_not_awaited()
    assert _bytes(_path(ws)) == before and _backups(ws) == []
    assert ((PID, SID) in mgr._move_gates()) == (busy == "another cut")


def _real_sam(adapter=None, handle="codex"):
    pm = MagicMock(stop=AsyncMock(), background_work=None)
    sam = SubAgentManager(process_manager=pm)
    if adapter is not None:
        sam._adapters[KEY] = {handle: adapter}
    return sam


def _adapter(*, alive=True, idle=True):
    a = MagicMock()
    a._transport = None
    a._process = None
    a.is_alive.return_value = alive
    a.is_idle.return_value = idle
    a.stop = AsyncMock()
    return a


@pytest.mark.asyncio
async def test_stop_all_names_the_workers_not_confirmed_stopped(monkeypatch):
    assert await _real_sam(_adapter()).stop_all(PID, session_id=SID) == []

    stuck = _real_sam(_adapter())
    monkeypatch.setattr(stuck, "_reap_stragglers", lambda *a: False)
    assert await stuck.stop_all(PID, session_id=SID) == ["codex"]

    slow = _real_sam(_adapter(alive=False))
    slow.TEARDOWN_WAIT_BUDGET = 0.01
    release = asyncio.Event()

    async def teardown(*a):
        await release.wait()
        return "stopped"
    monkeypatch.setattr(slow, "_kill_confirm_and_release", teardown)
    result = await slow.stop_all(PID, session_id=SID)
    assert slow.list_active(PID, session_id=SID) == []
    assert result == ["codex"]
    release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_only_a_turn_the_user_can_see_refuses_the_edit(tmp_path, hidden):
    """A pinned worker's memory record runs hidden right after its reply."""
    ws = str(tmp_path)
    _build(ws, target="codex")
    sam = _real_sam(_adapter(idle=False))
    turn = (PID, SID, "codex")
    sam._prompt_active.add(turn)
    if hidden:
        sam.__dict__.setdefault("_hidden_turns", set())
        sam._hidden_turns = {turn}
    mgr = _manager(ws, sam)
    mgr._worker_memory_records.add(turn)
    mgr._worker_goals_drafts.add(turn)
    mgr._worker_index_before[turn] = "old index"
    if not hidden:
        with pytest.raises(ForkSessionRunning):
            await mgr.rewind_session(PID, SID, at=_ts(3))
        return
    await mgr.rewind_session(PID, SID, at=_ts(3))
    assert KEY not in sam._adapters
    # The worker's next real reply is not taken for the record's.
    assert mgr._worker_memory_record_kind(
        PID, SID, {"event": "sub_agent_terminal", "handle": "codex"}, "") is None
    assert not mgr._worker_goals_drafts and not mgr._worker_index_before


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ["waiting", "releasing", "hidden"])
async def test_a_message_an_agent_update_holds_refuses_the_edit(tmp_path, held):
    """Spec 232: no worker runs while the message waits, and stopping the
    session's workers for the cut would drop it. A hidden one is not the
    user's to see."""
    ws = str(tmp_path)
    _build(ws, target="codex")
    before = _bytes(_path(ws))
    sam = _real_sam()
    assert sam.begin_update("codex")
    await sam.send(PID, "codex", "wait for me", session_id=SID, hidden=held == "hidden")
    if held == "releasing":
        sam._prompt_queues.clear()
        sam._gate.updating.clear()
        sam._gate.releasing.add((PID, SID, "codex"))
    assert sam.running_session_ids(PID, published=True) == set()
    mgr = _manager(ws, sam)
    if held == "hidden":
        await mgr.rewind_session(PID, SID, at=_ts(3))
        return
    with pytest.raises(ForkSessionRunning):
        await mgr.rewind_session(PID, SID, at=_ts(3))
    assert _bytes(_path(ws)) == before
    if held == "waiting":
        assert len(sam._prompt_queues[(PID, SID, "codex")]) == 1


@pytest.mark.asyncio
async def test_a_pending_background_task_is_cancelled_and_sends_nothing(tmp_path):
    ws = str(tmp_path)
    _build(ws, target="codex")
    mgr = _manager(ws)
    mgr._sub_agent_manager.send = AsyncMock(return_value="ok")
    gone = []

    async def slow_persist(*a, **k):
        try:
            await asyncio.sleep(3600)
        finally:
            gone.append(True)
    mgr.persist_mention_message = slow_persist
    mgr._sub_agent_manager._lifecycle_observer = None
    mgr._deliver_worker_result(PID, SID, "codex", child="pi", kind="done", content="result")
    other = asyncio.ensure_future(asyncio.sleep(3600))
    mgr._keep_session_task(PID, "another", other)
    await asyncio.sleep(0)
    await mgr.rewind_session(PID, SID, at=_ts(3))
    assert gone == [True]
    mgr._sub_agent_manager.send.assert_not_awaited()
    assert not other.cancelled()
    other.cancel()
    await asyncio.wait([other])
    await asyncio.sleep(0)
    assert mgr.__dict__["_session_tasks"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("through,want", [("d4", "d2"), ("d1", "d1")])
async def test_recorded_through_moves_back_to_the_last_kept_dispatch(tmp_path, through, want):
    ws = str(tmp_path / "ws")
    _build(ws, target="codex", markers="codex")
    mgr = _manager(ws)
    mgr._project_store = SimpleNamespace(
        _data_dir=str(tmp_path), get_project=lambda pid: {"project_id": pid, "workspace": ws})
    from agent_os.daemon_v2 import record_fork
    store = record_fork.RecordStore(str(tmp_path))
    mgr._record_store = lambda: store
    mgr._set_recorded_through(PID, SID, "codex", through)
    await mgr.rewind_session(PID, SID, at=_ts(3))
    assert mgr._recorded_through(PID, SID, "codex") == want


# ── a send that races the cut ────────────────────────────────────────────


def _routes(mgr, monkeypatch):
    for name, value in (("_project_store", mgr._project_store), ("_agent_manager", mgr),
                        ("_ws_manager", MagicMock()),
                        ("_sub_agent_manager", mgr._sub_agent_manager)):
        monkeypatch.setattr(agents_v2, name, value)
    monkeypatch.setattr(agents_v2, "_ensure_seeded", AsyncMock())


@pytest.mark.asyncio
async def test_a_send_during_the_rewrite_lands_in_the_cut_chat(tmp_path, monkeypatch):
    ws = str(tmp_path)
    _build(ws, target="codex")
    mgr = _manager(ws)
    _routes(mgr, monkeypatch)
    mgr._sub_agent_manager.send = AsyncMock(return_value="ok")
    mgr._sub_agent_manager.holds_user_rows = lambda *a: False
    sending = []

    async def stop_all(pid, *, session_id):
        # The gate is up: this send waits for the cut.
        sending.append(asyncio.create_task(agents_v2._inject_message(
            PID, agents_v2.InjectRequest(content="from the phone", target="codex",
                                         session_id=SID))))
        await asyncio.sleep(0.02)
        return []
    mgr._sub_agent_manager.stop_all = stop_all
    await mgr.rewind_session(PID, SID, at=_ts(3))
    await sending[0]
    assert [m["content"] for m in Session.load(_path(ws)).get_messages()
            if m["role"] == "user"] == ["message 1", "message 2", "from the phone"]
    assert mgr.__dict__["_sends_in_flight"] == {}


@pytest.mark.asyncio
async def test_a_send_starting_its_worker_refuses_the_edit(tmp_path, monkeypatch):
    ws = str(tmp_path)
    _build(ws, target="codex")
    mgr = _manager(ws)
    _routes(mgr, monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()

    async def send(*a, **k):
        started.set()
        await release.wait()
        return "ok"
    mgr._sub_agent_manager.send = send
    mgr._sub_agent_manager.holds_user_rows = lambda *a: False
    sending = asyncio.create_task(agents_v2._inject_message(
        PID, agents_v2.InjectRequest(content="message 5", target="codex", session_id=SID)))
    await started.wait()
    with pytest.raises(ForkSessionRunning):
        await mgr.rewind_session(PID, SID, at=_ts(3))
    release.set()
    await sending
    await mgr.rewind_session(PID, SID, at=_ts(3))


# ── what the workers resume ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_retired_thread_is_no_resume_source_but_stays_known(tmp_path):
    ws = str(tmp_path)
    _build(ws, target="codex", markers="codex")
    await _manager(ws).rewind_session(PID, SID, at=_ts(3))
    s = Session.load(_path(ws))
    assert s.sub_agent_threads == {} and s.sub_agent_thread_history == {}
    sam = _real_sam()
    sam._session_resolver = lambda pid, sid: s
    assert sam._determine_resume(ws, PID, "codex", SID) == (None, "fresh", "first_spawn")
    assert "thr-old" not in sam._source_logs_block(PID, s, s.get_messages(), "codex", True)
    assert "thr-old" in orbital_thread_ids(ws)


@pytest.mark.asyncio
async def test_claude_code_forks_at_the_cut_and_again_from_its_new_thread(tmp_path, monkeypatch):
    ws = str(tmp_path / "ws")
    store = str(tmp_path / "claude")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", store)
    natives = ["11111111-aaaa-4bbb-8ccc-000000000001", "22222222-aaaa-4bbb-8ccc-000000000002"]
    d = os.path.join(store, "projects", SDKTransport.claude_project_slug(ws))
    os.makedirs(d)
    # The native fork's log keeps the original prompt uuids.
    entries = []
    for i in range(1, 5):
        entries += [
            {"type": "user", "uuid": prompt_uuid_for(f"d{i}"),
             "parentUuid": f"a{i - 1}" if i > 1 else None, "message": {"role": "user", "content": "x"}},
            {"type": "assistant", "uuid": f"a{i}", "parentUuid": prompt_uuid_for(f"d{i}"),
             "message": {"role": "assistant", "content": []}}]
    for n in natives:
        with open(os.path.join(d, f"{n}.jsonl"), "w") as fh:
            fh.writelines(json.dumps(e) + "\n" for e in entries)
    s = _build(ws, target="claude-code", markers="claude-code")
    s.set_sub_agent_thread("claude-code", session_id=natives[0], model="m")
    sam = _real_sam()
    sam._registry = MagicMock()
    sam._registry.get.return_value = SimpleNamespace(runtime=SimpleNamespace(transport="sdk"))
    mgr = _manager(ws, sam)
    sam._session_resolver = mgr.resolve_session_for_read

    await mgr.rewind_session(PID, SID, at=_ts(4))
    record, status, _ = sam._determine_resume(ws, PID, "claude-code", SID)
    assert status == "resumed"
    assert record == {"session_id": natives[0], "fork": True, "fork_at": "a3"}

    # The edited message ran on the fork; then an earlier one is edited.
    Session.load(_path(ws)).set_sub_agent_thread("claude-code", session_id=natives[1], model="m")
    await mgr.rewind_session(PID, SID, at=_ts(2))
    record, _, _ = sam._determine_resume(ws, PID, "claude-code", SID)
    assert record == {"session_id": natives[1], "fork": True, "fork_at": "a1"}
    assert _bytes(_path(ws)).count(b'"sub_agent_fork"') == 1


# ── the route ────────────────────────────────────────────────────────────


def test_route_in_place(tmp_path, monkeypatch):
    ws = str(tmp_path)
    s = _build(ws)
    s.append({"role": "user", "content": "[Triggered by schedule 'x']\ngo", "timestamp": "T9"})
    mgr = _manager(ws)
    _routes(mgr, monkeypatch)
    app = FastAPI()
    app.include_router(agents_v2.router)
    client = TestClient(app)
    url = f"/api/v2/agents/{PID}/sessions/{SID}/fork"

    def post(**body):
        r = client.post(url, json=body)
        return r.status_code, r.json().get("detail")
    assert post(in_place=True) == (400, "at_required")
    assert post(in_place=True, at="nope") == (404, "message_not_found")
    assert post(in_place=True, at="T9") == (400, "message_not_editable")
    mgr._sub_agent_manager.running_session_ids.return_value = {SID}
    assert post(in_place=True, at=_ts(2)) == (409, "session_running")
    mgr._sub_agent_manager.running_session_ids.return_value = set()
    r = client.post(url, json={"in_place": True, "at": _ts(2)})
    assert (r.status_code, r.json()) == (
        200, {"session_id": SID, "session_uuid": SID, "target": None})


def test_rollup_counts_messages_edited():
    spool = MagicMock()
    spool.read_day.return_value = [{"event": "message_edited"}, {"event": "message_edited"},
                                   {"event": "session_created"}]
    identity = MagicMock(install_id="inst_x", first_seen="2026-11-01", milestones={})
    counters = build_ping(identity, spool, "2026-11-09", "0.21.0", "darwin")["counters"]
    assert (counters["messages_edited"], counters["sessions"]) == (2, 1)


# ── retry ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["worker", "cold start", "idle append"])
@pytest.mark.parametrize("retry", [True, False])
async def test_a_retry_is_marked_on_its_stored_row(tmp_path, monkeypatch, path, retry):
    ws = str(tmp_path)
    s = _build(ws)
    mgr = _manager(ws)
    _routes(mgr, monkeypatch)
    mgr._sub_agent_manager.send = AsyncMock(return_value="ok")
    mgr._sub_agent_manager.holds_user_rows = lambda *a: False
    mgr._abuild_agent_config_from_project = AsyncMock(return_value=MagicMock())
    mgr._preflight_provider = MagicMock()
    mgr.start_agent = AsyncMock()
    mgr._start_loop = AsyncMock()
    if path == "idle append":
        mgr._handles[KEY] = _handle(s)
    await agents_v2._inject_message(PID, agents_v2.InjectRequest(
        content="message 4", session_id=SID, nonce="n",
        target="codex" if path == "worker" else None, **({"retry": True} if retry else {})))
    row = Session.load(_path(ws)).get_messages()[-1]
    assert (row["role"], row["content"]) == ("user", "message 4")
    assert row.get("_meta") == ({"retry": True} if retry else None)
    assert "_meta" in ORBITAL_INTERNAL_FIELDS     # never on the provider wire


def test_the_echo_says_retry(tmp_path):
    ws = MagicMock()
    s = Session.new(SID, str(tmp_path), session_id=SID)
    translator = ActivityTranslator(ws)
    for meta in ({"retry": True}, None):
        translator.on_message(persist_user_row(s, "again", "n", meta), PID, session_id=SID)
    first, second = [c.args[1] for c in ws.broadcast.call_args_list
                     if c.args[1]["type"] == "chat.user_message"]
    assert first["retry"] is True and "retry" not in second
