# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Taking back a queued answer reopens its asks (2026-12-25).

An answer sent while the agent works is queued and its asks close at once.
Deleting or editing the queued message is the user taking the answer back:
the asks that message closed open again, for both queues (this chat's own
agent, an outside agent). Only on a confirmed removal, and never an ask that
has since been closed some other way.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent import asks
from agent_os.agent.session import Session
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.sub_agent_manager import HeldUserRow
from tests.unit.test_import_scan_160 import _confirm_env


class _Env:
    def __init__(self, tmp_path):
        self.tc, self.deps, self.pid, self.sid, ws, _scan, _ = _confirm_env(tmp_path, keyed=True)
        self.orbital = str(ws / "orbital")
        self.mgr = self.deps["agent_manager"]
        self.session = Session.load(str(ws / "orbital" / "sessions" / f"{self.sid}.jsonl"))
        task = MagicMock()
        task.done.return_value = False
        loop = MagicMock()
        loop.yield_memory_record.return_value = False
        self.mgr._handles[make_session_key(self.pid, self.sid)] = SimpleNamespace(
            session=self.session, task=task, loop=loop, interceptor=None, last_activity=0)
        self.events = []
        real = self.deps["ws_manager"].broadcast
        self.deps["ws_manager"].broadcast = lambda pid, p, **k: (self.events.append(p), real(pid, p, **k))[1]

    def ask(self, text):
        return asks.open_ask(self.orbital, text).id

    def state(self, ask_id):
        return {a.id: a for a in asks.read_asks(self.orbital)}[ask_id]

    def answer(self, pairs, nonce="n1"):
        wire = "\n\n".join(f'[Answer to ask {i}, already closed: "q"]\n{w}' for i, w in pairs)
        r = self.tc.post(f"/api/v2/agents/{self.pid}/inject", json={
            "content": wire, "session_id": self.sid, "nonce": nonce,
            "ask_answers": [{"id": i, "answer": w} for i, w in pairs]})
        assert r.status_code == 200, r.text
        return r.json()

    def cancel(self, **which):
        r = self.tc.post(f"/api/v2/agents/{self.pid}/pending/cancel",
                         json={"session_id": self.sid, **which})
        assert r.status_code == 200, r.text
        return r.json()

    def close(self):
        self.mgr._handles.clear()


@pytest.fixture
def env(tmp_path):
    e = _Env(tmp_path)
    yield e
    e.close()


def test_removing_a_queued_answer_reopens_every_ask_it_closed(env):
    a, b, c = env.ask("Which venue?"), env.ask("Which day?"), env.ask("How many?")
    assert env.answer([(a, "Hall"), (b, "Tuesday\nor Wednesday")])["status"] == "queued_same_session"
    assert not env.state(a).is_open and not env.state(b).is_open
    env.events.clear()
    body = env.cancel(nonce="n1")
    assert body["removed"] is True
    assert body["reopened"] == [{"id": a, "answer": "Hall"},
                                {"id": b, "answer": "Tuesday\nor Wednesday"}]
    assert env.state(a).is_open and env.state(b).is_open and env.state(c).is_open
    # Every open card reads the list again.
    assert "workbench.changed" in [e["type"] for e in env.events]
    assert [e["kind"] for e in _log(env, a)] == ["open", "done", "reopen"]


def _log(env, ask_id):
    with open(asks.asks_path(env.orbital), encoding="utf-8") as f:
        return [{"kind": e.kind} for e in asks.parse_events(f.read()) if e.id == ask_id]


def test_a_message_that_already_went_out_reopens_nothing(env):
    a = env.ask("Which venue?")
    env.answer([(a, "Hall")])
    env.session.pop_queued_messages()  # the agent took it
    body = env.cancel(nonce="n1")
    assert body["removed"] is False and not body.get("reopened")
    assert not env.state(a).is_open


def test_an_ask_ticked_meanwhile_stays_closed(env):
    a, b = env.ask("Which venue?"), env.ask("Which day?")
    env.answer([(a, "Hall"), (b, "Tuesday")])
    asks.append_event(env.orbital, "done", a, "", "user")
    body = env.cancel(nonce="n1")
    assert [r["id"] for r in body["reopened"]] == [b]
    assert env.state(a).closed_by == "user" and env.state(b).is_open


def test_an_ask_closed_before_the_answer_was_sent_stays_closed(env):
    a = env.ask("Which venue?")
    asks.append_event(env.orbital, "dropped", a, '"skip it"', "agent")
    env.answer([(a, "Hall")])
    assert env.cancel(nonce="n1")["reopened"] == []
    assert not env.state(a).is_open


def test_removing_one_answer_leaves_a_newer_answer_to_the_same_ask(env):
    """Answered, reopened in the To-do page, answered again: the first
    message no longer speaks for the ask."""
    a = env.ask("Which venue?")
    env.answer([(a, "Hall")], nonce="n1")
    asks.append_event(env.orbital, "reopen", a, "", "user")
    env.answer([(a, "Garden")], nonce="n2")
    assert env.cancel(nonce="n1")["reopened"] == []
    assert env.state(a).note == "Garden" and not env.state(a).is_open


def test_an_older_client_that_reads_only_removed_still_gets_its_ask_back(env):
    a = env.ask("Which venue?")
    r = env.tc.post(f"/api/v2/agents/{env.pid}/inject", json={
        "content": f'[Answer to ask {a}, already closed: "q"]\nHall', "session_id": env.sid,
        "nonce": "n9", "ask_id": a, "ask_answer": "Hall"})
    assert r.status_code == 200
    assert env.cancel(nonce="n9")["removed"] is True
    assert env.state(a).is_open


def test_the_queue_list_carries_the_answers_for_a_reload(env):
    a = env.ask("Which venue?")
    env.answer([(a, "Hall")])
    (row,) = env.mgr.list_pending(env.pid)
    assert row["answers"] == [{"id": a, "answer": "Hall"}]


def test_a_queue_dropped_with_its_session_reopens_its_asks(env):
    a = env.ask("Which venue?")
    env.answer([(a, "Hall")])
    env.mgr._drop_same_session_pending(env.pid, env.sid)
    assert env.state(a).is_open


# ---- waiting behind an outside agent ----

def test_removing_an_answer_held_for_a_worker_reopens_it(env, monkeypatch):
    sam = env.mgr._sub_agent_manager
    a = env.ask("Which venue?")
    taken = {}

    async def send(project_id, handle, message, *, session_id, dispatch_id, held_row=None, **k):
        taken.update(held=held_row, dispatch=dispatch_id)
        return "queued"

    monkeypatch.setattr(sam, "send", send)
    monkeypatch.setattr(sam, "holds_user_rows", lambda *x: True)
    monkeypatch.setattr(sam, "queued_position", lambda *x: 1)
    r = env.tc.post(f"/api/v2/agents/{env.pid}/inject", json={
        "content": f'[Answer to ask {a}, already closed: "q"]\nHall', "session_id": env.sid,
        "nonce": "n1", "target": "codex", "ask_id": a, "ask_answer": "Hall"})
    assert r.status_code == 200 and r.json()["held"] is True, r.text
    assert isinstance(taken["held"], HeldUserRow)
    assert [x["id"] for x in taken["held"].answers] == [a]

    held = taken["held"]
    monkeypatch.setattr(sam, "queued_answers", lambda *x: held.answers)
    monkeypatch.setattr(sam, "remove_queued_prompt", AsyncMock(return_value=False))
    assert env.cancel(dispatch_id=taken["dispatch"])["removed"] is False
    assert not env.state(a).is_open
    monkeypatch.setattr(sam, "remove_queued_prompt", AsyncMock(return_value=True))
    body = env.cancel(dispatch_id=taken["dispatch"])
    assert body["reopened"] == [{"id": a, "answer": "Hall"}] and env.state(a).is_open


def test_the_worker_queue_names_the_answers_of_a_waiting_prompt():
    from tests.unit.test_composer_queue_1124 import P, S, _held, _sam

    async def run():
        mgr, _pm, _t = _sam()
        await mgr.send(P, "codex", "Orbital's task", session_id=S, dispatch_id="d1")
        held, _ = _held()
        held.answers = [{"id": "aaaaaa", "answer": "Hall", "closed": True}]
        await mgr.send(P, "codex", "user msg", session_id=S, dispatch_id="d2",
                       initiator="user_pinned", held_row=held)
        assert mgr.queued_answers(P, S, "d2") == held.answers
        assert mgr.queued_answers(P, S, "d1") == [] and mgr.queued_answers(P, S, "zz") == []
        (row,) = mgr.list_held_prompts(P)
        assert row["answers"] == [{"id": "aaaaaa", "answer": "Hall"}]

    asyncio.run(run())
