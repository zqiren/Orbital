# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 225 — the To-do page's data: which asks are on the list (the open
ones; an answered or closed ask is in the Done fold), the feed's ``todos`` / ``ticked`` keys, ``POST /workbench/todos``,
the composer answer's ``by:answer`` close, and the hand-off link
(``todo_id`` on the inject route).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import httpx
import pytest
from fastapi import FastAPI

from agent_os.agent import asks
from agent_os.api.routes import workbench as wb
from agent_os.daemon_v2.checked_store import CheckedStore

NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
TODAY = "2026-12-20"
SINCE = "2026-12-17"


# ---------------------------------------------------------------------------
# asks: the rule
# ---------------------------------------------------------------------------

def _log(*lines: str) -> str:
    return "\n".join([asks.FORMAT_HEADER, *lines, ""])


def _by_id(content: str) -> dict:
    return {a.id: a for a in asks.fold(content)}


def test_answer_is_a_writer_and_folds_as_not_the_user(tmp_path):
    orbital = str(tmp_path)
    opened = asks.open_ask(orbital, "Which logo?", today=TODAY)
    line = asks.append_event(orbital, "done", opened.id, '"the blue one"', "answer",
                             today=TODAY)
    assert line is not None and "by:answer" in line
    a = {x.id: x for x in asks.read_asks(orbital)}[opened.id]
    assert a.state == "done" and a.closed_by == "answer"
    # Still undoable from an old build's "recently closed" (not the user's).
    assert [x.id for x in asks.recently_closed(asks.read_asks(orbital), TODAY)] == [opened.id]


def test_the_tick_writes_after_an_agent_close(tmp_path):
    orbital = str(tmp_path)
    opened = asks.open_ask(orbital, "Renew the domain", today=TODAY)
    asks.append_event(orbital, "done", opened.id, '"renewed"', "agent", today=TODAY)
    line = asks.append_event(orbital, "done", opened.id, "", "user", today=TODAY)
    assert line is not None and "by:user" in line
    a = {x.id: x for x in asks.read_asks(orbital)}[opened.id]
    assert a.closed_by == "user"
    # A second tick is still a no-op.
    assert asks.append_event(orbital, "done", opened.id, "", "user", today=TODAY) is None
    # An agent close after the user's tick is still refused (no write).
    assert asks.append_event(orbital, "done", opened.id, '"x"', "agent", today=TODAY) is None


def test_on_the_list_rule():
    content = _log(
        "- open aaaaa1 2026-12-01 still open",
        "- open aaaaa2 2026-12-01 agent closed after the ship date",
        f"- done aaaaa2 {SINCE} by:agent \"yes\"",
        "- open aaaaa3 2026-11-01 agent closed long ago",
        "- done aaaaa3 2026-11-02 by:agent \"ok\"",
        "- open aaaaa4 2026-12-01 ticked by the user",
        f"- done aaaaa4 {SINCE} by:user",
        "- open aaaaa5 2026-12-01 answered from the composer",
        f"- done aaaaa5 {SINCE} by:answer \"blue\"",
        "- open aaaaa6 2026-12-01 declined in chat",
        f"- dropped aaaaa6 {SINCE} by:agent \"no thanks\"",
        "- open aaaaa7 2026-12-01 closed by a human in an editor, no by:",
        f"- done aaaaa7 {SINCE} handled",
        "- open aaaaa8 2026-12-01 ticked then unticked",
        f"- done aaaaa8 {SINCE} by:user",
        f"- reopen aaaaa8 {SINCE} by:user",
        "- open aaaaa9 2026-12-01 memory editor close",
        f"- done aaaaa9 {SINCE} by:editor \"done\"",
    )
    by_id = _by_id(content)
    on = {i for i, a in by_id.items() if asks.is_todo(a)}
    # Only what still waits on the user: an ask answered from the composer,
    # closed by an agent, the memory editor or by hand has left the list.
    assert on == {"aaaaa1", "aaaaa8"}
    assert asks.is_ticked(by_id["aaaaa4"])
    assert not asks.is_ticked(by_id["aaaaa2"])


def test_done_fold_is_every_close_in_seven_days_newest_first():
    content = _log(
        "- open ccccc1 2026-12-01 one",
        "- done ccccc1 2026-12-19 by:user",
        "- open ccccc2 2026-12-01 two",
        "- done ccccc2 2026-12-20 by:user",
        "- open ccccc3 2026-12-01 three, too old",
        "- done ccccc3 2026-12-01 by:user",
        "- open ccccc4 2026-12-01 four, by agent",
        "- done ccccc4 2026-12-20 by:agent \"x\"",
        "- open ccccc5 2026-12-01 five, answered from the composer",
        "- done ccccc5 2026-12-18 by:answer \"blue\"",
        "- open ccccc6 2026-12-01 six, agent close too old",
        "- done ccccc6 2026-12-02 by:agent \"ok\"",
        "- open ccccc7 2026-12-01 seven, still open",
    )
    got = [a.id for a in asks.recently_ticked(asks.fold(content), TODAY)]
    assert got == ["ccccc4", "ccccc2", "ccccc1", "ccccc5"]


def test_a_file_the_new_build_writes_still_folds_with_old_rules(tmp_path):
    """Downgrade: every line this build adds is one the grammar has always
    accepted — ``parse_line`` takes any ``by:`` token, and a later close wins
    in ``fold``. (The previous release's own fold is run on the same file by
    the report's stated check; here the shapes are pinned.)"""
    orbital = str(tmp_path)
    a = asks.open_ask(orbital, "Typed on the To-do page", today=TODAY)
    asks.append_event(orbital, "done", a.id, '"yes"', "answer", today=TODAY)
    asks.append_event(orbital, "done", a.id, "", "user", today=TODAY)
    raw = open(asks.asks_path(orbital), encoding="utf-8").read()
    events = [asks.parse_line(ln) for ln in raw.split("\n") if asks.parse_line(ln)]
    assert [e.kind for e in events] == ["open", "done", "done"]
    assert [e.by for e in events] == [None, "answer", "user"]
    # Nothing rewritten in place: the open line is byte-identical after both closes.
    first = raw.split("\n")[1]
    assert first.startswith(f"- open {a.id} {TODAY} Typed on the To-do page")


# ---------------------------------------------------------------------------
# The feed's todos / ticked, POST /workbench/todos, the answer close
# ---------------------------------------------------------------------------

class FakeStore:
    def __init__(self, projects):
        self._p = {p["project_id"]: p for p in projects}

    def list_projects(self):
        return list(self._p.values())

    def get_project(self, pid):
        return self._p.get(pid)

    def find_scratch_project(self):
        return next((p for p in self._p.values() if p.get("is_scratch")), None)


class FakeManager:
    def __init__(self, sessions):
        self.sessions = sessions

    def list_sessions(self, pid, include_memory=False):
        return [dict(r) for r in self.sessions.get(pid, [])]


class FakeWS:
    def __init__(self):
        self.events = []

    def broadcast(self, pid, payload):
        self.events.append((pid, payload))


def _project(tmp_path, pid, **extra):
    ws = tmp_path / pid
    (ws / "orbital" / "sessions").mkdir(parents=True, exist_ok=True)
    return {"project_id": pid, "name": pid, "workspace": str(ws), "timezone": "UTC", **extra}


def _asks_file(project, lines):
    path = os.path.join(project["workspace"], "orbital", "ASKS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join([asks.FORMAT_HEADER, *lines, ""]))


def _row(sid, **extra):
    return {"session_id": sid, "session_uuid": f"uuid-{sid}", "status": "idle",
            "name": f"task {sid}", "pinned_target": None,
            "last_user_at": "2026-12-20T08:00:00+00:00",
            "last_reply_at": "2026-12-20T08:05:00+00:00",
            "last_activity_at": "2026-12-20T08:05:00+00:00", "origin": "chat", **extra}


def _client(tmp_path, projects, sessions):
    ws = FakeWS()
    store = CheckedStore.in_dir(str(tmp_path / "data"), now_fn=lambda: NOW)
    wb.configure(FakeStore(projects), FakeManager(sessions), None, now_fn=lambda: NOW,
                 ws_manager=ws, checked_store=store)
    app = FastAPI()
    app.include_router(wb.router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t"), ws


@pytest.fixture
def world(tmp_path):
    a = _project(tmp_path, "proj_a")
    q = _project(tmp_path, "proj_q", is_scratch=True, name="Quick Tasks")
    x = _project(tmp_path, "proj_x", workbench_exclude_global=True)
    _asks_file(a, [
        "- open a00001 2026-12-18 first ask of the session",
        "- open a00002 2026-12-19 second ask of the session",
        "- open a00003 2026-12-19 session-less",
        "- open a00004 2026-12-18 answered in chat",
        f"- done a00004 {TODAY} by:agent \"go\"",
        "- open a00005 2026-11-01 answered long ago",
        "- done a00005 2026-11-02 by:agent \"ok\"",
        "- open a00006 2026-12-18 ticked",
        f"- done a00006 {TODAY} by:user",
    ])
    _asks_file(q, ["- open b00001 2026-12-20 renew the domain"])
    _asks_file(x, ["- open c00001 2026-12-20 hidden"])
    sessions = {
        "proj_a": [
            _row("s_multi", ask_ids=["a00001", "a00002"], pinned_target="claude-code"),
            _row("s_answered", ask_ids=["a00004"]),
            _row("s_mem", ask_ids=["a00003"], origin="memory"),
        ],
        "proj_q": [], "proj_x": [],
    }
    return [a, q, x], sessions


@pytest.mark.asyncio
async def test_feed_carries_todos_and_ticked(tmp_path, world):
    projects, sessions = world
    client, _ = _client(tmp_path, projects, sessions)
    body = (await client.get("/api/v2/workbench/feed")).json()
    todos = {(t["project_id"], t["id"]): t for t in body["todos"]}
    assert set(todos) == {("proj_a", "a00001"), ("proj_a", "a00002"), ("proj_a", "a00003"),
                          ("proj_q", "b00001")}
    # Every ask of a session is linked, not only its last open one.
    assert todos[("proj_a", "a00001")]["session_id"] == "s_multi"
    assert todos[("proj_a", "a00002")]["session_id"] == "s_multi"
    assert todos[("proj_a", "a00002")]["session_uuid"] == "uuid-s_multi"
    assert todos[("proj_a", "a00002")]["session_name"] == "task s_multi"
    assert todos[("proj_a", "a00002")]["agent"] == "claude-code"
    # The Memory session is never the link (it is hidden).
    assert todos[("proj_a", "a00003")]["session_id"] is None
    assert todos[("proj_a", "a00001")]["answered"] is False
    for key in ("text", "detail", "due", "opened", "options", "order"):
        assert key in todos[("proj_a", "a00001")]
    # The Done fold: ticked by the user, or answered (here in chat, closed by
    # the agent) in the last seven days; never the one answered long ago.
    ticked = {(t["project_id"], t["id"]): t for t in body["ticked"]}
    assert set(ticked) == {("proj_a", "a00004"), ("proj_a", "a00006")}
    answered = ticked[("proj_a", "a00004")]
    assert answered["answered"] is True and answered["closed_by"] == "agent"
    assert answered["closed_at"] == TODAY and answered["session_id"] == "s_answered"
    # The rows are as before: the multi-ask session still shows its last open ask.
    rows = {(r["project_id"], r["session_id"]): r for r in body["rows"]}
    assert rows[("proj_a", "s_multi")]["ask"]["id"] == "a00002"


@pytest.mark.asyncio
async def test_add_a_todo_to_a_project_or_no_project(tmp_path, world):
    projects, sessions = world
    client, ws = _client(tmp_path, projects, sessions)
    r = await client.post("/api/v2/workbench/todos",
                          json={"text": "  Call the accountant ", "project_id": "proj_a"})
    assert r.status_code == 200, r.text
    got = r.json()
    assert got["project_id"] == "proj_a" and len(got["id"]) == 6
    folded = {a.id: a for a in asks.read_asks(os.path.join(projects[0]["workspace"], "orbital"))}
    assert folded[got["id"]].text == "Call the accountant" and folded[got["id"]].is_open
    assert ("proj_a", {"type": "workbench.changed", "project_id": "proj_a"}) in ws.events
    # The same text again answers the existing id, writes nothing.
    again = (await client.post("/api/v2/workbench/todos",
                               json={"text": "Call the accountant", "project_id": "proj_a"})).json()
    assert again == got
    # No project → Quick Tasks.
    nq = (await client.post("/api/v2/workbench/todos",
                            json={"text": "Buy stamps", "project_id": None})).json()
    assert nq["project_id"] == "proj_q"
    # An excluded project can still be chosen explicitly.
    ex = await client.post("/api/v2/workbench/todos",
                           json={"text": "Private thing", "project_id": "proj_x"})
    assert ex.status_code == 200 and ex.json()["project_id"] == "proj_x"
    # Empty text and an unknown project are refused.
    assert (await client.post("/api/v2/workbench/todos", json={"text": "  "})).status_code == 422
    assert (await client.post("/api/v2/workbench/todos",
                              json={"text": "x", "project_id": "nope"})).status_code == 404


@pytest.mark.asyncio
async def test_add_a_todo_on_auto_rides_pick_project(tmp_path, world, monkeypatch):
    projects, sessions = world
    client, _ = _client(tmp_path, projects, sessions)
    calls = []

    async def pick(text):
        calls.append(text)
        return {"project_id": "proj_a", "by": "model"}

    monkeypatch.setattr(wb, "pick_project", pick)
    r = await client.post("/api/v2/workbench/todos", json={"text": "Ship the notes", "auto": True})
    assert r.status_code == 200 and r.json()["project_id"] == "proj_a"
    assert calls == ["Ship the notes"]

    async def fallback(text):
        return {"project_id": "proj_q", "by": "fallback", "reason": "no key"}

    monkeypatch.setattr(wb, "pick_project", fallback)
    r = await client.post("/api/v2/workbench/todos", json={"text": "Water plants", "auto": True})
    assert r.json()["project_id"] == "proj_q"

    async def failed(text):
        return {"project_id": None, "by": "failed", "reason": "timeout"}

    monkeypatch.setattr(wb, "pick_project", failed)
    r = await client.post("/api/v2/workbench/todos", json={"text": "Something", "auto": True})
    assert r.status_code == 409


@pytest.mark.asyncio
async def test_an_answered_ask_comes_back_from_the_done_fold(tmp_path, world):
    projects, sessions = world
    client, _ = _client(tmp_path, projects, sessions)
    # Untick = reopen: back on the list, open.
    r = await client.post("/api/v2/workbench/proj_a/asks/a00004/reopen")
    assert r.status_code == 200
    body = (await client.get("/api/v2/workbench/feed")).json()
    t = {(x["project_id"], x["id"]): x for x in body["todos"]}[("proj_a", "a00004")]
    assert t["answered"] is False
    assert ("proj_a", "a00004") not in {(x["project_id"], x["id"]) for x in body["ticked"]}


@pytest.mark.asyncio
async def test_answering_from_the_composer_moves_the_ask_to_done(tmp_path, world):
    projects, sessions = world
    client, _ = _client(tmp_path, projects, sessions)
    wb.close_answered_ask(projects[0], "a00001", "the blue one")
    body = (await client.get("/api/v2/workbench/feed")).json()
    assert ("proj_a", "a00001") not in {(t["project_id"], t["id"]) for t in body["todos"]}
    done = {(t["project_id"], t["id"]): t for t in body["ticked"]}
    assert done[("proj_a", "a00001")]["closed_by"] == "answer"


@pytest.mark.asyncio
async def test_an_ask_of_no_conversation_is_answered_on_the_page(tmp_path, world):
    projects, sessions = world
    client, ws = _client(tmp_path, projects, sessions)
    r = await client.post("/api/v2/workbench/proj_a/asks/a00003/answer", json={"answer": " the  blue one "})
    assert r.status_code == 200 and r.json() == {"status": "ok", "closed": True}
    a = {x.id: x for x in asks.read_asks(os.path.join(projects[0]["workspace"], "orbital"))}["a00003"]
    assert a.state == "done" and a.closed_by == "answer"
    with open(os.path.join(projects[0]["workspace"], "orbital", "ASKS.md"), encoding="utf-8") as f:
        assert "the blue one" in f.read()
    assert ("proj_a", {"type": "workbench.changed", "project_id": "proj_a"}) in ws.events
    body = (await client.get("/api/v2/workbench/feed")).json()
    assert ("proj_a", "a00003") not in {(t["project_id"], t["id"]) for t in body["todos"]}
    # Already closed: nothing more is written. Empty or unknown: refused.
    again = await client.post("/api/v2/workbench/proj_a/asks/a00003/answer", json={"answer": "red"})
    assert again.json() == {"status": "ok", "closed": False}
    assert (await client.post("/api/v2/workbench/proj_a/asks/a00002/answer", json={"answer": "  "})).status_code == 400
    assert (await client.post("/api/v2/workbench/proj_a/asks/ffffff/answer", json={"answer": "x"})).status_code == 404


def test_close_answered_ask_writes_by_answer(tmp_path, world):
    projects, sessions = world
    _client(tmp_path, projects, sessions)
    wb.close_answered_ask(projects[0], "a00001", "the blue one")
    a = {x.id: x for x in asks.read_asks(os.path.join(projects[0]["workspace"], "orbital"))}
    assert a["a00001"].closed_by == "answer"
    assert not asks.is_todo(a["a00001"])


# ---------------------------------------------------------------------------
# Hand-off: todo_id on the inject route
# ---------------------------------------------------------------------------

@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    return h


def _session_rows(ws, stem):
    p = os.path.join(ws, "orbital", "sessions", f"{stem}.jsonl")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class _Sub:
    def __init__(self):
        self.sent = []

    async def send(self, project_id, handle, message, **kwargs):
        self.sent.append(message)
        return f"Message sent to {handle}"

    def last_start_failure_meta(self, project_id, handle):
        return {}


@pytest.fixture
def inject_env(tmp_path, home, monkeypatch):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from agent_os.api.app import create_app
    from agent_os.api.routes import agents_v2 as routes_mod
    app = create_app(data_dir=str(tmp_path / "data"))
    client = TestClient(app)
    monkeypatch.setattr(routes_mod, "_sub_agent_manager", _Sub())
    monkeypatch.setattr(routes_mod, "_pinned_consolidation", MagicMock())
    monkeypatch.setattr(routes_mod._ws_manager, "broadcast", lambda *a, **k: None)
    ws = str(tmp_path / "ws_todo")
    os.makedirs(ws, exist_ok=True)
    r = client.post("/api/v2/projects", json={"name": "todo", "workspace": ws,
                                              "model": "gpt-4", "api_key": "test-key"})
    assert r.status_code == 201, r.text
    pid = r.json()["project_id"]
    orbital = os.path.join(ws, "orbital")
    ask = asks.open_ask(orbital, "Renew the domain")
    return client, routes_mod, pid, ws, orbital, ask


def test_todo_id_links_the_session_and_leaves_the_ask_open(inject_env):
    client, _routes, pid, ws, orbital, ask = inject_env
    sid = f"{pid}_aaaa0001"
    r = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "Renew the domain", "target": "claude-code", "session_id": sid,
        "todo_id": ask.id,
    })
    assert r.status_code == 200, r.text
    rows = _session_rows(ws, sid)
    kinds = [(row.get("role"), row.get("_kind")) for row in rows if row.get("role") != "meta"]
    # The user's row first (so a targeted first send still pins the session),
    # then the ask card that links the to-do.
    assert kinds[0][0] == "user"
    card = [row for row in rows if row.get("_kind") == "ask_card"]
    assert len(card) == 1 and card[0]["_meta"]["ask_id"] == ask.id
    assert {a.id: a for a in asks.read_asks(orbital)}[ask.id].is_open


def test_todo_id_for_an_unknown_ask_is_ignored(inject_env):
    client, _routes, pid, ws, _orbital, _ask = inject_env
    sid = f"{pid}_aaaa0002"
    r = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "hello", "target": "claude-code", "session_id": sid, "todo_id": "ffffff",
    })
    assert r.status_code == 200
    assert not [row for row in _session_rows(ws, sid) if row.get("_kind") == "ask_card"]


def test_todo_id_on_a_manager_send(inject_env, monkeypatch):
    client, routes_mod, pid, ws, _orbital, ask = inject_env

    async def _inject(project_id, content, **kwargs):
        return "started"

    monkeypatch.setattr(routes_mod._agent_manager, "inject_message", _inject)
    sid = f"{pid}_aaaa0003"
    r = client.post(f"/api/v2/agents/{pid}/inject", json={
        "content": "Renew the domain", "session_id": sid, "todo_id": ask.id,
    })
    assert r.status_code == 200, r.text
    card = [row for row in _session_rows(ws, sid) if row.get("_kind") == "ask_card"]
    assert len(card) == 1 and card[0]["_meta"]["ask_id"] == ask.id


# ---------------------------------------------------------------------------
# Prompt: a pinned worker is told where a to-do it is asked to record goes
# ---------------------------------------------------------------------------

def test_pinned_brief_names_a_recorded_todo(tmp_path):
    from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
    rendered = " ".join(render_sub_agent_prompt(
        str(tmp_path), None, "codex", ["codex"], pinned=True).split())
    assert ("a decision they put off for later, or a to-do the user asks you to "
            "record for them (not your own task list) — a TBD note in a file is not "
            "an ask) go in") in rendered
    # A dispatched (non-pinned) worker is still told not to write ASKS.md.
    plain = render_sub_agent_prompt(str(tmp_path), None, "codex", ["codex"], pinned=False)
    assert "to-do the user asks you to record" not in plain


def test_a_tick_racing_an_agent_close_keeps_the_tick(tmp_path):
    """Spec 225 §7: the user ticks while an agent's edit (computed from the
    file before the tick) closes the same ask. ``process_write`` rebuilds
    from the file on disk, so the tick survives and the late agent close is
    refused (no second close line)."""
    orbital = str(tmp_path)
    a = asks.open_ask(orbital, "Renew the domain", today=TODAY)
    before = open(asks.asks_path(orbital), encoding="utf-8").read()
    asks.append_event(orbital, "done", a.id, "", "user", today=TODAY)  # the tick lands first
    on_disk = open(asks.asks_path(orbital), encoding="utf-8").read()
    agent_new = before + f'- done {a.id} "renewed it"\n'                # the agent's stale view
    out, warnings = asks.process_write(on_disk, agent_new, today=TODAY)
    folded = {x.id: x for x in asks.fold(out)}
    assert folded[a.id].closed_by == "user" and asks.is_ticked(folded[a.id])
    assert out.count(f"- done {a.id}") == 1
    assert any("already done" in w for w in warnings)
