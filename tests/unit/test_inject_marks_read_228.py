# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 228 step 1: a message the user typed marks the session read, for
every way of sending, through the real inject route."""

import pytest
from fastapi.testclient import TestClient

from agent_os.agent.session import Session
from agent_os.api.routes import agents_v2 as routes
from agent_os.api.routes import workbench as wb


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_OS_API_KEY", "sk-env-test")
    monkeypatch.setattr("agent_os.api.app.acquire_pid_file", lambda *a, **k: None, raising=False)
    from agent_os.api.app import create_app
    client = TestClient(create_app(data_dir=str(tmp_path / "data")))
    ws = tmp_path / "ws"
    ws.mkdir()
    r = client.post("/api/v2/projects", json={
        "name": "p", "workspace": str(ws), "model": "gpt-4", "api_key": "k"})
    pid = r.json()["project_id"]
    wb._checked_store.seed_if_absent(pid, [])
    s = Session.new("sess_read_0001", str(ws))
    s.append({"role": "user", "content": "go", "source": "user"})
    s.append({"role": "assistant", "content": "one", "source": "management"})
    reply = s._messages[-1]["timestamp"]
    events = []
    monkeypatch.setattr(routes._ws_manager, "broadcast", lambda p, e: events.append(e["type"]))

    async def inject(project_id, content, **kw):
        # The answer lands before the send returns: it must stay unread.
        s.append({"role": "user", "content": content, "source": "user"})
        s.append({"role": "assistant", "content": "two", "source": "management"})
        return "delivered"

    monkeypatch.setattr(routes._agent_manager, "inject_message", inject)
    return client, pid, s, reply, events


def _row(client, pid):
    (row,) = client.get(f"/api/v2/projects/{pid}/sessions").json()["sessions"]
    return row


def _send(client, pid, **extra):
    return client.post(f"/api/v2/agents/{pid}/inject",
                       json={"content": "next", "session_id": "sess_read_0001", **extra})


def test_a_typed_message_clears_the_flag_and_the_reading_position(env):
    client, pid, s, reply, events = env
    wb._checked_store.mark_unread(pid, "sess_read_0001")
    wb._checked_store.set_reading(pid, "sess_read_0001", reply, reply, 2)
    before = _row(client, pid)
    assert before["marked_unread"] is True and before["reading"]["block"] == 2
    assert _send(client, pid, nonce="n1").status_code == 200
    row = _row(client, pid)
    assert row["marked_unread"] is False and row["reading"] is None
    assert row["checked_reply_at"] == reply
    assert row["last_reply_at"] > reply  # the new answer is not checked by it
    assert "workbench.changed" in events


def test_a_scripts_message_clears_nothing(env):
    client, pid, s, reply, events = env
    wb._checked_store.set_reading(pid, "sess_read_0001", reply, reply, 2)
    assert _send(client, pid).status_code == 200
    row = _row(client, pid)
    assert row["checked_reply_at"] is None and row["reading"]["block"] == 2


def test_a_refused_message_clears_nothing(env, monkeypatch):
    client, pid, s, reply, events = env
    wb._checked_store.set_reading(pid, "sess_read_0001", reply, reply, 2)
    r = _send(client, pid, nonce="n1", attachments=[{"path": "../../nope", "mime": "text/plain", "size": 1}])
    assert r.status_code >= 400
    assert _row(client, pid)["reading"]["block"] == 2


def test_the_mark_never_breaks_a_send(env, monkeypatch):
    client, pid, s, reply, events = env

    def boom(*a, **k):
        raise OSError("disk")

    monkeypatch.setattr(wb._checked_store, "mark", boom)
    assert _send(client, pid, nonce="n1").status_code == 200
