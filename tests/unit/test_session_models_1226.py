# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-26 — models belong to the session.

Orbital's own card and each worker's model / thinking are the session's from
its creation. The project remembers the latest pick, which only a NEW session
starts on. A session from before this keeps what its project ran on then.
"""

from __future__ import annotations

import json
import os

import pytest

from agent_os.agent.project_paths import ProjectPaths
from agent_os.agent.session import (
    Session, cut_for_fork, fork_session_lines, persist_user_row, read_session_start,
)


class _Rig:
    def __init__(self, client, tmp_path):
        from agent_os.api.routes import agents_v2
        self.client = client
        self.am = agents_v2._agent_manager
        self.sam = agents_v2._sub_agent_manager
        self.store = agents_v2._project_store
        self.ws = str(tmp_path / "ws")
        os.makedirs(self.ws, exist_ok=True)
        cards = self.am._settings_store
        self.a, self.b, self.c = (
            cards.create_card(provider="openai", model=m).id
            for m in ("model-a", "model-b", "model-c"))
        r = client.post("/api/v2/projects", json={
            "name": "p", "workspace": self.ws, "card_id": self.a})
        assert r.status_code == 201, r.text
        self.pid = r.json()["project_id"]

    def path(self, sid):
        return os.path.join(ProjectPaths(self.ws).sessions_dir, f"{sid}.jsonl")

    def first_message(self, sid):
        """What the first send does: build the config, mint, write the row."""
        cfg = self.am._build_agent_config_from_project(self.pid, sid)
        session = self.am._new_session_object(cfg, sid)
        persist_user_row(session, "hi")
        return session

    def old_session(self, sid, **meta):
        """A log written by a version before models were per session."""
        session = Session.new(sid, self.ws, session_id=sid)
        if meta:
            session._apply_meta_fields(**meta)
        persist_user_row(session, "hi")
        assert "manager_card_id" not in read_session_start(self.path(sid))

    def model(self, sid=None):
        return self.am._build_agent_config_from_project(self.pid, sid).model

    def pick_card(self, sid, card):
        r = self.client.patch(f"/api/v2/agents/{self.pid}/sessions/{sid}/card",
                              json={"card_id": card})
        assert r.status_code == 200, r.text
        return r.json()

    def pick_worker(self, sid, **body):
        r = self.client.patch(
            f"/api/v2/agents/{self.pid}/sessions/{sid}/sub-agent-params",
            json={"slug": "claude-code", **body})
        assert r.status_code == 200, r.text

    def shown(self, sid):
        return self.client.get(
            f"/api/v2/agents/{self.pid}/sessions/{sid}/sub-agent-params").json()

    def restart_worker_cache(self):
        self.sam._session_params.clear()
        self.sam._session_params_own.clear()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    os.makedirs(str(tmp_path / "home"), exist_ok=True)
    from fastapi.testclient import TestClient
    from agent_os.api.app import create_app
    from agent_os.api.routes import settings as settings_routes
    app = create_app(data_dir=str(tmp_path / "data"))

    async def _no_live(*_a, **_k):
        return None
    monkeypatch.setattr(settings_routes, "_claude_live_models", _no_live)
    monkeypatch.setattr(settings_routes, "_codex_live_models", _no_live)
    return _Rig(TestClient(app), tmp_path)


# ── Orbital's own agent ───────────────────────────────────────────────────

def test_a_pick_changes_only_its_session_and_the_next_new_one(rig):
    rig.first_message("s1")
    rig.first_message("s2")
    assert rig.pick_card("s1", rig.b)["persisted"] is True
    assert (rig.model("s1"), rig.model("s2")) == ("model-b", "model-a")
    assert (rig.shown("s1")["card_id"], rig.shown("s2")["card_id"]) == (rig.b, rig.a)
    # The next new session starts on the latest pick, and then keeps it.
    rig.first_message("s3")
    rig.pick_card("s2", rig.c)
    assert [rig.model(s) for s in ("s1", "s2", "s3")] == ["model-b", "model-c", "model-b"]


def test_a_project_settings_change_leaves_existing_sessions(rig):
    rig.first_message("s1")
    rig.client.put(f"/api/v2/projects/{rig.pid}", json={"card_id": rig.b})
    assert rig.model("s1") == "model-a"
    assert rig.model("new") == rig.model() == "model-b"


def test_a_pick_before_the_first_message_is_kept(rig):
    assert rig.pick_card("fresh", rig.b)["persisted"] is False
    rig.first_message("other")
    rig.pick_card("other", rig.c)
    assert rig.shown("fresh")["card_id"] == rig.b
    rig.first_message("fresh")
    assert read_session_start(rig.path("fresh"))["manager_card_id"] == rig.b
    assert rig.model("fresh") == "model-b"


def test_default_follows_the_global_default(rig):
    rig.first_message("s1")
    rig.pick_card("s1", None)
    rig.am._settings_store.set_default_card(rig.b)
    assert rig.shown("s1")["card_id"] is None
    assert rig.model("s1") == "model-b"


def test_a_deleted_card_reads_as_the_projects(rig):
    rig.first_message("s1")
    rig.pick_card("s1", rig.b)
    rig.pick_card("other", rig.c)
    assert rig.client.delete(f"/api/v2/settings/cards/{rig.b}").status_code < 300
    assert rig.model("s1") == "model-c"
    assert rig.shown("s1")["card_id"] == rig.c


def test_unknown_card_or_project_is_refused_and_changes_nothing(rig):
    rig.first_message("s1")
    base = f"/api/v2/agents/{rig.pid}/sessions/s1/card"
    assert 400 <= rig.client.patch(base, json={"card_id": "nope"}).status_code < 500
    assert rig.client.patch("/api/v2/agents/nope/sessions/s1/card",
                            json={"card_id": None}).status_code == 404
    assert rig.model("s1") == rig.model() == "model-a"


# ── Workers ───────────────────────────────────────────────────────────────

def test_a_worker_pick_changes_only_its_session_and_the_next_new_one(rig):
    rig.first_message("s1")
    rig.first_message("s2")
    rig.pick_worker("s1", model="opus", effort="high")
    assert rig.shown("s2")["params"] == {}
    rig.first_message("s3")
    rig.pick_worker("s2", model="sonnet")
    for _ in range(2):
        opus = {"claude-code": {"model": "opus", "effort": "high"}}
        assert rig.shown("s1")["params"] == rig.shown("s3")["params"] == opus
        assert rig.shown("s2")["params"] == {"claude-code": {"model": "sonnet"}}
        rig.restart_worker_cache()   # the same answers from the files


def test_a_worker_cleared_to_default_stays_there(rig):
    rig.pick_worker("other", model="opus")
    rig.first_message("s1")
    rig.pick_worker("s1", model=None)
    rig.pick_worker("other", model="sonnet")
    rig.restart_worker_cache()
    assert rig.shown("s1")["params"] == {}


@pytest.mark.asyncio
async def test_a_session_opened_by_a_worker_message_is_stamped(rig):
    rig.pick_worker("other", model="opus")
    rig.pick_card("other", rig.b)
    await rig.am.persist_mention_message(
        rig.pid, "direct", {"role": "user", "content": "hi", "target": "claude-code"})
    rig.pick_worker("other", model="sonnet")
    rig.pick_card("other", rig.c)
    assert rig.shown("direct")["params"] == {"claude-code": {"model": "opus"}}
    assert rig.model("direct") == "model-b"


# ── Sessions from before ──────────────────────────────────────────────────

def test_an_old_session_keeps_what_its_project_ran_on(rig):
    rig.store.update_project(rig.pid, {"sub_agent_params": {"claude-code": {"model": "opus"}}})
    rig.store._projects[rig.pid].pop("session_model_base", None)   # as the old version left it
    rig.old_session("old")
    assert rig.model("old") == "model-a"
    rig.pick_worker("new", model="sonnet")
    rig.pick_card("new", rig.b)
    rig.pick_card("new", rig.c)
    rig.restart_worker_cache()
    assert rig.model("old") == "model-a"
    assert rig.shown("old")["params"] == {"claude-code": {"model": "opus"}}
    assert rig.shown("old")["card_id"] == rig.a
    # Its own pick sticks, and so does going back to Default.
    rig.pick_card("old", rig.b)
    rig.pick_worker("old", model=None)
    rig.restart_worker_cache()
    assert rig.model("old") == "model-b"
    assert rig.shown("old")["params"] == {}


def test_the_memory_session_follows_the_project(rig):
    s = Session.new("mem", rig.ws, session_id="mem", origin="memory")
    persist_user_row(s, "tidy")
    rig.pick_card("new", rig.b)
    assert rig.model("mem") == "model-b"


# ── Forks ─────────────────────────────────────────────────────────────────

def test_a_fork_goes_on_with_its_parents_models(rig):
    rig.pick_worker("parent", model="opus")
    rig.first_message("parent")
    rig.pick_card("parent", rig.b)
    rig.pick_card("other", rig.c)
    with open(rig.path("parent"), encoding="utf-8") as f:
        text = f.read()
    at = next(r["timestamp"] for r in map(json.loads, text.splitlines())
              if r.get("role") == "user")
    with open(rig.path("fork"), "w", encoding="utf-8") as f:
        f.writelines(fork_session_lines(
            cut_for_fork(text, at), session_uuid="fork", name=None,
            parent_session_id="parent", at=at))
    assert rig.model("fork") == "model-b"
    assert rig.shown("fork")["params"] == {"claude-code": {"model": "opus"}}
