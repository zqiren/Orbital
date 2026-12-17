# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Workbench's arrivals (2026-12-17): ``GET /api/v2/workbench/arrivals``
lists what came in without the user typing it — a task from a task source,
an automation run, a send left on 自动 — from what the daemon records:

* source: the sources core's session index (``mark_for_session``);
* automation: ``trigger_type`` on the session row;
* 自动: ``auto_routed`` on the session_start meta (written with the ✦ and
  never cleared), or a ✦ still there (``routed_by``).

A session the user started with a project is not an arrival. The time is the
session_start meta's ``timestamp``. Newest first, inside the window, excluded
projects left out. The recent rows of ``/feed`` carry the source mark too
(additive), so the New session page can leave source arrivals out of 最近.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import httpx
import pytest
from fastapi import FastAPI

from agent_os.agent.project_paths import ProjectPaths
from agent_os.agent.session import Session
from agent_os.api.routes import workbench as wb
from agent_os.daemon_v2.checked_store import CheckedStore
from agent_os.sources import core as sources_core

NOW = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)


class FakeStore:
    def __init__(self, projects):
        self._p = {p["project_id"]: p for p in projects}

    def list_projects(self):
        return list(self._p.values())

    def get_project(self, pid):
        return self._p.get(pid)


class FakeManager:
    def __init__(self, sessions):
        self.sessions = sessions

    def list_sessions(self, pid, include_memory=False):
        return [dict(r) for r in self.sessions.get(pid, [])]


class FakeSubAgents:
    def running_session_ids(self, pid, **_kw):
        return set()


class FakeSources:
    def __init__(self, marks):
        self.marks = marks

    def mark_for_session(self, session_id):
        return self.marks.get(session_id)


@pytest.fixture(autouse=True)
def _no_sources():
    sources_core.install(None)
    wb._start_meta_cache.clear()
    yield
    sources_core.install(None)


def _project(tmp_path, pid, **extra):
    ws = tmp_path / pid
    ws.mkdir(parents=True, exist_ok=True)
    return {"project_id": pid, "name": f"Name {pid}", "workspace": str(ws),
            "timezone": "UTC", **extra}


def _write_log(project, sid, *, started, **meta):
    path = ProjectPaths(project["workspace"]).session_file(sid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    start = {"role": "meta", "event": "session_start", "session_id": sid,
             "session_uuid": sid, "origin": "chat", "timestamp": started, **meta}
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(start) + "\n")
        fh.write(json.dumps({"role": "user", "content": "hi", "timestamp": started}) + "\n")


def _row(sid, at, **extra):
    return {"session_id": sid, "session_uuid": sid, "status": "idle", "name": f"title {sid}",
            "pinned_target": None, "last_user_at": at, "last_reply_at": None,
            "last_activity_at": at, "origin": "chat", **extra}


def _client(tmp_path, projects, sessions):
    store = CheckedStore.in_dir(str(tmp_path / "data"), now_fn=lambda: NOW)
    wb.configure(FakeStore(projects), FakeManager(sessions), None, now_fn=lambda: NOW,
                 checked_store=store, sub_agent_manager=FakeSubAgents())
    app = FastAPI()
    app.include_router(wb.router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def _arrivals(client, **params):
    resp = await client.get("/api/v2/workbench/arrivals", params=params)
    assert resp.status_code == 200, resp.text
    return resp.json()


# ── the stamp ────────────────────────────────────────────────────────────

def test_a_routed_stamp_also_writes_auto_routed_and_a_clear_keeps_it(tmp_path):
    s = Session.new("s1", str(tmp_path))
    s.set_routed_by("model")
    s.append({"role": "user", "content": "hello", "timestamp": "2026-12-17T08:00:00+00:00"})
    meta = wb.read_start_meta(s._filepath)
    assert meta["routed_by"] == "model" and meta["auto_routed"] is True
    s.set_routed_by(None)  # the user opened the card: the ✦ goes
    wb._start_meta_cache.clear()
    meta = wb.read_start_meta(s._filepath)
    assert meta["routed_by"] is None
    assert meta["auto_routed"] is True


def test_a_session_never_routed_carries_no_auto_routed(tmp_path):
    s = Session.new("s1", str(tmp_path))
    s.append({"role": "user", "content": "hello", "timestamp": "2026-12-17T08:00:00+00:00"})
    assert "auto_routed" not in wb.read_start_meta(s._filepath)


def test_read_start_meta_misses_cleanly(tmp_path):
    assert wb.read_start_meta(str(tmp_path / "nope.jsonl")) is None
    p = tmp_path / "plain.jsonl"
    p.write_text(json.dumps({"role": "user", "content": "x"}) + "\n")
    assert wb.read_start_meta(str(p)) is None


# ── the kind ─────────────────────────────────────────────────────────────

def test_arrival_kind_order():
    mark = {"source_id": "src_1", "type": "github", "name": "GitHub", "arrival_id": "a1"}
    # A source's task is routed by 自动 too: the source wins.
    assert wb.arrival_kind({"routed_by": "model"}, {"auto_routed": True}, mark) == "source"
    assert wb.arrival_kind({"trigger_type": "schedule"}, None, None) == "automation"
    assert wb.arrival_kind({"routed_by": "fallback"}, None, None) == "auto"
    assert wb.arrival_kind({}, {"auto_routed": True}, None) == "auto"
    # A ✦ still on the meta of an older log (written before auto_routed).
    assert wb.arrival_kind({}, {"routed_by": "agent"}, None) == "auto"
    assert wb.arrival_kind({}, {"routed_by": None}, None) is None
    assert wb.arrival_kind({}, None, None) is None


# ── the route ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_lists_sources_automations_and_auto_sends_newest_first(tmp_path):
    a = _project(tmp_path, "pa")
    b = _project(tmp_path, "pb")
    _write_log(a, "src1", started="2026-12-17T09:00:00+00:00")
    _write_log(a, "auto1", started="2026-12-17T10:00:00+00:00", routed_by=None, auto_routed=True)
    _write_log(a, "mine", started="2026-12-17T11:00:00+00:00")
    _write_log(b, "run1", started="2026-12-16T08:00:00+00:00")
    sources_core.install(FakeSources({"src1": {
        "source_id": "src_1", "type": "github", "name": "GitHub", "arrival_id": "a1"}}))
    client = _client(tmp_path, [a, b], {
        "pa": [_row("src1", "2026-12-17T09:05:00+00:00"),
               _row("auto1", "2026-12-17T10:05:00+00:00"),
               _row("mine", "2026-12-17T11:05:00+00:00")],
        "pb": [_row("run1", "2026-12-16T08:05:00+00:00", trigger_type="schedule")],
    })
    body = await _arrivals(client)
    assert [(r["session_id"], r["kind"]) for r in body["rows"]] == [
        ("auto1", "auto"), ("src1", "source"), ("run1", "automation")]
    src = body["rows"][1]
    assert src["source"]["type"] == "github" and src["project_id"] == "pa"
    assert src["arrived_at"].startswith("2026-12-17T09:00:00")
    assert body["window_days"] == wb.ARRIVALS_WINDOW_DAYS
    # The state facts a feed row carries, for the same marks.
    for key in ("status", "worker_running", "last_reply_at", "checked_reply_at",
                "marked_unread", "needs_you", "last_turn"):
        assert key in src


@pytest.mark.asyncio
async def test_a_live_star_counts_without_reading_the_file(tmp_path):
    a = _project(tmp_path, "pa")
    client = _client(tmp_path, [a], {
        # Not on disk yet (its first write pending): the row's ✦ says it.
        "pa": [_row("fresh", "2026-12-17T11:00:00+00:00", routed_by="model")],
    })
    body = await _arrivals(client)
    assert [(r["session_id"], r["kind"]) for r in body["rows"]] == [("fresh", "auto")]
    # No meta to date it: the user's message is the arrival time.
    assert body["rows"][0]["arrived_at"].startswith("2026-12-17T11:00:00")


@pytest.mark.asyncio
async def test_outside_the_window_memory_imported_and_excluded_are_left_out(tmp_path):
    a = _project(tmp_path, "pa")
    x = _project(tmp_path, "px", workbench_exclude_global=True)
    _write_log(a, "old", started="2026-11-01T08:00:00+00:00")
    _write_log(a, "oldbutbusy", started="2026-11-01T08:00:00+00:00")
    _write_log(x, "hidden", started="2026-12-17T08:00:00+00:00")
    client = _client(tmp_path, [a, x], {
        "pa": [_row("old", "2026-11-01T08:05:00+00:00", trigger_type="schedule"),
               # Made before the window, still active in it: not an arrival now.
               _row("oldbutbusy", "2026-12-17T08:05:00+00:00", trigger_type="schedule"),
               _row("mem", "2026-12-17T08:05:00+00:00", origin="memory", trigger_type="schedule"),
               _row("imp", "2026-12-17T08:05:00+00:00", origin="imported", routed_by="model")],
        "px": [_row("hidden", "2026-12-17T08:05:00+00:00", trigger_type="schedule")],
    })
    body = await _arrivals(client)
    assert body["rows"] == []


@pytest.mark.asyncio
async def test_limit_caps_the_newest(tmp_path):
    a = _project(tmp_path, "pa")
    rows = []
    for i in range(5):
        at = f"2026-12-17T0{i}:00:00+00:00"
        _write_log(a, f"r{i}", started=at)
        rows.append(_row(f"r{i}", at, trigger_type="schedule"))
    client = _client(tmp_path, [a], {"pa": rows})
    body = await _arrivals(client, limit=2)
    assert [r["session_id"] for r in body["rows"]] == ["r4", "r3"]


@pytest.mark.asyncio
async def test_feed_recent_rows_carry_the_source_mark(tmp_path):
    a = _project(tmp_path, "pa")
    sources_core.install(FakeSources({"s1": {
        "source_id": "src_1", "type": "github", "name": "GitHub", "arrival_id": "a1"}}))
    client = _client(tmp_path, [a], {
        "pa": [{**_row("s1", "2026-12-17T09:00:00+00:00"), "last_user_at": None},
               {**_row("s2", "2026-12-17T08:00:00+00:00"), "last_user_at": None}],
    })
    resp = await client.get("/api/v2/workbench/feed")
    recent = {r["session_id"]: r for r in resp.json()["recent"]}
    assert recent["s1"]["source"]["type"] == "github"
    assert recent["s2"]["source"] is None
