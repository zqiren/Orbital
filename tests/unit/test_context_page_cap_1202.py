# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The context page lists at most 5,000 files (batch 1201, defect D3).

A docs or site folder with tens of thousands of pages made the answer many
megabytes, sent and stored on every open. Now: every document comes first
(the agents', then the folder's own, each newest first), then the files
agents wrote that are not documents (since 2026-12-03, they too are capped),
5,000 in all, and ``artifacts_left_out`` says how many were not listed. A
folder under the cap answers exactly what it did (no new key).

Also here: the stored answer is written only when it changed, and a deleted
project's stored answer is removed (defect D7).
"""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

from agent_os.context_page import memory
from agent_os.context_page import page

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHARED = os.path.join(ROOT, "web", "src", "vendor", "project-page")


def _entry(sid):
    return {"session_id": sid, "session_uuid": sid, "last_activity_at": "2026-11-26T10:00:00+00:00",
            "pinned_target": None, "trigger_type": None, "origin": None, "name": sid}


def _version(rel, ts="2026-09-01T10:00:00+00:00"):
    return {"path": rel, "ts": ts, "kind": "create", "sessions": [{"session_id": "s1", "agents": ["orbital"]}],
            "user": False, "orbital": False}


def _day(i):
    return f"2026-10-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00"       # later i = newer


def _build(tmp_path, *, found, versions=()):
    ws = str(tmp_path / "ws")
    os.makedirs(ws, exist_ok=True)
    mem = {"exists": False, "loads": 0, "files": [memory.read_file(ws, k) for k in memory.FILES]}
    return page.build(workspace=ws, entries=[_entry("s1")], ledger={}, native={}, native_paths={}, native_written={},
                      versions=list(versions), mem=mem, unfinished={}, today="2026-11-29", found=found)


def test_the_cap_is_five_thousand():
    assert page.MAX_ARTIFACTS == 5000


def test_a_folder_under_the_cap_answers_what_it_did(tmp_path, monkeypatch):
    found = {f"docs/f{i:02d}.md": _day(i) for i in range(8)}
    versions = [_version("docs/f00.md"), _version("made/by-agent.md")]
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 10**9)
    uncapped = _build(tmp_path, found=found, versions=versions)
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 9)                     # 9 files: exactly at the cap
    at_cap = _build(tmp_path, found=found, versions=versions)
    assert json.dumps(at_cap, sort_keys=False) == json.dumps(uncapped, sort_keys=False)
    assert "artifacts_left_out" not in at_cap
    assert len(at_cap["artifacts"]) == 9


def test_over_the_cap_keeps_the_agents_files_and_the_newest_of_the_folder_s(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 10)
    found = {f"docs/f{i:02d}.md": _day(i) for i in range(30)}           # f29 newest
    # the agent wrote the three OLDEST files, and one that is no longer on disk
    versions = [_version("docs/f00.md"), _version("docs/f01.md"), _version("docs/f02.md"), _version("gone/x.md")]
    out = _build(tmp_path, found=found, versions=versions)
    rels = [a["rel"] for a in out["artifacts"]]
    assert len(rels) == 10
    assert {"docs/f00.md", "docs/f01.md", "docs/f02.md", "gone/x.md"} <= set(rels)
    own = [r for r in rels if r not in ("docs/f00.md", "docs/f01.md", "docs/f02.md", "gone/x.md")]
    assert own == [f"docs/f{i:02d}.md" for i in range(29, 23, -1)]      # the six newest, newest first
    assert out["artifacts_left_out"] == 27 - 6
    # the agents' figures do not move
    assert out["by_agent"]["orbital"]["artifacts"] == 4
    assert out["sessions"][0]["artifacts"] == 4


def test_the_cap_holds_even_for_the_agents_files(tmp_path, monkeypatch):
    """Until 2026-12-03 every file an agent wrote was kept past the cap. With
    code counted they alone pass it in a big repo: the cap now holds for the
    whole answer, the newest of the agents' files kept (their documents
    first: test_context_page_agent_written_1203.py), the figures whole."""
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 5)
    found = {f"own/o{i}.md": _day(i) for i in range(4)}
    versions = [_version(f"made/m{i}.md", ts=_day(i)) for i in range(8)]
    out = _build(tmp_path, found=found, versions=versions)
    rels = [a["rel"] for a in out["artifacts"]]
    assert rels == [f"made/m{i}.md" for i in range(7, 2, -1)]
    assert out["artifacts_left_out"] == 3 + 4
    assert out["by_agent"]["orbital"]["artifacts"] == 8 and out["sessions"][0]["artifacts"] == 8


def test_the_folder_s_own_documents_outrank_the_agents_other_files(tmp_path, monkeypatch):
    """Orbital-marketing, 2026-12-03: 5,000 agent-written non-documents
    filled the cap before the folder's own documents, and 664 documents the
    documents-only rule drew (README.md among them) vanished."""
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 6)
    found = {"README.md": _day(0), "drafts/a.md": _day(1), "drafts/b.md": _day(2)}
    versions = [_version("made/m.md", ts=_day(3))] + [_version(f"src/c{i}.json", ts=_day(10 + i)) for i in range(9)]
    out = _build(tmp_path, found=found, versions=versions)
    rels = [a["rel"] for a in out["artifacts"]]
    assert rels == ["src/c8.json", "src/c7.json", "made/m.md", "drafts/b.md", "drafts/a.md", "README.md"]
    assert out["artifacts_left_out"] == 7
    assert out["by_agent"]["orbital"]["artifacts"] == 10


def test_the_capped_answer_has_the_shared_shape_plus_one_extra(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("project_page_check_shape", os.path.join(SHARED, "check_shape.py"))
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    from tests.unit.test_context_page_shape import EXTRAS
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 3)
    out = _build(tmp_path, found={f"f{i}.md": _day(i) for i in range(6)}, versions=[_version("f0.md")])
    answer = {"project": {"id": "p1", "name": "P", "workspace": "/w", "path": "/w", "exists": True},
              **out, "now": "2026-11-29T10:00:00+00:00"}
    assert answer["artifacts_left_out"] == 3
    assert "artifacts_left_out" in EXTRAS
    assert check.problems(json.loads(json.dumps(answer)), EXTRAS) == []
    assert any("artifacts_left_out" in p for p in check.problems(json.loads(json.dumps(answer)), EXTRAS - {"artifacts_left_out"}))


# -- the stored answer -----------------------------------------------------------------


@pytest.fixture
def served(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agent_os.api.routes import context_page as route

    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    projects = {"p1": {"project_id": "p1", "name": "P", "workspace": ws, "is_scratch": True}}

    class Store:
        def get_project(self, pid):
            return projects.get(pid)

        def list_projects(self):
            return list(projects.values())

    class Manager:
        def list_sessions(self, pid):
            return [_entry("s1")]

    data = str(tmp_path / "data")
    route.configure(Store(), Manager(), data_dir=data)
    monkeypatch.setattr(route, "_built", set())
    monkeypatch.setattr(route, "_inflight", {})
    app = FastAPI()
    app.include_router(route.router)
    client = TestClient(app)
    client.__enter__()
    yield client, route, projects, ws, os.path.join(data, route.STORE_DIRNAME)
    client.__exit__(None, None, None)


@pytest.fixture
def writes(served, monkeypatch):
    """How many times the stored answer file was written (renamed over)."""
    _client, route, _projects, _ws, _store = served
    count = []
    real = os.replace

    def replace(src, dst, *a, **kw):
        if os.path.dirname(os.fspath(dst)).endswith(route.STORE_DIRNAME):
            count.append(os.path.basename(os.fspath(dst)))
        return real(src, dst, *a, **kw)

    monkeypatch.setattr(route.os, "replace", replace)
    return count


def test_the_stored_answer_is_not_rewritten_when_nothing_changed(served, writes):
    client, route, _projects, ws, _store = served
    for _ in range(4):
        assert client.get("/api/v2/projects/p1/context?fresh=1").status_code == 200
    assert writes == ["p1.json"]
    # something changed: written again, and what is stored is the new answer
    os.makedirs(os.path.join(ws, "orbital"))
    with open(os.path.join(ws, "orbital", "LESSONS.md"), "w", encoding="utf-8") as fh:
        fh.write("- a lesson\n")
    body = client.get("/api/v2/projects/p1/context?fresh=1").json()
    assert writes == ["p1.json", "p1.json"]
    stored = route._stored("p1")
    assert stored["memory"] == body["memory"] and stored["memory"]["exists"] is True


def test_a_new_process_does_not_rewrite_an_answer_that_is_still_right(served, writes, monkeypatch):
    """After a restart nothing is remembered: the file on disk is compared."""
    client, route, _projects, _ws, _store = served
    client.get("/api/v2/projects/p1/context?fresh=1")
    monkeypatch.setattr(route, "_kept", {})                                       # as a fresh process
    client.get("/api/v2/projects/p1/context?fresh=1")
    client.get("/api/v2/projects/p1/context?fresh=1")
    assert writes == ["p1.json"]


def test_a_stored_file_someone_else_changed_is_written_again(served, writes):
    client, route, _projects, _ws, store = served
    client.get("/api/v2/projects/p1/context?fresh=1")
    with open(os.path.join(store, "p1.json"), "w", encoding="utf-8") as fh:
        fh.write("not an answer at all")
    client.get("/api/v2/projects/p1/context?fresh=1")
    assert writes == ["p1.json", "p1.json"]
    assert route._stored("p1") is not None


def test_a_deleted_project_s_stored_answer_is_removed(served):
    client, route, projects, ws, store = served
    projects["p2"] = {"project_id": "p2", "name": "Q", "workspace": ws, "is_scratch": True}
    assert client.get("/api/v2/projects/p2/context?fresh=1").status_code == 200
    assert client.get("/api/v2/projects/p1/context?fresh=1").status_code == 200
    assert sorted(os.listdir(store)) == ["p1.json", "p2.json"]
    with open(os.path.join(store, "notes.txt"), "w") as fh:                       # not ours: left alone
        fh.write("x")
    del projects["p2"]                                                            # the project is deleted
    assert client.get("/api/v2/projects/p2/context").status_code == 404
    assert sorted(os.listdir(store)) == ["notes.txt", "p1.json"]
    # and one that was deleted while nobody asked for it goes with the next build of any project
    projects["p3"] = {"project_id": "p3", "name": "R", "workspace": ws, "is_scratch": True}
    client.get("/api/v2/projects/p3/context?fresh=1")
    del projects["p3"]
    client.get("/api/v2/projects/p1/context?fresh=1")
    assert sorted(os.listdir(store)) == ["notes.txt", "p1.json"]
