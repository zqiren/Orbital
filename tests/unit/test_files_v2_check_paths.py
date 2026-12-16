# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 213: the batch path check behind chat file links.

A span in an agent's reply becomes a link only after this route says a click
on it opens a file. One call answers up to 200 paths: ``exact`` (the path
itself is a file), ``unique`` / ``ambiguous`` (files whose path ends with it
on a segment boundary, the click-time resolve rule) or ``none``. A path that
fails containment answers ``none``; it never fails the batch. Everything that
is not exact is answered from ONE walk of the project.
"""
import os
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import files_v2

URL = "/api/v2/projects/proj_1/files/check-paths"


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    (ws / "content" / "drafts").mkdir(parents=True)
    (ws / "content" / "drafts" / "003-async.md").write_text("a", encoding="utf-8")
    (ws / "orbital").mkdir()
    (ws / "orbital" / "DECISIONS.md").write_text("d", encoding="utf-8")
    (ws / "notes.md").write_text("n", encoding="utf-8")
    (ws / "content" / "todo.md").write_text("t1", encoding="utf-8")
    (ws / "orbital" / "todo.md").write_text("t2", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config.toml").write_text("x", encoding="utf-8")
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "lib.js").write_text("x", encoding="utf-8")
    return ws


def _client(workspace, agent_manager=None):
    app = FastAPI()
    store = MagicMock()
    store.get_project.return_value = {"project_id": "proj_1", "workspace": str(workspace)}
    files_v2.configure(store, agent_manager=agent_manager)
    app.include_router(files_v2.router)
    return TestClient(app)


@pytest.fixture
def client(workspace):
    return _client(workspace)


def _check(client, paths, **extra):
    resp = client.post(URL, json={"paths": paths, **extra})
    assert resp.status_code == 200, resp.text
    return resp.json()["results"]


class TestStatuses:
    def test_exact(self, client):
        r = _check(client, ["notes.md", "content/drafts/003-async.md"])
        assert r["notes.md"] == {"status": "exact", "matches": ["notes.md"]}
        assert r["content/drafts/003-async.md"] == {
            "status": "exact", "matches": ["content/drafts/003-async.md"],
        }

    def test_exact_keyed_by_the_path_as_sent(self, client):
        r = _check(client, ["./notes.md"])
        assert r["./notes.md"] == {"status": "exact", "matches": ["notes.md"]}

    def test_unique_bare_name_and_suffix(self, client):
        r = _check(client, ["DECISIONS.md", "drafts/003-async.md"])
        assert r["DECISIONS.md"] == {"status": "unique", "matches": ["orbital/DECISIONS.md"]}
        assert r["drafts/003-async.md"] == {
            "status": "unique", "matches": ["content/drafts/003-async.md"],
        }

    def test_ambiguous_lists_matches_sorted(self, client):
        r = _check(client, ["todo.md"])
        assert r["todo.md"] == {
            "status": "ambiguous", "matches": ["content/todo.md", "orbital/todo.md"],
        }

    def test_none(self, client):
        r = _check(client, ["latest.json", "release/v0.23.0", "sync.md"])
        for p in ("latest.json", "release/v0.23.0", "sync.md"):
            assert r[p] == {"status": "none", "matches": []}

    def test_a_folder_answers_dir_not_exact(self, client):
        # 2026-12-16: a folder is its own answer (the chat reveals it); it
        # is never "exact", and the project root itself is nothing.
        r = _check(client, ["content", "content/drafts/", "."])
        assert r["content"] == {"status": "dir", "matches": ["content"]}
        assert r["content/drafts/"] == {"status": "dir", "matches": ["content/drafts"]}
        assert r["."]["status"] == "none"

    def test_skip_list_folders_never_match(self, client):
        r = _check(client, ["config.toml", "lib.js"])
        assert r["config.toml"]["status"] == "none"
        assert r["lib.js"]["status"] == "none"

    def test_empty_batch(self, client):
        assert _check(client, []) == {}


class TestContainment:
    def test_traversal_inside_a_batch_answers_none(self, client):
        r = _check(client, ["../outside.md", "/etc/hosts", "notes.md"])
        assert r["../outside.md"] == {"status": "none", "matches": []}
        assert r["/etc/hosts"] == {"status": "none", "matches": []}
        assert r["notes.md"]["status"] == "exact"

    def test_symlink_leaving_the_project(self, workspace, tmp_path, client):
        secret = tmp_path / "secret.md"
        secret.write_text("s", encoding="utf-8")
        os.symlink(secret, workspace / "link.md")
        os.makedirs(workspace / "sub")
        os.symlink(secret, workspace / "sub" / "secret.md")
        r = _check(client, ["link.md", "secret.md", "sub/secret.md"])
        # Neither the exact name nor the walk may hand out a file a click
        # could not open (the content route refuses it).
        assert r["link.md"]["status"] == "none"
        assert r["secret.md"]["status"] == "none"
        assert r["sub/secret.md"]["status"] == "none"

    def test_project_not_found_fails_the_batch(self, workspace):
        app = FastAPI()
        store = MagicMock()
        store.get_project.return_value = None
        files_v2.configure(store)
        app.include_router(files_v2.router)
        resp = TestClient(app).post(URL, json={"paths": ["notes.md"]})
        assert resp.status_code == 404


class TestLimits:
    def test_two_hundred_paths_answer(self, client):
        paths = [f"missing-{i}.md" for i in range(200)]
        assert len(_check(client, paths)) == 200

    def test_more_than_two_hundred_is_refused(self, client):
        resp = client.post(URL, json={"paths": [f"m-{i}.md" for i in range(201)]})
        assert resp.status_code == 422

    def test_scan_cap_leaves_unanswered_paths_none(self, client, monkeypatch):
        monkeypatch.setattr(files_v2, "MAX_RESOLVE_SCAN", 0)
        r = _check(client, ["DECISIONS.md", "notes.md"])
        assert r["DECISIONS.md"] == {"status": "none", "matches": []}
        # An exact hit needs no walk, so the cap does not touch it.
        assert r["notes.md"]["status"] == "exact"

    def test_matches_capped_per_path(self, workspace, client):
        for i in range(25):
            d = workspace / f"d{i:02d}"
            d.mkdir()
            (d / "same.txt").write_text("x", encoding="utf-8")
        r = _check(client, ["same.txt"])
        assert r["same.txt"]["status"] == "ambiguous"
        assert len(r["same.txt"]["matches"]) == files_v2.MAX_RESOLVE_MATCHES


class TestOneWalk:
    def test_one_walk_for_the_whole_batch(self, client, monkeypatch):
        calls = []
        real_walk = os.walk

        def counting_walk(*a, **kw):
            calls.append(a)
            return real_walk(*a, **kw)

        monkeypatch.setattr(files_v2.os, "walk", counting_walk)
        r = _check(client, ["DECISIONS.md", "todo.md", "missing.md", "drafts/003-async.md", "notes.md"])
        assert len(calls) == 1
        assert r["todo.md"]["status"] == "ambiguous"

    def test_no_walk_when_every_path_is_exact(self, client, monkeypatch):
        calls = []
        real_walk = os.walk
        monkeypatch.setattr(files_v2.os, "walk", lambda *a, **kw: calls.append(a) or real_walk(*a, **kw))
        _check(client, ["notes.md", "orbital/todo.md"])
        assert calls == []


class TestWorktreeSession:
    def test_a_worktree_session_checks_its_worktree(self, workspace, tmp_path):
        wt = tmp_path / "wt"
        (wt / "src").mkdir(parents=True)
        (wt / "src" / "only_in_wt.py").write_text("x", encoding="utf-8")
        mgr = MagicMock()
        mgr.session_working_dir.side_effect = (
            lambda pid, sid: str(wt) if sid == "W" else str(workspace)
        )
        c = _client(workspace, agent_manager=mgr)
        with_session = _check(c, ["src/only_in_wt.py", "only_in_wt.py", "notes.md"], session_id="W")
        assert with_session["src/only_in_wt.py"]["status"] == "exact"
        assert with_session["only_in_wt.py"] == {"status": "unique", "matches": ["src/only_in_wt.py"]}
        assert with_session["notes.md"]["status"] == "none"
        without = _check(c, ["src/only_in_wt.py", "notes.md"], session_id=None)
        assert without["src/only_in_wt.py"]["status"] == "none"
        assert without["notes.md"]["status"] == "exact"
