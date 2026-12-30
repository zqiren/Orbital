# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Outside-project paths in chat (2026-12-16): check, read, preview, reveal.

A path in an agent's reply that points outside the project opens read-only.
The daemon answers for it only when the chat session names it (see
``chat_named_paths``); the session id comes from the client, the transcript
from the disk. In-project answers are unchanged. Every write route keeps
refusing an outside path, named or not.
"""
import base64
import json
import os
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api import chat_named_paths
from agent_os.api.routes import files_v2

BASE = "/api/v2/projects/proj_1/files"


@pytest.fixture(autouse=True)
def _fresh_cache():
    chat_named_paths.cache.clear()
    yield
    chat_named_paths.cache.clear()


@pytest.fixture
def outside(tmp_path):
    root = tmp_path / "run"
    (root / "shots").mkdir(parents=True)
    (root / "shots" / "1-row.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (root / "prototype.html").write_text("<p>proto</p>", encoding="utf-8")
    (root / "suite.log").write_text("all green\n", encoding="utf-8")
    (root / "report.pdf").write_bytes(b"%PDF-1.4 fake")
    (root / "secret.txt").write_text("do not serve", encoding="utf-8")
    (root / "Orbital.app" / "Contents").mkdir(parents=True)
    (root / "调研").mkdir()
    (root / "调研" / "报告.md").write_text("# 报告", encoding="utf-8")
    (root / "My Notes").mkdir()
    (root / "My Notes" / "plan v2.md").write_text("plan", encoding="utf-8")
    return root


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    (ws / "docs").mkdir(parents=True)
    (ws / "docs" / "plan.md").write_text("plan", encoding="utf-8")
    (ws / "orbital" / "sessions").mkdir(parents=True)
    return ws


def _session(workspace, rows, stem="sess_a"):
    path = workspace / "orbital" / "sessions" / f"{stem}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _say(workspace, text, stem="sess_a"):
    _session(workspace, [{"role": "assistant", "content": text}], stem=stem)


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr(files_v2, "_spawn_reveal",
                        lambda target, is_root, platform: calls.append((target, is_root, platform)))
    monkeypatch.setattr(files_v2.sys, "platform", "darwin")
    return calls


@pytest.fixture
def client(workspace, spawned):
    app = FastAPI()
    store = MagicMock()
    store.get_project.side_effect = lambda pid: (
        {"project_id": "proj_1", "workspace": str(workspace)} if pid == "proj_1" else None)
    files_v2.configure(store)
    app.include_router(files_v2.router)
    return TestClient(app)


def _set_home(monkeypatch, home):
    """``~`` is ``home`` for this test on either OS: ``expanduser`` reads
    HOME on macOS/Linux but USERPROFILE on Windows (HOME is ignored there)."""
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def _check(client, paths, **extra):
    resp = client.post(f"{BASE}/check-paths", json={"paths": paths, **extra})
    assert resp.status_code == 200, resp.text
    return resp.json()["results"]


# ---------------------------------------------------------------------------
# check-paths
# ---------------------------------------------------------------------------

class TestCheck:
    def test_named_outside_file(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"Log: `{f}`")
        r = _check(client, [f], chat_session_id="sess_a")
        assert r[f] == {"status": "outside", "matches": [f]}

    def test_named_by_a_reply_the_worker_started_itself(self, client, workspace, outside):
        # No dispatch, so no stamped transcript row: only the daemon's row.
        f = str(outside / "shots" / "1-row.png")
        _session(workspace, [{
            "role": "system", "source": "daemon", "content": "[Sub-agent] claude-code continued.",
            "_meta": {"event": "sub_agent_terminal", "kind": "continued", "handle": "claude-code",
                      "reply": f"Open `{f}`", "cause": "success", "suppress_wake": True}}])
        assert _check(client, [f], chat_session_id="sess_a")[f] == {"status": "outside", "matches": [f]}
        assert _check(client, [f], chat_session_id="sess_b")[f]["status"] == "none"

    def test_unnamed_outside_file_is_none(self, client, workspace, outside):
        _say(workspace, f"Log: `{outside / 'suite.log'}`")
        secret = str(outside / "secret.txt")
        assert _check(client, [secret], chat_session_id="sess_a")[secret]["status"] == "none"

    def test_without_a_chat_session_outside_is_none(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"`{f}`")
        assert _check(client, [f])[f] == {"status": "none", "matches": []}

    def test_named_in_another_session_is_none(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"`{f}`", stem="sess_b")
        _say(workspace, "nothing here", stem="sess_a")
        assert _check(client, [f], chat_session_id="sess_a")[f]["status"] == "none"

    def test_named_outside_folder_and_app_bundle(self, client, workspace, outside):
        d, app = str(outside) + "/", str(outside / "Orbital.app")
        _say(workspace, f"Shots in {d} and `{app}`")
        r = _check(client, [d, app], chat_session_id="sess_a")
        assert r[d] == {"status": "outside_dir", "matches": [str(outside)]}
        assert r[app] == {"status": "outside_dir", "matches": [app]}

    def test_home_spelling_expanded_on_the_daemon(self, client, workspace, outside, tmp_path, monkeypatch):
        _set_home(monkeypatch, tmp_path)
        _say(workspace, "Open `~/run/prototype.html`")
        r = _check(client, ["~/run/prototype.html"], chat_session_id="sess_a")
        assert r["~/run/prototype.html"] == {"status": "outside", "matches": [str(outside / "prototype.html")]}

    def test_relative_name_beside_named_folder(self, client, workspace, outside):
        _say(workspace, f"Screens are in `{outside}/`: `shots/1-row.png` and `prototype.html`.")
        joined = str(outside / "shots" / "1-row.png")
        sibling = str(outside / "secret.txt")
        r = _check(client, [joined, sibling], chat_session_id="sess_a")
        assert r[joined] == {"status": "outside", "matches": [joined]}
        assert r[sibling]["status"] == "none"

    def test_chinese_and_spaces(self, client, workspace, outside):
        cn, sp = str(outside / "调研" / "报告.md"), str(outside / "My Notes" / "plan v2.md")
        _say(workspace, f"见 `{cn}`；also [plan]({sp.replace(' ', '%20')})")
        r = _check(client, [cn, sp], chat_session_id="sess_a")
        assert r[cn]["status"] == "outside"
        assert r[sp]["status"] == "outside"

    def test_missing_outside_file_is_none(self, client, workspace, outside):
        gone = str(outside / "gone.txt")
        _say(workspace, f"`{gone}`")
        assert _check(client, [gone], chat_session_id="sess_a")[gone]["status"] == "none"

    def test_in_project_answers_unchanged_with_a_chat_session(self, client, workspace):
        _say(workspace, "`docs/plan.md`")
        abs_in = str(workspace / "docs" / "plan.md")
        r = _check(client, ["docs/plan.md", "plan.md", abs_in], chat_session_id="sess_a")
        assert r["docs/plan.md"] == {"status": "exact", "matches": ["docs/plan.md"]}
        assert r["plan.md"] == {"status": "unique", "matches": ["docs/plan.md"]}
        assert r[abs_in] == {"status": "exact", "matches": ["docs/plan.md"]}

    def test_in_project_folder(self, client, workspace):
        r = _check(client, ["docs/", "docs", "."])
        assert r["docs/"] == {"status": "dir", "matches": ["docs"]}
        assert r["docs"] == {"status": "dir", "matches": ["docs"]}
        assert r["."]["status"] == "none"

    def test_home_path_into_the_project_is_in_project(self, client, workspace, tmp_path, monkeypatch):
        _set_home(monkeypatch, tmp_path)
        r = _check(client, ["~/ws/docs/plan.md"])
        assert r["~/ws/docs/plan.md"] == {"status": "exact", "matches": ["docs/plan.md"]}

    def test_symlink_out_of_a_named_folder_is_none(self, client, workspace, outside):
        os.symlink(outside / "secret.txt", outside / "shots" / "s.txt")
        _say(workspace, f"`{outside / 'shots'}` has `s.txt`")
        p = str(outside / "shots" / "s.txt")
        assert _check(client, [p], chat_session_id="sess_a")[p]["status"] == "none"


# ---------------------------------------------------------------------------
# content / preview / download
# ---------------------------------------------------------------------------

def _get(client, route, path, session="sess_a", **params):
    q = {"path": path, **params}
    if session is not None:
        q["session_id"] = session
    return client.get(f"{BASE}/outside/{route}", params=q)


class TestContent:
    def test_named_text_file_is_served_read_only(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"`{f}`")
        resp = _get(client, "content", f, document_preview=1)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["outside"] is True
        assert body["type"] == "text" and body["content"] == "all green\n"
        assert body["path"] == f

    def test_unnamed_is_refused(self, client, workspace, outside):
        _say(workspace, f"`{outside / 'suite.log'}`")
        assert _get(client, "content", str(outside / "secret.txt")).status_code == 403

    def test_no_session_is_refused(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"`{f}`")
        assert _get(client, "content", f, session=None).status_code in (403, 422)

    def test_dotdot_out_of_a_named_path_is_refused(self, client, workspace, outside):
        _say(workspace, f"`{outside / 'shots'}/`")
        sneaky = str(outside / "shots") + "/../secret.txt"
        assert _get(client, "content", sneaky).status_code == 403

    def test_named_but_missing_is_404(self, client, workspace, outside):
        gone = str(outside / "gone.txt")
        _say(workspace, f"`{gone}`")
        assert _get(client, "content", gone).status_code == 404

    def test_folder_is_not_content(self, client, workspace, outside):
        _say(workspace, f"`{outside}`")
        assert _get(client, "content", str(outside)).status_code == 404

    def test_image_is_base64(self, client, workspace, outside):
        f = str(outside / "shots" / "1-row.png")
        _say(workspace, f"`{f}`")
        body = _get(client, "content", f).json()
        assert body["type"] == "image"
        assert base64.b64decode(body["content"]) == (outside / "shots" / "1-row.png").read_bytes()

    def test_html_is_tagged_html(self, client, workspace, outside):
        f = str(outside / "prototype.html")
        _say(workspace, f"`{f}`")
        body = _get(client, "content", f).json()
        assert body["type"] == "html" and body["content"] == "<p>proto</p>"

    def test_document_preview_url_goes_through_the_outside_route(self, client, workspace, outside):
        f = str(outside / "report.pdf")
        _say(workspace, f"`{f}`")
        body = _get(client, "content", f, document_preview=1).json()
        assert body["type"] == "document"
        assert body["preview_url"].startswith("/api/v2/projects/proj_1/files/outside/preview?")
        assert "session_id=sess_a" in body["preview_url"]
        raw = client.get(body["preview_url"])
        assert raw.status_code == 200 and raw.content == b"%PDF-1.4 fake"

    def test_conditional_reread(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"`{f}`")
        rev = _get(client, "content", f).json()["revision"]
        again = _get(client, "content", f, if_revision=rev).json()
        assert again == {"path": f, "revision": rev, "unchanged": True, "outside": True}

    def test_preview_refuses_unnamed(self, client, workspace, outside):
        _say(workspace, "nothing")
        assert _get(client, "preview", str(outside / "report.pdf")).status_code == 403

    def test_download_named_and_unnamed(self, client, workspace, outside):
        f = str(outside / "suite.log")
        _say(workspace, f"`{f}`")
        assert _get(client, "download", f).status_code == 200
        assert _get(client, "download", str(outside / "secret.txt")).status_code == 403

    def test_unknown_project(self, client, outside):
        resp = client.get("/api/v2/projects/nope/files/outside/content",
                          params={"path": str(outside / "suite.log"), "session_id": "sess_a"})
        assert resp.status_code == 404

    def test_home_spelling(self, client, workspace, outside, tmp_path, monkeypatch):
        _set_home(monkeypatch, tmp_path)
        _say(workspace, "`~/run/suite.log`")
        body = _get(client, "content", "~/run/suite.log").json()
        assert body["content"] == "all green\n"

    def test_worker_named_path_served(self, client, workspace, outside):
        transcript = workspace / "orbital" / "sub_agents" / "codex" / "t.jsonl"
        transcript.parent.mkdir(parents=True)
        f = str(outside / "suite.log")
        transcript.write_text(json.dumps({"content": f"see {f}", "dispatch_id": "sess_a:1"}) + "\n")
        _session(workspace, [{"role": "system", "content": "m",
                              "_meta": {"dispatch_id": "sess_a:1", "transcript_path": str(transcript)}}])
        assert _get(client, "content", f).status_code == 200


# ---------------------------------------------------------------------------
# reveal
# ---------------------------------------------------------------------------

class TestReveal:
    def _reveal(self, client, path, session="sess_a", **kw):
        return client.post(f"{BASE}/outside/reveal", json={"path": path, "session_id": session}, **kw)

    def test_named_folder_is_revealed(self, client, workspace, outside, spawned):
        _say(workspace, f"`{outside / 'Orbital.app'}`")
        resp = self._reveal(client, str(outside / "Orbital.app"))
        assert resp.status_code == 200, resp.text
        assert spawned == [(str(outside / "Orbital.app"), False, "darwin")]

    def test_named_file_is_revealed(self, client, workspace, outside, spawned):
        _say(workspace, f"`{outside / 'suite.log'}`")
        assert self._reveal(client, str(outside / "suite.log")).status_code == 200
        assert spawned[0][0] == str(outside / "suite.log")

    def test_unnamed_is_refused(self, client, workspace, outside, spawned):
        _say(workspace, "nothing")
        assert self._reveal(client, str(outside / "secret.txt")).status_code == 403
        assert spawned == []

    def test_phone_is_refused(self, client, workspace, outside, spawned, monkeypatch):
        _say(workspace, f"`{outside / 'suite.log'}`")
        monkeypatch.setattr(files_v2, "_via_relay", lambda request: True)
        assert self._reveal(client, str(outside / "suite.log")).status_code == 403
        assert spawned == []


# ---------------------------------------------------------------------------
# writes never reach outside, named or not
# ---------------------------------------------------------------------------

class TestWritesRefuseOutside:
    @pytest.fixture
    def named(self, workspace, outside):
        f = outside / "suite.log"
        _say(workspace, f"`{f}` and `{outside}/`")
        return f

    def test_put_content(self, client, named):
        for extra in ({}, {"session_id": "sess_a"}):
            resp = client.put(f"{BASE}/content", json={"path": str(named), "content": "x", **extra})
            assert resp.status_code == 400
        assert named.read_text() == "all green\n"

    def test_upload(self, client, named, outside, workspace):
        # The upload route strips the leading "/", so an absolute folder is
        # read as a folder INSIDE the project: it never lands outside.
        resp = client.post(f"{BASE}/upload", params={"path": str(outside), "session_id": "sess_a",
                                                     "notify": "false"},
                           files={"file": ("evil.txt", b"x")})
        assert not (outside / "evil.txt").exists()
        if resp.status_code == 200:
            landed = os.path.realpath(os.path.join(str(workspace), resp.json()["path"]))
            assert landed.startswith(os.path.realpath(str(workspace)) + os.sep)
        else:
            assert resp.status_code == 400
        home = os.path.expanduser("~")
        resp = client.post(f"{BASE}/upload", params={"path": "~/", "notify": "false"},
                           files={"file": ("evil2.txt", b"x")})
        assert not os.path.exists(os.path.join(home, "evil2.txt"))

    def test_in_project_reveal_and_open_in_browser(self, client, named, outside, spawned):
        assert client.post(f"{BASE}/reveal", json={"path": str(named), "session_id": "sess_a"}).status_code == 400
        assert client.post(f"{BASE}/open-in-browser",
                           json={"path": str(outside / "prototype.html"), "session_id": "sess_a"}).status_code == 400
        assert spawned == []

    def test_in_project_read_routes_still_refuse(self, client, named):
        assert client.get(f"{BASE}/content", params={"path": str(named), "session_id": "sess_a"}).status_code == 400
        assert client.get(f"{BASE}/download", params={"path": str(named), "session_id": "sess_a"}).status_code == 400

    def test_no_outside_write_routes_exist(self, client, named):
        for method in ("put", "post", "delete", "patch"):
            resp = getattr(client, method)(f"{BASE}/outside/content",
                                           params={"path": str(named), "session_id": "sess_a"})
            assert resp.status_code == 405, (method, resp.status_code)
        assert named.read_text() == "all green\n"
