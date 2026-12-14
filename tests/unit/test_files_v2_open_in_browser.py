# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for the files_v2 open-in-browser endpoint.

``POST /projects/{id}/files/open-in-browser`` hands a workspace ``.html`` /
``.htm`` file to the OS: ``open <file>`` on macOS (LaunchServices, no
Automation prompt) and ``os.startfile`` on Windows. Both open the file with
the system's default handler for HTML, which is the default browser on a
normal machine.

It mirrors the reveal endpoint (spec 093): realpath containment through
``_resolve_path``, 404 for a missing path, 403 for a relayed request (the
browser would open on the desktop, not on the phone), 501 elsewhere. On top
of that it refuses anything that is not a regular HTML file, server-side,
so the endpoint can never become "run any file with its default handler".

Nothing real is spawned here: the route tests replace
``_spawn_open_in_browser``, and the spawner tests replace ``subprocess.run``
/ ``os.startfile``.
"""
import os
import subprocess

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from agent_os.api.routes import files_v2
from agent_os.utils.subprocess_flags import win_no_window_flags


URL = "/api/v2/projects/proj_1/files/open-in-browser"


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "index.html").write_text("<h1>hi</h1>\n", encoding="utf-8")
    (ws / "notes.md").write_text("# notes\n", encoding="utf-8")
    (ws / "run.sh").write_text("echo hi\n", encoding="utf-8")
    (ws / "site").mkdir()
    (ws / "site" / "page.htm").write_text("<p>x</p>\n", encoding="utf-8")
    return ws


@pytest.fixture
def spawned(monkeypatch):
    """Record every open instead of launching a real browser."""
    calls = []
    monkeypatch.setattr(
        files_v2, "_spawn_open_in_browser",
        lambda target, platform: calls.append((target, platform)),
    )
    return calls


@pytest.fixture
def client(workspace, spawned, monkeypatch):
    monkeypatch.setattr(files_v2.sys, "platform", "darwin")
    app = FastAPI()
    mock_store = MagicMock()
    mock_store.get_project.side_effect = lambda pid: (
        {"project_id": "proj_1", "workspace": str(workspace)} if pid == "proj_1" else None
    )
    files_v2.configure(mock_store)
    app.include_router(files_v2.router)
    return TestClient(app)


# ── the argv each platform needs ──────────────────────────────────────────


class TestOpenInBrowserArgv:
    def test_macos_uses_open_on_the_file(self):
        assert files_v2._open_in_browser_argv("/ws/a b/页面.html", "darwin") == [
            "open", "/ws/a b/页面.html",
        ]

    def test_windows_is_left_to_startfile(self):
        assert files_v2._open_in_browser_argv(r"C:\ws\a.html", "win32") is None

    def test_other_platforms_are_refused(self):
        with pytest.raises(ValueError):
            files_v2._open_in_browser_argv("/ws/a.html", "linux")


# ── the spawner ───────────────────────────────────────────────────────────


class TestSpawnOpenInBrowser:
    def test_macos_runs_open_without_a_shell(self, monkeypatch):
        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        monkeypatch.setattr(files_v2.subprocess, "run", fake_run)
        files_v2._spawn_open_in_browser("/ws/a b/页面.html", "darwin")
        assert captured["argv"] == ["open", "/ws/a b/页面.html"]
        assert captured["kwargs"]["creationflags"] == win_no_window_flags()
        assert captured["kwargs"]["timeout"] == 10
        assert captured["kwargs"].get("shell") in (None, False)

    def test_macos_open_failure_raises(self, monkeypatch):
        """Unlike Explorer, `open` reports a failure honestly; the user asked
        for a browser window, so a failure must reach them, not just the log."""
        monkeypatch.setattr(
            files_v2.subprocess, "run",
            lambda argv, **k: subprocess.CompletedProcess(argv, 1, b"", b"no app"),
        )
        with pytest.raises(OSError):
            files_v2._spawn_open_in_browser("/ws/a.html", "darwin")

    def test_windows_goes_through_startfile(self, monkeypatch):
        opened = []
        monkeypatch.setattr(files_v2.os, "startfile", opened.append, raising=False)
        monkeypatch.setattr(
            files_v2.subprocess, "run",
            lambda *a, **k: pytest.fail("Windows must not spawn a process"),
        )
        files_v2._spawn_open_in_browser(r"C:\ws\a b\页面.html", "win32")
        assert opened == [r"C:\ws\a b\页面.html"]


# ── the route ─────────────────────────────────────────────────────────────


class TestOpenInBrowserRoute:
    def test_opens_an_html_file(self, client, spawned, workspace):
        resp = client.post(URL, json={"path": "index.html"})
        assert resp.status_code == 200
        assert resp.json() == {"opened": True, "path": "index.html"}
        assert spawned == [(str(workspace / "index.html"), "darwin")]

    def test_opens_a_nested_htm_file(self, client, spawned, workspace):
        resp = client.post(URL, json={"path": "site/page.htm"})
        assert resp.status_code == 200
        assert spawned == [(str(workspace / "site" / "page.htm"), "darwin")]

    def test_extension_is_case_insensitive(self, client, spawned, workspace):
        (workspace / "UPPER.HTML").write_text("<p/>\n", encoding="utf-8")
        resp = client.post(URL, json={"path": "UPPER.HTML"})
        assert resp.status_code == 200
        assert len(spawned) == 1

    def test_space_and_cjk_path(self, client, spawned, workspace):
        d = workspace / "报告 草稿"
        d.mkdir()
        (d / "首页 v2.html").write_text("<p/>\n", encoding="utf-8")
        resp = client.post(URL, json={"path": "报告 草稿/首页 v2.html"})
        assert resp.status_code == 200
        assert spawned == [(str(d / "首页 v2.html"), "darwin")]

    @pytest.mark.parametrize("path", ["notes.md", "run.sh"])
    def test_non_html_file_is_400(self, client, spawned, path):
        resp = client.post(URL, json={"path": path})
        assert resp.status_code == 400
        assert spawned == []

    def test_directory_is_400(self, client, spawned, workspace):
        (workspace / "fake.html").mkdir()
        for path in ("site", "fake.html"):
            resp = client.post(URL, json={"path": path})
            assert resp.status_code == 400, path
        assert spawned == []

    @pytest.mark.parametrize("body", [{"path": ""}, {"path": "."}, {}])
    def test_workspace_root_is_400(self, client, spawned, body):
        resp = client.post(URL, json=body)
        assert resp.status_code == 400
        assert spawned == []

    def test_html_named_symlink_to_a_non_html_file_is_400(self, client, spawned, workspace):
        """`open` follows the link, so an `.html` name pointing at a script
        inside the workspace would run that script's handler. The resolved
        file must be HTML too."""
        os.symlink(workspace / "run.sh", workspace / "trap.html")
        resp = client.post(URL, json={"path": "trap.html"})
        assert resp.status_code == 400
        assert spawned == []

    def test_missing_path_is_404(self, client, spawned):
        resp = client.post(URL, json={"path": "nope.html"})
        assert resp.status_code == 404
        assert spawned == []

    def test_unknown_project_is_404(self, client, spawned):
        resp = client.post(
            "/api/v2/projects/nope/files/open-in-browser", json={"path": "index.html"},
        )
        assert resp.status_code == 404
        assert spawned == []

    def test_traversal_is_400(self, client, spawned, workspace):
        (workspace.parent / "secret.html").write_text("<p/>\n", encoding="utf-8")
        for path in ("..", "../secret.html", "site/../../secret.html"):
            resp = client.post(URL, json={"path": path})
            assert resp.status_code == 400, path
        assert spawned == []

    def test_absolute_path_outside_is_400(self, client, spawned, workspace):
        outside = workspace.parent / "elsewhere.html"
        outside.write_text("<p/>\n", encoding="utf-8")
        resp = client.post(URL, json={"path": str(outside)})
        assert resp.status_code == 400
        assert spawned == []

    def test_symlink_pointing_outside_is_400(self, client, spawned, workspace):
        outside = workspace.parent / "outside.html"
        outside.write_text("<p/>\n", encoding="utf-8")
        os.symlink(outside, workspace / "evil.html")
        resp = client.post(URL, json={"path": "evil.html"})
        assert resp.status_code == 400
        assert spawned == []

    def test_relayed_request_is_refused(self, client, spawned):
        """A phone through the anywhere address (spec 211, the in-process
        flag): the file manager / browser would open on the computer, so the
        daemon refuses rather than acting remotely."""
        from tests.unit.remote_flag import remote_client
        resp = remote_client(client).post(URL, json={"path": "index.html"})
        assert resp.status_code == 403
        assert spawned == []

    def test_the_old_relay_header_alone_changes_nothing(self, client, spawned):
        resp = client.post(URL, json={"path": "index.html"}, headers={"X-Via-Relay": "true"})
        assert resp.status_code == 200
        assert len(spawned) == 1

    def test_unsupported_platform_is_501(self, client, spawned, monkeypatch):
        monkeypatch.setattr(files_v2.sys, "platform", "linux")
        resp = client.post(URL, json={"path": "index.html"})
        assert resp.status_code == 501
        assert spawned == []

    def test_windows_platform_is_passed_to_the_spawner(self, client, spawned, monkeypatch):
        monkeypatch.setattr(files_v2.sys, "platform", "win32")
        resp = client.post(URL, json={"path": "index.html"})
        assert resp.status_code == 200
        assert spawned[0][1] == "win32"

    def test_spawn_failure_is_500(self, client, monkeypatch):
        def boom(target, platform):
            raise OSError("open exited 1")

        monkeypatch.setattr(files_v2, "_spawn_open_in_browser", boom)
        resp = client.post(URL, json={"path": "index.html"})
        assert resp.status_code == 500
