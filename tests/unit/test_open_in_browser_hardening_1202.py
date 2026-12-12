# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hardening of ``POST /projects/{id}/files/open-in-browser`` (2026-12-02).

The endpoint makes the daemon launch a local file in the user's browser, so:

(a) a request whose ``Origin`` is a foreign web page is refused (the daemon's
    CORS is ``*``, so without this any page the user visits could trigger it).
    No ``Origin`` (curl, same-origin GETs), a loopback origin (the packaged
    shell loads ``http://127.0.0.1:<port>``; the Vite dev UI is
    ``http://127.0.0.1:5173``) and an origin equal to the request's own
    ``Host`` (the dev UI opened over the LAN: Vite's proxy keeps ``Host``)
    still work.
(b) UNC and device paths are refused before any filesystem call: resolving
    ``\\\\host\\share`` makes Windows open an SMB connection to ``host``.
(c) an NTFS alternate data stream (a colon after the drive part) is refused:
    ``run.bat:.html`` otherwise reads as "a regular file ending in .html".
(d) an ``OSError`` while resolving the path is a 400, never an unhandled 500.

Nothing real is spawned: ``_spawn_open_in_browser`` is replaced.
"""
import os
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from agent_os.api.routes import files_v2


URL = "/api/v2/projects/proj_1/files/open-in-browser"


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "index.html").write_text("<h1>hi</h1>\n", encoding="utf-8")
    (ws / "run.bat").write_text("@echo hi\n", encoding="utf-8")
    return ws


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr(
        files_v2, "_spawn_open_in_browser",
        lambda target, platform: calls.append((target, platform)),
    )
    return calls


def _client(workspace, monkeypatch, platform):
    monkeypatch.setattr(files_v2.sys, "platform", platform)
    app = FastAPI()
    store = MagicMock()
    store.get_project.side_effect = lambda pid: (
        {"project_id": "proj_1", "workspace": str(workspace)} if pid == "proj_1" else None
    )
    files_v2.configure(store)
    app.include_router(files_v2.router)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def client(workspace, spawned, monkeypatch):
    return _client(workspace, monkeypatch, "darwin")


@pytest.fixture
def win_client(workspace, spawned, monkeypatch):
    """The route as it runs on Windows (the path rules are Windows rules)."""
    return _client(workspace, monkeypatch, "win32")


def _post(client, path="index.html", **headers):
    return client.post(URL, json={"path": path}, headers=headers)


# ── (a) Origin ────────────────────────────────────────────────────────────


class TestOrigin:
    @pytest.mark.parametrize("origin", [
        "https://evil.example",
        "http://evil.example:8000",
        "http://127.0.0.1.evil.example",
        "http://localhost.evil.example:5173",
        "http://evil-localhost",
        "http://192.168.1.20:5173",       # not this request's Host
        "null",                           # sandboxed iframe / file:// page
        "file://",
        "chrome-extension://abcdefgh",
        "",
        "garbage",
    ])
    def test_foreign_origin_is_403_and_nothing_launches(self, client, spawned, origin):
        resp = _post(client, Origin=origin)
        assert resp.status_code == 403, resp.text
        assert spawned == []

    @pytest.mark.parametrize("origin", [
        "http://127.0.0.1:5173",          # Vite dev UI
        "http://127.0.0.1:8000",          # packaged shell, same origin
        "http://localhost:5173",
        "http://LOCALHOST:8000",
        "http://[::1]:8000",
        "http://app.localhost:3000",
        "https://localhost",
        "http://127.0.0.1",
    ])
    def test_loopback_origin_opens(self, client, spawned, origin):
        resp = _post(client, Origin=origin)
        assert resp.status_code == 200, resp.text
        assert len(spawned) == 1

    def test_no_origin_header_opens(self, client, spawned):
        resp = _post(client)
        assert resp.status_code == 200, resp.text
        assert len(spawned) == 1

    def test_origin_equal_to_the_requests_own_host_opens(self, client, spawned):
        # The dev UI opened from another address of this machine: Vite's proxy
        # forwards the browser's Host unchanged, so Origin and Host agree.
        resp = _post(client, Origin="http://192.168.1.20:5173", Host="192.168.1.20:5173")
        assert resp.status_code == 200, resp.text
        assert len(spawned) == 1

    def test_same_host_on_another_port_is_403(self, client, spawned):
        resp = _post(client, Origin="http://192.168.1.20:9999", Host="192.168.1.20:5173")
        assert resp.status_code == 403
        assert spawned == []

    def test_foreign_origin_is_refused_before_the_path_is_looked_at(
        self, client, spawned, monkeypatch,
    ):
        def boom(*a, **k):
            raise AssertionError("filesystem touched for a foreign origin")
        monkeypatch.setattr(files_v2, "_resolve_path", boom)
        assert _post(client, Origin="https://evil.example").status_code == 403


# ── the relay header, in any spelling ─────────────────────────────────────


class TestRelayHeader:
    """Spec 211: "through the relay" is an in-process flag, never a header."""

    def test_through_the_anywhere_address_is_403(self, client, spawned):
        from tests.unit.remote_flag import remote_client
        resp = _post(remote_client(client, raise_server_exceptions=False), **{"X-Via-Relay": "false"})
        assert resp.status_code == 403
        assert spawned == []

    @pytest.mark.parametrize("value", ["true", "false"])
    def test_the_old_relay_header_means_nothing_on_this_computer(self, client, spawned, value):
        assert _post(client, **{"X-Via-Relay": value}).status_code == 200
        assert len(spawned) == 1


# ── (b) UNC / device paths never reach the filesystem ─────────────────────


UNC_PATHS = [
    "\\\\192.0.2.77\\share\\a.html",
    "//192.0.2.77/share/a.html",
    "\\/192.0.2.77/share/a.html",
    "/\\192.0.2.77\\share\\a.html",
    "\\\\?\\C:\\Windows\\a.html",
    "\\\\?\\UNC\\192.0.2.77\\share\\a.html",
    "\\\\.\\C:\\a.html",
    "//./pipe/a.html",
    "//?/C:/a.html",
]


class TestNetworkPaths:
    @pytest.fixture
    def no_fs(self, monkeypatch):
        """Record every path lookup made on a network-looking path.

        Such a lookup is what reaches the network, so the tests assert the
        list stays empty. The recorded call fails fast instead of really
        going out; lookups on ordinary paths (pytest's own) pass through.
        """
        touched = []

        def guard(name):
            real = getattr(files_v2.os.path, name)

            def _f(path, *a, **k):
                text = os.fspath(path)
                if isinstance(text, str) and text.replace("/", "\\").startswith("\\\\"):
                    touched.append((name, text))
                    raise OSError(64, "network path reached the filesystem")
                return real(path, *a, **k)
            return _f

        for name in ("realpath", "exists", "isfile", "isdir", "lexists"):
            monkeypatch.setattr(files_v2.os.path, name, guard(name))
        return touched

    @pytest.mark.parametrize("path", UNC_PATHS)
    def test_is_400_without_touching_the_filesystem(self, win_client, spawned, no_fs, path):
        started = time.monotonic()
        resp = _post(win_client, path)
        assert resp.status_code == 400, resp.text
        assert spawned == []
        assert no_fs == []
        assert time.monotonic() - started < 1.0

    @pytest.mark.parametrize("path", UNC_PATHS)
    def test_resolve_path_refuses_it_for_every_files_route(self, win_client, no_fs, path):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as err:
            files_v2._resolve_path("proj_1", path)
        assert err.value.status_code == 400
        assert no_fs == []

    def test_reveal_refuses_it_without_touching_the_filesystem(self, win_client, no_fs, monkeypatch):
        monkeypatch.setattr(files_v2, "_spawn_reveal", lambda *a, **k: None)
        resp = win_client.post(
            "/api/v2/projects/proj_1/files/reveal", json={"path": UNC_PATHS[0]},
        )
        assert resp.status_code == 400
        assert no_fs == []


# ── (c) alternate data streams ────────────────────────────────────────────


class TestAlternateDataStreams:
    @pytest.mark.parametrize("path", [
        "run.bat:.html",
        "index.html:x",
        "index.html::$DATA",
        "tool.exe:a.html",
        "sub\\run.bat:.html",
        "sub/run.bat:a.htm",
        "C:run.bat:.html",
    ])
    def test_a_colon_after_the_drive_is_400(self, win_client, spawned, path):
        resp = _post(win_client, path)
        assert resp.status_code == 400, resp.text
        assert spawned == []

    def test_a_stream_that_really_exists_is_400(self, win_client, spawned, workspace):
        if os.name != "nt":
            pytest.skip("alternate data streams are NTFS-only")
        try:
            with open(str(workspace / "run.bat") + ":.html", "w", encoding="utf-8") as f:
                f.write("<p>ads</p>")
        except OSError:
            pytest.skip("this volume has no alternate data streams")
        resp = _post(win_client, "run.bat:.html")
        assert resp.status_code == 400, resp.text
        assert spawned == []

    def test_a_drive_letter_alone_is_not_a_stream(self, win_client, spawned, workspace):
        if os.name != "nt":
            pytest.skip("drive letters are a Windows path rule")
        resp = _post(win_client, str(workspace / "index.html"))
        assert resp.status_code == 200, resp.text
        assert len(spawned) == 1


# ── (d) a failing lookup is a 400 ─────────────────────────────────────────


class TestResolutionErrors:
    @pytest.mark.parametrize("exc", [
        OSError(64, "The specified network name is no longer available"),
        PermissionError(13, "denied"),
        ValueError("embedded null character in path"),
    ])
    def test_error_in_realpath_is_400(self, client, spawned, monkeypatch, exc):
        def boom(*a, **k):
            raise exc
        monkeypatch.setattr(files_v2.os.path, "realpath", boom)
        resp = _post(client)
        assert resp.status_code == 400, resp.text
        assert spawned == []

    def test_error_in_isfile_is_400(self, client, spawned, monkeypatch):
        def boom(*a, **k):
            raise OSError(5, "I/O error")
        monkeypatch.setattr(files_v2.os.path, "isfile", boom)
        resp = _post(client)
        assert resp.status_code == 400, resp.text
        assert spawned == []

    def test_unknown_project_is_still_404(self, client):
        resp = client.post(
            "/api/v2/projects/nope/files/open-in-browser", json={"path": "index.html"},
        )
        assert resp.status_code == 404
