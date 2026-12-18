# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""An HTML file in the side panel loads from its real place (2026-12-18).

The panel used to hand the page over as text (``<iframe srcdoc>``), so every
relative URL in it (``<img src="m/01.jpg">``, a sibling stylesheet, script,
video or font) resolved against the Orbital app's own address and failed.
``/files/page/<path>`` serves the file's raw bytes with the path in the URL
PATH, so the page's relative URLs land on its sibling files through the same
route. A worktree session's page lives under ``/sessions/<id>/files/page/``,
so the session survives relative resolution too.

Every answer carries ``Content-Security-Policy: sandbox allow-scripts``: the
document has an opaque origin wherever it is opened, and can never act as
the Orbital app. Containment is ``_resolve_path`` (realpath both sides, UNC
and device paths refused on their spelling). A phone is refused: its device
cookie is ``SameSite=Strict``, which an opaque-origin frame never sends, so
the panel keeps rendering the text there (no ``page_url`` in the envelope).
"""

import base64
import os
import sys
from unittest.mock import MagicMock
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api import local_callers as lc
from agent_os.api.routes import files_v2
from tests.unit.remote_flag import remote_client

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
PAGE = '<!doctype html><html><body><img src="m/01-ref.jpg"><p>首页</p></body></html>'
SANDBOX = "sandbox allow-scripts"


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "proj"
    (ws / "deliverables" / "m").mkdir(parents=True)
    (ws / "deliverables" / "index.html").write_text(PAGE, encoding="utf-8")
    (ws / "deliverables" / "m" / "01-ref.jpg").write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
    (ws / "deliverables" / "m" / "dot.png").write_bytes(TINY_PNG)
    (ws / "deliverables" / "style.css").write_text("body{color:red}", encoding="utf-8")
    (ws / "deliverables" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (ws / "deliverables" / "font.woff2").write_bytes(b"wOF2fake")
    (ws / "西湖 场景").mkdir()
    (ws / "西湖 场景" / "scene page.html").write_text(PAGE, encoding="utf-8")
    (ws / "西湖 场景" / "图 1.png").write_bytes(TINY_PNG)
    (ws / "gbk.html").write_bytes('<meta charset="gbk"><p>首页</p>'.encode("gb18030"))
    (ws / "notes.txt").write_text("plain", encoding="utf-8")
    return ws


def _app(workspace, agent_manager=None, guard=False):
    app = FastAPI()
    store = MagicMock()
    store.get_project.return_value = {"project_id": "p1", "workspace": str(workspace)}
    files_v2.configure(store, agent_manager=agent_manager)
    app.include_router(files_v2.router)
    if guard:
        lc.install(app, environ={})
    return app


@pytest.fixture
def client(workspace):
    return TestClient(_app(workspace))


def _page(client, path, prefix="/api/v2/projects/p1/files/page/", **kw):
    return client.get(prefix + quote(path, safe="/"), **kw)


def _sandboxed(resp):
    assert resp.headers.get("content-security-policy") == SANDBOX, resp.headers
    assert resp.headers.get("x-content-type-options") == "nosniff", resp.headers


class TestServing:
    def test_the_page_itself_is_html(self, client):
        r = _page(client, "deliverables/index.html")
        assert r.status_code == 200
        assert r.content == PAGE.encode("utf-8")
        assert r.headers["content-type"] == "text/html; charset=utf-8"
        _sandboxed(r)

    def test_a_sibling_picture_has_its_content_type(self, client):
        r = _page(client, "deliverables/m/01-ref.jpg")
        assert r.status_code == 200
        assert r.content == b"\xff\xd8\xff\xe0fakejpeg"
        assert r.headers["content-type"] == "image/jpeg"
        _sandboxed(r)
        png = _page(client, "deliverables/m/dot.png")
        assert png.headers["content-type"] == "image/png"
        assert png.content == TINY_PNG

    def test_a_relative_url_lands_on_the_sibling(self, client):
        """What the browser does with ``<img src="m/01-ref.jpg">`` on the page."""
        from urllib.parse import urljoin
        page = "http://127.0.0.1:8000/api/v2/projects/p1/files/page/deliverables/index.html?v=1"
        url = urljoin(page, "m/01-ref.jpg")
        assert url == "http://127.0.0.1:8000/api/v2/projects/p1/files/page/deliverables/m/01-ref.jpg"
        assert client.get(url.split("8000", 1)[1]).status_code == 200

    def test_non_ascii_and_spaces(self, client):
        r = _page(client, "西湖 场景/scene page.html")
        assert r.status_code == 200
        assert r.content == PAGE.encode("utf-8")
        img = _page(client, "西湖 场景/图 1.png")
        assert img.status_code == 200
        assert img.headers["content-type"] == "image/png"

    def test_a_page_that_is_not_utf8_keeps_its_own_charset(self, client):
        """The header charset beats ``<meta charset>``: a GBK page is sent
        without one so its meta decides."""
        r = _page(client, "gbk.html")
        assert r.status_code == 200
        assert r.headers["content-type"] == "text/html"
        _sandboxed(r)

    def test_scripts_and_styles_are_typed(self, client):
        assert _page(client, "deliverables/style.css").headers["content-type"].startswith("text/css")
        js = _page(client, "deliverables/app.js").headers["content-type"]
        assert js.split(";")[0] in ("text/javascript", "application/javascript")

    def test_revalidates_to_304_with_the_same_headers(self, client):
        first = _page(client, "deliverables/m/dot.png")
        etag = first.headers["etag"]
        again = _page(client, "deliverables/m/dot.png", headers={"if-none-match": etag})
        assert again.status_code == 304
        _sandboxed(again)

    def test_head_is_answered(self, client):
        r = client.head("/api/v2/projects/p1/files/page/deliverables/m/dot.png")
        assert r.status_code == 200
        _sandboxed(r)


class TestRefusals:
    def test_missing_file_is_404_and_sandboxed(self, client):
        r = _page(client, "deliverables/m/nope.jpg")
        assert r.status_code == 404
        _sandboxed(r)

    @pytest.mark.parametrize("path", ["deliverables", "deliverables/", ""])
    def test_a_folder_is_404_not_a_listing(self, client, path):
        r = client.get("/api/v2/projects/p1/files/page/" + path)
        assert r.status_code == 404
        _sandboxed(r)

    # A literal ``../`` is folded by every client (httpx and browsers alike)
    # before it is sent; the encoded spelling reaches the route as ``..``.
    @pytest.mark.parametrize("raw", [
        "%2e%2e/secret.txt",
        "deliverables%2f%2e%2e%2f%2e%2e%2fsecret.txt",
        "deliverables/%2e%2e/%2e%2e/secret.txt",
    ])
    def test_dot_dot_escape_is_refused(self, client, workspace, raw):
        (workspace.parent / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
        r = client.get("/api/v2/projects/p1/files/page/" + raw)
        assert r.status_code in (400, 404)
        assert "TOPSECRET" not in r.text
        _sandboxed(r)

    def test_absolute_path_is_refused(self, client, workspace):
        (workspace.parent / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
        r = client.get("/api/v2/projects/p1/files/page/" + str(workspace.parent / "secret.txt"))
        assert r.status_code == 400
        assert "TOPSECRET" not in r.text

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
    def test_symlink_out_of_the_workspace_is_refused(self, client, workspace):
        secret = workspace.parent / "secret.png"
        secret.write_bytes(b"TOPSECRET")
        os.symlink(secret, workspace / "deliverables" / "m" / "innocent.png")
        r = _page(client, "deliverables/m/innocent.png")
        assert r.status_code == 400
        assert b"TOPSECRET" not in r.content
        _sandboxed(r)

    def test_sibling_prefix_folder_is_refused(self, client, workspace):
        evil = workspace.parent / (workspace.name + "-evil")
        evil.mkdir()
        (evil / "x.png").write_bytes(b"TOPSECRET")
        r = client.get(f"/api/v2/projects/p1/files/page/%2e%2e/{evil.name}/x.png")
        assert r.status_code == 400
        assert b"TOPSECRET" not in r.content

    @pytest.mark.parametrize("raw", ["//host/share/x.png", "%5C%5Chost%5Cshare%5Cx.png"])
    def test_unc_path_is_refused_before_any_filesystem_call(self, client, monkeypatch, raw):
        monkeypatch.setattr(files_v2.sys, "platform", "win32")
        seen = []
        real = os.path.realpath
        monkeypatch.setattr(files_v2.os.path, "realpath", lambda p: seen.append(p) or real(p))
        r = client.get("/api/v2/projects/p1/files/page/" + raw)
        assert r.status_code == 400
        assert not any("host" in s for s in seen)
        _sandboxed(r)

    def test_unknown_project_is_404_and_sandboxed(self, workspace):
        app = FastAPI()
        store = MagicMock()
        store.get_project.return_value = None
        files_v2.configure(store)
        app.include_router(files_v2.router)
        r = TestClient(app).get("/api/v2/projects/nope/files/page/x.html")
        assert r.status_code == 404
        _sandboxed(r)

    def test_a_phone_is_refused(self, client):
        """A phone's cookie is SameSite=Strict, so the opaque frame's own
        loads would never carry it: the panel keeps the text there."""
        r = _page(remote_client(client), "deliverables/m/dot.png")
        assert r.status_code == 403
        assert r.content != TINY_PNG
        _sandboxed(r)


class TestWorktreeSession:
    @pytest.fixture
    def wt_client(self, workspace, tmp_path):
        wt = tmp_path / "wt"
        (wt / "deliverables" / "m").mkdir(parents=True)
        (wt / "deliverables" / "index.html").write_text("<p>worktree</p>", encoding="utf-8")
        (wt / "deliverables" / "m" / "only-in-wt.png").write_bytes(TINY_PNG)
        mgr = MagicMock()
        mgr.session_working_dir.side_effect = (
            lambda pid, sid: str(wt) if sid == "W" else str(workspace)
        )
        return TestClient(_app(workspace, agent_manager=mgr))

    def test_the_session_prefix_serves_the_worktree(self, wt_client):
        prefix = "/api/v2/projects/p1/sessions/W/files/page/"
        page = _page(wt_client, "deliverables/index.html", prefix=prefix)
        assert page.status_code == 200
        assert page.text == "<p>worktree</p>"
        _sandboxed(page)
        # what <img src="m/only-in-wt.png"> on that page resolves to
        img = _page(wt_client, "deliverables/m/only-in-wt.png", prefix=prefix)
        assert img.status_code == 200
        assert img.content == TINY_PNG

    def test_without_the_prefix_it_is_the_project_folder(self, wt_client):
        assert _page(wt_client, "deliverables/m/only-in-wt.png").status_code == 404
        assert _page(wt_client, "deliverables/index.html").text == PAGE

    def test_the_session_prefix_has_the_same_containment(self, wt_client, tmp_path):
        (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
        r = wt_client.get("/api/v2/projects/p1/sessions/W/files/page/%2e%2e/secret.txt")
        assert r.status_code == 400
        assert "TOPSECRET" not in r.text


class TestEnvelope:
    """``/files/content`` tells the panel where the page lives."""

    def _content(self, client, path, session=""):
        return client.get(
            f"/api/v2/projects/p1/files/content?path={quote(path)}&document_preview=1{session}"
        ).json()

    def test_html_envelope_has_a_page_url_with_the_revision(self, client):
        body = self._content(client, "西湖 场景/scene page.html")
        assert body["type"] == "html"
        assert body["page_url"] == (
            "/api/v2/projects/p1/files/page/"
            + quote("西湖 场景/scene page.html", safe="/")
            + f"?v={body['revision']}"
        )
        assert body["content"] == PAGE  # Source view and the phone still read the text

    def test_other_types_have_none(self, client):
        assert "page_url" not in self._content(client, "notes.txt")
        assert "page_url" not in self._content(client, "deliverables/m/dot.png")

    def test_a_phone_gets_no_page_url(self, client):
        body = remote_client(client).get(
            "/api/v2/projects/p1/files/content?path=deliverables/index.html&document_preview=1"
        ).json()
        assert body["type"] == "html"
        assert "page_url" not in body
        assert body["content"] == PAGE

    def test_a_worktree_session_page_url_carries_the_session(self, workspace, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        (wt / "a.html").write_text("<p>x</p>", encoding="utf-8")
        mgr = MagicMock()
        mgr.session_working_dir.side_effect = (
            lambda pid, sid: str(wt) if sid == "W 1" else str(workspace)
        )
        c = TestClient(_app(workspace, agent_manager=mgr))
        body = self._content(c, "a.html", session="&session_id=W%201")
        assert body["page_url"].startswith("/api/v2/projects/p1/sessions/W%201/files/page/a.html?v=")
        # a session without a worktree keeps the plain URL
        body = self._content(c, "deliverables/index.html", session="&session_id=other")
        assert body["page_url"].startswith("/api/v2/projects/p1/files/page/deliverables/index.html?v=")


class TestGuard:
    """What an opaque-origin page's own loads look like (measured in
    Chromium and WebKit, 2026-12-18): no-cors loads (img, css, classic
    script, video) send no Origin and ``Sec-Fetch-Site: cross-site``; a
    module script, and in Chromium a font, send ``Origin: null``. No
    Referer in Chromium. The guard lets exactly those through on this
    read-only route, and nothing more."""

    @pytest.fixture
    def gclient(self, workspace):
        return TestClient(_app(workspace, guard=True), base_url="http://127.0.0.1:8000")

    NO_CORS = {"host": "127.0.0.1:8000", "sec-fetch-site": "cross-site",
               "sec-fetch-mode": "no-cors", "sec-fetch-dest": "image"}

    def test_the_page_s_pictures_load(self, gclient):
        r = _page(gclient, "deliverables/m/dot.png", headers=self.NO_CORS)
        assert r.status_code == 200
        assert r.content == TINY_PNG
        assert "access-control-allow-origin" not in r.headers

    @pytest.mark.parametrize("dest,path", [
        ("font", "deliverables/font.woff2"),
        ("script", "deliverables/app.js"),
        ("style", "deliverables/style.css"),
    ])
    def test_module_scripts_fonts_and_crossorigin_styles_load(self, gclient, dest, path):
        r = _page(gclient, path, headers={
            "host": "127.0.0.1:8000", "origin": "null", "sec-fetch-site": "cross-site",
            "sec-fetch-mode": "cors", "sec-fetch-dest": dest})
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == "null"
        _sandboxed(r)

    @pytest.mark.parametrize("dest", ["empty", "image", "document", "iframe", ""])
    def test_a_fetch_from_the_page_cannot_read_a_file(self, gclient, dest):
        """``fetch('x.json')`` from the opaque page: Origin null, dest empty."""
        headers = {"host": "127.0.0.1:8000", "origin": "null", "sec-fetch-site": "cross-site",
                   "sec-fetch-mode": "cors"}
        if dest:
            headers["sec-fetch-dest"] = dest
        r = _page(gclient, "notes.txt", headers=headers)
        assert r.status_code == 403
        assert "plain" not in r.text
        assert "access-control-allow-origin" not in r.headers

    def test_the_page_cannot_reach_the_rest_of_the_api(self, gclient):
        """``fetch('/api/v2/projects…')`` and ``<img src="../../content?…">``."""
        for headers in (
            {"host": "127.0.0.1:8000", "origin": "null", "sec-fetch-site": "cross-site",
             "sec-fetch-mode": "cors", "sec-fetch-dest": "script"},
            self.NO_CORS,
        ):
            r = gclient.get("/api/v2/projects/p1/files/content?path=notes.txt", headers=headers)
            assert r.status_code == 403, headers
            r = gclient.get("/api/v2/projects/p1/files/download?path=notes.txt", headers=headers)
            assert r.status_code == 403, headers

    def test_a_foreign_origin_is_still_refused_on_this_route(self, gclient):
        r = _page(gclient, "deliverables/m/dot.png", headers={
            "host": "127.0.0.1:8000", "origin": "http://evil.example", "sec-fetch-dest": "image"})
        assert r.status_code == 403

    def test_a_foreign_host_is_still_refused_on_this_route(self, gclient):
        r = _page(gclient, "deliverables/m/dot.png", headers={**self.NO_CORS, "host": "evil.example:8000"})
        assert r.status_code == 403

    def test_only_get_and_head(self, gclient):
        r = gclient.post("/api/v2/projects/p1/files/page/deliverables/m/dot.png", headers=self.NO_CORS)
        assert r.status_code in (403, 405)

    def test_the_allowance_is_this_route_only(self):
        ok, _ = lc.check([(b"host", b"127.0.0.1:8000"), (b"sec-fetch-site", b"cross-site"),
                          (b"sec-fetch-mode", b"no-cors")], lc.Rules(),
                         path="/api/v2/projects/p1/files/pageX/a.png", method="GET")
        assert not ok
        ok, _ = lc.check([(b"host", b"127.0.0.1:8000"), (b"sec-fetch-site", b"cross-site"),
                          (b"sec-fetch-mode", b"no-cors")], lc.Rules(),
                         path="/api/v2/projects/p1/sessions/W/files/page/a.png", method="GET")
        assert ok
