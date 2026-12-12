# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Only this machine's own callers drive the daemon (batch 1201, 2026-12-02).

The daemon listens on loopback (and, for phone testing, the LAN) with no
login. Before this, CORS answered ``*`` and nothing looked at ``Host`` or
``Origin``: any web page the user merely visited could read the project list
and file contents, POST, and open the event WebSocket; a page whose DNS name
was re-pointed at 127.0.0.1 (DNS rebinding) did the same as "same-origin".

``agent_os/api/local_callers.py`` refuses, on every HTTP request and every
WebSocket handshake:

* a ``Host`` that is a DNS name other than localhost / ``*.localhost`` (an IP
  literal is fine: a re-pointed page's Host is always a name) unless
  ``AGENT_OS_ALLOWED_HOSTS`` or the configured relay names it;
* an ``Origin`` that is not loopback, not the request's own ``Host``, and not
  allowlisted — ``null`` included, safe methods included;
* a cross-site sub-resource load that carries no ``Origin`` (an ``<img>`` or
  ``<script>`` tag on a foreign page), told by ``Sec-Fetch-Site``.

No ``Origin`` at all (curl, the workers' MCP calls, the desktop shell's own
probes, tests) is let through.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from agent_os.api import local_callers as lc

LOCAL = "127.0.0.1:8000"
LAN = "192.168.1.23:5173"


def _app(environ=None) -> FastAPI:
    app = FastAPI()
    hits: list[str] = []
    app.state.hits = hits

    @app.get("/api/v2/projects")
    def projects():
        hits.append("GET")
        return [{"project_id": "p1"}]

    @app.post("/api/v2/projects")
    def create():
        hits.append("POST")
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        hits.append("WS")
        await websocket.accept()
        await websocket.send_json({"type": "hello"})
        await websocket.close()

    lc.install(app, environ=environ if environ is not None else {})
    return app


@pytest.fixture
def app():
    return _app()


@pytest.fixture
def client(app):
    return TestClient(app, base_url=f"http://{LOCAL}")


def _get(client, host=LOCAL, origin=None, **extra):
    headers = {"host": host, **extra}
    if origin is not None:
        headers["origin"] = origin
    return client.get("/api/v2/projects", headers=headers)


def _post(client, host=LOCAL, origin=None, **extra):
    headers = {"host": host, **extra}
    if origin is not None:
        headers["origin"] = origin
    return client.post("/api/v2/projects", headers=headers, json={})


def _preflight(client, origin, host=LOCAL, method="POST"):
    return client.options("/api/v2/projects", headers={
        "host": host, "origin": origin, "access-control-request-method": method,
        "access-control-request-headers": "content-type"})


# -- a foreign page ------------------------------------------------------------------


@pytest.mark.parametrize("origin", [
    "http://evil.example", "https://evil.example", "http://evil.example:8000", "null",
    "http://127.0.0.1.evil.example", "http://localhost.evil.example", "http://evillocalhost",
    "http://192.168.1.99:5173",            # another machine (or port) on the LAN
    "http://192.168.1.23:9999",
    "file://", "chrome-extension://abcdefgh", "ftp://127.0.0.1", "garbage", "", "http://",
])
def test_a_foreign_origin_can_neither_read_nor_write(app, client, origin):
    r = _get(client, origin=origin)
    assert r.status_code == 403, r.text
    assert "access-control-allow-origin" not in r.headers
    assert "p1" not in r.text
    r = _post(client, origin=origin)
    assert r.status_code == 403
    assert "access-control-allow-origin" not in r.headers
    assert app.state.hits == []            # refused before the route ran


@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE", "PATCH"])
def test_a_foreign_preflight_fails(client, method):
    r = _preflight(client, "http://evil.example", method=method)
    assert r.status_code == 403
    assert "access-control-allow-origin" not in r.headers
    assert "access-control-allow-methods" not in r.headers


def test_two_origin_headers_are_all_checked(client):
    r = client.get("/api/v2/projects", headers=[("host", LOCAL), ("origin", "http://127.0.0.1:5173"),
                                                ("origin", "http://evil.example")])
    assert r.status_code == 403


# -- DNS rebinding -------------------------------------------------------------------


@pytest.mark.parametrize("host", [
    "evil.example:8000", "evil.example", "rebind.attacker.net:8000", "127.0.0.1.evil.example:8000",
    "localhost.evil.example", "evillocalhost:8000", "testserver.evil.example", "2130706433:8000",
    "0x7f.1:8000", "a b", "[not-an-ip]:8000", "evil.example:8000, 127.0.0.1",
])
def test_a_request_under_a_dns_name_is_refused(app, client, host):
    """The page was loaded from the attacker's name, which now resolves to
    127.0.0.1: same-origin for the browser (no Origin on a GET), but the Host
    is still the attacker's name."""
    assert _get(client, host=host).status_code == 403
    assert _get(client, host=host, origin=f"http://{host}").status_code == 403
    assert _post(client, host=host, origin=f"http://{host}").status_code == 403
    assert app.state.hits == []


# -- this machine's own callers ---------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000", "localhost", "LOCALHOST:8000", "localhost.:8000",
                                  "app.localhost:8000", "[::1]:8000", "127.0.0.2:8414", "192.168.1.23:8000",
                                  "10.0.0.5", "[fe80::1]:8000"])
def test_no_origin_is_let_through_under_a_local_host(client, host):
    """curl, the desktop shell's probes, the workers' MCP calls, the relay
    client's own httpx call: none states an Origin."""
    assert _get(client, host=host).status_code == 200
    assert _post(client, host=host).status_code == 200


@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:8000",       # the packaged window, same origin
    "http://127.0.0.1:5173",       # Vite on loopback
    "http://localhost:5173", "http://LOCALHOST:5173", "https://localhost", "http://app.localhost:3000",
    "http://[::1]:5173", "http://127.0.0.9:1",
])
def test_a_loopback_origin_is_let_through(client, origin):
    r = _get(client, origin=origin)
    assert r.status_code == 200
    assert _post(client, origin=origin).status_code == 200


def test_a_loopback_origin_on_another_port_gets_its_cors_headers(client):
    """The dev UI talking straight to the daemon (``VITE_API_URL``): the
    browser needs ACAO naming that origin, never ``*``."""
    r = _get(client, origin="http://localhost:5173")
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert r.headers.get("access-control-expose-headers") == "X-Total-Count"
    p = _preflight(client, "http://localhost:5173")
    assert p.status_code == 200
    assert p.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in p.headers["access-control-allow-methods"]


def test_the_lan_dev_ui_is_let_through(client):
    """``vite --host 0.0.0.0`` opened by the LAN address: Vite's proxy passes
    Host unchanged, so Host and Origin are both the LAN address."""
    assert _get(client, host=LAN).status_code == 200
    assert _get(client, host=LAN, origin=f"http://{LAN}").status_code == 200
    assert _post(client, host=LAN, origin=f"http://{LAN}").status_code == 200
    assert _post(client, host="192.168.1.23", origin="http://192.168.1.23").status_code == 200      # port 80 both ways
    assert _post(client, host="192.168.1.23:80", origin="http://192.168.1.23").status_code == 200
    assert _post(client, host="192.168.1.23:443", origin="https://192.168.1.23").status_code == 200


def test_an_ip_origin_that_is_not_the_host_is_refused(client):
    assert _post(client, host=LAN, origin="http://192.168.1.23:9999").status_code == 403
    assert _post(client, host=LAN, origin="http://192.168.1.24:5173").status_code == 403
    assert _post(client, host=LOCAL, origin=f"http://{LAN}").status_code == 403


# -- sub-resource loads from a foreign page (no Origin) ------------------------


def test_a_cross_site_tag_load_is_refused(app, client):
    """``<img src="http://127.0.0.1:8000/api/…">`` on a foreign page sends no
    Origin; the browser says where it came from in Sec-Fetch-Site."""
    r = _get(client, **{"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors", "sec-fetch-dest": "image"})
    assert r.status_code == 403
    assert app.state.hits == []


@pytest.mark.parametrize("fetch", [
    {"sec-fetch-site": "same-origin", "sec-fetch-mode": "cors"},
    {"sec-fetch-site": "same-site", "sec-fetch-mode": "no-cors"},
    {"sec-fetch-site": "none", "sec-fetch-mode": "navigate"},
    # a link or a sign-in redirect that lands on the app: a navigation, whose answer no page can read
    {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"},
])
def test_other_fetches_without_an_origin_are_let_through(client, fetch):
    assert _get(client, **fetch).status_code == 200


# -- the allowlist ---------------------------------------------------------------------


def test_the_allowlist_names_more_hosts_and_origins():
    client = TestClient(_app({"AGENT_OS_ALLOWED_HOSTS": " my-pc.lan , https://ui.example.com:8443,, Other.Example "}),
                        base_url=f"http://{LOCAL}")
    assert _get(client, host="my-pc.lan:8000").status_code == 200
    assert _post(client, host="my-pc.lan:8000", origin="http://my-pc.lan:8000").status_code == 200
    r = _post(client, host=LOCAL, origin="https://ui.example.com:8443")
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "https://ui.example.com:8443"
    assert _get(client, host="other.example").status_code == 200
    # nothing else came in with it
    assert _get(client, host="evil.example").status_code == 403
    assert _post(client, host=LOCAL, origin="http://sub.my-pc.lan").status_code == 403
    assert _post(client, host=LOCAL, origin="http://ui.example.com.evil.example").status_code == 403


def test_the_old_relay_url_allowlists_nothing():
    """Spec 211: the old relay (and AGENT_OS_RELAY_URL) is gone; a phone on the
    anywhere address reaches the daemon in process, its Host checked there."""
    env = {"AGENT_OS_RELAY_URL": "https://relay.example.app"}
    assert lc.rules_from_env(env).hosts == frozenset()
    client = TestClient(_app(env), base_url=f"http://{LOCAL}")
    assert _get(client, host="relay.example.app", **{"x-via-relay": "true"}).status_code == 403


def test_a_request_through_the_anywhere_address_has_its_host_checked_already():
    from tests.unit.remote_flag import RemoteFlag
    client = TestClient(RemoteFlag(_app({})), base_url=f"http://{LOCAL}")
    host = "k7q2m4x9p1c8d3f6h5j2n7r4t0.phone.test"
    assert _get(client, host=host).status_code == 200
    assert _post(client, host=host, origin=f"https://{host}").status_code == 200
    # the Origin is still checked: a foreign page through the relay is refused
    assert _post(client, host=host, origin="https://evil.example").status_code == 403


def test_without_the_env_nothing_is_allowlisted():
    rules = lc.rules_from_env({})
    assert rules.hosts == frozenset()
    assert not lc.host_allowed("my-pc.lan:8000", rules)


def test_the_test_client_names_pass_only_under_pytest(monkeypatch):
    """Starlette's TestClient says ``Host: testserver``; httpx clients in the
    suite say ``test`` / ``t``. They pass while pytest is running a test and
    at no other time, so the suite needs no allowlist and production has no
    extra name."""
    rules = lc.rules_from_env({})
    for name in ("testserver", "test", "t"):
        assert lc.host_allowed(name, rules)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    for name in ("testserver", "test", "t", "testserver:8000"):
        assert not lc.host_allowed(name, rules)
    assert lc.host_allowed("127.0.0.1:8000", rules)


def test_a_request_with_no_host_is_no_browser(app):
    rules = lc.rules_from_env({})
    assert lc.host_allowed(None, rules) and lc.host_allowed("", rules)
    ok, _why = lc.check([], rules)
    assert ok


# -- WebSockets ------------------------------------------------------------------------


def _ws(client, **headers):
    with client.websocket_connect("/ws", headers=headers) as ws:
        return ws.receive_json()


@pytest.mark.parametrize("headers", [
    {"host": LOCAL, "origin": "http://evil.example"},
    {"host": LOCAL, "origin": "null"},
    {"host": "evil.example:8000", "origin": "http://evil.example:8000"},      # rebinding
    {"host": "evil.example:8000"},
    {"host": LAN, "origin": "http://192.168.1.23:9999"},
])
def test_a_foreign_websocket_handshake_is_refused(app, client, headers):
    with pytest.raises(WebSocketDisconnect):
        _ws(client, **headers)
    assert app.state.hits == []            # never reached the endpoint, never accepted


@pytest.mark.parametrize("headers", [
    {"host": LOCAL},                                               # a script, the relay client
    {"host": LOCAL, "origin": "http://127.0.0.1:8000"},            # the packaged window
    {"host": "localhost:5173", "origin": "http://localhost:5173"},  # through Vite's proxy
    {"host": LAN, "origin": f"http://{LAN}"},                      # the LAN dev UI
])
def test_a_local_websocket_handshake_is_accepted(client, headers):
    assert _ws(client, **headers) == {"type": "hello"}


# -- the real app ----------------------------------------------------------------------


def test_the_daemon_s_app_has_the_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "in-memory")
    monkeypatch.setenv("AGENT_OS_API_KEY", "test")
    monkeypatch.delenv("AGENT_OS_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("AGENT_OS_RELAY_URL", raising=False)
    from agent_os.api.app import create_app

    app = create_app(data_dir=str(tmp_path))
    with TestClient(app) as client:                    # Host: testserver, as the rest of the suite
        assert client.get("/api/v2/projects").status_code == 200
        ok = client.get("/api/v2/projects", headers={"host": LOCAL, "origin": "http://127.0.0.1:5173"})
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
        for headers in ({"host": LOCAL, "origin": "http://evil.example"},
                        {"host": "evil.example:8000"},
                        {"host": "evil.example:8000", "origin": "http://evil.example:8000"},
                        {"host": LOCAL, "origin": "null"}):
            r = client.get("/api/v2/projects", headers=headers)
            assert r.status_code == 403, headers
            assert "access-control-allow-origin" not in r.headers
            assert client.post("/api/v2/projects", headers=headers, json={"name": "x", "workspace": str(tmp_path)}
                               ).status_code == 403
        r = client.options("/api/v2/projects", headers={"host": LOCAL, "origin": "http://evil.example",
                                                        "access-control-request-method": "POST"})
        assert r.status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"host": LOCAL, "origin": "http://evil.example"}):
                pass
        with client.websocket_connect("/ws", headers={"host": LOCAL, "origin": "http://127.0.0.1:5173"}) as ws:
            ws.send_json({"type": "subscribe", "project_ids": []})
            assert ws.receive_json()["type"] == "subscribed"
