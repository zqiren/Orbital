# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phone pairing on home Wi-Fi: the computer decides who is paired (spec 210).

Who is who, once per request and WebSocket upgrade:

- this machine: a loopback peer (or one of this machine's own addresses) with
  no forwarding header that names anyone else, and not relayed;
- a paired phone: a valid ``orbital_device`` cookie;
- anyone else: the app's static files and the grant-redeem call only.

The test clients state their peer address explicitly: ``127.0.0.1`` is the
desktop window, ``192.168.1.50`` a phone on the Wi-Fi.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from agent_os.api import paired_phones
from agent_os.api.paired_phones import (
    COOKIE_NAME, Caller, PairingGuard, PhoneStore, classify, permits,
)
from agent_os.api.routes import pairing

COMPUTER = ("127.0.0.1", 50000)
PHONE = ("192.168.1.50", 50000)
OTHER = ("192.168.1.77", 50000)
OWN_LAN = "192.168.1.10"            # this machine's own Wi-Fi address in these tests


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = PhoneStore(tmp_path / "data" / "paired_devices.json",
                   legacy_path=tmp_path / "home" / "orbital" / "paired_devices.json")
    paired_phones.configure(s)
    monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset({OWN_LAN}))
    yield s
    paired_phones.configure(None)


class _WS:
    """A stand-in for the WebSocket manager: records global broadcasts."""

    def __init__(self):
        self.sent = []

    def broadcast_global(self, payload):
        self.sent.append(payload)


@pytest.fixture
def app(store):
    app = FastAPI(docs_url="/docs", openapi_url="/openapi.json")
    ws_mgr = _WS()
    app.state.ws_mgr = ws_mgr
    pairing.configure(None, ws_manager=ws_mgr)
    app.include_router(pairing.router)

    @app.get("/api/v2/projects")
    async def projects():
        return [{"project_id": "p1", "api_key": "sk-secret"}]

    @app.api_route("/mcp", methods=["GET", "POST"])
    async def mcp():
        return {"tools": []}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_json()
                await websocket.send_json({"echo": msg})
        except WebSocketDisconnect:
            app.state.ws_cleanup = True

    @app.get("/{full_path:path}")
    async def spa(full_path: str):
        return {"spa": full_path}

    app.add_middleware(PairingGuard)
    return app


def _client(app, peer, **kw):
    return TestClient(app, client=peer, **kw)


def _pair(app, peer=PHONE, ua="Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)"):
    """Mint a grant as the computer and redeem it from ``peer``; returns the
    phone's client (its cookie jar holds the device cookie) and the answer."""
    grant = _client(app, COMPUTER).post("/api/v2/pairing/wifi-grant").json()["grant"]
    phone = _client(app, peer, headers={"user-agent": ua})
    r = phone.post("/api/v2/pairing/redeem", json={"grant": grant})
    return phone, r


def _scope(peer="127.0.0.1", headers=(), path="/api/v2/projects", method="GET", type_="http"):
    return {"type": type_, "path": path, "method": method, "client": (peer, 1),
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers]}


# ── who is who ──────────────────────────────────────────────────────────────


class TestClassify:
    def test_loopback_with_no_forwarding_header_is_this_machine(self, store):
        assert classify(_scope("127.0.0.1"), store).kind == "computer"
        assert classify(_scope("::1"), store).kind == "computer"
        assert classify(_scope("::ffff:127.0.0.1"), store).kind == "computer"

    def test_this_machine_s_own_wifi_address_is_this_machine(self, store):
        assert classify(_scope(OWN_LAN), store).kind == "computer"

    def test_another_lan_address_is_anonymous(self, store):
        assert classify(_scope("192.168.1.50"), store).kind == "anonymous"

    def test_a_forwarding_header_naming_another_device_is_not_this_machine(self, store):
        # Vite with xfwd: the peer is loopback, the header names the phone.
        c = classify(_scope("127.0.0.1", [("X-Forwarded-For", "192.168.1.50")]), store)
        assert c.kind == "anonymous"
        # A forged "127.0.0.1" ahead of the real one appended by the proxy.
        c = classify(_scope("192.168.1.50", [("X-Forwarded-For", "127.0.0.1, 192.168.1.50")]), store)
        assert c.kind == "anonymous"
        # A forged header sent straight to the daemon from the LAN.
        assert classify(_scope("192.168.1.50", [("X-Forwarded-For", "127.0.0.1")]), store).kind == "anonymous"
        assert classify(_scope("127.0.0.1", [("Forwarded", "for=127.0.0.1")]), store).kind == "anonymous"

    def test_the_computer_through_its_own_dev_proxy_is_this_machine(self, store):
        assert classify(_scope("127.0.0.1", [("X-Forwarded-For", "127.0.0.1")]), store).kind == "computer"
        assert classify(_scope("127.0.0.1", [("X-Forwarded-For", OWN_LAN)]), store).kind == "computer"

    def test_a_relayed_request_is_never_this_machine(self, store):
        c = classify(_scope("127.0.0.1", [("X-Via-Relay", "true")]), store)
        assert c.kind == "anonymous"
        assert c.relayed

    def test_a_valid_cookie_is_a_paired_phone_with_who_and_for_what(self, store):
        grant = store.issue_grant()
        phone_id, value = store.redeem(grant, name="iPhone")
        c = classify(_scope("192.168.1.50", [("Cookie", f"a=b; {COOKIE_NAME}={value}")]), store)
        assert (c.kind, c.phone_id, c.person, c.role, c.scope) == ("phone", phone_id, "owner", "owner", "machine")
        # The relay passes the phone's own cookie through: still a phone, marked relayed.
        c = classify(_scope("127.0.0.1", [("X-Via-Relay", "true"), ("Cookie", f"{COOKIE_NAME}={value}")]), store)
        assert (c.kind, c.relayed) == ("phone", True)

    def test_a_wrong_secret_is_anonymous(self, store):
        phone_id, value = store.redeem(store.issue_grant(), name="iPhone")
        bad = f"{phone_id}.not-the-secret"
        assert classify(_scope("192.168.1.50", [("Cookie", f"{COOKIE_NAME}={bad}")]), store).kind == "anonymous"


class TestPermits:
    def _phone(self, role="owner", scope="machine"):
        return Caller(kind="phone", phone_id="ph_1", person="owner", role=role, scope=scope)

    def test_this_machine_gets_everything(self):
        c = Caller(kind="computer")
        for path in ("/api/v2/projects", "/mcp", "/docs", "/openapi.json", "/api/v2/pairing/wifi-grant"):
            assert permits(c, _scope(path=path, method="POST")) == (True, 200, "")

    def test_an_owner_phone_gets_everything_but_the_computer_only_actions(self):
        c = self._phone()
        assert permits(c, _scope(path="/api/v2/projects"))[0]
        assert permits(c, _scope(path="/ws", type_="websocket"))[0]
        for path, method in (("/api/v2/pairing/wifi-grant", "POST"), ("/api/v2/pairing/start", "POST"),
                             ("/api/v2/pairing/devices/ph_2", "DELETE"), ("/mcp", "POST"),
                             ("/docs", "GET"), ("/redoc", "GET"), ("/openapi.json", "GET")):
            assert permits(c, _scope(path=path, method=method)) == (False, 403, "computer_only"), path

    def test_the_computer_only_trees_include_their_subpaths(self):
        c = self._phone()
        for path in ("/mcp/", "/mcp/x", "/docs/oauth2-redirect", "/redoc/x"):
            assert permits(c, _scope(path=path, method="POST")) == (False, 403, "computer_only"), path

    def test_a_narrower_role_or_scope_gets_nothing_yet(self):
        assert permits(self._phone(scope="project:p1"), _scope())[0] is False
        assert permits(self._phone(role="guest"), _scope())[0] is False

    def test_anyone_else_gets_static_files_and_redeem_only(self):
        c = Caller(kind="anonymous")
        assert permits(c, _scope(path="/"))[0]
        assert permits(c, _scope(path="/assets/index-abc.js"))[0]
        assert permits(c, _scope(path="/api/v2/pairing/redeem", method="POST"))[0]
        for path, method, type_ in (("/api/v2/projects", "GET", "http"), ("/api/v2/pairing/me", "GET", "http"),
                                    ("/api/v2/pairing/devices", "GET", "http"), ("/docs", "GET", "http"),
                                    ("/openapi.json", "GET", "http"), ("/redoc", "GET", "http"),
                                    ("/mcp", "POST", "http"), ("/", "POST", "http"),
                                    ("/ws", "GET", "websocket"),
                                    ("/api/v2/agents/p1/browser/live", "GET", "websocket")):
            assert permits(c, _scope(path=path, method=method, type_=type_)) == (False, 401, "not_paired"), path


# ── the guard on a real app ─────────────────────────────────────────────────


class TestGuard:
    def test_unpaired_device_gets_nothing_but_static_files(self, app):
        other = _client(app, OTHER)
        r = other.get("/api/v2/projects")
        assert r.status_code == 401
        assert r.json() == {"detail": {"code": "not_paired"}}
        for path in ("/docs", "/openapi.json", "/redoc", "/api/v2/pairing/devices", "/api/v2/pairing/me"):
            assert other.get(path).status_code == 401, path
        assert other.post("/mcp", json={}).status_code == 401
        assert other.get("/").status_code == 200
        with pytest.raises(WebSocketDisconnect):
            with other.websocket_connect("/ws"):
                pass

    def test_path_tricks_do_not_reach_a_route(self, app):
        other = _client(app, OTHER)
        for path in ("//api/v2/projects", "/api//v2/projects", "/./api/v2/projects", "/api/v2/./projects",
                     "/%61pi/v2/projects", "/ws/", "/mcp/"):
            r = other.get(path)
            assert r.status_code == 401 or "sk-secret" not in r.text, path
            assert "sk-secret" not in r.text, path

    def test_this_machine_gets_everything(self, app):
        c = _client(app, COMPUTER)
        assert c.get("/api/v2/projects").json()[0]["api_key"] == "sk-secret"
        assert c.get("/openapi.json").status_code == 200
        assert c.post("/mcp", json={}).status_code == 200
        assert c.get("/api/v2/pairing/me").json()["caller"] == "computer"
        with c.websocket_connect("/ws") as ws:
            ws.send_json({"a": 1})
            assert ws.receive_json() == {"echo": {"a": 1}}

    def test_pair_then_fetch_then_both_kinds_of_socket(self, app, store):
        phone, r = _pair(app)
        assert r.status_code == 200
        cookie = r.headers["set-cookie"]
        assert cookie.startswith(f"{COOKIE_NAME}=")
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie
        assert f"Max-Age={400 * 24 * 3600}" in cookie
        assert "Secure" not in cookie
        me = phone.get("/api/v2/pairing/me").json()
        assert me["caller"] == "phone" and me["name"] == "iPhone"
        assert phone.get("/api/v2/projects").status_code == 200
        with phone.websocket_connect("/ws") as ws:
            ws.send_json({"b": 2})
            assert ws.receive_json() == {"echo": {"b": 2}}
        # The computer is told so its open Phone page refreshes.
        assert {"type": "pairing.changed"} in app.state.ws_mgr.sent

    def test_a_phone_cannot_pair_or_remove_phones_or_reach_mcp_or_docs(self, app):
        phone, _ = _pair(app)
        assert phone.post("/api/v2/pairing/wifi-grant").status_code == 403
        assert phone.post("/api/v2/pairing/start").status_code == 403
        devices = phone.get("/api/v2/pairing/devices").json()
        assert phone.delete(f"/api/v2/pairing/devices/{devices[0]['phone_id']}").status_code == 403
        assert phone.post("/mcp", json={}).status_code == 403
        assert phone.get("/openapi.json").status_code == 403
        assert phone.get("/docs").status_code == 403

    def test_the_cookie_is_renewed_on_use(self, app, store, monkeypatch):
        phone, _ = _pair(app)
        assert "set-cookie" not in phone.get("/api/v2/projects").headers     # just set: not due
        monkeypatch.setattr(paired_phones, "RENEW_EVERY", 0.0)
        renewed = phone.get("/api/v2/projects").headers.get("set-cookie", "")
        assert renewed.startswith(f"{COOKIE_NAME}=") and f"Max-Age={400 * 24 * 3600}" in renewed

    def test_last_used_is_recorded(self, app, store, monkeypatch):
        phone, _ = _pair(app)
        pid = store.list_public()[0]["phone_id"]
        monkeypatch.setattr(paired_phones, "LAST_SEEN_EVERY", 0.0)
        store._phones[pid]["last_seen"] = "2020-01-01T00:00:00+00:00"
        phone.get("/api/v2/projects")
        on_disk = json.loads(store.path.read_text(encoding="utf-8"))
        assert on_disk[0]["last_seen"] > "2020-01-02"


# ── grants ──────────────────────────────────────────────────────────────────


class TestGrant:
    def test_only_the_computer_creates_a_grant(self, app):
        assert _client(app, OTHER).post("/api/v2/pairing/wifi-grant").status_code == 401
        r = _client(app, COMPUTER).post("/api/v2/pairing/wifi-grant")
        assert r.status_code == 200
        body = r.json()
        assert len(body["grant"]) >= 32 and body["expires_in"] == 300 and "ip" in body

    def test_a_grant_works_once(self, app):
        grant = _client(app, COMPUTER).post("/api/v2/pairing/wifi-grant").json()["grant"]
        assert _client(app, PHONE).post("/api/v2/pairing/redeem", json={"grant": grant}).status_code == 200
        r = _client(app, OTHER).post("/api/v2/pairing/redeem", json={"grant": grant})
        assert r.status_code == 410
        assert "set-cookie" not in r.headers

    def test_a_grant_expires_after_five_minutes(self, store, monkeypatch):
        grant = store.issue_grant()
        real = time.monotonic
        monkeypatch.setattr(paired_phones.time, "monotonic", lambda: real() + 301)
        assert store.redeem(grant, name="x") is None

    def test_an_unknown_grant_is_refused(self, app):
        assert _client(app, PHONE).post("/api/v2/pairing/redeem", json={"grant": "nope"}).status_code == 410

    def test_a_grant_and_the_phone_it_makes_carry_who_and_for_what(self, store):
        phone_id, _ = store.redeem(store.issue_grant(), name="Android")
        rec = json.loads(store.path.read_text(encoding="utf-8"))[0]
        assert rec["phone_id"] == phone_id
        assert (rec["person"], rec["role"], rec["scope"]) == ("owner", "owner", "machine")
        assert rec["name"] == "Android" and rec["paired_at"] and rec["last_seen"]
        assert len(rec["secret_sha256"]) == 64
        assert "public_key" in rec and rec["public_key"] is None

    def test_an_already_paired_phone_rescanning_keeps_one_pairing(self, app, store):
        phone, _ = _pair(app)
        grant = _client(app, COMPUTER).post("/api/v2/pairing/wifi-grant").json()["grant"]
        assert phone.post("/api/v2/pairing/redeem", json={"grant": grant}).status_code == 200
        assert len(store.list_public()) == 1


# ── the list and Remove ─────────────────────────────────────────────────────


class TestDevices:
    def test_list_never_shows_the_secret(self, app):
        _pair(app)
        rows = _client(app, COMPUTER).get("/api/v2/pairing/devices").json()
        assert len(rows) == 1
        row = rows[0]
        assert row["name"] == "iPhone" and row["last_seen"] and row["open_connections"] == 0
        assert "secret_sha256" not in row

    def test_only_the_computer_removes(self, app, store):
        phone, _ = _pair(app)
        pid = store.list_public()[0]["phone_id"]
        assert phone.delete(f"/api/v2/pairing/devices/{pid}").status_code == 403
        r = _client(app, COMPUTER).delete(f"/api/v2/pairing/devices/{pid}")
        assert r.status_code == 200 and r.json()["status"] == "revoked"
        assert phone.get("/api/v2/projects").status_code == 401
        assert store.list_public() == []
        assert _client(app, COMPUTER).delete(f"/api/v2/pairing/devices/{pid}").status_code == 404

    def test_remove_closes_an_open_socket(self, app, store):
        phone, _ = _pair(app)
        pid = store.list_public()[0]["phone_id"]
        computer = _client(app, COMPUTER)
        with phone.websocket_connect("/ws") as ws:
            ws.send_json({"x": 1})
            assert ws.receive_json() == {"echo": {"x": 1}}
            assert computer.get("/api/v2/pairing/devices").json()[0]["open_connections"] == 1
            r = computer.delete(f"/api/v2/pairing/devices/{pid}")
            assert r.json()["closed_connections"] == 1
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 4401
        deadline = time.monotonic() + 2
        while not getattr(app.state, "ws_cleanup", False) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert app.state.ws_cleanup               # the route's own cleanup ran
        assert store.open_sockets(pid) == 0
        with pytest.raises(WebSocketDisconnect):
            with phone.websocket_connect("/ws"):
                pass


# ── the device file ─────────────────────────────────────────────────────────


class TestDeviceFile:
    def test_an_old_relay_file_is_read_and_left_in_place(self, tmp_path):
        legacy = tmp_path / "home" / "orbital" / "paired_devices.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text(json.dumps([{"phone_id": "ph_old", "paired_at": "2025-01-01T00:00:00Z"}]))
        s = PhoneStore(tmp_path / "data" / "paired_devices.json", legacy_path=legacy)
        rows = s.list_public()
        assert [r["phone_id"] for r in rows] == ["ph_old"]
        assert rows[0]["kind"] == "relay"
        assert json.loads(legacy.read_text()) == [{"phone_id": "ph_old", "paired_at": "2025-01-01T00:00:00Z"}]
        # an old relay row has no secret: no cookie ever matches it
        assert s.check("ph_old.anything") is None

    @pytest.mark.parametrize("content", ["", "not json", "{}", "[1, \"x\", null]", "[{\"no_id\": 1}]"])
    def test_a_damaged_file_does_not_fail(self, tmp_path, content):
        f = tmp_path / "paired_devices.json"
        f.write_text(content)
        s = PhoneStore(f)
        assert s.list_public() == []
        assert s.redeem(s.issue_grant(), name="x") is not None

    def test_an_unreadable_file_is_kept_before_the_first_overwrite(self, tmp_path):
        f = tmp_path / "paired_devices.json"
        f.write_text("{not json", encoding="utf-8")
        s = PhoneStore(f)
        s.redeem(s.issue_grant(), name="x")
        kept = list(tmp_path.glob("paired_devices.json.unreadable-*"))
        assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{not json"
        assert len(json.loads(f.read_text(encoding="utf-8"))) == 1
        s.redeem(s.issue_grant(), name="y")
        assert len(list(tmp_path.glob("paired_devices.json.unreadable-*"))) == 1

    def test_an_empty_list_is_not_damage(self, tmp_path):
        f = tmp_path / "paired_devices.json"
        f.write_text("[]", encoding="utf-8")
        s = PhoneStore(f)
        s.redeem(s.issue_grant(), name="x")
        assert list(tmp_path.glob("paired_devices.json.unreadable-*")) == []

    def test_the_previous_version_reads_the_new_file(self, store):
        """v0.27.0's ``_load_devices`` is ``json.loads`` of a list and its
        ``add_paired_device`` / revoke read ``phone_id`` from each row."""
        store.redeem(store.issue_grant(), name="iPhone")
        rows = json.loads(store.path.read_text())
        assert isinstance(rows, list)
        assert all(isinstance(r.get("phone_id"), str) and r.get("paired_at") for r in rows)

    def test_the_relay_s_pairing_notice_lands_in_the_same_list(self, store):
        pairing.add_paired_device("ph_relay")
        pairing.add_paired_device("ph_relay")
        rows = store.list_public()
        assert [(r["phone_id"], r["kind"]) for r in rows] == [("ph_relay", "relay")]


# ── the refusals and key redaction a relayed phone already had ─────────────


class TestComputerOnlyRefusals:
    """Reveal, open-in-browser, System Settings and key redaction keyed on
    "a paired phone or relayed", not only on the X-Via-Relay header."""

    def _with_guard(self, router_app, store):
        router_app.add_middleware(PairingGuard)
        phone_id, value = store.redeem(store.issue_grant(), name="iPhone")
        phone = TestClient(router_app, client=PHONE, cookies={COOKIE_NAME: value})
        return phone, TestClient(router_app, client=COMPUTER)

    def test_redaction(self, store):
        from agent_os.api.middleware import RelayRedactionMiddleware
        app = FastAPI()

        @app.get("/api/v2/x")
        async def x():
            return {"api_key": "sk-1", "n": 1}

        app.add_middleware(RelayRedactionMiddleware)
        phone, computer = self._with_guard(app, store)
        assert phone.get("/api/v2/x").json() == {"api_key": "***", "n": 1}
        assert computer.get("/api/v2/x").json() == {"api_key": "sk-1", "n": 1}

    def test_reveal_and_open_in_browser(self, store, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        from agent_os.api.routes import files_v2
        ws = tmp_path / "proj"
        ws.mkdir()
        (ws / "a.md").write_text("a", encoding="utf-8")
        (ws / "p.html").write_text("<p>", encoding="utf-8")
        spawned = []
        monkeypatch.setattr(files_v2, "_spawn_reveal", lambda *a: spawned.append(a))
        monkeypatch.setattr(files_v2, "_spawn_open_in_browser", lambda *a: spawned.append(a))
        monkeypatch.setattr(files_v2.sys, "platform", "darwin")
        mock_store = MagicMock()
        mock_store.get_project.side_effect = lambda pid: {"project_id": "p", "workspace": str(ws)}
        files_v2.configure(mock_store)
        app = FastAPI()
        app.include_router(files_v2.router)
        phone, computer = self._with_guard(app, store)
        assert phone.post("/api/v2/projects/p/files/reveal", json={"path": "a.md"}).status_code == 403
        assert phone.post("/api/v2/projects/p/files/open-in-browser", json={"path": "p.html"}).status_code == 403
        assert spawned == []
        assert computer.post("/api/v2/projects/p/files/reveal", json={"path": "a.md"}).status_code == 200
        assert computer.post("/api/v2/projects/p/files/open-in-browser", json={"path": "p.html"}).status_code == 200

    def test_sources_system_settings(self, store, monkeypatch):
        from agent_os.api.routes import sources
        opened = []
        monkeypatch.setattr(sources.subprocess, "run", lambda *a, **k: opened.append(a))
        monkeypatch.setattr(sources.sys, "platform", "darwin")
        app = FastAPI()
        app.include_router(sources.router)
        phone, _ = self._with_guard(app, store)
        r = phone.post("/api/v2/sources/open-settings")
        assert r.status_code == 403 and r.json()["detail"]["code"] == "local_only"
        assert opened == []


# ── the relay replay ────────────────────────────────────────────────────────


class TestRelayReplay:
    def test_replay_strips_forwarding_and_host_and_keeps_the_phone_cookie(self, monkeypatch, store):
        from agent_os.relay import client as relay_client
        seen = {}

        class _Resp:
            status_code = 200
            headers = {}
            text = "{}"

            def json(self):
                return {}

        class _Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def request(self, method, url, headers=None, **kw):
                seen["headers"] = dict(headers)
                return _Resp()

        monkeypatch.setattr(relay_client.httpx, "AsyncClient", lambda *a, **k: _Client())
        rc = relay_client.RelayClient("https://relay.example", "dev", "secret",
                                      daemon_base_url="http://127.0.0.1:8000")
        sent = []

        async def _send(msg):
            sent.append(msg)

        rc._send = _send
        asyncio.run(rc._tunnel_rest_request({
            "request_id": "r1", "method": "GET", "path": "/api/v2/projects",
            "headers": {"X-Forwarded-For": "127.0.0.1", "forwarded": "for=127.0.0.1",
                        "Host": "127.0.0.1:8000", "x-real-ip": "127.0.0.1",
                        "x-via-relay": "false", "Cookie": f"{COOKIE_NAME}=ph_1.s"},
        }))
        lower = {k.lower(): v for k, v in seen["headers"].items()}
        assert "x-forwarded-for" not in lower and "forwarded" not in lower
        assert "host" not in lower and "x-real-ip" not in lower
        assert lower["x-via-relay"] == "true"
        assert [k for k in seen["headers"] if k.lower() == "x-via-relay"] == ["X-Via-Relay"]
        assert lower["cookie"] == f"{COOKIE_NAME}=ph_1.s"
        # What it replays is relayed, never this machine: a phone only with a
        # cookie this computer issued, anonymous otherwise.
        c = classify(_scope("127.0.0.1", list(seen["headers"].items())), store)
        assert (c.kind, c.relayed) == ("anonymous", True)


# ── the Wi-Fi address ───────────────────────────────────────────────────────


class TestWifiAddress:
    def _net(self, monkeypatch, addrs, flags, default_iface):
        import socket
        from types import SimpleNamespace
        from agent_os.api.routes import agents_v2
        psutil = pytest.importorskip("psutil")
        monkeypatch.setattr(psutil, "net_if_addrs", lambda: {
            name: [SimpleNamespace(family=socket.AF_INET, address=ip)] for name, ip in addrs.items()})
        monkeypatch.setattr(psutil, "net_if_stats", lambda: {
            name: SimpleNamespace(isup=True, flags=flags.get(name, "up,broadcast,running")) for name in addrs})
        monkeypatch.setattr(agents_v2, "_default_route_interface", lambda: default_iface)
        monkeypatch.setattr(agents_v2, "_udp_route_ip", lambda: None)
        return agents_v2._get_lan_ip

    def test_the_default_route_interface_wins_over_a_proxy_tunnel(self, monkeypatch):
        get = self._net(monkeypatch,
                        {"lo0": "127.0.0.1", "utun6": "192.168.255.10", "en0": "10.64.33.105"},
                        {"utun6": "up,pointopoint,running", "lo0": "up,loopback,running"}, "en0")
        assert get() == "10.64.33.105"

    def test_a_point_to_point_interface_is_never_picked(self, monkeypatch):
        get = self._net(monkeypatch,
                        {"utun6": "192.168.255.10", "en0": "10.64.33.105"},
                        {"utun6": "up,pointopoint,running"}, "utun6")
        assert get() == "10.64.33.105"

    def test_a_tunnel_by_name_is_skipped_where_flags_are_missing(self, monkeypatch):
        get = self._net(monkeypatch, {"utun3": "192.168.255.10", "Wi-Fi": "10.0.0.8"}, {"utun3": ""}, None)
        assert get() == "10.0.0.8"

    def test_no_default_route_falls_back_to_a_private_lan_address(self, monkeypatch):
        get = self._net(monkeypatch, {"en0": "192.168.1.10", "en5": "10.8.0.2"}, {}, None)
        assert get() == "192.168.1.10"


# ── the daemon's own app ────────────────────────────────────────────────────


class TestTheDaemonsApp:
    @pytest.fixture
    def real(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "in-memory")
        monkeypatch.setenv("AGENT_OS_API_KEY", "test")
        monkeypatch.delenv("AGENT_OS_ALLOWED_HOSTS", raising=False)
        monkeypatch.delenv("AGENT_OS_RELAY_URL", raising=False)
        spa = tmp_path / "spa"
        (spa / "assets").mkdir(parents=True)
        (spa / "index.html").write_text("<html><head></head><body>app</body></html>", encoding="utf-8")
        (spa / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
        monkeypatch.setenv("AGENT_OS_SPA_DIR", str(spa))
        monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset({OWN_LAN}))
        from agent_os.api.app import create_app
        app = create_app(data_dir=str(tmp_path / "data"))
        yield app, tmp_path
        paired_phones.configure(None)

    def test_an_unpaired_device_gets_only_the_app_files(self, real):
        app, _ = real
        other = TestClient(app, client=OTHER)          # no lifespan: nothing here needs startup
        for path in ("/api/v2/projects", "/api/v2/settings", "/docs", "/redoc", "/openapi.json",
                     "/api/v2/pairing/devices", "/api/v2/network/lan-url"):
            r = other.get(path)
            assert r.status_code == 401, path
            assert r.json() == {"detail": {"code": "not_paired"}}, path
        assert other.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                          headers={"accept": "application/json, text/event-stream"}).status_code == 401
        assert other.post("/api/v2/pairing/wifi-grant").status_code == 401
        for path in ("/ws", "/api/v2/agents/p1/browser/live"):
            with pytest.raises(WebSocketDisconnect):
                with other.websocket_connect(path):
                    pass
        for path in ("//api/v2/projects", "/api//v2/projects", "/%61pi/v2/projects", "//openapi.json",
                     "//docs", "/mcp/", "/API/v2/projects"):
            r = other.get(path)
            assert r.status_code in (401, 404) or "project_id" not in r.text, path
            assert '"openapi"' not in r.text and "swagger" not in r.text.lower(), path
        index = other.get("/")
        assert index.status_code == 200 and "app" in index.text
        assert other.get("/assets/app.js").status_code == 200

    def test_this_computer_on_loopback_and_on_its_own_wifi_address(self, real):
        app, _ = real
        for peer in (COMPUTER, (OWN_LAN, 50000)):
            c = TestClient(app, client=peer)
            assert c.get("/api/v2/projects").status_code == 200
            assert c.get("/openapi.json").status_code == 200
            assert c.get("/api/v2/pairing/me").json() == {"caller": "computer"}
            with c.websocket_connect("/ws") as ws:
                ws.send_json({"type": "subscribe", "project_ids": []})
                assert ws.receive_json()["type"] == "subscribed"

    def test_pair_fetch_stream_and_remove_on_the_real_app(self, real):
        app, tmp_path = real
        computer = TestClient(app, client=COMPUTER)
        phone = TestClient(app, client=PHONE, headers={"user-agent": "Android"})
        grant = computer.post("/api/v2/pairing/wifi-grant").json()["grant"]
        assert phone.post("/api/v2/pairing/redeem", json={"grant": grant}).status_code == 200
        assert phone.get("/api/v2/projects").status_code == 200
        assert phone.get("/openapi.json").status_code == 403
        assert (tmp_path / "data" / "paired_devices.json").is_file()
        pid = computer.get("/api/v2/pairing/devices").json()[0]["phone_id"]
        with phone.websocket_connect("/ws") as ws:
            ws.send_json({"type": "subscribe", "project_ids": []})
            assert ws.receive_json()["type"] == "subscribed"
            assert computer.delete(f"/api/v2/pairing/devices/{pid}").json()["closed_connections"] == 1
            with pytest.raises(WebSocketDisconnect) as exc:
                while True:
                    ws.receive_json()
            assert exc.value.code == 4401
        assert phone.get("/api/v2/projects").status_code == 401
