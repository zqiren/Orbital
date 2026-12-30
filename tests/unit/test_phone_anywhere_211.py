# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reach this Mac from anywhere (spec 211): the machine side.

- the machine identity and its address (shared test vector with the relay);
- the TLS endpoint: every request through it is remote (needs a device
  cookie, never "this machine"), a foreign Host is a 421;
- the byte pipe: framing, signed-challenge sign-in, per-stream credit;
- the anywhere grants and the move-over from Wi-Fi;
- a failed turn-on never falls back to anything readable;
- live view frame cap and pause for callers through the relay;
- gzip + long cache for the app's static files, and the page flags.

The switch is gone (spec 240): asking for a code is what turns access on. The
lifecycle of that rule is in ``test_phone_no_switch_240.py``.
"""

from __future__ import annotations

import asyncio
import datetime
import gzip
import json
import os
import ssl
import stat

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import NameOID
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from agent_os.api import paired_phones
from agent_os.api.paired_phones import COOKIE_NAME, PhoneStore
from agent_os.api.routes import pairing, phone_anywhere
from agent_os.relay import client as pipe_mod
from agent_os.relay import identity as identity_mod
from agent_os.relay.acme import dns01_txt, renew_after, thumbprint, jwk_of
from agent_os.relay.endpoint import RemoteApp, TlsEndpoint
from tests.unit.remote_flag import RemoteFlag

SEED = bytes(range(32))
VECTOR_ID = "srouskzyefomx67xd64s7je7cm"     # same vector in relay/tests/helpers.ts
ZONE = "phone.test"
HOST = f"{VECTOR_ID}.{ZONE}"
COMPUTER = ("127.0.0.1", 50000)
PHONE = ("192.168.1.50", 50000)


# ── identity ────────────────────────────────────────────────────────────────


class TestIdentity:
    def test_address_id_matches_the_relay_s_derivation(self):
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        assert ident.id == VECTOR_ID
        assert ident.public_b64 == "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg"
        assert ident.host(ZONE) == HOST

    def test_the_signature_is_over_relay_and_nonce(self):
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        sig = ident.sign_challenge("relay.phone.test", "n1")
        import base64
        raw = base64.urlsafe_b64decode(sig + "==")
        pub = ed25519.Ed25519PublicKey.from_public_bytes(ident.public_raw)
        pub.verify(raw, b"orbital-relay-v1\nrelay.phone.test\nn1")
        with pytest.raises(Exception):
            pub.verify(raw, b"orbital-relay-v1\nrelay.phone.test\nn2")

    def test_made_once_kept_in_the_data_folder_readable_only_by_this_user(self, tmp_path):
        a = identity_mod.load_or_create(tmp_path / "pa")
        b = identity_mod.load_or_create(tmp_path / "pa")
        assert a.id == b.id
        if os.name != "nt":     # Windows has no owner-only mode bits; the user profile's ACL applies
            mode = stat.S_IMODE(os.stat(tmp_path / "pa" / identity_mod.KEY_FILE).st_mode)
            assert mode == 0o600
        assert identity_mod.load(tmp_path / "none") is None


# ── certificates for tests ───────────────────────────────────────────────────


def _make_cert(folder, host, issuer_name="Test CA"):
    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer_name)])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(1)
          .not_valid_before(now - datetime.timedelta(minutes=1)).not_valid_after(now + datetime.timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                       content_commitment=False, key_encipherment=False,
                                       data_encipherment=False, key_agreement=False,
                                       encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
            .issuer_name(ca_name).public_key(key.public_key()).serial_number(2)
            .not_valid_before(now - datetime.timedelta(minutes=1)).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cert.pem").write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    (folder / "key.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                                       serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption()))
    (folder / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    return folder / "cert.pem", folder / "key.pem", folder / "ca.pem"


# ── the app the endpoint serves ─────────────────────────────────────────────


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = PhoneStore(tmp_path / "data" / "paired_devices.json")
    paired_phones.configure(s)
    monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset())
    yield s
    paired_phones.configure(None)
    phone_anywhere.configure(None)


class FakeManager:
    """What the routes read from ``AnywhereManager``. Asking for a code turns
    it on, unless ``fails`` names why it cannot."""

    def __init__(self, state="on", relay_connected=True, fails=None):
        self.state = state
        self.available = True
        self.host = HOST
        self.address = f"https://{HOST}"
        self.relay_connected = relay_connected
        self.fails = fails
        self.checks = 0

    def snapshot(self):
        return {"available": True, "state": self.state, "host": self.host, "address": self.address,
                "relay_connected": self.relay_connected}

    async def serve_code(self, issue):
        from agent_os.relay.anywhere import AnywhereFailed
        if self.fails:
            raise AnywhereFailed(self.fails, "test")
        self.state = "on"
        return issue()

    async def check(self):
        self.checks += 1


def _app():
    app = FastAPI()
    pairing.configure(ws_manager=None)
    app.include_router(pairing.router)
    app.include_router(phone_anywhere.router)

    @app.get("/api/v2/projects")
    async def projects():
        return [{"project_id": "p1"}]

    app.add_middleware(paired_phones.PairingGuard)
    return app


# ── the TLS endpoint, end to end in process ─────────────────────────────────


async def _tls_request(endpoint, ca_file, raw_request: bytes, server_name=HOST) -> bytes:
    """Open an endpoint connection and speak TLS to it as a phone would,
    bridging the relay side through a second socket pair."""
    import socket
    reader, writer, handshake = await endpoint.open()
    a, b = socket.socketpair()
    br, bw = await asyncio.open_connection(sock=a)

    async def pump(r, w):
        try:
            while data := await r.read(65536):
                w.write(data)
                await w.drain()
        except Exception:
            pass
        finally:
            w.close()

    tasks = [asyncio.ensure_future(pump(reader, bw)), asyncio.ensure_future(pump(br, writer))]
    ctx = ssl.create_default_context(cafile=str(ca_file))
    pr, pw = await asyncio.open_connection(sock=b, ssl=ctx, server_hostname=server_name)
    pw.write(raw_request)
    await pw.drain()
    data = await asyncio.wait_for(pr.read(65536), 5)
    pw.close()
    for t in tasks:
        t.cancel()
    handshake.cancel()
    return data


class TestTlsEndpoint:
    @pytest.mark.asyncio
    async def test_every_request_is_remote_and_needs_a_device_cookie(self, store, tmp_path):
        cert, key, ca = _make_cert(tmp_path / "c", HOST)
        endpoint = TlsEndpoint(_app(), lambda: HOST)
        endpoint.set_certificate(str(cert), str(key), HOST)
        # In process the peer is a socket pair: it would look local. It is not.
        out = await _tls_request(endpoint, ca, f"GET /api/v2/pairing/me HTTP/1.1\r\nHost: {HOST}\r\nConnection: close\r\n\r\n".encode())
        assert out.startswith(b"HTTP/1.1 401"), out[:200]
        assert b"not_paired" in out
        # With a cookie this computer issued for the anywhere address: a phone.
        _, value = store.redeem(store.issue_grant(kind="anywhere"), name="iPhone", kind="anywhere")
        out = await _tls_request(endpoint, ca, (
            f"GET /api/v2/pairing/me HTTP/1.1\r\nHost: {HOST}\r\nCookie: {COOKIE_NAME}={value}\r\n"
            "Connection: close\r\n\r\n").encode())
        assert out.startswith(b"HTTP/1.1 200"), out[:200]
        body = json.loads(out.split(b"\r\n\r\n", 1)[1])
        assert body["caller"] == "phone" and body["via"] == "anywhere"

    @pytest.mark.asyncio
    async def test_a_foreign_host_is_421(self, store, tmp_path):
        cert, key, ca = _make_cert(tmp_path / "c", HOST)
        endpoint = TlsEndpoint(_app(), lambda: HOST)
        endpoint.set_certificate(str(cert), str(key), HOST)
        out = await _tls_request(endpoint, ca, b"GET /api/v2/projects HTTP/1.1\r\nHost: other.phone.test\r\nConnection: close\r\n\r\n")
        assert out.startswith(b"HTTP/1.1 421"), out[:200]

    @pytest.mark.asyncio
    async def test_another_server_name_is_refused_in_the_handshake(self, store, tmp_path):
        cert, key, ca = _make_cert(tmp_path / "c", HOST)
        endpoint = TlsEndpoint(_app(), lambda: HOST)
        endpoint.set_certificate(str(cert), str(key), HOST)
        with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
            await _tls_request(endpoint, ca, b"GET / HTTP/1.1\r\n\r\n", server_name="other.phone.test")

    @pytest.mark.asyncio
    async def test_no_certificate_no_connection(self):
        endpoint = TlsEndpoint(_app(), lambda: HOST)
        assert await endpoint.open() is None


class TestRemoteApp:
    def test_marks_remote_and_refuses_a_foreign_host(self, store):
        seen = {}

        async def inner(scope, receive, send):
            seen.update(scope)
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        c = TestClient(RemoteApp(inner, lambda: HOST))
        assert c.get("/", headers={"host": "evil.test"}).status_code == 421
        assert c.get("/", headers={"host": f"{HOST}:443"}).status_code == 204
        assert seen["orbital.remote"] is True and seen["client"] == ("relay", 0)
        # off: nothing is served
        assert TestClient(RemoteApp(inner, lambda: None)).get("/", headers={"host": HOST}).status_code == 421


# ── grants and the move-over ────────────────────────────────────────────────


class TestAnywhereGrants:
    def test_asking_for_a_code_turns_it_on_and_is_computer_only(self, store):
        app = _app()
        computer = TestClient(app, client=COMPUTER)
        # a build with no relay configured
        r = computer.post("/api/v2/phone/anywhere/grant")
        assert r.status_code == 409
        assert r.json() == {"detail": {"code": "anywhere_failed", "reason": "not_configured"}}
        mgr = FakeManager("off")
        phone_anywhere.configure(mgr)
        r = computer.post("/api/v2/phone/anywhere/grant").json()
        assert mgr.state == "on"
        assert r["url"] == f"https://{HOST}/#pair={r['grant']}" and r["expires_in"] == 300
        assert store.take_grant(r["grant"], "anywhere") is not None
        # it could not be turned on: the reason, and no code
        phone_anywhere.configure(FakeManager("off", fails="relay_unreachable"))
        r = computer.post("/api/v2/phone/anywhere/grant")
        assert r.status_code == 409
        assert r.json() == {"detail": {"code": "anywhere_failed", "reason": "relay_unreachable"}}
        assert store.anywhere_code_wait() is None
        # a paired phone, on Wi-Fi or through the relay, cannot ask for one
        mgr = FakeManager("off")
        phone_anywhere.configure(mgr)
        _, value = store.redeem(store.issue_grant(), name="x")
        phone = TestClient(app, client=PHONE, cookies={COOKIE_NAME: value})
        r = phone.post("/api/v2/phone/anywhere/grant")
        assert r.status_code == 403 and r.json()["detail"]["code"] == "computer_only"
        _, value = store.redeem(store.issue_grant(kind="anywhere"), name="y", kind="anywhere")
        relayed = TestClient(RemoteFlag(app), client=PHONE, base_url=f"https://{HOST}",
                             cookies={COOKIE_NAME: value})
        assert relayed.get("/api/v2/pairing/me").json()["via"] == "anywhere"
        r = relayed.post("/api/v2/phone/anywhere/grant")
        assert r.status_code == 403 and r.json()["detail"]["code"] == "computer_only"
        # nor can a device on the Wi-Fi that is not paired, or anyone at the relay address
        for stranger in (TestClient(app, client=PHONE),
                         TestClient(RemoteFlag(app), client=COMPUTER, base_url=f"https://{HOST}")):
            r = stranger.post("/api/v2/phone/anywhere/grant")
            assert r.status_code == 401 and r.json()["detail"]["code"] == "not_paired"
        assert mgr.state == "off" and store.anywhere_code_wait() is None

    def test_an_anywhere_grant_redeems_only_through_the_anywhere_address(self, store):
        app = _app()
        phone_anywhere.configure(FakeManager("on"))
        computer = TestClient(app, client=COMPUTER)
        grant = computer.post("/api/v2/phone/anywhere/grant").json()["grant"]
        wifi_phone = TestClient(app, client=PHONE)
        r = wifi_phone.post("/api/v2/pairing/redeem", json={"grant": grant})
        assert r.status_code == 409 and r.json()["detail"]["code"] == "grant_wrong_address"
        remote = TestClient(RemoteFlag(app), client=PHONE, base_url=f"https://{HOST}",
                            headers={"user-agent": "iPhone"})
        r = remote.post("/api/v2/pairing/redeem", json={"grant": grant})   # not used up by the 409
        assert r.status_code == 200
        assert "Secure" in r.headers["set-cookie"]
        assert remote.get("/api/v2/pairing/me").json()["via"] == "anywhere"
        assert [(d["kind"], d["name"]) for d in store.list_public()] == [("anywhere", "iPhone")]
        # and a Wi-Fi grant is not redeemable through the relay
        wifi_grant = computer.post("/api/v2/pairing/wifi-grant").json()["grant"]
        fresh = TestClient(RemoteFlag(app), client=PHONE, base_url=f"https://{HOST}")
        assert fresh.post("/api/v2/pairing/redeem", json={"grant": wifi_grant}).status_code == 409

    def test_a_wifi_phone_moves_over_with_one_tap(self, store):
        app = _app()
        phone_anywhere.configure(FakeManager("on"))
        computer = TestClient(app, client=COMPUTER)
        wifi = TestClient(app, client=PHONE, headers={"user-agent": "Android"})
        grant = computer.post("/api/v2/pairing/wifi-grant").json()["grant"]
        assert wifi.post("/api/v2/pairing/redeem", json={"grant": grant}).status_code == 200
        old_id = store.list_public()[0]["phone_id"]
        assert computer.post("/api/v2/phone/anywhere/move").json()["detail"]["code"] == "phone_only"
        # the move never turns access on, and needs the tunnel connected
        phone_anywhere.configure(FakeManager("off"))
        assert wifi.post("/api/v2/phone/anywhere/move").json() == {"detail": {"code": "anywhere_off"}}
        phone_anywhere.configure(FakeManager("on", relay_connected=False))
        r = wifi.post("/api/v2/phone/anywhere/move")
        assert r.status_code == 409
        assert r.json() == {"detail": {"code": "anywhere_failed", "reason": "relay_unreachable"}}
        mgr = FakeManager("on")
        phone_anywhere.configure(mgr)
        r = wifi.post("/api/v2/phone/anywhere/move")
        assert r.status_code == 200 and mgr.checks == 1
        url = r.json()["url"]
        assert url.startswith(f"https://{HOST}/#pair=")
        moved = TestClient(RemoteFlag(app), client=PHONE, base_url=f"https://{HOST}",
                           headers={"user-agent": "Mozilla"})
        assert moved.post("/api/v2/pairing/redeem", json={"grant": url.split("#pair=")[1]}).status_code == 200
        rows = store.list_public()
        assert len(rows) == 1 and rows[0]["kind"] == "anywhere" and rows[0]["name"] == "Android"
        assert rows[0]["phone_id"] != old_id
        assert wifi.get("/api/v2/projects").status_code == 401      # the Wi-Fi login ended
        assert moved.post("/api/v2/phone/anywhere/move").json()["detail"]["code"] == "already_anywhere"

    def test_the_switch_route_is_gone_and_the_state_stays_readable(self, store):
        app = _app()
        computer = TestClient(app, client=COMPUTER)
        snap = computer.get("/api/v2/phone/anywhere").json()
        assert (snap["available"], snap["state"], snap["reason"]) == (False, "off", "not_configured")
        mgr = FakeManager("off")
        phone_anywhere.configure(mgr)
        assert computer.post("/api/v2/phone/anywhere", json={"enabled": True}).status_code == 405
        assert mgr.state == "off"
        _, value = store.redeem(store.issue_grant(), name="x")
        phone = TestClient(app, client=PHONE, cookies={COOKIE_NAME: value})
        assert phone.get("/api/v2/phone/anywhere").status_code == 200
        assert phone.post("/api/v2/phone/anywhere", json={"enabled": True}).status_code == 405

    def test_the_phone_page_hears_of_a_change_even_when_the_rule_check_fails(self, store):
        class Events:
            sent = []

            def broadcast_global(self, event):
                self.sent.append(event["type"])

        class Broken(FakeManager):
            async def check(self):
                raise RuntimeError("boom")

        app = _app()
        events = Events()
        pairing.configure(ws_manager=events)
        phone_anywhere.configure(Broken("on"))
        computer = TestClient(app, client=COMPUTER, raise_server_exceptions=False)
        grant = computer.post("/api/v2/phone/anywhere/grant").json()["grant"]
        remote = TestClient(RemoteFlag(app), client=PHONE, base_url=f"https://{HOST}",
                            raise_server_exceptions=False)
        assert remote.post("/api/v2/pairing/redeem", json={"grant": grant}).status_code == 500
        assert events.sent == ["pairing.changed"]
        phone_id = store.list_public()[0]["phone_id"]
        assert computer.delete(f"/api/v2/pairing/devices/{phone_id}").status_code == 500
        assert events.sent == ["pairing.changed"] * 2 and store.list_public() == []
        pairing.configure(ws_manager=None)

    def test_pairing_and_removing_a_phone_have_the_rule_checked(self, store):
        app = _app()
        mgr = FakeManager("on")
        phone_anywhere.configure(mgr)
        computer = TestClient(app, client=COMPUTER)
        grant = computer.post("/api/v2/phone/anywhere/grant").json()["grant"]
        remote = TestClient(RemoteFlag(app), client=PHONE, base_url=f"https://{HOST}")
        assert remote.post("/api/v2/pairing/redeem", json={"grant": grant}).status_code == 200
        assert mgr.checks == 1
        phone_id = store.list_public()[0]["phone_id"]
        assert computer.delete(f"/api/v2/pairing/devices/{phone_id}").status_code == 200
        assert mgr.checks == 2
        assert computer.delete("/api/v2/pairing/devices/ph_nobody").status_code == 404
        assert mgr.checks == 2


# ── the pipe ────────────────────────────────────────────────────────────────


class FakeWS:
    def __init__(self, incoming=()):
        self.sent: list = []
        self._in = asyncio.Queue()
        for m in incoming:
            self._in.put_nowait(m)

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        return await self._in.get()

    def push(self, m):
        self._in.put_nowait(m)


class PairEndpoint:
    """``open()`` hands out one end of a socket pair; the test holds the other."""

    def __init__(self):
        self.peers: list = []

    async def open(self):
        import socket
        a, b = socket.socketpair()
        r, w = await asyncio.open_connection(sock=a)
        pr, pw = await asyncio.open_connection(sock=b)
        self.peers.append((pr, pw))
        return r, w, asyncio.ensure_future(asyncio.sleep(0))


def _frames(ws, t=None, sid=None):
    out = []
    for m in ws.sent:
        if isinstance(m, bytes) and (t is None or m[0] == t) and (sid is None or int.from_bytes(m[1:5], "big") == sid):
            out.append(m)
    return out


async def _until(cond, timeout=3.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "timed out"
        await asyncio.sleep(0.005)


class TestPipe:
    @pytest.mark.asyncio
    async def test_sign_in_answers_the_challenge_and_checks_the_address(self):
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        pipe = pipe_mod.RelayPipe("relay.phone.test", ident, PairEndpoint())
        ws = FakeWS([json.dumps({"type": "challenge", "nonce": "abc", "relay": "relay.phone.test"}),
                     json.dumps({"type": "ready", "id": ident.id})])
        await pipe._handshake(ws)
        hello = json.loads(ws.sent[0])
        assert hello["public_key"] == ident.public_b64
        assert hello["signature"] == ident.sign_challenge("relay.phone.test", "abc")
        # a relay that names another address, or challenges for another relay, is refused
        ws = FakeWS([json.dumps({"type": "challenge", "nonce": "abc", "relay": "relay.phone.test"}),
                     json.dumps({"type": "ready", "id": "x" * 26})])
        with pytest.raises(pipe_mod.RelayRefused):
            await pipe._handshake(ws)
        ws = FakeWS([json.dumps({"type": "challenge", "nonce": "abc", "relay": "evil.test"})])
        with pytest.raises(pipe_mod.RelayRefused):
            await pipe._handshake(ws)

    @pytest.mark.asyncio
    async def test_framing_and_credit_both_ways(self):
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        ep = PairEndpoint()
        pipe = pipe_mod.RelayPipe("relay.phone.test", ident, ep)
        ws = FakeWS()
        pipe._ws = ws
        pipe._on_frame(pipe_mod.frame(pipe_mod.OPEN, 7))
        await _until(lambda: ep.peers)
        pr, pw = ep.peers[0]
        # relay -> endpoint: bytes arrive in order; credit is granted back once handed on
        chunk = os.urandom(pipe_mod.MAX_DATA)
        for _ in range(4):
            pipe._on_frame(pipe_mod.frame(pipe_mod.DATA, 7, chunk))
        got = await asyncio.wait_for(pr.readexactly(4 * len(chunk)), 3)
        assert got == chunk * 4
        await _until(lambda: _frames(ws, pipe_mod.WINDOW_T, 7))
        assert int.from_bytes(_frames(ws, pipe_mod.WINDOW_T, 7)[0][5:], "big") == 4 * len(chunk)
        # endpoint -> relay: never more than WINDOW without credit, frames <= MAX_DATA
        pw.write(os.urandom(3 * pipe_mod.WINDOW))
        await _until(lambda: sum(len(f) - 5 for f in _frames(ws, pipe_mod.DATA, 7)) >= pipe_mod.WINDOW)
        await asyncio.sleep(0.1)
        data = _frames(ws, pipe_mod.DATA, 7)
        assert sum(len(f) - 5 for f in data) == pipe_mod.WINDOW
        assert max(len(f) - 5 for f in data) <= pipe_mod.MAX_DATA
        pipe._on_frame(pipe_mod.window_frame(7, pipe_mod.WINDOW))
        await _until(lambda: sum(len(f) - 5 for f in _frames(ws, pipe_mod.DATA, 7)) >= 2 * pipe_mod.WINDOW)
        # the relay closes the stream: the endpoint connection ends
        pipe._on_frame(pipe_mod.frame(pipe_mod.END, 7))
        assert pipe.open_streams == 0

    @pytest.mark.asyncio
    async def test_a_relay_ignoring_credit_loses_that_stream_only(self):
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        ep = PairEndpoint()
        pipe = pipe_mod.RelayPipe("relay.phone.test", ident, ep)
        ws = FakeWS()
        pipe._ws = ws
        pipe._on_frame(pipe_mod.frame(pipe_mod.OPEN, 1))
        pipe._on_frame(pipe_mod.frame(pipe_mod.OPEN, 2))
        await _until(lambda: len(ep.peers) == 2)
        big = b"x" * pipe_mod.MAX_DATA
        for _ in range(2 * pipe_mod.WINDOW // pipe_mod.MAX_DATA + 2):
            pipe._on_frame(pipe_mod.frame(pipe_mod.DATA, 1, big))
        assert 1 not in pipe._streams and 2 in pipe._streams
        await _until(lambda: _frames(ws, pipe_mod.END, 1))


class TestGivingUpOnADeadRelay:
    """Connect a phone waited the full 25 s on a relay that refused every
    connection at once (seen by the owner, 2026-12-30)."""

    @staticmethod
    def _pipe(port):
        return pipe_mod.RelayPipe("relay.phone.test", identity_mod.MachineIdentity.from_seed(SEED),
                                  PairEndpoint(), relay_port=port, connect_addr=("127.0.0.1", port))

    @staticmethod
    def _dead_port():
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    @pytest.mark.asyncio
    async def test_two_refused_connections_end_the_wait(self):
        pipe = self._pipe(self._dead_port())
        loop = asyncio.get_running_loop()
        pipe.start()
        try:
            began = loop.time()
            assert await pipe.wait_connected(25.0, give_up=True) is False
            assert 0.5 < loop.time() - began < 12      # a second try, then no more waiting; Windows takes ~2 s to report each refused connection
            assert pipe.last_error
        finally:
            await pipe.stop()

    @pytest.mark.asyncio
    async def test_a_wait_during_a_long_backoff_tries_now(self):
        # A paired phone keeps the tunnel retrying, up to 30 s apart.
        pipe = self._pipe(self._dead_port())
        pipe._backoff = 30.0
        loop = asyncio.get_running_loop()
        pipe.start()
        try:
            await _until(lambda: pipe.last_error is not None)
            began = loop.time()
            assert await pipe.wait_connected(25.0, give_up=True) is False
            assert loop.time() - began < 12
        finally:
            await pipe.stop()

    @pytest.mark.asyncio
    async def test_a_connection_that_hangs_gets_the_whole_timeout(self):
        async def silent(reader, writer):
            await asyncio.sleep(30)                    # accepts, never answers

        server = await asyncio.start_server(silent, "127.0.0.1", 0)
        pipe = self._pipe(server.sockets[0].getsockname()[1])
        loop = asyncio.get_running_loop()
        pipe.start()
        try:
            began = loop.time()
            assert await pipe.wait_connected(2.0, give_up=True) is False
            assert loop.time() - began >= 1.9
        finally:
            await pipe.stop()
            server.close()

    @pytest.mark.asyncio
    async def test_one_failure_then_a_connection_is_a_connection(self, monkeypatch):
        pipe = self._pipe(1)
        async def runs():                              # what _run reports, without a network
            pipe._attempt_failed()
            await asyncio.sleep(0.01)
            pipe._set_ready(True)
        asyncio.ensure_future(runs())
        assert await pipe.wait_connected(5.0, give_up=True) is True

    @pytest.mark.asyncio
    async def test_without_give_up_refused_connections_are_waited_out(self):
        # A certificate request in progress and a renewal keep the long wait.
        pipe = self._pipe(self._dead_port())
        loop = asyncio.get_running_loop()
        pipe.start()
        try:
            began = loop.time()
            assert await pipe.wait_connected(3.0) is False
            assert loop.time() - began >= 2.9
        finally:
            await pipe.stop()


class TestPipeAgainstARealSocket:
    """Found in the merged integrated run (2026-12-13): every clean close of
    the tunnel logged ``AttributeError: 'ClientConnection' object has no
    attribute 'close_rcvd'`` (websockets >= 13 asyncio API) instead of the
    relay's close code, and a send on a closed tunnel escaped a stream task
    ("Task exception was never retrieved")."""

    @pytest.mark.asyncio
    async def test_the_relays_close_code_is_kept(self, tmp_path):
        import websockets
        cert, key, ca = _make_cert(tmp_path / "relay", "relay.phone.test")
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(str(cert), str(key))

        async def relay(conn):
            await conn.send(json.dumps({"type": "challenge", "nonce": "n1", "relay": "relay.phone.test"}))
            await conn.recv()
            await conn.send(json.dumps({"type": "ready", "id": ident.id}))
            await conn.close(4409, "replaced by a newer connection")

        async with websockets.serve(relay, "127.0.0.1", 0, ssl=ctx) as server:
            port = server.sockets[0].getsockname()[1]
            pipe = pipe_mod.RelayPipe("relay.phone.test", ident, PairEndpoint(), relay_port=port,
                                      connect_addr=("127.0.0.1", port), ca_file=str(ca))
            pipe.start()
            try:
                await _until(lambda: pipe.last_error is not None, timeout=10)
            finally:
                await pipe.stop()
        assert pipe.last_error == "relay closed the tunnel: 4409 replaced by a newer connection"

    @pytest.mark.asyncio
    async def test_a_clean_close_is_not_an_error(self, tmp_path, caplog):
        import logging
        import websockets
        cert, key, ca = _make_cert(tmp_path / "relay", "relay.phone.test")
        ident = identity_mod.MachineIdentity.from_seed(SEED)
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(str(cert), str(key))
        sessions = []

        async def relay(conn):
            sessions.append(conn)
            await conn.send(json.dumps({"type": "challenge", "nonce": "n1", "relay": "relay.phone.test"}))
            await conn.recv()
            await conn.send(json.dumps({"type": "ready", "id": ident.id}))
            await conn.close(1001, "going away")

        caplog.set_level(logging.INFO, logger="agent_os.relay.client")
        async with websockets.serve(relay, "127.0.0.1", 0, ssl=ctx) as server:
            port = server.sockets[0].getsockname()[1]
            pipe = pipe_mod.RelayPipe("relay.phone.test", ident, PairEndpoint(), relay_port=port,
                                      connect_addr=("127.0.0.1", port), ca_file=str(ca))
            pipe.start()
            try:
                await _until(lambda: sessions and not pipe.connected and
                             any("connected to the relay" in r.getMessage() for r in caplog.records), timeout=10)
                await asyncio.sleep(0.1)
            finally:
                await pipe.stop()
        assert "AttributeError" not in (pipe.last_error or "")
        assert not any("AttributeError" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_a_send_on_a_closed_tunnel_ends_the_stream_quietly(self):
        from websockets.exceptions import ConnectionClosedError

        class ClosedWS(FakeWS):
            async def send(self, data):
                raise ConnectionClosedError(None, None)

        ident = identity_mod.MachineIdentity.from_seed(SEED)
        ep = PairEndpoint()
        pipe = pipe_mod.RelayPipe("relay.phone.test", ident, ep)
        pipe._ws = ClosedWS()
        with pytest.raises(ConnectionError):
            await pipe._send(b"x")
        pipe._on_frame(pipe_mod.frame(pipe_mod.OPEN, 3))
        await _until(lambda: ep.peers)
        stream = pipe._streams[3]
        pipe._on_frame(pipe_mod.window_frame(3, pipe_mod.WINDOW))
        ep.peers[0][1].write(b"hello from the endpoint")
        await _until(lambda: 3 not in pipe._streams)
        await asyncio.sleep(0.05)
        for task in stream.tasks:
            if task.done() and not task.cancelled():
                assert task.exception() is None, task


# ── never readable ──────────────────────────────────────────────────────────


class TestNeverReadable:
    @pytest.mark.asyncio
    async def test_relay_unreachable_means_could_not_be_turned_on(self, tmp_path, monkeypatch):
        from agent_os.relay.anywhere import AnywhereConfig, AnywhereFailed, AnywhereManager
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()      # nothing listens there
        cfg = AnywhereConfig(relay_host="relay.phone.test", relay_port=port, zone=ZONE,
                             connect_addr=("127.0.0.1", port), ct_url=None)
        seen = []
        mgr = AnywhereManager(tmp_path, _app(), cfg, notify=seen.append)
        issued = []
        began = asyncio.get_running_loop().time()
        with pytest.raises(AnywhereFailed) as failure:
            await mgr.serve_code(lambda: issued.append(1))
        assert asyncio.get_running_loop().time() - began < 12      # refused outright: not the 25 s for one that hangs; Windows takes ~2 s to report each refused connection
        assert failure.value.reason == "relay_unreachable"
        assert issued == [] and not mgr.endpoint.ready     # nothing is ever served
        snap = mgr.snapshot()
        assert snap["host"] and snap["host"].endswith("." + ZONE)
        failed = next(x for x in seen if x["state"] == "failed")
        assert failed["reason"] == "relay_unreachable"
        assert {"turning_on", "failed"} <= {x["state"] for x in seen}
        assert snap["state"] == "off"              # nothing wants it: off, no retry
        await mgr.shutdown()

    def test_absent_without_configuration(self, monkeypatch):
        from agent_os.relay.anywhere import AnywhereConfig
        monkeypatch.delenv("AGENT_OS_PHONE_RELAY", raising=False)
        monkeypatch.setenv("AGENT_OS_PHONE_DOMAIN", ZONE)
        assert AnywhereConfig.from_env() is None
        monkeypatch.setenv("AGENT_OS_PHONE_RELAY", "relay.phone.test:8443")
        cfg = AnywhereConfig.from_env()
        assert (cfg.relay_host, cfg.relay_port, cfg.zone) == ("relay.phone.test", 8443, ZONE)


# ── ACME helpers, certificate log ───────────────────────────────────────────


class TestAcmeAndCt:
    def test_dns01_value_and_renewal_point(self):
        key = ec.derive_private_key(12345, ec.SECP256R1())
        tp = thumbprint(jwk_of(key))
        import base64
        import hashlib
        want = base64.urlsafe_b64encode(hashlib.sha256(f"tok.{tp}".encode()).digest()).decode().rstrip("=")
        assert dns01_txt("tok", tp) == want
        nb = "2026-01-01T00:00:00+00:00"
        na = "2026-04-01T00:00:00+00:00"   # 90 days
        assert renew_after(nb, na) == pytest.approx(
            datetime.datetime(2026, 3, 2, tzinfo=datetime.timezone.utc).timestamp(), abs=1)

    @pytest.mark.asyncio
    async def test_ct_watch_reports_only_certificates_this_machine_did_not_request(self, monkeypatch):
        import httpx
        from agent_os.relay import ct_watch
        from agent_os.relay.ct_watch import unknown_certificates
        answers = []
        real = httpx.AsyncClient

        def handler(request):
            assert request.url.params["q"] == HOST
            return answers.pop(0)

        monkeypatch.setattr(ct_watch.httpx, "AsyncClient",
                            lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        rows = [
            {"name_value": HOST, "common_name": HOST, "serial_number": "0a1b", "issuer_name": "C=US, O=Let's Encrypt"},
            {"name_value": HOST, "common_name": HOST, "serial_number": "ffee", "issuer_name": "C=XX, O=Evil CA",
             "not_before": "2026-12-01T00:00:00", "entry_timestamp": "2026-12-01T00:00:01"},
            {"name_value": "other." + ZONE, "common_name": "other." + ZONE, "serial_number": "1234", "issuer_name": "x"},
        ]
        answers.append(httpx.Response(200, json=rows))
        found = await unknown_certificates(HOST, ["0A:1B"], "https://ct.example/")
        assert [f["serial"] for f in found] == ["ffee"]
        assert "Evil" in found[0]["issuer"]
        answers.append(httpx.Response(502))
        assert await unknown_certificates(HOST, [], "https://ct.example/") is None


# ── renewal backoff (Let's Encrypt: 1 min, 10 min, 100 min, then daily) ────


NB = "2026-01-01T00:00:00+00:00"
NA = "2026-04-01T00:00:00+00:00"          # 90 days; renewal due at day 60
DUE = renew_after(NB, NA)


class _Clock:
    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now


def _renewing_manager(tmp_path, monkeypatch, clock, outcomes, attempts, **cfg_kw):
    """A manager whose renew loop runs on a fake clock; each renewal attempt
    pops the next outcome (True = success, False = failure) and records when."""
    from agent_os.relay import anywhere as anywhere_mod
    from agent_os.relay.anywhere import AnywhereConfig, AnywhereManager

    import types
    monkeypatch.setattr(anywhere_mod, "time", types.SimpleNamespace(time=clock.time))
    real_sleep = asyncio.sleep

    async def fake_sleep(s):
        clock.now += s
        await real_sleep(0)

    monkeypatch.setattr(anywhere_mod, "_sleep", fake_sleep)
    cfg = AnywhereConfig(relay_host="relay.phone.test", relay_port=1, zone=ZONE, ct_url=None, **cfg_kw)
    mgr = AnywhereManager(tmp_path, _app(), cfg)
    mgr.cert = {"not_before": NB, "not_after": NA, "serial": "1"}

    async def fake_obtain(first_time):
        attempts.append(clock.now)
        if not outcomes:
            raise asyncio.CancelledError()       # ends the loop in the test
        if not outcomes.pop(0):
            raise RuntimeError("boom")
        # a fresh 90-day certificate from "now"
        nb = datetime.datetime.fromtimestamp(clock.now, datetime.timezone.utc)
        mgr.cert = {"not_before": nb.isoformat(),
                    "not_after": (nb + datetime.timedelta(days=90)).isoformat(), "serial": "2"}
        mgr._saved.setdefault("issued", []).append(mgr.cert)

    monkeypatch.setattr(mgr, "_obtain", fake_obtain)
    monkeypatch.setattr(mgr, "_serve_cert", lambda: None)
    return mgr


async def _run_loop(mgr):
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(mgr._renew_loop(), 5)


class TestRenewBackoff:
    @pytest.mark.asyncio
    async def test_failures_back_off_1m_10m_100m_then_daily(self, tmp_path, monkeypatch):
        clock = _Clock(DUE - 3600)
        attempts = []
        mgr = _renewing_manager(tmp_path, monkeypatch, clock, [False] * 6, attempts)
        await _run_loop(mgr)
        gaps = [round(b - a) for a, b in zip(attempts, attempts[1:])]
        assert attempts[0] >= DUE and attempts[0] - DUE < 2
        assert gaps == [60, 600, 6000, 86400, 86400, 86400]
        assert mgr._saved["renew_failures"]["count"] == 6

    @pytest.mark.asyncio
    async def test_a_success_resets_the_schedule(self, tmp_path, monkeypatch):
        clock = _Clock(DUE)
        attempts = []
        mgr = _renewing_manager(tmp_path, monkeypatch, clock, [False, False, True, False], attempts)
        await _run_loop(mgr)
        assert [round(b - a) for a, b in zip(attempts, attempts[1:3])] == [60, 600]
        new_due = renew_after(mgr.cert["not_before"], mgr.cert["not_after"])
        # after the success the next attempt waits for the new certificate's
        # renewal point, and its first failure retries after one minute again
        assert attempts[3] >= new_due and attempts[3] - new_due < 2
        assert round(attempts[4] - attempts[3]) == 60
        on_disk = json.loads((tmp_path / "phone_anywhere" / "state.json").read_text())
        assert on_disk["renew_failures"]["count"] == 1

    @pytest.mark.asyncio
    async def test_the_count_and_last_failure_survive_a_restart(self, tmp_path, monkeypatch):
        clock = _Clock(DUE)
        attempts = []
        mgr = _renewing_manager(tmp_path, monkeypatch, clock, [False, False, False], attempts)
        await _run_loop(mgr)
        last_failure = attempts[2]
        assert json.loads((tmp_path / "phone_anywhere" / "state.json").read_text())["renew_failures"] == {
            "count": 3, "last_at": pytest.approx(last_failure)}

        # the app restarts ten minutes after the third failure
        clock.now = last_failure + 600
        attempts2 = []
        mgr2 = _renewing_manager(tmp_path, monkeypatch, clock, [False], attempts2)
        await _run_loop(mgr2)
        # third failure -> next try 6000 s after it, not one minute after the restart
        assert round(attempts2[0] - last_failure) == 6000
        assert round(attempts2[1] - attempts2[0]) == 86400

    @pytest.mark.asyncio
    async def test_an_expired_certificate_is_not_served_while_waiting(self, tmp_path, monkeypatch):
        expires = datetime.datetime.fromisoformat(NA).timestamp()
        clock = _Clock(expires - 3600)
        attempts = []
        mgr = _renewing_manager(tmp_path, monkeypatch, clock, [False], attempts)
        mgr._saved["renew_failures"] = {"count": 4, "last_at": expires - 7200}
        mgr.state = "on"
        await asyncio.wait_for(mgr._renew_loop(), 5)
        assert attempts == []                       # no early attempt
        assert mgr.state == "failed" and not mgr.endpoint.ready
        assert clock.now >= expires

    def test_the_test_override_shrinks_the_schedule_but_never_slows_it(self, monkeypatch):
        from agent_os.relay.anywhere import AnywhereConfig, RENEW_RETRY_S
        monkeypatch.setenv("AGENT_OS_PHONE_RELAY", "relay.phone.test")
        monkeypatch.setenv("AGENT_OS_PHONE_DOMAIN", ZONE)
        monkeypatch.delenv("AGENT_OS_PHONE_RENEW_CHECK_S", raising=False)
        assert AnywhereConfig.from_env().renew_retry_s == RENEW_RETRY_S == (60.0, 600.0, 6000.0, 86400.0)
        monkeypatch.setenv("AGENT_OS_PHONE_RENEW_CHECK_S", "20")
        sched = AnywhereConfig.from_env().renew_retry_s
        assert len(sched) == 4 and all(1.0 <= s <= 30.0 for s in sched)
        assert list(sched) == sorted(sched) and sched[-1] == 30.0


# ── live view ───────────────────────────────────────────────────────────────


class TestLiveViewRemote:
    @pytest.mark.asyncio
    async def test_frames_capped_for_a_caller_through_the_relay_and_paused_off_screen(self):
        from tests.unit.test_browser_live import FakeBrowserManager, FakeWebSocket, make_page
        from agent_os.api.routes import browser_live

        async def run(remote, seconds=0.6):
            page, cdp = make_page()
            ws = FakeWebSocket()
            task = asyncio.ensure_future(browser_live.serve(
                ws, "p", None, browser_manager=FakeBrowserManager([page]), remote=remote))
            await _until(lambda: cdp.listeners.get("Page.screencastFrame"))
            await asyncio.sleep(0.05)
            start = len(ws.of_type("frame"))
            end = asyncio.get_running_loop().time() + seconds
            i = 0
            while asyncio.get_running_loop().time() < end:
                cdp.emit_frame(f"RlJBTUU{i % 10}", session_id=i)
                i += 1
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.25)
            sent = len(ws.of_type("frame")) - start
            return sent, i, ws, cdp, task

        sent, emitted, ws, _, task = await run(remote=False)
        assert sent > 20, (sent, emitted)
        ws.disconnect.set()
        await asyncio.wait_for(task, 2)

        sent, emitted, ws, cdp, task = await run(remote=True)
        assert emitted > 30
        assert sent <= 0.85 * browser_live.REMOTE_MAX_FPS + 2, sent   # 0.85 s at 5/s, plus the first
        # off screen: nothing; back on screen: the newest frame at once
        ws.push({"type": "visibility", "visible": False})
        await asyncio.sleep(0.3)
        before = len(ws.of_type("frame"))
        for i in range(10):
            cdp.emit_frame("TkVXRVNU", session_id=100 + i)
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        assert len(ws.of_type("frame")) == before
        ws.push({"type": "visibility", "visible": True})
        await _until(lambda: len(ws.of_type("frame")) == before + 1)
        assert ws.of_type("frame")[-1]["jpeg"] == "TkVXRVNU"
        ws.disconnect.set()
        await asyncio.wait_for(task, 2)


# ── static files and page flags ─────────────────────────────────────────────


class TestStaticFiles:
    @pytest.fixture
    def spa(self, tmp_path, monkeypatch):
        d = tmp_path / "dist"
        (d / "assets").mkdir(parents=True)
        (d / "index.html").write_text("<html><head><title>x</title></head><body></body></html>")
        (d / "assets" / "index-abc.js").write_text("console.log('hi');\n" * 500)
        (d / "sw.js").write_text("self.addEventListener('fetch',()=>{});\n" * 100)
        return d

    def _client(self, spa, peer, remote=False, cookie=None):
        from agent_os.api import spa_static

        app = FastAPI()

        @app.get("/{full_path:path}")
        async def fallback(full_path: str, request: Request):
            path = spa / full_path
            if full_path and path.is_file():
                return await spa_static.file_response(request, str(path), full_path)
            return spa_static.index_html((spa / "index.html").read_text(), paired_phones.caller_of(request))

        app.add_middleware(paired_phones.PairingGuard)
        inner = RemoteFlag(app) if remote else app
        return TestClient(inner, client=peer, cookies={COOKIE_NAME: cookie} if cookie else None)

    def test_assets_are_gzipped_and_cached_for_a_year(self, store, spa):
        c = self._client(spa, COMPUTER)
        r = c.get("/assets/index-abc.js", headers={"accept-encoding": "gzip, br"})
        assert r.headers["content-encoding"] == "gzip"
        assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert r.content == (spa / "assets" / "index-abc.js").read_bytes()   # httpx decodes it
        raw = c.get("/assets/index-abc.js", headers={"accept-encoding": "identity"})
        assert "content-encoding" not in raw.headers
        assert c.get("/sw.js").headers["cache-control"] == "no-cache"
        assert gzip.decompress(gzip.compress(b"x")) == b"x"

    def test_page_flags_by_caller(self, store, spa):
        html = self._client(spa, COMPUTER).get("/").text
        assert "__AGENT_OS_LOCAL__=true" in html and "__ORBITAL_REMOTE__" not in html
        html = self._client(spa, PHONE).get("/").text      # unpaired: the scan screen loads
        assert "__ORBITAL_REMOTE__=true" in html and "__ORBITAL_ANYWHERE__" not in html
        _, value = store.redeem(store.issue_grant(kind="anywhere"), kind="anywhere")
        r = self._client(spa, COMPUTER, remote=True, cookie=value).get("/")
        assert "__ORBITAL_REMOTE__=true" in r.text and "__ORBITAL_ANYWHERE__=true" in r.text
        assert r.headers["cache-control"] == "no-cache"
