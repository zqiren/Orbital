# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pairing routes (agent_os.api.routes.pairing), spec 210 contract.

The paired phones live in a ``PhoneStore`` in the data folder (no longer
``~/orbital/paired_devices.json``). Creating a pairing code and Remove are
this computer's alone; the Wi-Fi grant, redeem, the guard and socket closing
are in test_phone_pairing_210.py. Clients here are the desktop window
(127.0.0.1) unless they say otherwise.
"""

import json
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api import paired_phones
from agent_os.api.routes import pairing

PHONE = ("192.168.1.50", 50000)


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = paired_phones.PhoneStore(tmp_path / "paired_devices.json")
    paired_phones.configure(s)
    monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset())
    yield s
    paired_phones.configure(None)


def _app(relay, guard=True):
    app = FastAPI()
    pairing.configure(relay)
    app.include_router(pairing.router)
    if guard:
        app.add_middleware(paired_phones.PairingGuard)
    return app


@pytest.fixture
def mock_relay():
    relay = AsyncMock()
    relay.relay_url = "http://localhost:3000"
    relay.send_pairing_create = AsyncMock(return_value={"type": "pairing.code", "code": "123456"})
    relay.send_pairing_revoke = AsyncMock()
    return relay


@pytest.fixture
def client(store, mock_relay):
    return TestClient(_app(mock_relay))


@pytest.fixture
def client_no_relay(store):
    return TestClient(_app(None))


class TestStartPairing:
    def test_start_pairing_returns_code(self, client):
        resp = client.post("/api/v2/pairing/start")
        assert resp.status_code == 200
        assert resp.json()["code"] == "123456"

    def test_start_pairing_503_when_no_relay(self, client_no_relay):
        resp = client_no_relay.post("/api/v2/pairing/start")
        assert resp.status_code == 503

    def test_another_device_cannot_start_pairing(self, store, mock_relay):
        assert TestClient(_app(mock_relay), client=PHONE).post("/api/v2/pairing/start").status_code == 401
        # and the route refuses on its own when mounted without the guard
        assert TestClient(_app(mock_relay, guard=False), client=PHONE).post(
            "/api/v2/pairing/start").status_code == 403
        mock_relay.send_pairing_create.assert_not_called()


class TestListDevices:
    def test_list_empty(self, client):
        resp = client.get("/api/v2/pairing/devices")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_with_devices(self, client, store):
        store.add_relay_phone("ph_1")
        store.redeem(store.issue_grant(), name="iPhone")
        rows = client.get("/api/v2/pairing/devices").json()
        assert [r["kind"] for r in rows] == ["relay", "wifi"]
        assert rows[0]["phone_id"] == "ph_1"
        assert rows[1]["name"] == "iPhone"
        assert all("secret_sha256" not in r for r in rows)


class TestRevokeDevice:
    def test_revoke_existing_device(self, client, store, mock_relay):
        store.add_relay_phone("ph_1")
        store.add_relay_phone("ph_2")

        resp = client.delete("/api/v2/pairing/devices/ph_1")
        assert resp.status_code == 200
        assert resp.json()["status"] == "revoked"

        remaining = json.loads(store.path.read_text(encoding="utf-8"))
        assert [r["phone_id"] for r in remaining] == ["ph_2"]
        mock_relay.send_pairing_revoke.assert_awaited_once_with("ph_1")

    def test_revoke_nonexistent_device(self, client):
        resp = client.delete("/api/v2/pairing/devices/ph_missing")
        assert resp.status_code == 404

    def test_a_wifi_phone_is_not_reported_to_the_relay(self, client, store, mock_relay):
        phone_id, _ = store.redeem(store.issue_grant(), name="iPhone")
        assert client.delete(f"/api/v2/pairing/devices/{phone_id}").status_code == 200
        mock_relay.send_pairing_revoke.assert_not_called()

    def test_another_device_cannot_remove(self, store, mock_relay):
        store.add_relay_phone("ph_1")
        assert TestClient(_app(mock_relay, guard=False), client=PHONE).delete(
            "/api/v2/pairing/devices/ph_1").status_code == 403
        assert [r["phone_id"] for r in store.list_public()] == ["ph_1"]


class TestAddPairedDevice:
    def test_add_new_device(self, store):
        pairing.add_paired_device("ph_new")
        devices = json.loads(store.path.read_text(encoding="utf-8"))
        assert len(devices) == 1
        assert devices[0]["phone_id"] == "ph_new"
        assert "paired_at" in devices[0]

    def test_add_duplicate_is_noop(self, store):
        pairing.add_paired_device("ph_dup")
        pairing.add_paired_device("ph_dup")
        devices = json.loads(store.path.read_text(encoding="utf-8"))
        assert len(devices) == 1  # not duplicated
