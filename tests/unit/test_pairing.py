# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pairing routes (agent_os.api.routes.pairing), spec 210 contract with the
spec 211 changes (the old relay's pairing code is gone).

The paired phones live in a ``PhoneStore`` in the data folder. Remove is this
computer's alone; the Wi-Fi grant, redeem, the guard and socket closing are
in test_phone_pairing_210.py, the anywhere grants in
test_phone_anywhere_211.py. Clients here are the desktop window (127.0.0.1)
unless they say otherwise.
"""

import json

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


def _app(guard=True):
    app = FastAPI()
    pairing.configure()
    app.include_router(pairing.router)
    if guard:
        app.add_middleware(paired_phones.PairingGuard)
    return app


@pytest.fixture
def client(store):
    return TestClient(_app())


class TestOldRelayCodeIsGone:
    def test_start_pairing_no_longer_exists(self, client):
        assert client.post("/api/v2/pairing/start").status_code in (404, 405)


class TestListDevices:
    def test_list_empty(self, client):
        resp = client.get("/api/v2/pairing/devices")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_with_devices(self, client, store):
        store.redeem(store.issue_grant(), name="iPhone")
        store.redeem(store.issue_grant(kind=paired_phones.KIND_ANYWHERE), name="Android",
                     kind=paired_phones.KIND_ANYWHERE)
        rows = client.get("/api/v2/pairing/devices").json()
        assert [(r["kind"], r["name"]) for r in rows] == [("wifi", "iPhone"), ("anywhere", "Android")]
        assert all("secret_sha256" not in r for r in rows)


class TestRevokeDevice:
    def test_revoke_existing_device(self, client, store):
        a, _ = store.redeem(store.issue_grant(), name="a")
        b, _ = store.redeem(store.issue_grant(), name="b")

        resp = client.delete(f"/api/v2/pairing/devices/{a}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "revoked"

        remaining = json.loads(store.path.read_text(encoding="utf-8"))
        assert [r["phone_id"] for r in remaining] == [b]

    def test_revoke_nonexistent_device(self, client):
        resp = client.delete("/api/v2/pairing/devices/ph_missing")
        assert resp.status_code == 404

    def test_another_device_cannot_remove(self, store):
        a, _ = store.redeem(store.issue_grant(), name="a")
        assert TestClient(_app(guard=False), client=PHONE).delete(
            f"/api/v2/pairing/devices/{a}").status_code == 403
        assert [r["phone_id"] for r in store.list_public()] == [a]
