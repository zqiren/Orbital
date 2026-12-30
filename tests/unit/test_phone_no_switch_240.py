# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phone access without the switch (spec 240, Part 1): the daemon side.

Any-network access is on while an any-network phone is paired, an unexpired
any-network code exists, or a code request is being served; otherwise the
computer does not contact the relay. These tests pin that rule's lifecycle:
launch, asking for a code, a code's real expiry, removing a phone, concurrent
callers on one bring-up, failure and retry, and the upgrade cases.

Nothing here reaches a network: the tunnel is ``FakePipe``, the certificate
request is a local self-made certificate, the certificate log is a stub, and
time is a fake clock.
"""

from __future__ import annotations

import asyncio
import json
import time
import types

import httpx
import pytest
from fastapi import FastAPI

from agent_os.api import paired_phones
from agent_os.api.paired_phones import PhoneStore
from agent_os.api.routes import phone_anywhere
from agent_os.relay import acme as acme_mod
from agent_os.relay import anywhere as anywhere_mod
from agent_os.relay import ct_watch
from agent_os.relay import identity as identity_mod
from agent_os.relay.anywhere import AnywhereConfig, AnywhereFailed, AnywhereManager
from tests.unit.remote_flag import RemoteFlag
from tests.unit.test_phone_anywhere_211 import COMPUTER, PHONE, ZONE, _app, _make_cert, _until


RENEW_CHECK = 7777.0      # the renewal loop's sleep in these tests, to tell it from the timers


class FakePipe:
    """The tunnel, without a network. ``up`` is what a new one connects as."""

    up = True
    made: list = []

    def __init__(self, relay_host, identity, endpoint, **kw):
        self.connected = FakePipe.up
        self.refused = False
        self.last_error = None if FakePipe.up else "OSError: nothing listens there"
        self.started = 0
        self.stopped = 0
        self.waits: list[float] = []
        self.gave_up: list[bool] = []
        self.closing: asyncio.Event | None = None     # set: ``stop`` waits on it, as a real close does
        FakePipe.made.append(self)

    def start(self):
        self.started += 1

    async def stop(self):
        if self.closing is not None:
            await self.closing.wait()
        self.stopped += 1
        self.connected = False

    async def wait_connected(self, timeout, give_up=False):
        self.waits.append(timeout)
        self.gave_up.append(give_up)
        return self.connected


class Clock:
    """The store's clock and the manager's sleeps, moved by the test."""

    def __init__(self):
        self.now = 1000.0
        self.sleeping: list = []          # [wake_at, seconds, event]

    async def sleep(self, seconds):
        entry = [self.now + seconds, seconds, asyncio.Event()]
        self.sleeping.append(entry)
        try:
            await entry[2].wait()
        finally:
            self.sleeping.remove(entry)

    def peek(self):
        """What is being slept on, in seconds asked for: the code timer and
        the retry. The renewal loop's own check (``RENEW_CHECK``) is left out."""
        return sorted(e[1] for e in self.sleeping if e[1] != RENEW_CHECK)

    async def waits(self):
        """``peek`` once every task that was just started has reached its sleep."""
        for _ in range(20):
            await asyncio.sleep(0)
        return self.peek()

    async def advance(self, seconds):
        await self.waits()                # a timer just armed is asleep before time moves
        self.now += seconds
        for entry in list(self.sleeping):
            if entry[0] <= self.now + 1e-9:
                entry[2].set()
        for _ in range(20):
            await asyncio.sleep(0)


class Rig:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.data = tmp_path / "data"
        self.folder = self.data / "phone_anywhere"
        self.clock = Clock()
        self.managers: list[AnywhereManager] = []
        self.obtained = 0
        self.outcomes: list = []           # per certificate request: True, or a failure reason
        self.gate: asyncio.Event | None = None    # set: certificate requests wait on it
        self.watchers: list = []           # every certificate-log watcher task ever started
        self.seen: list = []
        FakePipe.up = True
        FakePipe.made = []
        monkeypatch.setattr(anywhere_mod, "RelayPipe", FakePipe)
        monkeypatch.setattr(anywhere_mod, "_sleep", self.clock.sleep)
        monkeypatch.setattr(paired_phones, "time", types.SimpleNamespace(
            monotonic=lambda: self.clock.now, time=time.time))
        monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset())

        async def no_unknown_certificates(host, known, url):
            self.watchers.append(asyncio.current_task())
            return []

        monkeypatch.setattr(ct_watch, "unknown_certificates", no_unknown_certificates)
        self.store = self.new_store()

    # the store

    def new_store(self) -> PhoneStore:
        """A (re)started daemon's store: phones from disk, no codes."""
        self.store = PhoneStore(self.data / "paired_devices.json")
        paired_phones.configure(self.store)
        return self.store

    def pair(self, kind="anywhere", name="iPhone") -> str:
        phone_id, _ = self.store.add_phone(
            {"person": "owner", "role": "owner", "scope": "machine", "kind": kind}, name)
        return phone_id

    def code(self) -> str:
        return self.store.issue_grant(kind="anywhere")

    # the manager

    def manager(self, ct=False, **cfg_kw) -> AnywhereManager:
        cfg = AnywhereConfig(relay_host="relay.phone.test", relay_port=1, zone=ZONE,
                             ct_url="https://ct.example/" if ct else None,
                             renew_check_s=RENEW_CHECK, **cfg_kw)
        mgr = AnywhereManager(self.data, _app(), cfg, notify=lambda snap: self.seen.append(snap["state"]),
                              phones=paired_phones.get_store)

        async def obtain(first_time):
            self.obtained += 1
            if self.gate is not None:
                await self.gate.wait()
            outcome = self.outcomes.pop(0) if self.outcomes else True
            if outcome is not True:
                raise AnywhereFailed(outcome, "test")
            self.write_cert(mgr.host)
            mgr.cert = mgr._load_cert()

        mgr._obtain = obtain
        self.managers.append(mgr)
        phone_anywhere.configure(mgr)
        return mgr

    def write_cert(self, host) -> None:
        cert, key, _ = _make_cert(self.tmp / "issued", host)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "cert.pem").write_bytes(cert.read_bytes())
        (self.folder / "cert_key.pem").write_bytes(key.read_bytes())

    def saved_certificate(self) -> None:
        """This computer was on before: its key and a valid certificate are on disk."""
        self.write_cert(identity_mod.load_or_create(self.folder).host(ZONE))

    def on_disk(self) -> dict:
        try:
            return json.loads((self.folder / "state.json").read_text())
        except FileNotFoundError:
            return {}

    async def close(self):
        for pipe in FakePipe.made:
            if pipe.closing is not None:
                pipe.closing.set()
        for mgr in self.managers:
            await mgr.shutdown()
        paired_phones.configure(None)
        phone_anywhere.configure(None)


@pytest.fixture
async def rig(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch)
    yield r
    await r.close()


async def _on(mgr):
    await _until(lambda: mgr.state == "on")


def _computer(app=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app or _app(), client=COMPUTER),
                             base_url="http://127.0.0.1:8000")


# ── at launch (5.6) ──────────────────────────────────────────────────────────


class TestLaunch:
    async def test_no_any_network_phone_no_relay_contact(self, rig):
        rig.pair(kind="wifi")
        mgr = rig.manager()
        await mgr.startup()
        await asyncio.sleep(0.05)
        assert FakePipe.made == [] and rig.obtained == 0
        assert mgr.state == "off" and mgr.enabled is False
        assert rig.seen == []
        assert not rig.folder.exists()        # nothing written either

    async def test_an_any_network_phone_brings_it_up(self, rig):
        rig.pair()
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        assert len(FakePipe.made) == 1 and FakePipe.made[0].started == 1
        assert mgr.endpoint.ready and mgr.enabled is True
        assert rig.on_disk()["enabled"] is True

    async def test_a_restart_with_a_code_outstanding_and_no_phone_contacts_nothing(self, rig):
        mgr = rig.manager()
        await mgr.serve_code(rig.code)
        assert mgr.state == "on" and rig.store.anywhere_code_wait() is not None
        await mgr.shutdown()
        made = len(FakePipe.made)
        rig.new_store()                       # codes live in memory: a restart has none
        again = rig.manager()
        await again.startup()
        await asyncio.sleep(0.05)
        assert len(FakePipe.made) == made and again.state == "off"

    @pytest.mark.parametrize("enabled, kinds, on", [
        (True, ["anywhere"], True),            # switch on, an any-network phone: stays on
        (True, [], False),                     # switch on, no phones: turns off
        (True, ["wifi"], False),               # switch on, only Wi-Fi phones: turns off
        (False, ["anywhere"], True),           # switch off, an any-network phone: on again
        (False, ["wifi"], False),              # switch off, Wi-Fi phones: nothing changes
        (False, [], False),                    # switch off, no phones: nothing changes
        (True, ["relay"], False),              # rows from the old relay change nothing
        (False, ["wifi", "anywhere"], True),
    ])
    async def test_an_existing_install_on_upgrade(self, rig, enabled, kinds, on):
        rig.folder.mkdir(parents=True)
        (rig.folder / "state.json").write_text(json.dumps({"enabled": enabled, "issued": []}))
        rows = [{"phone_id": f"ph_{i}", "paired_at": "2026-12-01T00:00:00+00:00", "kind": kind,
                 "name": "phone", "secret_sha256": "0" * 64} for i, kind in enumerate(kinds)]
        phones_file = rig.data / "paired_devices.json"
        phones_file.write_text(json.dumps(rows))
        before = phones_file.read_bytes()
        rig.new_store()
        mgr = rig.manager()
        await mgr.startup()
        if on:
            await _on(mgr)
        else:
            await asyncio.sleep(0.05)
        assert (mgr.state == "on") is on
        assert len(FakePipe.made) == (1 if on else 0)
        # Going back to v0.29.0: it reads ``enabled`` as its switch.
        assert rig.on_disk()["enabled"] is on and rig.on_disk()["issued"] == []
        assert phones_file.read_bytes() == before        # no phone record is changed


# ── asking for a code (5.2) ──────────────────────────────────────────────────


class TestAskingForACode:
    async def test_it_turns_access_on_and_answers_a_code(self, rig):
        mgr = rig.manager()
        grant = await mgr.serve_code(rig.code)
        assert mgr.state == "on" and mgr.endpoint.ready
        assert rig.store.take_grant(grant, "anywhere") is not None
        assert rig.seen[:2] == ["turning_on", "on"]

    async def test_relay_unreachable_fails_with_the_reason_and_a_second_call_tries_again(self, rig):
        rig.outcomes = ["relay_unreachable"]
        mgr = rig.manager()
        issued = []
        with pytest.raises(AnywhereFailed) as failure:
            await mgr.serve_code(lambda: issued.append(1))
        assert failure.value.reason == "relay_unreachable"
        assert issued == [] and not mgr.endpoint.ready      # nothing is ever served
        assert {"turning_on", "failed"} <= set(rig.seen)
        # No phone is paired: nothing wants it, so it is off, and nothing retries.
        assert mgr.state == "off" and FakePipe.made[0].stopped >= 1
        assert (await rig.clock.waits()) == []
        await mgr.serve_code(rig.code)
        assert rig.obtained == 2 and mgr.state == "on"

    async def test_a_saved_certificate_and_no_relay_gives_no_code(self, rig):
        rig.saved_certificate()
        rig.pair()
        FakePipe.up = False
        mgr = rig.manager(connect_timeout_s=7.0)
        await mgr.startup()
        await _on(mgr)                        # on without waiting for the relay
        issued = []
        with pytest.raises(AnywhereFailed) as failure:
            await mgr.serve_code(lambda: issued.append(1))
        assert failure.value.reason == "relay_unreachable"
        assert issued == [] and rig.store.anywhere_code_wait() is None
        (pipe,) = FakePipe.made               # it waited for the tunnel; restarted nothing
        assert pipe.waits == [7.0] and pipe.gave_up == [True]      # refused outright: no full wait
        assert pipe.started == 1 and pipe.stopped == 0
        assert mgr.state == "on" and rig.obtained == 0

    async def test_a_dropped_tunnel_that_comes_back_is_waited_for(self, rig):
        rig.pair()
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        (pipe,) = FakePipe.made
        pipe.connected = False
        back = asyncio.Event()

        async def wait_connected(timeout, give_up=False):
            await back.wait()
            pipe.connected = True
            return True

        pipe.wait_connected = wait_connected
        asking = asyncio.ensure_future(mgr.serve_code(rig.code))
        await asyncio.sleep(0.05)
        assert not asking.done()
        back.set()
        assert await asking
        assert len(FakePipe.made) == 1 and pipe.stopped == 0

    async def test_two_callers_at_once_get_codes_from_one_bring_up(self, rig):
        rig.gate = asyncio.Event()
        mgr = rig.manager()
        first = asyncio.ensure_future(mgr.serve_code(rig.code))
        second = asyncio.ensure_future(mgr.serve_code(rig.code))
        await _until(lambda: rig.obtained == 1)
        await asyncio.sleep(0.05)
        rig.gate.set()
        a, b = await asyncio.gather(first, second)
        assert a != b and rig.obtained == 1 and len(FakePipe.made) == 1
        assert rig.seen.count("turning_on") == 1

    async def test_one_caller_cancelled_does_not_cancel_the_other_s(self, rig):
        rig.gate = asyncio.Event()
        mgr = rig.manager()
        first = asyncio.ensure_future(mgr.serve_code(rig.code))
        second = asyncio.ensure_future(mgr.serve_code(rig.code))
        await _until(lambda: rig.obtained == 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        rig.gate.set()
        assert await second
        assert rig.obtained == 1 and mgr.state == "on"

    async def test_the_only_caller_gone_the_attempt_ends_and_is_taken_down(self, rig):
        rig.gate = asyncio.Event()
        mgr = rig.manager()
        only = asyncio.ensure_future(mgr.serve_code(rig.code))
        await _until(lambda: rig.obtained == 1)
        only.cancel()
        with pytest.raises(asyncio.CancelledError):
            await only
        assert mgr.state == "turning_on"      # the certificate request is not cut off
        rig.gate.set()
        await _until(lambda: mgr.state == "off")
        assert FakePipe.made[0].stopped >= 1 and not mgr.endpoint.ready
        assert (rig.folder / "cert.pem").exists()        # kept: the next turn-on is fast

    async def test_a_phone_removed_during_bring_up_with_no_caller_left(self, rig):
        phone = rig.pair()
        rig.gate = asyncio.Event()
        mgr = rig.manager()
        await mgr.startup()
        await _until(lambda: rig.obtained == 1)
        rig.store.remove(phone)
        await mgr.check()
        assert mgr.state == "turning_on" and mgr.enabled is False
        rig.gate.set()
        await _until(lambda: mgr.state == "off")
        assert FakePipe.made[0].stopped >= 1 and not mgr.endpoint.ready

    async def test_without_a_relay_configured_it_fails_as_not_configured(self, rig):
        mgr = AnywhereManager(rig.data, _app(), None, phones=paired_phones.get_store)
        with pytest.raises(AnywhereFailed) as failure:
            await mgr.serve_code(rig.code)
        assert failure.value.reason == "not_configured"
        await mgr.startup()
        await mgr.check()
        assert FakePipe.made == [] and rig.on_disk() == {}


# ── a code keeps access on exactly until it expires (5.1) ────────────────────


class TestCodeExpiry:
    async def test_on_until_the_code_s_real_expiry_then_off(self, rig):
        mgr = rig.manager()
        await mgr.serve_code(rig.code)
        assert (await rig.clock.waits()) == [300.0]                 # one timer, the code's own expiry
        await rig.clock.advance(299)
        assert mgr.state == "on"
        await rig.clock.advance(1)
        await _until(lambda: mgr.state == "off")
        assert FakePipe.made[0].stopped >= 1 and not mgr.endpoint.ready
        assert (await rig.clock.waits()) == [] and rig.seen[-1] == "off"

    async def test_a_second_code_moves_the_check_to_the_later_expiry(self, rig):
        mgr = rig.manager()
        await mgr.serve_code(rig.code)
        await rig.clock.advance(100)
        await mgr.serve_code(rig.code)                      # expires at 400
        assert (await rig.clock.waits()) == [200.0]                 # still one timer, on the first
        await rig.clock.advance(200)                        # the first code's expiry
        assert mgr.state == "on" and len(await rig.clock.waits()) == 1
        assert (await rig.clock.waits())[0] == pytest.approx(100.0)
        await rig.clock.advance(99)
        assert mgr.state == "on"
        await rig.clock.advance(1)
        await _until(lambda: mgr.state == "off")

    async def test_a_code_alone_never_writes_enabled(self, rig):
        mgr = rig.manager()
        await mgr.serve_code(rig.code)
        assert mgr.state == "on" and rig.on_disk().get("enabled", False) is False
        assert mgr.snapshot()["enabled"] is False

    async def test_a_used_code_leaves_the_paired_phone_keeping_it_on(self, rig):
        mgr = rig.manager()
        grant = await mgr.serve_code(rig.code)
        rig.store.redeem(grant, "iPhone", "anywhere")
        await mgr.check()
        assert rig.on_disk()["enabled"] is True
        await rig.clock.advance(400)
        assert mgr.state == "on" and (await rig.clock.waits()) == []


# ── removing a phone (5.4) ───────────────────────────────────────────────────


class TestRemoval:
    async def test_the_last_any_network_phone_removed_turns_it_off_and_discards_codes(self, rig):
        phone = rig.pair()
        rig.pair(kind="wifi")                 # a Wi-Fi phone does not keep it on
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        mgr._saved["unknown_certificate"] = {"serial": "ffee"}
        qr = await mgr.serve_code(rig.code)
        wifi_qr = rig.store.issue_grant()
        rig.store.remove(phone)
        await mgr.check()
        assert mgr.state == "off" and mgr.enabled is False
        assert FakePipe.made[0].stopped >= 1 and not mgr.endpoint.ready
        assert rig.store.take_grant(qr, "anywhere") is None
        assert rig.store.take_grant(wifi_qr, "wifi") is None
        assert (await rig.clock.waits()) == []                      # the code's timer went with it
        # Removing the phones is the advice under the unknown-certificate
        # warning; off, the warning goes (the next turn-on checks the log again).
        assert mgr.snapshot()["unknown_certificate"] is None
        assert "unknown_certificate" not in rig.on_disk()

    async def test_a_failed_state_write_still_takes_access_down(self, rig, monkeypatch):
        """The disk refusing ``state.json`` must not leave the tunnel up after
        the last phone is removed, and ``enabled`` is written once it can be."""
        phone = rig.pair()
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        write = mgr._write_state

        def full_disk():
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(mgr, "_write_state", full_disk)
        rig.store.remove(phone)
        await mgr.check()                     # does not raise
        assert mgr.state == "off" and FakePipe.made[0].stopped >= 1 and not mgr.endpoint.ready
        assert rig.seen[-1] == "off"
        assert rig.on_disk()["enabled"] is True and mgr.enabled is True     # memory says what disk says
        monkeypatch.setattr(mgr, "_write_state", write)
        await mgr.check()
        assert rig.on_disk()["enabled"] is False and mgr.enabled is False

    async def test_a_failed_state_write_does_not_lose_an_issued_code_or_the_launch(self, rig, monkeypatch):
        rig.pair()
        mgr = rig.manager()

        def full_disk():
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(mgr, "_write_state", full_disk)
        await mgr.startup()                   # does not raise
        await _on(mgr)
        assert await mgr.serve_code(rig.code)

    async def test_off_at_once_while_the_tunnel_is_still_closing(self, rig):
        """A real tunnel takes up to 5 s to close. In that time nothing may
        still read as on: the move route would hand out a code no phone can use."""
        phone = rig.pair()
        app = _app()
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        wifi = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=PHONE),
                                 base_url="http://192.168.1.2:8000", headers={"user-agent": "Android"})
        async with _computer(app) as computer, wifi:
            grant = (await computer.post("/api/v2/pairing/wifi-grant")).json()["grant"]
            assert (await wifi.post("/api/v2/pairing/redeem", json={"grant": grant})).status_code == 200
            (pipe,) = FakePipe.made
            pipe.closing = asyncio.Event()
            rig.store.remove(phone)
            taking_down = asyncio.ensure_future(mgr.check())
            await asyncio.sleep(0.05)
            assert not taking_down.done() and pipe.connected       # the close is in flight
            assert mgr.state == "off" and mgr.endpoint.host_getter() is None
            r = await wifi.post("/api/v2/phone/anywhere/move")
            assert r.status_code == 409 and r.json() == {"detail": {"code": "anywhere_off"}}
            assert rig.store.anywhere_code_wait() is None
            pipe.closing.set()
            await taking_down
            assert mgr.state == "off" and pipe.stopped == 1

    async def test_one_of_two_removed_leaves_it_on(self, rig):
        first = rig.pair()
        rig.pair()
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        rig.store.remove(first)
        await mgr.check()
        assert mgr.state == "on" and mgr.enabled is True and FakePipe.made[0].stopped == 0

    async def test_removing_an_unknown_phone_discards_nothing(self, rig):
        qr = rig.store.issue_grant(kind="anywhere")
        assert rig.store.remove("ph_nobody") == (None, 0)
        assert rig.store.take_grant(qr, "anywhere") is not None

    async def test_a_move_code_for_a_removed_phone_no_longer_pairs_it(self, rig):
        wifi = rig.pair(kind="wifi", name="Android")
        move = rig.store.issue_grant(kind="anywhere", replaces=wifi)
        rig.store.remove(wifi)
        assert rig.store.redeem(move, "Android", "anywhere") is None
        assert rig.store.list_public() == []


# ── failure and recovery (5.5) ───────────────────────────────────────────────


class TestFailureAndRetry:
    async def test_a_failure_keeps_enabled_and_retries_on_the_renewal_schedule(self, rig):
        rig.pair()
        rig.outcomes = ["relay_unreachable", "ca_unreachable", "rate_limited", "internal",
                        "relay_unreachable"]
        mgr = rig.manager()
        await mgr.startup()
        asked = []
        for _ in range(5):
            await _until(lambda: mgr.state == "failed" and rig.clock.peek())
            assert rig.on_disk()["enabled"] is True          # a failure is not "off"
            (wait,) = (await rig.clock.waits())
            asked.append(wait)
            await rig.clock.advance(wait)
        await _on(mgr)
        assert asked == [60.0, 600.0, 6000.0, 86400.0, 86400.0]
        assert rig.obtained == 6 and (await rig.clock.waits()) == []
        assert all(p.stopped >= 1 for p in FakePipe.made[:-1]) and FakePipe.made[-1].stopped == 0

    async def test_no_retry_when_no_phone_is_paired(self, rig):
        rig.outcomes = ["ca_unreachable"]
        mgr = rig.manager()
        with pytest.raises(AnywhereFailed):
            await mgr.serve_code(rig.code)
        await rig.clock.advance(86400)
        assert rig.obtained == 1 and (await rig.clock.waits()) == [] and mgr.state == "off"

    async def test_a_code_request_during_the_wait_starts_an_attempt_now(self, rig):
        rig.pair()
        rig.outcomes = ["relay_unreachable"]
        mgr = rig.manager()
        await mgr.startup()
        await _until(lambda: mgr.state == "failed" and rig.clock.peek() == [60.0])
        assert await mgr.serve_code(rig.code)
        assert mgr.state == "on" and rig.obtained == 2
        assert (await rig.clock.waits()) == [300.0]                  # the pending retry is gone
        await rig.clock.advance(60)
        assert rig.obtained == 2 and len(FakePipe.made) == 2

    async def test_a_failed_request_with_a_phone_paired_fails_now_and_keeps_retrying(self, rig):
        rig.pair()
        rig.outcomes = ["relay_unreachable", "relay_unreachable"]
        mgr = rig.manager()
        await mgr.startup()
        await _until(lambda: mgr.state == "failed" and rig.clock.peek() == [60.0])
        with pytest.raises(AnywhereFailed):
            await mgr.serve_code(rig.code)
        assert mgr.state == "failed" and mgr.snapshot()["reason"] == "relay_unreachable"
        assert (await rig.clock.waits()) == [600.0]

    async def test_after_an_expired_certificate_the_retry_leaves_one_loop_and_one_watcher(self, rig):
        rig.pair()
        mgr = rig.manager(ct=True)
        await mgr.startup()
        await _on(mgr)
        await _until(lambda: len(rig.watchers) == 1)
        old = list(mgr._tasks)
        assert len(old) == 2
        await mgr._expired("certificate_refused")
        assert mgr.state == "failed" and not mgr.endpoint.ready
        assert rig.on_disk()["enabled"] is True
        assert (await rig.clock.waits()) == [60.0]
        await rig.clock.advance(60)
        await _on(mgr)
        await _until(lambda: len(rig.watchers) == 2)
        assert all(t.done() for t in old)
        assert len(mgr._tasks) == 2 and not any(t.done() for t in mgr._tasks)
        assert [t.done() for t in rig.watchers] == [True, False]     # never two watchers
        assert len(FakePipe.made) == 2 and FakePipe.made[0].stopped >= 1

    async def test_shutdown_stops_everything(self, rig):
        rig.pair()
        mgr = rig.manager(ct=True)
        await mgr.startup()
        await _on(mgr)
        await mgr.serve_code(rig.code)
        tasks = list(mgr._tasks)
        await mgr.shutdown()
        assert all(t.done() for t in tasks) and rig.clock.sleeping == []
        assert FakePipe.made[0].stopped >= 1


# ── the routes, against the real manager ─────────────────────────────────────


class TestRoutes:
    async def test_the_code_route_turns_it_on_and_answers_the_code(self, rig):
        mgr = rig.manager()
        async with _computer() as computer:
            assert (await computer.get("/api/v2/phone/anywhere")).json()["state"] == "off"
            r = await computer.post("/api/v2/phone/anywhere/grant")
            assert r.status_code == 200
            body = r.json()
            assert body == {"grant": body["grant"], "expires_in": 300,
                            "url": f"https://{mgr.host}/#pair={body['grant']}"}
            snap = (await computer.get("/api/v2/phone/anywhere")).json()
            assert (snap["state"], snap["relay_connected"], snap["enabled"]) == ("on", True, False)

    async def test_the_code_route_answers_the_failure_with_its_reason(self, rig):
        rig.outcomes = ["rate_limited"]
        mgr = rig.manager()
        async with _computer() as computer:
            r = await computer.post("/api/v2/phone/anywhere/grant")
            assert r.status_code == 409
            assert r.json() == {"detail": {"code": "anywhere_failed", "reason": "rate_limited"}}
            assert rig.store.anywhere_code_wait() is None and mgr.state == "off"
            assert (await computer.post("/api/v2/phone/anywhere/grant")).status_code == 200

    async def test_the_move_route_needs_the_tunnel_and_its_code_keeps_access_on(self, rig):
        app = _app()
        mgr = rig.manager()
        wifi = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=PHONE),
                                 base_url="http://192.168.1.2:8000", headers={"user-agent": "Android"})
        async with _computer(app) as computer, wifi:
            grant = (await computer.post("/api/v2/pairing/wifi-grant")).json()["grant"]
            assert (await wifi.post("/api/v2/pairing/redeem", json={"grant": grant})).status_code == 200
            # A phone can never turn it on.
            r = await wifi.post("/api/v2/phone/anywhere/move")
            assert r.status_code == 409 and r.json() == {"detail": {"code": "anywhere_off"}}
            assert FakePipe.made == []
            # A QR on the computer turns it on; the tunnel then drops.
            assert (await computer.post("/api/v2/phone/anywhere/grant")).status_code == 200
            (pipe,) = FakePipe.made
            pipe.connected = False
            r = await wifi.post("/api/v2/phone/anywhere/move")
            assert r.status_code == 409
            assert r.json() == {"detail": {"code": "anywhere_failed", "reason": "relay_unreachable"}}
            pipe.connected = True
            await rig.clock.advance(200)
            r = await wifi.post("/api/v2/phone/anywhere/move")
            assert r.status_code == 200
            assert r.json()["url"].startswith(f"https://{mgr.host}/#pair=") and r.json()["expires_in"] == 300
            # The QR's code expires at 300: the move code (500) keeps access on.
            await rig.clock.advance(100)
            assert mgr.state == "on"
            await rig.clock.advance(199)
            assert mgr.state == "on"
            await rig.clock.advance(1)
            await _until(lambda: mgr.state == "off")

    async def test_pairing_writes_enabled_and_removing_the_phone_turns_it_off(self, rig):
        app = _app()
        mgr = rig.manager()
        remote = httpx.AsyncClient(transport=httpx.ASGITransport(app=RemoteFlag(app), client=PHONE),
                                   base_url="https://phone.test", headers={"user-agent": "iPhone"})
        async with _computer(app) as computer, remote:
            grant = (await computer.post("/api/v2/phone/anywhere/grant")).json()["grant"]
            assert rig.on_disk().get("enabled", False) is False
            assert (await remote.post("/api/v2/pairing/redeem", json={"grant": grant})).status_code == 200
            assert rig.on_disk()["enabled"] is True
            (phone,) = (await computer.get("/api/v2/pairing/devices")).json()
            leftover = (await computer.post("/api/v2/phone/anywhere/grant")).json()["grant"]
            r = await computer.delete(f"/api/v2/pairing/devices/{phone['phone_id']}")
            assert r.status_code == 200
            # Off at once, by the removal call itself.
            assert mgr.state == "off" and rig.on_disk()["enabled"] is False
            assert FakePipe.made[0].stopped >= 1
            fresh = httpx.AsyncClient(transport=httpx.ASGITransport(app=RemoteFlag(app), client=PHONE),
                                      base_url="https://phone.test")
            async with fresh:
                r = await fresh.post("/api/v2/pairing/redeem", json={"grant": leftover})
                assert r.status_code == 410

    async def test_a_move_request_already_let_in_when_its_phone_is_removed_gets_no_code(self, rig):
        """The guard let the phone in, Remove ran, then the move handler ran:
        a code naming the removed phone would pair it back as a new phone."""
        rig.pair()
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        routes = FastAPI()                    # no guard: the caller below is what it had decided
        routes.include_router(phone_anywhere.router)

        async def let_in_before_remove(scope, receive, send):
            scope = dict(scope)
            scope["state"] = {"orbital_caller": paired_phones.Caller(
                kind="phone", phone_id="ph_removed", person="owner", role="owner", scope="machine")}
            await routes(scope, receive, send)

        phone = httpx.AsyncClient(transport=httpx.ASGITransport(app=let_in_before_remove, client=PHONE),
                                  base_url="http://192.168.1.2:8000")
        async with phone:
            r = await phone.post("/api/v2/phone/anywhere/move")
            assert r.status_code == 401 and r.json() == {"detail": {"code": "not_paired"}}
        assert rig.store.anywhere_code_wait() is None

    async def test_a_phone_that_tapped_the_move_cannot_pair_itself_back_after_remove(self, rig):
        app = _app()
        rig.pair()                            # an any-network phone keeps access on
        mgr = rig.manager()
        await mgr.startup()
        await _on(mgr)
        wifi = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=PHONE),
                                 base_url="http://192.168.1.2:8000", headers={"user-agent": "Android"})
        async with _computer(app) as computer, wifi:
            grant = (await computer.post("/api/v2/pairing/wifi-grant")).json()["grant"]
            assert (await wifi.post("/api/v2/pairing/redeem", json={"grant": grant})).status_code == 200
            url = (await wifi.post("/api/v2/phone/anywhere/move")).json()["url"]
            android = next(d for d in (await computer.get("/api/v2/pairing/devices")).json()
                           if d["kind"] == "wifi")
            assert (await computer.delete(f"/api/v2/pairing/devices/{android['phone_id']}")).status_code == 200
            moved = httpx.AsyncClient(transport=httpx.ASGITransport(app=RemoteFlag(app), client=PHONE),
                                      base_url="https://phone.test")
            async with moved:
                r = await moved.post("/api/v2/pairing/redeem", json={"grant": url.split("#pair=")[1]})
                assert r.status_code == 410
            kinds = [d["kind"] for d in (await computer.get("/api/v2/pairing/devices")).json()]
            assert kinds == ["anywhere"] and mgr.state == "on"
