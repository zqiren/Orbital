# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 211: the Mac sends phone notifications itself (web push, RFC 8291),
encrypted to the phone's keys, with its own VAPID keys, straight to the
phone vendor's push endpoint. No relay holds a subscription."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from agent_os.phone_push import webpush
from agent_os.phone_push.choice import EventChoice
from agent_os.phone_push.sender import PhonePush
from agent_os.phone_push.store import PushSubscriptions


def b64u(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# RFC 8291 Appendix A.
RFC_PLAINTEXT = b"When I grow up, I want to be a watermelon"
RFC_AS_PRIVATE = "yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"
RFC_UA_PRIVATE = "q1dXpw3UpT5VOmu_cf_v6ih07Aems3njxI-JWgLcM94"
RFC_UA_PUBLIC = ("BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4")
RFC_AUTH = "BTBZMqHH6r4Tts7J_aSIgg"
RFC_SALT = "DGv6ra1nlYgDCS1FRnbzlw"
RFC_BODY = (
    "DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN"
)


def _private(raw_b64u: str) -> ec.EllipticCurvePrivateKey:
    return ec.derive_private_key(int.from_bytes(b64u(raw_b64u), "big"), ec.SECP256R1())


class TestRfc8291:
    def test_matches_the_rfc_test_vector(self):
        body = webpush.encrypt(
            RFC_PLAINTEXT, b64u(RFC_UA_PUBLIC), b64u(RFC_AUTH),
            salt=b64u(RFC_SALT), as_private=_private(RFC_AS_PRIVATE),
        )
        assert body == b64u(RFC_BODY)

    def test_the_rfc_body_decrypts_with_the_phone_keys(self):
        out = webpush.decrypt(b64u(RFC_BODY), _private(RFC_UA_PRIVATE), b64u(RFC_AUTH))
        assert out == RFC_PLAINTEXT

    def test_round_trip_with_fresh_keys(self):
        phone = ec.generate_private_key(ec.SECP256R1())
        pub = phone.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        auth = b"0123456789abcdef"
        msg = json.dumps({"title": "需要批准", "body": "rm -rf build"}).encode()
        body = webpush.encrypt(msg, pub, auth)
        assert msg not in body
        assert webpush.decrypt(body, phone, auth) == msg

    def test_wrong_auth_secret_fails(self):
        phone = ec.generate_private_key(ec.SECP256R1())
        pub = phone.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        body = webpush.encrypt(b"x", pub, b"a" * 16)
        with pytest.raises(Exception):
            webpush.decrypt(body, phone, b"b" * 16)


class TestVapid:
    def test_key_is_made_once_and_kept(self, tmp_path):
        path = tmp_path / "vapid.pem"
        a = webpush.VapidKey.load_or_create(path)
        b = webpush.VapidKey.load_or_create(path)
        assert a.public_key_b64u == b.public_key_b64u
        assert len(b64u(a.public_key_b64u)) == 65
        if os.name != "nt":     # Windows has no owner-only mode bits; the user profile's ACL applies
            assert (path.stat().st_mode & 0o777) == 0o600

    def test_header_is_a_valid_es256_jwt_for_the_endpoint_origin(self, tmp_path):
        key = webpush.VapidKey.load_or_create(tmp_path / "vapid.pem")
        now = 1_800_000_000
        header = key.authorization("https://web.push.apple.com/QGuQyavXutnMH/abc", now=now)
        assert header.startswith("vapid t=")
        t_part, k_part = header[len("vapid "):].split(", ")
        token = t_part[2:]
        assert k_part == "k=" + key.public_key_b64u
        head_b64, claims_b64, sig_b64 = token.split(".")
        assert json.loads(b64u(head_b64)) == {"typ": "JWT", "alg": "ES256"}
        claims = json.loads(b64u(claims_b64))
        assert claims["aud"] == "https://web.push.apple.com"
        assert now < claims["exp"] <= now + 24 * 3600
        assert claims["sub"].startswith(("mailto:", "https://"))
        sig = b64u(sig_b64)
        assert len(sig) == 64
        der = encode_dss_signature(int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:], "big"))
        pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), b64u(key.public_key_b64u))
        pub.verify(der, f"{head_b64}.{claims_b64}".encode(), ec.ECDSA(hashes.SHA256()))


class FakeProjects:
    def __init__(self, prefs=None, name="Garden"):
        self.prefs = prefs
        self.name = name

    def get_project(self, pid):
        p = {"project_id": pid, "name": self.name}
        if self.prefs is not None:
            p["notification_prefs"] = self.prefs
        return p


class TestEventChoice:
    def choice(self, **kw):
        return EventChoice(FakeProjects(**kw))

    def test_approval_always_pushes(self):
        got = self.choice().choose("p1", {"type": "approval.request", "what": "Run shell: ls"})
        assert got["title"] == "Agent needs approval"
        assert got["body"] == "Run shell: ls"
        assert got["urgency"] == "high"

    def test_scheduled_approval_title(self):
        got = self.choice().choose("p1", {"type": "approval.request", "tool_args": {"a": 1},
                                          "trigger_source": "schedule"})
        assert got["title"] == "(scheduled) Agent needs approval"

    def test_budget_events(self):
        c = self.choice()
        assert c.choose("p1", {"type": "budget.exhausted"})["title"] == "Budget exhausted"
        got = c.choose("p1", {"type": "budget.threshold", "pct": 90})
        assert got["title"] == "Budget warning" and "90%" in got["body"]

    def test_agent_error_respects_pref(self):
        ev = {"type": "agent.status", "status": "error", "reason": "provider down"}
        assert self.choice().choose("p1", ev)["title"] == "Agent error"
        assert self.choice(prefs={"errors": False}).choose("p1", ev) is None

    def test_other_events_never_push(self):
        c = self.choice()
        for ev in ({"type": "chat.stream_delta"}, {"type": "agent.status", "status": "running"},
                   {"type": "pairing.changed"}):
            assert c.choose("p1", ev) is None

    def test_task_completed_after_a_run(self):
        c = self.choice()
        assert c.choose("p1", {"type": "agent.status", "status": "idle", "session_id": "s1"}) is None
        assert c.choose("p1", {"type": "agent.status", "status": "running",
                               "source": "management", "session_id": "s1"}) is None
        got = c.choose("p1", {"type": "agent.status", "status": "idle", "session_id": "s1"})
        assert got["title"] == "Task completed"
        # Once per run.
        assert c.choose("p1", {"type": "agent.status", "status": "idle", "session_id": "s1"}) is None

    def test_task_completed_respects_pref(self):
        c = self.choice(prefs={"task_completed": False})
        c.choose("p1", {"type": "agent.status", "status": "running", "source": "management",
                        "session_id": "s1"})
        assert c.choose("p1", {"type": "agent.status", "status": "idle", "session_id": "s1"}) is None

    def test_notify_limited_to_five_an_hour_per_project(self):
        c = self.choice()
        ev = {"type": "agent.notify", "title": "Build done", "body": "All green", "urgency": "normal"}
        got = [c.choose("p1", ev) for _ in range(7)]
        assert [g is not None for g in got] == [True] * 5 + [False] * 2
        assert got[0]["title"] == "Build done"
        # Another project has its own five.
        assert c.choose("p2", ev) is not None

    def test_notify_window_slides(self, monkeypatch):
        c = self.choice()
        clock = [1000.0]
        monkeypatch.setattr("agent_os.phone_push.choice.time.time", lambda: clock[0])
        ev = {"type": "agent.notify", "title": "t", "body": "b"}
        for _ in range(5):
            assert c.choose("p1", ev) is not None
        assert c.choose("p1", ev) is None
        clock[0] += 3601
        assert c.choose("p1", ev) is not None

    def test_notify_low_urgency_and_prefs(self):
        c = self.choice(prefs={"agent_messages": False})
        assert c.choose("p1", {"type": "agent.notify", "title": "t", "body": "b", "urgency": "low"}) is None
        assert c.choose("p1", {"type": "agent.notify", "title": "t", "body": "b"}) is None
        assert c.choose("p1", {"type": "agent.notify", "title": "t", "body": "b",
                               "urgency": "high"}) is not None


class FakePhones:
    def __init__(self, ids, watching=()):
        self.ids = set(ids)
        self.on_screen = set(watching)

    def get(self, pid):
        return {"phone_id": pid} if pid in self.ids else None

    def watching(self, pid):
        return pid in self.on_screen


def _phone_sub(endpoint):
    key = ec.generate_private_key(ec.SECP256R1())
    pub = key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    auth = b"authsecret123456"
    sub = {"endpoint": endpoint, "keys": {
        "p256dh": base64.urlsafe_b64encode(pub).rstrip(b"=").decode(),
        "auth": base64.urlsafe_b64encode(auth).rstrip(b"=").decode()}}
    return sub, key, auth


class TestStore:
    def test_put_get_remove_persist(self, tmp_path):
        path = tmp_path / "subs.json"
        s = PushSubscriptions(path)
        sub, _, _ = _phone_sub("https://web.push.apple.com/x")
        s.put("ph_1", sub)
        assert PushSubscriptions(path).get("ph_1")["endpoint"] == sub["endpoint"]
        s.remove("ph_1")
        assert PushSubscriptions(path).get("ph_1") is None

    def test_damaged_file_reads_empty(self, tmp_path):
        path = tmp_path / "subs.json"
        path.write_text("{nope")
        assert PushSubscriptions(path).all() == {}

    def test_endpoint_must_be_a_push_service(self):
        ok = webpush.endpoint_allowed
        assert ok("https://web.push.apple.com/abc")
        assert ok("https://fcm.googleapis.com/fcm/send/abc")
        assert ok("https://updates.push.services.mozilla.com/wpush/v2/abc")
        assert ok("https://wns2-db5p.notify.windows.com/w/?token=abc")
        assert not ok("http://web.push.apple.com/abc")
        assert not ok("https://evil.example.com/abc")
        assert not ok("https://push.apple.com.evil.example/abc")
        assert not ok("http://127.0.0.1:9/abc")
        assert ok("http://127.0.0.1:9/abc", allow_loopback_http=True)
        assert not ok("http://10.0.0.1:9/abc", allow_loopback_http=True)


class RecordingPost:
    def __init__(self, status=201):
        self.calls = []
        self.status = status

    async def __call__(self, url, headers, body):
        self.calls.append((url, headers, body))
        return self.status


def _push(tmp_path, phones, post, prefs=None):
    subs = PushSubscriptions(tmp_path / "subs.json")
    vapid = webpush.VapidKey.load_or_create(tmp_path / "vapid.pem")
    sender = PhonePush(subs, vapid, phones=lambda: phones, projects=FakeProjects(prefs=prefs),
                       post=post, allow_loopback_http=True)
    return sender, subs


async def _event(sender, project_id, payload):
    """The hook, then the sends it queued."""
    await sender.on_event(project_id, payload)
    await asyncio.gather(*sender._senders.values())


class TestSender:
    def test_sends_encrypted_with_project_name_and_title(self, tmp_path):
        post = RecordingPost()
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        sub, key, auth = _phone_sub("http://127.0.0.1:9/push/1")
        subs.put("ph_1", sub)
        asyncio.run(_event(sender, "p1", {"type": "approval.request", "what": "Run: ls",
                                          "session_id": "s1"}))
        assert len(post.calls) == 1
        url, headers, body = post.calls[0]
        assert url == "http://127.0.0.1:9/push/1"
        assert headers["Content-Encoding"] == "aes128gcm"
        assert headers["Authorization"].startswith("vapid t=")
        assert headers["Urgency"] == "high"
        assert int(headers["TTL"]) > 0
        msg = json.loads(webpush.decrypt(body, key, auth))
        assert msg["title"] == "Garden · Agent needs approval"
        assert msg["body"] == "Run: ls"
        assert msg["data"] == {"project_id": "p1", "session_id": "s1"}

    def test_removed_phone_gets_nothing_and_its_subscription_dies(self, tmp_path):
        post = RecordingPost()
        phones = FakePhones({"ph_1"})
        sender, subs = _push(tmp_path, phones, post)
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/1")
        subs.put("ph_1", sub)
        phones.ids.clear()  # Remove on the Mac
        asyncio.run(_event(sender, "p1", {"type": "approval.request", "what": "x"}))
        assert post.calls == []
        assert subs.get("ph_1") is None

    def test_phone_with_the_app_on_screen_is_not_buzzed(self, tmp_path):
        # "On screen" is PhoneStore.watching (a recent pong, page not hidden),
        # not a bare open socket: see test_phone_push_worker_and_watching.py.
        post = RecordingPost()
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}, {"ph_1"}), post)
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/1")
        subs.put("ph_1", sub)
        asyncio.run(_event(sender, "p1", {"type": "approval.request", "what": "x"}))
        assert post.calls == []

    def test_gone_subscription_is_dropped(self, tmp_path):
        post = RecordingPost(status=410)
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/1")
        subs.put("ph_1", sub)
        asyncio.run(_event(sender, "p1", {"type": "budget.exhausted"}))
        assert len(post.calls) == 1
        assert subs.get("ph_1") is None

    def test_uninteresting_event_sends_nothing(self, tmp_path):
        post = RecordingPost()
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/1")
        subs.put("ph_1", sub)
        asyncio.run(_event(sender, "p1", {"type": "chat.stream_delta", "text": "hi"}))
        assert post.calls == []

    def test_a_failing_post_never_raises(self, tmp_path):
        async def boom(url, headers, body):
            raise OSError("network down")
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), boom)
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/1")
        subs.put("ph_1", sub)
        asyncio.run(_event(sender, "p1", {"type": "budget.exhausted"}))
        assert subs.get("ph_1") is not None

    def test_a_failing_post_is_logged_and_the_next_one_still_goes(self, tmp_path, caplog):
        sent = []

        async def post(url, headers, body):
            sent.append(body)
            if len(sent) == 1:
                raise OSError("network down")
            return 201
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        subs.put("ph_1", _phone_sub("http://127.0.0.1:9/push/1")[0])

        async def run():
            await sender.on_event("p1", {"type": "budget.exhausted"})
            await _event(sender, "p1", {"type": "budget.exhausted"})
        with caplog.at_level("WARNING", logger="agent_os.phone_push.sender"):
            asyncio.run(run())
        assert len(sent) == 2
        assert any("ph_1 failed: OSError" in r.getMessage() for r in caplog.records)


class GatedPost:
    """A push service that answers nothing until ``gate`` opens."""

    def __init__(self, blocked=None, status=201):
        self.gate = asyncio.Event()
        self.started = asyncio.Event()
        self.blocked = blocked      # only this endpoint; None = all
        self.status = status
        self.calls = []

    async def __call__(self, url, headers, body):
        self.calls.append((url, body))
        self.started.set()
        if self.blocked is None or url == self.blocked:
            await self.gate.wait()
        return self.status


class FakeSocket:
    def __init__(self):
        self.got = asyncio.Queue()

    async def send_json(self, payload):
        self.got.put_nowait(payload)


def _approval(what):
    return {"type": "approval.request", "what": what, "session_id": "s1"}


class TestSlowPushService:
    """The broadcast pipeline waits for its hooks: the push must not."""

    URL_1, URL_2 = "http://127.0.0.1:9/push/1", "http://127.0.0.1:9/push/2"

    def _bodies(self, post, url, key, auth):
        return [json.loads(webpush.decrypt(b, key, auth))["body"]
                for u, b in post.calls if u == url]

    @pytest.mark.asyncio
    async def test_live_events_and_later_hooks_do_not_wait_for_it(self, tmp_path):
        from agent_os.api.ws import WebSocketManager
        post = GatedPost()
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        subs.put("ph_1", _phone_sub(self.URL_1)[0])
        ws, sock, seen = WebSocketManager(), FakeSocket(), []

        async def slow_ordered_hook(project_id, payload):
            """The pipeline still waits for a hook, so it keeps its order."""
            seen.append(("start", payload["what"]))
            await asyncio.sleep(0.01)
            seen.append(("end", payload["what"]))
        ws.add_broadcast_hook(sender.on_event)
        ws.add_broadcast_hook(slow_ordered_hook)
        ws.connect(sock)
        ws.subscribe(sock, ["p1"])
        try:
            for what in ("one", "two", "three"):
                ws.broadcast("p1", _approval(what))
            got = [(await asyncio.wait_for(sock.got.get(), 5))["what"] for _ in range(3)]
            assert got == ["one", "two", "three"]
            await asyncio.wait_for(post.started.wait(), 5)
            for _ in range(500):
                if len(seen) == 6:
                    break
                await asyncio.sleep(0.01)
            assert seen == [(step, what) for what in got for step in ("start", "end")]
            assert not post.gate.is_set() and len(post.calls) == 1
            post.gate.set()
            await asyncio.gather(*sender._senders.values())
            assert len(post.calls) == 3
        finally:
            ws._drain_task.cancel()

    @pytest.mark.asyncio
    async def test_one_phone_keeps_its_order_and_does_not_hold_up_another(self, tmp_path):
        post = GatedPost(blocked=self.URL_1)
        sender, subs = _push(tmp_path, FakePhones({"ph_1", "ph_2"}), post)
        sub1, key1, auth1 = _phone_sub(self.URL_1)
        sub2, key2, auth2 = _phone_sub(self.URL_2)
        subs.put("ph_1", sub1)
        subs.put("ph_2", sub2)
        for what in ("one", "two", "three"):
            await sender.on_event("p1", _approval(what))
        await asyncio.wait_for(sender._senders["ph_2"], 5)
        assert self._bodies(post, self.URL_2, key2, auth2) == ["one", "two", "three"]
        assert self._bodies(post, self.URL_1, key1, auth1) == ["one"]
        post.gate.set()
        await asyncio.wait_for(sender._senders["ph_1"], 5)
        assert self._bodies(post, self.URL_1, key1, auth1) == ["one", "two", "three"]
        assert sender._queued == {} and sender._senders == {}

    @pytest.mark.asyncio
    async def test_the_waiting_messages_are_bounded_and_the_newest_are_kept(
            self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr("agent_os.phone_push.sender.MAX_QUEUED", 2)
        post = GatedPost()
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        sub, key, auth = _phone_sub(self.URL_1)
        subs.put("ph_1", sub)
        await sender.on_event("p1", _approval("sending"))
        await asyncio.wait_for(post.started.wait(), 5)
        with caplog.at_level("WARNING", logger="agent_os.phone_push.sender"):
            for what in ("one", "two", "three"):
                await sender.on_event("p1", _approval(what))
        assert any("dropped the oldest" in r.getMessage() for r in caplog.records)
        post.gate.set()
        await asyncio.wait_for(sender._senders["ph_1"], 5)
        assert self._bodies(post, self.URL_1, key, auth) == ["sending", "two", "three"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("gone", ["removed_on_the_mac", "subscription_expired"])
    async def test_a_phone_gone_while_messages_wait_gets_no_more(self, tmp_path, gone):
        post = GatedPost(status=410 if gone == "subscription_expired" else 201)
        phones = FakePhones({"ph_1"})
        sender, subs = _push(tmp_path, phones, post)
        subs.put("ph_1", _phone_sub(self.URL_1)[0])
        await sender.on_event("p1", _approval("one"))
        await sender.on_event("p1", _approval("two"))
        await asyncio.wait_for(post.started.wait(), 5)
        if gone == "removed_on_the_mac":
            phones.ids.clear()
        post.gate.set()
        await asyncio.wait_for(sender._senders["ph_1"], 5)
        assert len(post.calls) == 1

    async def _one_sending_two_waiting(self, tmp_path, phones=None):
        post = GatedPost()
        sender, subs = _push(tmp_path, phones or FakePhones({"ph_1"}), post)
        sub, key, auth = _phone_sub(self.URL_1)
        subs.put("ph_1", sub)
        for what in ("one", "two", "three"):
            await sender.on_event("p1", _approval(what))
        await asyncio.wait_for(post.started.wait(), 5)
        return sender, post, lambda: self._bodies(post, self.URL_1, key, auth)

    @pytest.mark.asyncio
    async def test_a_cancelled_sender_leaves_no_queue_or_task(self, tmp_path):
        sender, post, sent = await self._one_sending_two_waiting(tmp_path)
        task = sender._senders["ph_1"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert sender._queued == {} and sender._senders == {}
        post.gate.set()
        await _event(sender, "p1", _approval("after"))   # the phone still works
        assert sent() == ["one", "after"]

    @pytest.mark.asyncio
    async def test_close_ends_the_sends_without_delivering_the_rest(self, tmp_path):
        sender, post, sent = await self._one_sending_two_waiting(tmp_path)
        task = sender._senders["ph_1"]
        await asyncio.wait_for(sender.close(), 5)        # the gate never opened
        assert task.cancelled()
        assert sender._queued == {} and sender._senders == {}
        post.gate.set()
        await sender.on_event("p1", _approval("late"))
        assert sender._queued == {} and sender._senders == {}
        assert sent() == ["one"]
        await sender.close()                             # twice is harmless

    @pytest.mark.asyncio
    async def test_close_before_a_sender_took_its_first_step(self, tmp_path):
        post = GatedPost()
        sender, subs = _push(tmp_path, FakePhones({"ph_1"}), post)
        subs.put("ph_1", _phone_sub(self.URL_1)[0])
        await sender.on_event("p1", _approval("one"))
        await asyncio.wait_for(sender.close(), 5)
        assert post.calls == [] and sender._queued == {} and sender._senders == {}

    @pytest.mark.asyncio
    async def test_a_phone_opened_while_messages_wait_is_not_buzzed(self, tmp_path):
        phones = FakePhones({"ph_1"})
        sender, post, sent = await self._one_sending_two_waiting(tmp_path, phones)
        phones.on_screen.add("ph_1")
        post.gate.set()
        await asyncio.wait_for(sender._senders["ph_1"], 5)
        assert sent() == ["one"]
        phones.on_screen.clear()                         # locked again
        await _event(sender, "p1", _approval("four"))
        assert sent() == ["one", "four"]


# ── routes, behind the spec 210 guard ───────────────────────────────────────

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from agent_os.api import paired_phones  # noqa: E402
from agent_os.api.routes import phone_push as phone_push_routes  # noqa: E402

PHONE_ADDR = ("192.168.1.50", 50000)
MAC_ADDR = ("127.0.0.1", 50001)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    phones = paired_phones.PhoneStore(tmp_path / "paired_devices.json")
    paired_phones.configure(phones)
    monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset())
    post = RecordingPost()
    subs = PushSubscriptions(tmp_path / "subs.json")
    vapid = webpush.VapidKey.load_or_create(tmp_path / "vapid.pem")
    sender = PhonePush(subs, vapid, phones=paired_phones.get_store, projects=FakeProjects(),
                       post=post, allow_loopback_http=True)
    phone_push_routes.configure(sender)
    app = FastAPI()
    app.include_router(phone_push_routes.router)
    app.add_middleware(paired_phones.PairingGuard)
    phone_id, cookie = phones.redeem(phones.issue_grant(), "iPhone")
    yield {"app": app, "phones": phones, "sender": sender, "post": post, "subs": subs,
           "phone_id": phone_id, "cookie": cookie}
    paired_phones.configure(None)
    phone_push_routes.configure(None)


def _phone_client(rig):
    c = TestClient(rig["app"], client=PHONE_ADDR)
    c.cookies.set(paired_phones.COOKIE_NAME, rig["cookie"])
    return c


class TestRoutes:
    def test_unpaired_caller_is_refused(self, rig):
        c = TestClient(rig["app"], client=PHONE_ADDR)
        assert c.get("/api/v2/phone-push").status_code == 401
        assert c.put("/api/v2/phone-push/subscription", json={}).status_code == 401

    def test_phone_reads_key_and_subscribes(self, rig):
        c = _phone_client(rig)
        r = c.get("/api/v2/phone-push")
        assert r.status_code == 200
        assert r.json() == {"vapid_key": rig["sender"].vapid.public_key_b64u, "subscribed": False}
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/a")
        assert c.put("/api/v2/phone-push/subscription", json=sub).status_code == 200
        assert rig["subs"].get(rig["phone_id"])["endpoint"] == sub["endpoint"]
        assert c.get("/api/v2/phone-push").json()["subscribed"] is True
        assert c.delete("/api/v2/phone-push/subscription").status_code == 200
        assert rig["subs"].get(rig["phone_id"]) is None

    def test_endpoint_off_the_push_services_is_refused(self, rig):
        sub, _, _ = _phone_sub("https://evil.example.com/collect")
        r = _phone_client(rig).put("/api/v2/phone-push/subscription", json=sub)
        assert r.status_code == 400
        assert r.json()["detail"]["code"] == "endpoint_not_allowed"

    def test_bad_keys_are_refused(self, rig):
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/a")
        sub["keys"]["auth"] = "c2hvcnQ"
        assert _phone_client(rig).put("/api/v2/phone-push/subscription", json=sub).status_code == 400

    def test_the_computer_cannot_subscribe(self, rig):
        sub, _, _ = _phone_sub("http://127.0.0.1:9/push/a")
        r = TestClient(rig["app"], client=MAC_ADDR).put("/api/v2/phone-push/subscription", json=sub)
        assert r.status_code == 403

    def test_remove_on_the_mac_ends_the_subscription(self, rig):
        sub, key, auth = _phone_sub("http://127.0.0.1:9/push/a")
        _phone_client(rig).put("/api/v2/phone-push/subscription", json=sub)
        asyncio.run(_event(rig["sender"], "p1", {"type": "budget.exhausted"}))
        assert len(rig["post"].calls) == 1
        msg = json.loads(webpush.decrypt(rig["post"].calls[0][2], key, auth))
        assert msg["title"] == "Garden · Budget exhausted"
        rig["phones"].remove(rig["phone_id"])
        asyncio.run(_event(rig["sender"], "p1", {"type": "budget.exhausted"}))
        assert len(rig["post"].calls) == 1
        assert rig["subs"].get(rig["phone_id"]) is None
