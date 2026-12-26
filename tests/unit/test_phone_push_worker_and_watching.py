# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two gaps in the phone notifications (spec 211 follow-up, 2026-12-14).

1. A session pinned to a worker never buzzed when the worker finished: no
   management run happens there, and ``EventChoice`` ignored every
   ``sub_agent.*`` event. The worker's terminal broadcast now says whether
   the turn that ended was the user's own pinned turn (``pinned: true``,
   read off the same registry that stamps ``suppress_wake``), and only those
   buzz. A worker a management run dispatched never does: that run's own
   idle buzzes, once.

2. A just-locked phone counted as "open" and was skipped: any registered
   socket counted, and a suspended iOS page's socket stays registered until
   TCP breaks. A phone now counts as watching only through an event socket
   that was heard from recently (its pong) and has not said the page is
   hidden.
"""

from __future__ import annotations

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from agent_os.api import paired_phones
from agent_os.api.paired_phones import PhoneStore
from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
from agent_os.phone_push import webpush
from agent_os.phone_push.choice import EventChoice
from agent_os.phone_push.sender import PhonePush
from agent_os.phone_push.store import PushSubscriptions

P, S, H = "p1", "s1", "claude-code"


class FakeProjects:
    def __init__(self, prefs=None):
        self.prefs = prefs

    def get_project(self, pid):
        p = {"project_id": pid, "name": "Garden"}
        if self.prefs is not None:
            p["notification_prefs"] = self.prefs
        return p


# ── 1a. the terminal broadcast says whether the user's pinned turn ended ────


def _observer():
    am = MagicMock()
    am.inject_system_message = AsyncMock(return_value="suppressed")
    am.has_running_children = MagicMock(return_value=False)
    ws = MagicMock()
    obs = LifecycleObserver(am, ws)
    return obs, ws


def _broadcast(ws, event_type):
    got = [c.args[1] for c in ws.broadcast.call_args_list if c.args[1].get("type") == event_type]
    assert len(got) == 1, got
    return got[0]


async def _end(obs, kind):
    if kind == "completed":
        await obs.on_completed(P, H, "Wrote hello.txt", "t.jsonl", session_id=S)
    elif kind == "error":
        await obs.on_error(P, H, "provider down", "t.jsonl", session_id=S)
    else:
        await obs.on_failed(P, H, "background_send_exception", session_id=S)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completed", "error", "failed"])
async def test_a_pinned_turns_end_is_marked_pinned(kind):
    obs, ws = _observer()
    obs.set_dispatch_initiator(P, H, "user_pinned", session_id=S)
    await _end(obs, kind)
    assert _broadcast(ws, f"sub_agent.{kind}")["pinned"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("initiator", ["management_agent", "queue_item", "worker:codex"])
@pytest.mark.parametrize("kind", ["completed", "error", "failed"])
async def test_any_other_turns_end_is_not_marked(kind, initiator):
    obs, ws = _observer()
    obs.set_dispatch_initiator(P, H, initiator, session_id=S)
    await _end(obs, kind)
    assert "pinned" not in _broadcast(ws, f"sub_agent.{kind}")


@pytest.mark.asyncio
async def test_a_later_management_dispatch_to_the_same_worker_is_not_pinned():
    obs, ws = _observer()
    obs.set_dispatch_initiator(P, H, "user_pinned", session_id=S)
    obs.set_dispatch_initiator(P, H, "management_agent", session_id=S)
    await _end(obs, "completed")
    assert "pinned" not in _broadcast(ws, "sub_agent.completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completed", "error", "failed"])
async def test_the_hidden_memory_record_turn_is_not_marked(kind):
    """The record turn after a pinned turn is the daemon's own bookkeeping
    (``send(hidden=True)``): its end ("Recorded.") must not buzz the phone."""
    obs, ws = _observer()
    obs.set_dispatch_initiator(P, H, "user_pinned", session_id=S, hidden=True)
    await _end(obs, kind)
    assert "pinned" not in _broadcast(ws, f"sub_agent.{kind}")


@pytest.mark.asyncio
async def test_the_users_next_pinned_turn_after_a_record_turn_is_marked_again():
    obs, ws = _observer()
    obs.set_dispatch_initiator(P, H, "user_pinned", session_id=S, hidden=True)
    obs.set_dispatch_initiator(P, H, "user_pinned", session_id=S)
    await _end(obs, "completed")
    assert _broadcast(ws, "sub_agent.completed")["pinned"] is True


# ── 1b. which of those buzz ────────────────────────────────────────────────


def _choice(prefs=None):
    return EventChoice(FakeProjects(prefs))


def _done(**kw):
    return {"type": "sub_agent.completed", "handle": H, "session_id": S,
            "summary": "Wrote hello.txt", "pinned": True, **kw}


class TestPinnedWorkerChoice:
    def test_pinned_finish_is_task_completed(self):
        got = _choice().choose(P, _done())
        assert got == {"title": "Task completed", "body": "Wrote hello.txt", "urgency": "normal"}

    def test_body_is_cut_like_orbitals_own(self):
        got = _choice().choose(P, _done(summary="x" * 500))
        assert got["body"] == "x" * 100

    @pytest.mark.parametrize("summary", ["", "(no output)", None, "   "])
    def test_no_reply_reads_agent_finished(self, summary):
        assert _choice().choose(P, _done(summary=summary))["body"] == "Agent finished"

    def test_task_completed_pref_off(self):
        assert _choice({"task_completed": False}).choose(P, _done()) is None

    def test_a_dispatched_workers_finish_does_not_buzz(self):
        ev = _done()
        ev.pop("pinned")
        assert _choice().choose(P, ev) is None
        assert _choice().choose(P, _done(pinned=False)) is None

    @pytest.mark.parametrize("ev,body", [
        ({"type": "sub_agent.error", "error": "provider down"}, "provider down"),
        ({"type": "sub_agent.failed", "reason": "background_send_exception"},
         "background_send_exception"),
    ])
    def test_pinned_error_is_agent_error(self, ev, body):
        ev = {**ev, "handle": H, "session_id": S, "pinned": True}
        got = _choice().choose(P, ev)
        assert got == {"title": "Agent error", "body": body, "urgency": "high"}
        assert _choice({"errors": False}).choose(P, ev) is None
        ev.pop("pinned")
        assert _choice().choose(P, ev) is None

    def test_error_body_is_cut_to_100(self):
        got = _choice().choose(P, {"type": "sub_agent.error", "error": "e" * 300, "pinned": True})
        assert got["body"] == "e" * 100

    @pytest.mark.parametrize("t", ["sub_agent.stopped", "sub_agent.turn_interrupted",
                                   "sub_agent.queue_dropped", "sub_agent.status",
                                   "sub_agent.continued", "sub_agent.dispatched"])
    def test_a_stopped_or_cancelled_turn_never_buzzes(self, t):
        assert _choice().choose(P, {"type": t, "handle": H, "session_id": S, "pinned": True,
                                    "status": "idle"}) is None


# ── shared push rig ─────────────────────────────────────────────────────────


class RecordingPost:
    def __init__(self):
        self.calls = []

    async def __call__(self, url, headers, body):
        self.calls.append((url, headers, body))
        return 201


def _phone_sub(endpoint):
    key = ec.generate_private_key(ec.SECP256R1())
    pub = key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    auth = b"authsecret123456"
    sub = {"endpoint": endpoint, "keys": {
        "p256dh": base64.urlsafe_b64encode(pub).rstrip(b"=").decode(),
        "auth": base64.urlsafe_b64encode(auth).rstrip(b"=").decode()}}
    return sub, key, auth


def _sender(tmp_path, phones):
    post = RecordingPost()
    subs = PushSubscriptions(tmp_path / "subs.json")
    vapid = webpush.VapidKey.load_or_create(tmp_path / "vapid.pem")
    sender = PhonePush(subs, vapid, phones=lambda: phones, projects=FakeProjects(),
                       post=post, allow_loopback_http=True)
    return sender, subs, post


async def _event(sender, project_id, payload):
    """The hook, then the sends it queued."""
    await sender.on_event(project_id, payload)
    await asyncio.gather(*sender._senders.values())


def test_pinned_worker_finish_reaches_the_phone_once_with_its_session(tmp_path):
    phones = PhoneStore(tmp_path / "paired.json")
    pid, _ = phones.redeem(phones.issue_grant(), "iPhone")
    sender, subs, post = _sender(tmp_path, phones)
    sub, key, auth = _phone_sub("http://127.0.0.1:9/push/1")
    subs.put(pid, sub)
    asyncio.run(_event(sender, P, {"type": "sub_agent.completed", "project_id": P,
                                   "handle": H, "summary": "Wrote hello.txt",
                                   "session_id": S, "pinned": True}))
    assert len(post.calls) == 1
    msg = json.loads(webpush.decrypt(post.calls[0][2], key, auth))
    assert msg == {"title": "Garden · Task completed", "body": "Wrote hello.txt",
                   "data": {"project_id": P, "session_id": S}}


def test_dispatched_worker_then_management_idle_is_one_push(tmp_path):
    """A management run dispatches a worker: the worker's finish adds
    nothing; the run's own end is the one notification."""
    phones = PhoneStore(tmp_path / "paired.json")
    pid, _ = phones.redeem(phones.issue_grant(), "iPhone")
    sender, subs, post = _sender(tmp_path, phones)
    subs.put(pid, _phone_sub("http://127.0.0.1:9/push/1")[0])

    async def run():
        await _event(sender, P, {"type": "agent.status", "status": "running",
                                 "source": "management", "session_id": S})
        await _event(sender, P, {"type": "sub_agent.completed", "handle": H,
                                 "summary": "done", "session_id": S})
        await _event(sender, P, {"type": "agent.status", "status": "idle",
                                 "source": "management", "session_id": S})
    asyncio.run(run())
    assert len(post.calls) == 1


# ── 2. a phone counts as watching only if it really is ─────────────────────


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(paired_phones.time, "monotonic", c)
    return c


class TestWatching:
    def _store(self, tmp_path):
        s = PhoneStore(tmp_path / "paired.json")
        pid, _ = s.redeem(s.issue_grant(), "iPhone")
        return s, pid

    def test_a_socket_never_heard_on_the_event_stream_is_not_watching(self, tmp_path, clock):
        s, pid = self._store(tmp_path)
        closer = object()
        s.register_socket(pid, closer)          # e.g. the live browser view
        assert s.open_sockets(pid) == 1
        assert s.watching(pid) is False

    def test_heard_recently_is_watching_then_it_lapses(self, tmp_path, clock):
        s, pid = self._store(tmp_path)
        closer = object()
        s.register_socket(pid, closer)
        s.note_heard(pid, closer)
        assert s.watching(pid) is True
        clock.t += paired_phones.WATCH_WINDOW_S - 1
        assert s.watching(pid) is True
        s.note_heard(pid, closer)               # the pong
        clock.t += paired_phones.WATCH_WINDOW_S - 1
        assert s.watching(pid) is True
        clock.t += 2                            # a suspended page stops answering
        assert s.watching(pid) is False
        assert s.open_sockets(pid) == 1         # still open as far as TCP knows

    def test_hidden_is_not_watching_at_once_and_visible_again_is(self, tmp_path, clock):
        s, pid = self._store(tmp_path)
        closer = object()
        s.register_socket(pid, closer)
        s.note_heard(pid, closer)
        s.note_heard(pid, closer, hidden=True)
        assert s.watching(pid) is False
        s.note_heard(pid, closer)               # a pong while hidden keeps it hidden
        assert s.watching(pid) is False
        s.note_heard(pid, closer, hidden=False)
        assert s.watching(pid) is True

    def test_any_one_watching_socket_counts(self, tmp_path, clock):
        s, pid = self._store(tmp_path)
        a, b = object(), object()
        s.register_socket(pid, a)
        s.register_socket(pid, b)
        s.note_heard(pid, a, hidden=True)
        assert s.watching(pid) is False
        s.note_heard(pid, b)
        assert s.watching(pid) is True

    def test_closed_socket_forgets_its_state(self, tmp_path, clock):
        s, pid = self._store(tmp_path)
        closer = object()
        s.register_socket(pid, closer)
        s.note_heard(pid, closer)
        s.unregister_socket(pid, closer)
        assert s.watching(pid) is False
        s.note_heard(pid, closer)               # a late message after close
        assert s.watching(pid) is False
        assert s._heard == {}

    def test_sender_skips_only_a_watching_phone(self, tmp_path, clock):
        s, pid = self._store(tmp_path)
        sender, subs, post = _sender(tmp_path, s)
        subs.put(pid, _phone_sub("http://127.0.0.1:9/push/1")[0])
        closer = object()
        s.register_socket(pid, closer)
        s.note_heard(pid, closer)
        ev = {"type": "approval.request", "what": "Run: ls"}
        asyncio.run(_event(sender, P, ev))
        assert post.calls == []                 # on screen: it sees the card
        s.note_heard(pid, closer, hidden=True)  # locked
        asyncio.run(_event(sender, P, ev))
        assert len(post.calls) == 1
        s.note_heard(pid, closer, hidden=False)
        clock.t += paired_phones.WATCH_WINDOW_S + 1   # suspended, never said so
        asyncio.run(_event(sender, P, ev))
        assert len(post.calls) == 2


# ── 2b. the real /ws endpoint feeds it ─────────────────────────────────────


PHONE_ADDR = ("192.168.1.50", 50000)
MAC_ADDR = ("127.0.0.1", 50001)


@pytest.fixture
def real_app(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    from agent_os.api.app import create_app
    app = create_app(data_dir=str(tmp_path / "data"))
    monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset())
    yield app
    paired_phones.configure(None)


def _wait_for(pred, timeout=2.0):
    import time
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_ws_endpoint_marks_a_phone_watching_and_hidden(real_app):
    from fastapi.testclient import TestClient
    store = paired_phones.get_store()
    pid, cookie = store.redeem(store.issue_grant(), "iPhone")
    phone = TestClient(real_app, client=PHONE_ADDR)
    phone.cookies.set(paired_phones.COOKIE_NAME, cookie)
    with phone.websocket_connect("/ws") as ws:
        assert _wait_for(lambda: store.watching(pid))
        ws.send_json({"type": "visibility", "hidden": True})
        assert _wait_for(lambda: not store.watching(pid))
        assert store.open_sockets(pid) == 1
        ws.send_json({"type": "pong"})
        ws.send_json({"type": "subscribe", "project_ids": []})
        assert ws.receive_json()["type"] == "subscribed"
        assert store.watching(pid) is False     # still hidden
        ws.send_json({"type": "visibility", "hidden": False})
        assert _wait_for(lambda: store.watching(pid))
    assert _wait_for(lambda: store.open_sockets(pid) == 0)
    assert store.watching(pid) is False


def test_ws_endpoint_computer_window_unaffected(real_app):
    from fastapi.testclient import TestClient
    computer = TestClient(real_app, client=MAC_ADDR)
    with computer.websocket_connect("/ws") as ws:
        ws.send_json({"type": "visibility", "hidden": True})
        ws.send_json({"type": "subscribe", "project_ids": ["p1"]})
        assert ws.receive_json() == {"type": "subscribed", "project_ids": ["p1"]}
    assert paired_phones.get_store()._heard == {}


# ── a notification shows plain words, not markdown signs ───────────────────

@pytest.mark.parametrize("text,plain", [
    ("**Done.** The fix is in `choice.py`.", "Done. The fix is in choice.py."),
    ("## Result\n\n- **Cause:** a _hidden_ turn\n- *Change:* one line",
     "Result\n• Cause: a hidden turn\n• Change: one line"),
    ("See [the report](https://example.com/r) and ~~ignore~~ this.",
     "See the report and ignore this."),
    ("```python\nprint('hi')\n```\nran fine", "print('hi')\nran fine"),
    ("1. first\n2. __second__\n> quoted", "1. first\n2. second\nquoted"),
    # Not markdown: names with underscores, globs, arithmetic stay as written.
    ("renamed my_var_name and tests/**/*.py, 2 * 3 * 4", "renamed my_var_name and tests/**/*.py, 2 * 3 * 4"),
    ("", ""),
])
def test_plain_text_drops_markdown_signs(text, plain):
    from agent_os.phone_push.choice import plain_text
    assert plain_text(text) == plain


def test_a_pinned_finish_is_shown_without_markdown_signs():
    got = _choice().choose(P, _done(summary="**Fixed.** The phone is quiet for `Recorded.` now."))
    assert got["body"] == "Fixed. The phone is quiet for Recorded. now."


def test_a_management_finish_and_a_notify_are_shown_without_markdown_signs():
    c = _choice()
    c.choose(P, {"type": "agent.status", "status": "running", "session_id": S})
    got = c.choose(P, {"type": "agent.status", "status": "idle", "session_id": S,
                       "summary": "### Done\n**3 files** changed"})
    assert got["body"] == "Done\n3 files changed"
    got = c.choose(P, {"type": "agent.notify", "title": "**Build** ready",
                       "body": "Open `dist/` — *all green*"})
    assert (got["title"], got["body"]) == ("Build ready", "Open dist/ — all green")


def test_the_cut_is_made_after_the_signs_are_gone():
    got = _choice().choose(P, _done(summary="**" + "a" * 100 + "**"))
    assert got["body"] == "a" * 100
