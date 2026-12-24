# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Native banners from the desktop app (agent_os/desktop/notify.py).

What notifies and its words are the phone's (``phone_push.choice``); these
tests pin that the two agree, that a window in front stays quiet, that a run
outside the app does nothing, and where a click goes. The operating systems'
own calls are faked: the real prompt, banner and click are checked on the CI
installers.
"""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import MagicMock

import pytest

from agent_os.desktop import notify, open_project, tray
from agent_os.phone_push.sender import PhonePush

P, S = "p1", "s1"


class FakeProjects:
    def __init__(self, prefs=None):
        self.prefs = prefs

    def get_project(self, pid):
        p = {"project_id": pid, "name": "Garden"}
        if self.prefs is not None:
            p["notification_prefs"] = self.prefs
        return p


class Shell:
    def __init__(self):
        self.shown = []

    def show(self, message):
        self.shown.append(message)


@pytest.fixture(autouse=True)
def _no_shell():
    notify.register_shell(None)
    yield
    notify.register_shell(None)


@pytest.fixture
def shell():
    s = Shell()
    notify.register_shell(s)
    return s


def _status(status, **extra):
    return {"type": "agent.status", "status": status, "source": "management",
            "session_id": S, **extra}


APPROVAL = {"type": "approval.request", "session_id": S, "what": "Run: ls"}
QUESTION = {"type": "approval.request", "session_id": S, "kind": "question",
            "what": "Sub-agent codex asks: Which one?"}
NOTIFY = {"type": "agent.notify", "session_id": S, "title": "**Ready**",
          "body": "See `a.md`", "urgency": "normal"}


async def _send(hook, *events):
    for e in events:
        await hook.on_event(P, e)


# ── what notifies ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("events, title, body", [
    ([APPROVAL], "Garden · Agent needs approval", "Run: ls"),
    ([QUESTION], "Garden · Agent needs approval", "Sub-agent codex asks: Which one?"),
    ([_status("running"), _status("idle", summary="**Done.**")],
     "Garden · Task completed", "Done."),
    ([_status("running"), _status("error", reason="No key")], "Garden · Agent error", "No key"),
    ([NOTIFY], "Garden · Ready", "See a.md"),
])
async def test_a_banner_for_each_event_that_buzzes_the_phone(shell, events, title, body):
    await _send(notify.DesktopNotify(FakeProjects()), *events)
    assert shell.shown == [{"title": title, "body": body,
                            "data": {"project_id": P, "session_id": S}}]


@pytest.mark.parametrize("events", [
    [{"type": "agent.activity", "session_id": S}],
    [_status("running")],
    [_status("idle")],  # no run ended
    [{**NOTIFY, "urgency": "low"}],
])
async def test_nothing_for_the_rest(shell, events):
    await _send(notify.DesktopNotify(FakeProjects()), *events)
    assert shell.shown == []


async def test_the_projects_own_choices_are_kept(shell):
    hook = notify.DesktopNotify(FakeProjects(
        {"task_completed": False, "errors": False, "agent_messages": False}))
    await _send(hook, _status("running"), _status("idle"), _status("error"), NOTIFY)
    assert shell.shown == []


async def test_a_run_that_began_before_the_window_existed_still_ends_in_a_banner():
    hook = notify.DesktopNotify(FakeProjects())
    await _send(hook, _status("running"))
    s = Shell()
    notify.register_shell(s)
    await _send(hook, _status("idle"))
    assert len(s.shown) == 1


async def test_the_words_are_the_phones(shell):
    projects = FakeProjects()
    hook = notify.DesktopNotify(projects)
    phone = PhonePush(MagicMock(), MagicMock(), phones=lambda: None, projects=projects)
    for e in (APPROVAL, NOTIFY):
        await _send(hook, e)
        chosen = phone._choice.choose(P, e)
        assert json.loads(phone._message(P, e, chosen)) == shell.shown[-1]


async def test_no_shell_is_a_quiet_no_op():
    await _send(notify.DesktopNotify(FakeProjects()), APPROVAL)
    notify.request_permission()


async def test_a_failing_shell_never_raises():
    s = MagicMock()
    s.show.side_effect = RuntimeError
    s.request_permission.side_effect = RuntimeError
    notify.register_shell(s)
    await _send(notify.DesktopNotify(FakeProjects()), APPROVAL)
    notify.request_permission()


# ── macOS ───────────────────────────────────────────────────────────────────

MSG = {"title": "Garden · Task completed", "body": "Done.",
       "data": {"project_id": P, "session_id": S}}


def _mac(front=False):
    un, center, opened = MagicMock(name="UN"), MagicMock(name="center"), []
    banners = notify.MacBanners(un, center, frontmost=lambda: front,
                                open_target=lambda *a: opened.append(a),
                                on_main=lambda f: f())
    return banners, un, center, opened


def test_mac_shows_the_message():
    banners, un, center, _ = _mac()
    banners.show(MSG)
    content = un.UNMutableNotificationContent.alloc().init()
    content.setTitle_.assert_called_once_with(MSG["title"])
    content.setBody_.assert_called_once_with("Done.")
    content.setUserInfo_.assert_called_once_with(MSG["data"])
    center.addNotificationRequest_withCompletionHandler_.assert_called_once()


def test_mac_stays_quiet_while_the_window_is_in_front():
    banners, _un, center, _ = _mac(front=True)
    banners.show(MSG)
    center.addNotificationRequest_withCompletionHandler_.assert_not_called()


def test_mac_asks_once_however_many_sends():
    banners, _un, center, _ = _mac()
    center.requestAuthorizationWithOptions_completionHandler_.assert_not_called()
    notify.register_shell(banners)
    for _ in range(3):
        notify.request_permission()
    center.requestAuthorizationWithOptions_completionHandler_.assert_called_once()


def test_mac_a_click_opens_the_session(monkeypatch):
    banners, un, _center, opened = _mac()
    monkeypatch.setattr(notify, "_in_background", lambda f: f())
    un.UNNotificationDefaultActionIdentifier = "default"
    response = MagicMock()
    response.actionIdentifier.return_value = "default"
    response.notification().request().content().userInfo.return_value = MSG["data"]
    banners.clicked(response)
    assert opened == [(P, S)]
    response.actionIdentifier.return_value = "dismiss"
    banners.clicked(response)
    assert opened == [(P, S)]


@pytest.mark.parametrize("active, visible, front", [
    (True, True, True), (True, False, False), (False, True, False)])
def test_mac_in_front_means_active_with_its_window_on_screen(monkeypatch, active, visible, front):
    appkit = types.ModuleType("AppKit")
    appkit.NSApplication = MagicMock()
    appkit.NSApplication.sharedApplication().isActive.return_value = active
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    window = MagicMock()
    window.native.isVisible.return_value = visible
    assert notify._mac_frontmost(window) is front


@pytest.mark.parametrize("bundle_id", [None, "org.python.python"])
def test_outside_the_app_macos_is_never_asked(monkeypatch, bundle_id):
    """``currentNotificationCenter`` throws in a process without an app
    bundle, and in python's own it would speak for Python."""
    appkit, un = types.ModuleType("AppKit"), types.ModuleType("UserNotifications")
    appkit.NSBundle = MagicMock()
    appkit.NSBundle.mainBundle().bundleIdentifier.return_value = bundle_id
    un.UNUserNotificationCenter = MagicMock()
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "UserNotifications", un)
    monkeypatch.setattr(notify.sys, "platform", "darwin")
    notify.start(MagicMock(), MagicMock(), on_main=lambda f: f())
    un.UNUserNotificationCenter.currentNotificationCenter.assert_not_called()
    assert notify._shell is None


def test_a_missing_framework_leaves_the_app_running(monkeypatch):
    monkeypatch.setitem(sys.modules, "AppKit", None)
    monkeypatch.setitem(sys.modules, "UserNotifications", None)
    monkeypatch.setattr(notify.sys, "platform", "darwin")
    notify.start(MagicMock(), MagicMock(), on_main=lambda f: f())
    assert notify._shell is None


@pytest.mark.skipif(sys.platform != "darwin", reason="needs pyobjc")
def test_mac_delegate_shows_and_answers_through_real_pyobjc():
    un = pytest.importorskip("UserNotifications")
    clicked = []
    delegate = notify._mac_delegate_class().alloc().init()
    delegate.on_click = clicked.append
    done = []
    delegate.userNotificationCenter_willPresentNotification_withCompletionHandler_(
        None, None, done.append)
    assert done == [un.UNNotificationPresentationOptionBanner
                    | un.UNNotificationPresentationOptionList]
    delegate.userNotificationCenter_didReceiveNotificationResponse_withCompletionHandler_(
        None, None, lambda: done.append("answered"))
    assert clicked == [None] and done[-1] == "answered"
    # The system hands both a block; pyobjc needs its signature to call it.
    for name in ("willPresentNotification", "didReceiveNotificationResponse"):
        method = getattr(type(delegate),
                         f"userNotificationCenter_{name}_withCompletionHandler_")
        assert "callable" in method.__metadata__()["arguments"][4]


# ── Windows (the tray icon's balloon, faked) ────────────────────────────────


class FakeIcon:
    def __init__(self):
        self.plain = []
        self._message_handlers = {tray._WM_TRAY: lambda w, l: self.plain.append(l)}
        self.notes = []

    def notify(self, message, title=None):
        self.notes.append((title, message))


@pytest.fixture
def icon(monkeypatch):
    i = FakeIcon()
    monkeypatch.setattr(tray, "_icon", i)
    monkeypatch.setattr(tray, "_balloon_click", None)
    monkeypatch.setattr(notify, "_in_background", lambda f: f())
    tray._hook_balloon_click(i)
    return i


def test_windows_shows_a_balloon_and_a_click_opens_the_session(icon):
    opened = []
    notify.WindowsBanners(frontmost=lambda: False,
                          open_target=lambda *a: opened.append(a)).show(MSG)
    assert icon.notes == [(MSG["title"], "Done.")]
    icon._message_handlers[tray._WM_TRAY](0, tray._NIN_BALLOONUSERCLICK)
    assert opened == [(P, S)] and icon.plain == []
    # Every other mouse message still reaches the tray icon.
    icon._message_handlers[tray._WM_TRAY](0, 0x0202)
    assert icon.plain == [0x0202]


def test_windows_stays_quiet_while_the_window_is_in_front(icon):
    notify.WindowsBanners(frontmost=lambda: True, open_target=MagicMock()).show(MSG)
    assert icon.notes == []


def test_windows_texts_fit_the_balloons_fields(icon):
    notify.WindowsBanners(frontmost=lambda: False, open_target=MagicMock()).show(
        {**MSG, "title": "😀" * 60, "body": "字" * 400})
    title, body = icon.notes[0]
    assert len(title.encode("utf-16-le")) // 2 <= 63 and title.startswith("😀")
    assert len(body) == 255


def test_windows_an_empty_body_still_shows(icon):
    """Windows shows no balloon at all for an empty text."""
    notify.WindowsBanners(frontmost=lambda: False, open_target=MagicMock()).show(
        {**MSG, "body": ""})
    assert icon.notes == [("Orbital", MSG["title"])]


def test_windows_without_a_tray_icon_is_a_no_op(monkeypatch):
    monkeypatch.setattr(tray, "_icon", None)
    monkeypatch.setattr(notify, "_in_background", lambda f: f())
    notify.WindowsBanners(frontmost=lambda: False, open_target=MagicMock()).show(MSG)


# ── a click lands in the window ─────────────────────────────────────────────


@pytest.mark.parametrize("hidden", [False, True])
def test_the_window_switches_in_place_and_comes_forward(hidden):
    """Closed by the user or not, the page is live: never reloaded, so a
    half-typed message is still there."""
    window, calls = MagicMock(), []
    window.evaluate_js.side_effect = lambda js: calls.append(js)
    window.show.side_effect = lambda: calls.append("show")
    reveal = open_project.Reveal(window, "http://127.0.0.1:1", is_hidden=lambda: hidden,
                                 mark_shown=lambda: calls.append("mark"),
                                 activate=lambda: calls.append("activate"))
    reveal.on_loaded()
    reveal.open_session(P, S)
    assert calls == [open_project.open_project_js(P, S), "mark", "show", "activate"]
    assert '"projectId": "p1", "sessionId": "s1"' in calls[0]
    window.load_url.assert_not_called()


def test_the_daemon_hooks_the_banners_to_its_events(tmp_path):
    from agent_os.api.app import create_app
    app = create_app(data_dir=str(tmp_path))
    assert isinstance(app.state.desktop_notify, notify.DesktopNotify)
