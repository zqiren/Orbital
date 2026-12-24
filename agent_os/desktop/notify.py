# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Native system notifications from the desktop app.

:class:`DesktopNotify` hangs on the daemon's broadcast pipeline beside the
phone's sender and asks the same :class:`EventChoice` what is worth a
notification and with what words, so the desktop and the phone never drift.
The packaged app runs the daemon in its own process; its shell registers a
way to show a banner (:func:`start`). A daemon without one (a dev run, a
browser tab, the smoke test) does nothing here.

A banner is shown only while the Orbital window is not the one in front (the
desktop's version of the phone's "watching" rule). A click brings the window
forward on the session.

macOS: ``UNUserNotificationCenter``, which exists only for a process started
from an app bundle: ``currentNotificationCenter`` throws otherwise, so it is
never touched outside Orbital.app. The system asks the user for permission
once, when the first message is sent (:func:`request_permission`, called by
the page); it keeps the answer, and asking again shows nothing.

Windows: the tray icon's balloon, which Windows 10 and 11 draw as a normal
notification. No permission, no new package, no shortcut or registry entry to
register. Windows tells the icon only that "the balloon" was clicked, so a
click opens the session of the newest one.
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Callable
from uuid import uuid4

from agent_os.phone_push.choice import EventChoice, message_for

logger = logging.getLogger(__name__)

# The balloon's fields hold 64 and 256 UTF-16 units, the closing zero included.
_BALLOON_TITLE = 63
_BALLOON_BODY = 255

_shell = None


def register_shell(shell) -> None:
    """The desktop shell's banners (``show(message)`` and, on macOS,
    ``request_permission()``); None takes them away."""
    global _shell
    _shell = shell


def request_permission() -> None:
    """The user sent a message from the app's window. Never raises."""
    try:
        if _shell is not None:
            _shell.request_permission()
    except Exception:
        logger.warning("desktop notify: could not ask for permission", exc_info=True)


class DesktopNotify:
    def __init__(self, projects=None):
        self._projects = projects
        self._choice = EventChoice(projects)

    async def on_event(self, project_id: str, payload: dict) -> None:
        """Broadcast hook. Never raises, never waits for the system."""
        try:
            # Asked even with no shell yet: it follows which runs are open.
            chosen = self._choice.choose(project_id, payload)
            if chosen is not None and _shell is not None:
                _shell.show(message_for(self._projects, project_id, payload, chosen))
        except Exception:
            logger.warning("desktop notify: event hook failed", exc_info=True)


def _in_background(func: Callable[[], object]) -> None:
    threading.Thread(target=func, name="desktop-notify", daemon=True).start()


def _open(open_target: Callable[[str, str | None], object], data) -> None:
    """Off the caller's thread: showing the page waits for it to answer."""
    project_id = (data or {}).get("project_id")
    if not project_id:
        return
    session_id = data.get("session_id")

    def run():
        try:
            open_target(str(project_id), str(session_id) if session_id else None)
        except Exception:
            logger.warning("desktop notify: could not open the session", exc_info=True)

    _in_background(run)


# ---------------------------------------------------------------------------
# macOS
# ---------------------------------------------------------------------------


def _mac_frontmost(window) -> bool:
    """Orbital is the active app and its window is on screen (not closed to
    the Dock, not minimized). Main thread only."""
    try:
        import AppKit
        return bool(AppKit.NSApplication.sharedApplication().isActive()
                    and window.native.isVisible())
    except Exception:
        return False


_MAC_DELEGATE_CLASS = None


def _mac_delegate_class():
    global _MAC_DELEGATE_CLASS
    if _MAC_DELEGATE_CLASS is None:
        import objc
        import UserNotifications as UN

        class OrbitalNotificationDelegate(
                UN.NSObject,
                protocols=[objc.protocolNamed("UNUserNotificationCenterDelegate")]):
            on_click = None

            def userNotificationCenter_willPresentNotification_withCompletionHandler_(
                    self, center, notification, done):
                # Asked only while Orbital is active, i.e. its window is
                # closed or minimized (else show() stayed quiet).
                done(UN.UNNotificationPresentationOptionBanner
                     | UN.UNNotificationPresentationOptionList)

            def userNotificationCenter_didReceiveNotificationResponse_withCompletionHandler_(
                    self, center, response, done):
                try:
                    if self.on_click is not None:
                        self.on_click(response)
                finally:
                    done()

        _MAC_DELEGATE_CLASS = OrbitalNotificationDelegate
    return _MAC_DELEGATE_CLASS


class MacBanners:
    def __init__(self, un, center, *, frontmost: Callable[[], bool], open_target,
                 on_main: Callable[[Callable[[], None]], None]):
        self._un = un
        self._center = center
        self._frontmost = frontmost
        self._open_target = open_target
        self._on_main = on_main
        self._asked = False

    def request_permission(self) -> None:
        """macOS shows its question once ever; after an answer this is
        silent. Once a launch is enough."""
        if self._asked:
            return
        self._asked = True
        self._center.requestAuthorizationWithOptions_completionHandler_(
            self._un.UNAuthorizationOptionAlert, _log_authorization)

    def show(self, message: dict) -> None:
        self._on_main(lambda: self._show(message))

    def _show(self, message: dict) -> None:
        try:
            if self._frontmost():
                return
            content = self._un.UNMutableNotificationContent.alloc().init()
            content.setTitle_(message["title"])
            content.setBody_(message["body"])
            content.setUserInfo_(message["data"])
            request = self._un.UNNotificationRequest.requestWithIdentifier_content_trigger_(
                uuid4().hex, content, None)
            self._center.addNotificationRequest_withCompletionHandler_(request, None)
        except Exception:
            logger.warning("desktop notify: macOS refused a banner", exc_info=True)

    def clicked(self, response) -> None:
        if response.actionIdentifier() == self._un.UNNotificationDefaultActionIdentifier:
            _open(self._open_target, response.notification().request().content().userInfo())


def _log_authorization(granted, error) -> None:
    logger.info("desktop notify: allowed=%s%s", bool(granted), f" ({error})" if error else "")


def _start_mac(window, open_target, on_main):
    import AppKit
    from agent_os.update_macos import BUNDLE_ID
    if AppKit.NSBundle.mainBundle().bundleIdentifier() != BUNDLE_ID:
        return None
    import UserNotifications as UN
    center = UN.UNUserNotificationCenter.currentNotificationCenter()
    banners = MacBanners(UN, center, frontmost=lambda: _mac_frontmost(window),
                         open_target=open_target, on_main=on_main)
    delegate = _mac_delegate_class().alloc().init()
    delegate.on_click = banners.clicked
    banners.delegate = delegate  # the center does not keep it alive
    center.setDelegate_(delegate)
    return banners


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


def _windows_frontmost() -> bool:
    """The window in front belongs to this process (the app or a dialog of
    its own)."""
    try:
        import ctypes
        import os
        from ctypes import wintypes
        user32 = ctypes.WinDLL("user32")  # its own copy: the types below stay here
        user32.GetForegroundWindow.restype = wintypes.HWND
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(
            wintypes.HWND(user32.GetForegroundWindow()), ctypes.byref(pid))
        return pid.value == os.getpid()
    except Exception:
        return False


def windows_to_front(window) -> None:
    """Un-minimize the window and make it the active one."""
    import ctypes
    from agent_os.desktop.win_titlebar import window_handle
    user32 = ctypes.windll.user32
    hwnd = ctypes.c_void_p(window_handle(window))
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE; else it would un-maximize
    user32.SetForegroundWindow(hwnd)


def _fit(text: str, units: int) -> str:
    return text.encode("utf-16-le", "replace")[:units * 2].decode("utf-16-le", "ignore")


class WindowsBanners:
    def __init__(self, *, frontmost: Callable[[], bool], open_target):
        self._frontmost = frontmost
        self._open_target = open_target

    def request_permission(self) -> None:
        """Windows asks nothing."""

    def show(self, message: dict) -> None:
        if self._frontmost():
            return
        from agent_os.desktop import tray
        title, body = message["title"], message["body"]
        if not body:  # Windows draws no balloon for an empty text
            title, body = "Orbital", title
        # Off the event loop: the call waits for Explorer.
        _in_background(lambda: tray.show_balloon(
            _fit(title, _BALLOON_TITLE), _fit(body, _BALLOON_BODY),
            lambda: _open(self._open_target, message["data"])))


# ---------------------------------------------------------------------------


def start(window, open_target: Callable[[str, str | None], object], *,
          on_main: Callable[[Callable[[], None]], None]) -> None:
    """Called by the shell once its window exists, before the GUI loop: a
    click that launched the app is delivered only to a delegate set by then.
    ``on_main`` runs a function on the GUI thread. Never raises."""
    try:
        if sys.platform == "darwin":
            register_shell(_start_mac(window, open_target, on_main))
        elif sys.platform == "win32":
            register_shell(WindowsBanners(frontmost=_windows_frontmost,
                                          open_target=open_target))
    except Exception:
        logger.warning("desktop notify: no system notifications", exc_info=True)
