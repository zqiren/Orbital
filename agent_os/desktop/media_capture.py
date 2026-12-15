# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The microphone in the desktop window (dictation in the composer).

macOS (WKWebView through pywebview 6.2.1), measured on macOS 15.6:

* ``navigator.mediaDevices`` is **undefined** in pywebview's WKWebView, even
  on the app's own ``http://127.0.0.1`` page (a secure context). WebKit
  exposes it only when the view's ``mediaDevicesEnabled`` preference is on
  (Safari turns it on; an embedding app has to). It is set on ``before_show``,
  which pywebview runs on the main thread right before the first page load,
  so the first page already has the API. ``_setMediaDevicesEnabled:`` is
  WebKit SPI: Orbital is distributed with a Developer ID, not through the App
  Store, so that is allowed; if a future WebKit drops it, the composer simply
  hides the mic (it checks for ``getUserMedia``).
* The permission request goes to the UI delegate's
  ``webView:requestMediaCapturePermissionForOrigin:...`` (macOS 12+).
  pywebview does not implement it, so WebKit would show its own "Allow
  127.0.0.1 to use your microphone?" alert on every launch. The app's own
  page asking for the microphone is granted here; macOS still asks the user
  once (the TCC prompt, worded by ``NSMicrophoneUsageDescription`` in
  Info.plist; the hardened runtime also needs the ``device.audio-input``
  entitlement). Anything else gets WebKit's default (its prompt).

Windows (WebView2): nothing here. WebView2 exposes ``getUserMedia`` on the
loopback origin and, without a ``PermissionRequested`` handler, shows its own
allow/block prompt once; the answer is kept in the profile (persistent since
``webview_storage_kwargs``). NOT run on Windows.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Callable

logger = logging.getLogger(__name__)

# WKPermissionDecision / WKMediaCaptureType (WebKit, macOS 12+).
PROMPT, GRANT = 0, 1
MICROPHONE = 1

_OWN_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_SELECTOR = b"webView:requestMediaCapturePermissionForOrigin:initiatedByFrame:type:decisionHandler:"


def decide(host: str | None, capture_type: int) -> int:
    """Grant the microphone to the app's own (loopback) page only."""
    if capture_type == MICROPHONE and (host or "").lower() in _OWN_HOSTS:
        return GRANT
    return PROMPT


def _request_permission(self, webview, origin, frame, capture_type, decision_handler):
    decision = PROMPT
    try:
        decision = decide(str(origin.host()) if origin is not None else None, int(capture_type))
    except Exception:
        logger.exception("media capture decision failed; WebKit asks the user")
    decision_handler(decision)


def _objc_add_method(cls, selector: bytes, fn: Callable) -> None:
    import objc

    objc.classAddMethods(cls, [objc.selector(fn, selector=selector, signature=b"v@:@@@q@?")])


def install_macos(cocoa: Any = None, add_method: Callable = _objc_add_method) -> bool:
    """Add the permission method to pywebview's UI delegate class (before
    ``webview.start``). Added to the class, not by subclassing, as
    ``context_menu.install_macos`` does."""
    try:
        if cocoa is None:
            from webview.platforms import cocoa  # noqa: PLW0621
        add_method(cocoa.BrowserView.BrowserDelegate, _SELECTOR, _request_permission)
        return True
    except Exception:
        logger.exception("could not install the microphone permission handler")
        return False


def enable_media_devices(window: Any, cocoa: Any = None) -> bool:
    """``before_show`` handler: turn on ``navigator.mediaDevices`` for the
    window's web view before its first page loads."""
    try:
        if cocoa is None:
            from webview.platforms import cocoa  # noqa: PLW0621
        view = cocoa.BrowserView.instances[window.uid].webview
        prefs = view.configuration().preferences()
        if not prefs.respondsToSelector_(b"_setMediaDevicesEnabled:"):
            logger.info("this WebKit has no mediaDevices switch; dictation stays hidden")
            return False
        prefs._setMediaDevicesEnabled_(True)
        return True
    except Exception:
        logger.exception("could not enable the microphone in the window")
        return False


def install(window: Any, platform: str | None = None) -> None:
    """Call before ``webview.start``."""
    if (platform or sys.platform) != "darwin":
        return
    install_macos()
    window.events.before_show += lambda: enable_media_devices(window)
