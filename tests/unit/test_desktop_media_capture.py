# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The microphone in the desktop window (agent_os/desktop/media_capture.py)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from agent_os.desktop import media_capture as mc


class TestDecide:
    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "LOCALHOST", "::1"])
    def test_the_apps_own_page_gets_the_microphone(self, host):
        assert mc.decide(host, mc.MICROPHONE) == mc.GRANT

    @pytest.mark.parametrize("host", ["example.com", "", None, "127.0.0.2"])
    def test_any_other_page_is_left_to_webkit(self, host):
        assert mc.decide(host, mc.MICROPHONE) == mc.PROMPT

    def test_the_camera_is_never_granted(self):
        assert mc.decide("127.0.0.1", 0) == mc.PROMPT
        assert mc.decide("127.0.0.1", 2) == mc.PROMPT


class TestHandler:
    def test_answers_through_the_decision_handler(self):
        out = []
        origin = SimpleNamespace(host=lambda: "127.0.0.1")
        mc._request_permission(None, None, origin, None, mc.MICROPHONE, out.append)
        assert out == [mc.GRANT]

    def test_a_broken_origin_still_answers(self):
        out = []

        class Bad:
            def host(self):
                raise RuntimeError("boom")
        mc._request_permission(None, None, Bad(), None, mc.MICROPHONE, out.append)
        assert out == [mc.PROMPT]


class TestInstall:
    def test_adds_the_method_to_pywebviews_ui_delegate(self):
        added = []
        cocoa = SimpleNamespace(BrowserView=SimpleNamespace(BrowserDelegate="Delegate"))
        assert mc.install_macos(cocoa, add_method=lambda *a: added.append(a))
        cls, sel, fn = added[0]
        assert cls == "Delegate" and fn is mc._request_permission
        assert sel == b"webView:requestMediaCapturePermissionForOrigin:initiatedByFrame:type:decisionHandler:"

    def test_a_failure_never_blocks_the_window(self):
        def boom(*a):
            raise RuntimeError("no objc")
        cocoa = SimpleNamespace(BrowserView=SimpleNamespace(BrowserDelegate="D"))
        assert mc.install_macos(cocoa, add_method=boom) is False


class FakePrefs:
    def __init__(self, has=True):
        self.has = has
        self.enabled = False

    def respondsToSelector_(self, sel):
        return self.has and sel == b"_setMediaDevicesEnabled:"

    def _setMediaDevicesEnabled_(self, value):
        self.enabled = value


def cocoa_with(prefs):
    view = SimpleNamespace(configuration=lambda: SimpleNamespace(preferences=lambda: prefs))
    return SimpleNamespace(BrowserView=SimpleNamespace(instances={"w1": SimpleNamespace(webview=view)}))


class TestEnableMediaDevices:
    def test_turns_the_preference_on(self):
        prefs = FakePrefs()
        assert mc.enable_media_devices(SimpleNamespace(uid="w1"), cocoa_with(prefs))
        assert prefs.enabled is True

    def test_a_webkit_without_the_switch_is_left_alone(self):
        prefs = FakePrefs(has=False)
        assert mc.enable_media_devices(SimpleNamespace(uid="w1"), cocoa_with(prefs)) is False
        assert prefs.enabled is False

    def test_an_unknown_window_does_not_raise(self):
        assert mc.enable_media_devices(SimpleNamespace(uid="nope"), cocoa_with(FakePrefs())) is False


@pytest.mark.skipif(sys.platform != "darwin", reason="PyObjC round trip")
def test_real_objc_round_trip_on_a_scratch_class():
    objc = pytest.importorskip("objc")
    AppKit = pytest.importorskip("AppKit")
    pytest.importorskip("WebKit")

    Host = type("OrbitalMediaCaptureProbe", (AppKit.NSObject,), {})
    mc._objc_add_method(Host, mc._SELECTOR, mc._request_permission)
    h = Host.alloc().init()
    assert h.respondsToSelector_(mc._SELECTOR)
    out = []
    origin = SimpleNamespace(host=lambda: "127.0.0.1")
    h.webView_requestMediaCapturePermissionForOrigin_initiatedByFrame_type_decisionHandler_(
        None, origin, None, mc.MICROPHONE, out.append)
    assert out == [mc.GRANT]
    assert objc  # imported for the bridge
