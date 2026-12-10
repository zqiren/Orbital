# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 214 — right-click in the desktop window shows the system menu for
text, text fields, links and images, minus anything that would navigate the
window, download, share or open developer tools.

pywebview empties the macOS menu and disables WebView2's outside debug mode.
The shell replaces that with a filter. The filter is a pure function, run
here over the menus WebKit really built on macOS 15.6.1 / pywebview 6.2.1
(``fixtures/webkit_context_menus.json``, recorded by right-clicking each kind
of target). The Windows half is pinned on item names only: it has never run
on a Windows machine.
"""

from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path

import pytest

from agent_os.desktop import context_menu as cm
from agent_os.desktop import main

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "webkit_context_menus.json").read_text(encoding="utf-8"))
MENUS = FIXTURE["menus"]


def _mac_items(target):
    return [
        cm.MacMenuItem(
            identifier=e.get("identifier"),
            tag=e.get("tag", 0),
            action=e.get("action"),
            separator=e.get("separator", False),
            submenu_tags=tuple(e["submenu_tags"]) if "submenu_tags" in e else None,
        )
        for e in MENUS[target]
    ]


def _kept_titles(target):
    entries = MENUS[target]
    return [
        "---" if entries[i].get("separator") else entries[i]["title"]
        for i in cm.mac_items_to_keep(_mac_items(target))
    ]


# ---------------------------------------------------------------------------
# macOS: the filter over the recorded menus
# ---------------------------------------------------------------------------

def test_selected_text_keeps_look_up_translate_search_copy_and_speech():
    assert _kept_titles("selected_text") == [
        "Look Up “The quick brown fox jump…”",
        "Translate “The quick brown fox jump…”",
        "Search with Baidu",
        "---",
        "Copy",
        "---",
        "Speech",
    ]


def test_text_field_keeps_editing_spelling_substitutions_transformations_speech():
    assert _kept_titles("text_field") == [
        "Look Up “word”",
        "Translate “word”",
        "Search with Baidu",
        "---",
        "Cut",
        "Copy",
        "Paste",
        "---",
        "Spelling and Grammar",
        "Substitutions",
        "Transformations",
        "Speech",
    ]


def test_text_field_drops_font_direction_share():
    kept = _kept_titles("text_field")
    for gone in ("Font", "Paragraph Direction", "Selection Direction", "Share…"):
        assert gone not in kept


def test_link_keeps_only_copy_link():
    # Open Link would navigate the app window itself; left-click already
    # opens links the way Orbital intends.
    assert _kept_titles("link") == ["Copy Link"]
    assert _kept_titles("link_with_selection") == ["Copy Link"]


def test_image_keeps_copy_image_and_the_system_image_look_up():
    assert _kept_titles("image") == ["Copy Image", "Copy Subject", "Look Up"]


@pytest.mark.parametrize("target", ["blank", "button_user_select_none", "unselectable_text"])
def test_nothing_to_act_on_leaves_no_menu(target):
    # WebKit offers only Reload here; with it gone nothing is left, and an
    # all-separator menu must not open either.
    assert cm.mac_items_to_keep(_mac_items(target)) == []


def test_no_navigation_or_developer_item_survives_any_recorded_menu():
    banned = {
        "WKMenuItemIdentifierReload", "WKMenuItemIdentifierGoBack", "WKMenuItemIdentifierGoForward",
        "WKMenuItemIdentifierStop", "WKMenuItemIdentifierInspectElement",
        "WKMenuItemIdentifierOpenLink", "WKMenuItemIdentifierOpenLinkInNewWindow",
        "WKMenuItemIdentifierDownloadLinkedFile", "WKMenuItemIdentifierDownloadImage",
        "WKMenuItemIdentifierOpenImageInNewWindow", "WKMenuItemIdentifierShareMenu",
        "WKMenuItemIdentifierCopyLinkWithHighlight",
    }
    for target in MENUS:
        items = _mac_items(target)
        for i in cm.mac_items_to_keep(items):
            assert items[i].identifier not in banned, (target, items[i])


def test_an_unknown_webkit_item_is_dropped_and_a_system_item_is_kept():
    items = [
        cm.MacMenuItem("WKMenuItemIdentifierSomethingNew", 120, "forwardContextMenuAction:"),
        # A WebKit item with no public identifier and an unknown action tag.
        cm.MacMenuItem("forwardContextMenuAction:", 999, "forwardContextMenuAction:"),
        cm.MacMenuItem(None, 0, "submenuAction:", submenu_tags=(998,)),
        # Added by AppKit (Services), an input method, or another app.
        cm.MacMenuItem(None, 0, "openServicesMenu:"),
        cm.MacMenuItem("WKMenuItemIdentifierCopy", 8, "forwardContextMenuAction:"),
    ]
    assert cm.mac_items_to_keep(items) == [3, 4]


def test_spelling_guesses_are_kept():
    # WebCore's SpellingGuess / NoGuessesFound / IgnoreSpelling / LearnSpelling,
    # which carry no public identifier (not seen in the recording: spell check
    # while typing is off until the user turns it on from the Spelling menu).
    items = [cm.MacMenuItem("forwardContextMenuAction:", t, "forwardContextMenuAction:") for t in (15, 16, 17, 18)]
    assert cm.mac_items_to_keep(items) == [0, 1, 2, 3]


@pytest.mark.parametrize("pattern, expected", [
    ("-a-", [1]),
    ("--a--b--", [2, 3, 5]),
    ("a-b", [0, 1, 2]),
    ("---", []),
    ("", []),
])
def test_separators_are_tidied(pattern, expected):
    seps = [c == "-" for c in pattern]
    assert cm.tidy_separators(list(range(len(pattern))), seps) == expected


# ---------------------------------------------------------------------------
# macOS: applying the filter to an NSMenu-shaped object
# ---------------------------------------------------------------------------

class _FakeNSItem:
    def __init__(self, entry):
        self.e = entry

    def identifier(self):
        return self.e.get("identifier")

    def tag(self):
        return self.e.get("tag", 0)

    def action(self):
        return self.e.get("action")

    def isSeparatorItem(self):
        return self.e.get("separator", False)

    def hasSubmenu(self):
        return "submenu_tags" in self.e

    def submenu(self):
        return _FakeNSMenu([{"tag": t} for t in self.e["submenu_tags"]])


class _FakeNSMenu:
    def __init__(self, entries):
        self.items = [_FakeNSItem(e) for e in entries]

    def numberOfItems(self):
        return len(self.items)

    def itemAtIndex_(self, i):
        return self.items[i]

    def removeItemAtIndex_(self, i):
        del self.items[i]

    def removeAllItems(self):
        self.items = []


def test_filter_ns_menu_removes_in_place():
    menu = _FakeNSMenu(MENUS["text_field"])
    cm.filter_ns_menu(menu)
    titles = ["---" if it.e.get("separator") else it.e["title"] for it in menu.items]
    assert titles == _kept_titles("text_field")


def test_filter_ns_menu_empties_a_menu_with_nothing_left():
    menu = _FakeNSMenu(MENUS["blank"])
    cm.filter_ns_menu(menu)
    assert menu.items == []


def test_filter_ns_menu_never_raises_and_falls_back_to_no_menu():
    class Broken(_FakeNSMenu):
        def itemAtIndex_(self, i):
            raise RuntimeError("boom")

    menu = Broken(MENUS["link"])
    cm.filter_ns_menu(menu)  # must not raise into AppKit
    assert menu.items == []  # today's behaviour, never an unfiltered menu


def test_install_macos_adds_the_filter_to_pywebviews_webkit_host():
    class WebKitHost:
        pass

    cocoa = types.SimpleNamespace(BrowserView=types.SimpleNamespace(WebKitHost=WebKitHost))
    added = []
    assert cm.install_macos(cocoa, add_method=lambda cls, sel, fn: added.append((cls, sel, fn)))
    assert len(added) == 1
    cls, sel, fn = added[0]
    assert cls is WebKitHost
    assert sel == b"willOpenMenu:withEvent:"
    menu = _FakeNSMenu(MENUS["link"])
    fn(None, menu, None)
    assert [it.e["title"] for it in menu.items] == ["Copy Link"]


@pytest.mark.skipif(sys.platform != "darwin", reason="needs PyObjC and pywebview's Cocoa backend")
def test_install_macos_on_the_real_webkit_host():
    """Guards a pywebview upgrade that renames the class or the hook: the
    override must land on the class pywebview instantiates."""
    from webview.platforms import cocoa

    assert hasattr(cocoa.BrowserView.WebKitHost, "willOpenMenu_withEvent_")
    assert cm.install_macos(cocoa)
    method = cocoa.BrowserView.WebKitHost.willOpenMenu_withEvent_
    assert getattr(method, "callable", method) is cm._will_open_menu


# ---------------------------------------------------------------------------
# Windows (WebView2): item names only. NEVER RUN ON WINDOWS.
# ---------------------------------------------------------------------------

def _names(items):
    return [items[i][0] for i in cm.webview2_items_to_keep(items)]


def test_webview2_text_field_menu():
    items = [
        ("spellCheck", "Command"), ("spellCheck", "Command"), ("separator", "Separator"),
        ("emoji", "Command"), ("separator", "Separator"),
        ("undo", "Command"), ("redo", "Command"), ("separator", "Separator"),
        ("cut", "Command"), ("copy", "Command"), ("paste", "Command"),
        ("pasteAsPlainText", "Command"), ("selectAll", "Command"),
        ("separator", "Separator"), ("writingDirection", "Submenu"),
        ("separator", "Separator"), ("inspectElement", "Command"),
    ]
    assert _names(items) == [
        "spellCheck", "spellCheck", "separator", "emoji", "separator",
        "undo", "redo", "separator", "cut", "copy", "paste", "pasteAsPlainText", "selectAll",
    ]


def test_webview2_page_menu_has_nothing_left():
    items = [
        ("back", "Command"), ("forward", "Command"), ("reload", "Command"),
        ("separator", "Separator"), ("saveAs", "Command"), ("print", "Command"),
        ("createQrCode", "Command"), ("share", "Submenu"), ("webCapture", "Command"),
        ("separator", "Separator"), ("inspectElement", "Command"),
    ]
    assert _names(items) == []


def test_webview2_link_and_image_menus():
    link = [
        ("openLinkInNewWindow", "Command"), ("saveLinkAs", "Command"),
        ("copyLinkLocation", "Command"), ("separator", "Separator"),
        ("copyLinkToHighlight", "Command"), ("inspectElement", "Command"),
    ]
    assert _names(link) == ["copyLinkLocation"]
    image = [
        ("openImageInNewWindow", "Command"), ("saveImageAs", "Command"),
        ("copyImage", "Command"), ("copyImageLocation", "Command"),
        ("separator", "Separator"), ("visualSearch", "Command"), ("inspectElement", "Command"),
    ]
    assert _names(image) == ["copyImage"]


class _FakeWv2Item:
    def __init__(self, name, kind):
        self.Name = name
        self.Kind = types.SimpleNamespace(ToString=lambda: kind)


class _FakeWv2List(list):
    @property
    def Count(self):
        return len(self)

    def RemoveAt(self, i):
        del self[i]


def test_filter_webview2_args_removes_in_place_and_hides_an_empty_menu():
    args = types.SimpleNamespace(
        MenuItems=_FakeWv2List([_FakeWv2Item("reload", "Command"), _FakeWv2Item("copy", "Command"),
                                _FakeWv2Item("separator", "Separator"), _FakeWv2Item("print", "Command")]),
        Handled=False,
    )
    cm.filter_webview2_args(args)
    assert [i.Name for i in args.MenuItems] == ["copy"]
    assert args.Handled is False

    empty = types.SimpleNamespace(
        MenuItems=_FakeWv2List([_FakeWv2Item("back", "Command"), _FakeWv2Item("reload", "Command")]),
        Handled=False,
    )
    cm.filter_webview2_args(empty)
    assert empty.Handled is True  # no menu at all


def test_filter_webview2_args_never_shows_an_unfiltered_menu_on_error():
    class Boom(_FakeWv2List):
        def RemoveAt(self, i):
            raise RuntimeError("interop")

    args = types.SimpleNamespace(MenuItems=Boom([_FakeWv2Item("reload", "Command")]), Handled=False)
    cm.filter_webview2_args(args)
    assert args.Handled is True


def _fake_edgechromium():
    calls = []

    class Settings:
        AreDefaultContextMenusEnabled = False

    class Core:
        def __init__(self, can_subscribe=True):
            self.Settings = Settings()
            self.handlers = []
            self.can_subscribe = can_subscribe

        @property
        def ContextMenuRequested(self):
            if not self.can_subscribe:
                raise AttributeError("ContextMenuRequested")
            return _Event(self.handlers)

        @ContextMenuRequested.setter
        def ContextMenuRequested(self, value):
            pass

    class _Event:
        def __init__(self, handlers):
            self.handlers = handlers

        def __iadd__(self, fn):
            self.handlers.append(fn)
            return self

    class EdgeChrome:
        def on_webview_ready(self, sender, args):
            calls.append("original")

    module = types.SimpleNamespace(EdgeChrome=EdgeChrome)
    return module, Core, calls


def test_install_windows_enables_the_menu_only_with_the_filter_attached():
    module, Core, calls = _fake_edgechromium()
    assert cm.install_windows(module)
    core = Core()
    sender = types.SimpleNamespace(CoreWebView2=core)
    module.EdgeChrome().on_webview_ready(sender, types.SimpleNamespace(IsSuccess=True))
    assert calls == ["original"]
    assert core.Settings.AreDefaultContextMenusEnabled is True
    assert core.handlers and core.handlers[0].__name__ == "_on_context_menu_requested"


def test_install_windows_leaves_the_menu_off_when_the_event_is_missing():
    module, Core, calls = _fake_edgechromium()
    cm.install_windows(module)
    core = Core(can_subscribe=False)
    module.EdgeChrome().on_webview_ready(types.SimpleNamespace(CoreWebView2=core),
                                         types.SimpleNamespace(IsSuccess=True))
    assert calls == ["original"]
    assert core.Settings.AreDefaultContextMenusEnabled is False


def test_install_windows_skips_a_failed_webview():
    module, Core, calls = _fake_edgechromium()
    cm.install_windows(module)
    module.EdgeChrome().on_webview_ready(types.SimpleNamespace(CoreWebView2=None),
                                         types.SimpleNamespace(IsSuccess=False))
    assert calls == ["original"]


def test_install_windows_is_idempotent():
    module, Core, calls = _fake_edgechromium()
    cm.install_windows(module)
    cm.install_windows(module)
    core = Core()
    module.EdgeChrome().on_webview_ready(types.SimpleNamespace(CoreWebView2=core),
                                         types.SimpleNamespace(IsSuccess=True))
    assert calls == ["original"]
    assert len(core.handlers) == 1


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------

def test_open_window_installs_the_menu_filter_before_the_run_loop():
    source = inspect.getsource(main.open_window)
    assert "install_context_menu(" in source
    assert source.index("install_context_menu(") < source.index("webview.start(icon=")
    # Never by turning on debug mode, which also brings dev tools and Reload.
    assert "debug=True" not in source
