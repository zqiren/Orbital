# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Right-click in the desktop window (spec 214).

pywebview strips the web view's context menu outside debug mode: on macOS
``WebKitHost.willOpenMenu_withEvent_`` empties every menu, and on Windows
``AreDefaultContextMenusEnabled`` is off. So right-click did nothing: no Copy
on a selection, no Paste in the composer, no Copy Link.

Here the system menu comes back, filtered. The system already knows what was
clicked and builds the right, localized items (Look Up, Translate, spelling,
Services). Orbital only removes what would break the app: navigation (Reload,
Back, Open Link, which would load a page *into the app window*), downloads
and save-as (the window has no download handler), share, print and developer
tools. WebKit's own items are allow-listed, so a future WebKit item stays out
until someone adds it here; items added by the system (Services, input
methods) are kept. Turning on debug mode is not an option: it also brings
dev tools and Reload.

The macOS lists below are what WebKit really built on macOS 15.6.1 with
pywebview 6.2.1 (``tests/unit/fixtures/webkit_context_menus.json``). The
Windows list is from WebView2's documented naming rule and has NOT run on a
Windows machine.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# macOS (WKWebView)
# ---------------------------------------------------------------------------

# WebKit items carrying a public identifier that stay.
WEBKIT_KEEP_IDENTIFIERS = frozenset({
    "WKMenuItemIdentifierCopy",
    "WKMenuItemIdentifierPaste",
    "WKMenuItemIdentifierCopyLink",
    "WKMenuItemIdentifierCopyImage",
    "WKMenuItemIdentifierCopySubject",  # an image's subject (Visual Look Up)
    "WKMenuItemIdentifierRevealImage",  # an image's "Look Up"
    "WKMenuItemIdentifierLookUp",
    "WKMenuItemIdentifierTranslate",
    "WKMenuItemIdentifierSearchWeb",
    "WKMenuItemIdentifierSpellingMenu",
    "WKMenuItemIdentifierSpeechMenu",
})

# Some WebKit items have no public identifier (Cut among them). They carry
# WebCore's context-menu action as their tag instead: these are the ones
# that stay. Observed: Cut 13 (Copy 8, Paste 14, SearchWeb 21 and LookUp 22
# match the same enum). Spelling guesses 15, "No Guesses Found" 16, Ignore
# Spelling 17 and Learn Spelling 18 follow WebCore's enum; not observed,
# because spell checking while typing is off until the user turns it on.
WEBKIT_KEEP_TAGS = frozenset({13, 15, 16, 17, 18})

# Unidentified WebKit submenus are told apart by their items' tags:
# Substitutions (Show Substitutions 64 … Text Replacement 69) and
# Transformations (Make Upper Case 71 … Capitalize 73) stay. Font (41-47),
# Paragraph Direction (52-54) and Selection Direction (59-61) go: Bold or
# Show Fonts do nothing useful in a plain-text field.
WEBKIT_KEEP_SUBMENU_TAGS = frozenset(range(64, 74))

# How a menu item is recognised as WebKit's own. Identified items start with
# the prefix; unidentified ones still dispatch through WebKit's menu target.
_WEBKIT_PREFIX = "WKMenuItemIdentifier"
_WEBKIT_ACTIONS = frozenset({"forwardContextMenuAction:", "submenuAction:", "performShare:"})


@dataclass(frozen=True)
class MacMenuItem:
    identifier: str | None
    tag: int = 0
    action: str | None = None
    separator: bool = False
    # Tags of the submenu's items, when the item opens a submenu.
    submenu_tags: tuple[int, ...] | None = None


def _is_webkit_item(item: MacMenuItem) -> bool:
    return bool(item.identifier and item.identifier.startswith(_WEBKIT_PREFIX)) or (
        item.action in _WEBKIT_ACTIONS)


def keep_mac_item(item: MacMenuItem) -> bool:
    if not _is_webkit_item(item):
        return True  # system-added: Services, input methods, other apps
    if item.identifier and item.identifier.startswith(_WEBKIT_PREFIX):
        return item.identifier in WEBKIT_KEEP_IDENTIFIERS
    if item.submenu_tags is not None:
        return any(t in WEBKIT_KEEP_SUBMENU_TAGS for t in item.submenu_tags)
    return item.tag in WEBKIT_KEEP_TAGS


def tidy_separators(indices: Sequence[int], is_separator: Sequence[bool]) -> list[int]:
    """Drop leading, trailing and doubled separators from the kept indices.
    Nothing but separators left means no menu at all."""
    out: list[int] = []
    for i in indices:
        if is_separator[i] and (not out or is_separator[out[-1]]):
            continue
        out.append(i)
    while out and is_separator[out[-1]]:
        out.pop()
    return out


def mac_items_to_keep(items: Sequence[MacMenuItem]) -> list[int]:
    kept = [i for i, it in enumerate(items) if it.separator or keep_mac_item(it)]
    return tidy_separators(kept, [it.separator for it in items])


def _read_ns_item(ns_item) -> MacMenuItem:
    identifier = ns_item.identifier()
    action = ns_item.action()
    submenu_tags = None
    if ns_item.hasSubmenu():
        sub = ns_item.submenu()
        submenu_tags = tuple(int(sub.itemAtIndex_(j).tag()) for j in range(sub.numberOfItems()))
    return MacMenuItem(
        identifier=str(identifier) if identifier else None,
        tag=int(ns_item.tag()),
        action=str(action) if action else None,
        separator=bool(ns_item.isSeparatorItem()),
        submenu_tags=submenu_tags,
    )


def filter_ns_menu(menu) -> None:
    """Filter the NSMenu WebKit is about to open, in place. On any error the
    menu is emptied (today's behaviour): never an unfiltered menu."""
    try:
        items = [_read_ns_item(menu.itemAtIndex_(i)) for i in range(menu.numberOfItems())]
        keep = set(mac_items_to_keep(items))
        for i in range(len(items) - 1, -1, -1):
            if i not in keep:
                menu.removeItemAtIndex_(i)
    except Exception:
        logger.exception("context menu filter failed; showing no menu")
        try:
            menu.removeAllItems()
        except Exception:
            pass


def _will_open_menu(self, menu, event):
    filter_ns_menu(menu)


def _objc_add_method(cls, selector: bytes, fn: Callable) -> None:
    import objc

    objc.classAddMethods(cls, [objc.selector(fn, selector=selector, signature=b"v@:@@")])


def install_macos(cocoa=None, add_method: Callable = _objc_add_method) -> bool:
    """Replace pywebview's "remove every item" with the filter, on the
    WKWebView subclass pywebview instantiates. Replaced on the class, not by
    subclassing: pywebview's own methods call ``super(BrowserView.WebKitHost,
    self)``, which a subclass swapped into that name would turn into
    infinite recursion."""
    try:
        if cocoa is None:
            from webview.platforms import cocoa  # noqa: PLW0621
        add_method(cocoa.BrowserView.WebKitHost, b"willOpenMenu:withEvent:", _will_open_menu)
        return True
    except Exception:
        logger.exception("could not install the context menu filter (macOS)")
        return False


# ---------------------------------------------------------------------------
# Windows (WebView2) — NOT RUN ON WINDOWS YET
# ---------------------------------------------------------------------------

# WebView2 names each item by its English label in lowerCamelCase ("Save as"
# is "saveAs"; spelling suggestions are "spellCheck"). Allow-listed for the
# same reason as WebKit: an unexpected name drops an item, never adds a
# navigation one. "copyLink" and "copyLinkLocation" are both listed because
# which one the runtime uses is unverified.
WEBVIEW2_KEEP_NAMES = frozenset({
    "cut", "copy", "paste", "pasteAsPlainText", "pasteAndMatchStyle", "selectAll",
    "undo", "redo", "emoji", "spellCheck",
    "copyLink", "copyLinkLocation", "copyImage",
})


def webview2_items_to_keep(items: Sequence[tuple[str, str]]) -> list[int]:
    """``items`` are (Name, Kind) pairs; Kind is the enum's name."""
    seps = [kind == "Separator" for _, kind in items]
    kept = [i for i, (name, _) in enumerate(items) if seps[i] or name in WEBVIEW2_KEEP_NAMES]
    return tidy_separators(kept, seps)


def filter_webview2_args(args) -> None:
    """Filter ``CoreWebView2ContextMenuRequestedEventArgs`` in place. An empty
    result, or any error, shows no menu (``Handled``), never an unfiltered one."""
    try:
        menu = args.MenuItems
        items = [(str(menu[i].Name), str(menu[i].Kind.ToString())) for i in range(menu.Count)]
        keep = set(webview2_items_to_keep(items))
        for i in range(len(items) - 1, -1, -1):
            if i not in keep:
                menu.RemoveAt(i)
        if not keep:
            args.Handled = True
    except Exception:
        logger.exception("context menu filter failed; showing no menu")
        try:
            args.Handled = True
        except Exception:
            pass


def _on_context_menu_requested(sender, args):
    filter_webview2_args(args)


def install_windows(edgechromium=None) -> bool:
    """Wrap pywebview's ``EdgeChrome.on_webview_ready``: after it sets the
    debug-only defaults, attach the filter and only then turn the default
    menu on. If the event cannot be attached the menu stays off, as today."""
    try:
        if edgechromium is None:
            from webview.platforms import edgechromium  # noqa: PLW0621
        cls = edgechromium.EdgeChrome
        original = cls.on_webview_ready
        if getattr(original, "_orbital_context_menu", False):
            return True

        def on_webview_ready(self, sender, args):
            original(self, sender, args)
            if not getattr(args, "IsSuccess", False):
                return
            try:
                core = sender.CoreWebView2
                core.ContextMenuRequested += _on_context_menu_requested
                core.Settings.AreDefaultContextMenusEnabled = True
            except Exception:
                logger.exception("WebView2 context menu filter unavailable; menu stays off")

        on_webview_ready._orbital_context_menu = True
        cls.on_webview_ready = on_webview_ready
        return True
    except Exception:
        logger.exception("could not install the context menu filter (Windows)")
        return False


def install_context_menu(platform: str | None = None) -> bool:
    """Call before ``webview.start``, which builds the web view."""
    platform = platform or sys.platform
    if platform == "darwin":
        return install_macos()
    if platform == "win32":
        return install_windows()
    return False

