# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 217 fix 1: the app brings its own window forward when the daemon
shows a project (the agent's ``--import`` line, or "already set up").

On macOS the app asks LaunchServices to open its own bundle, which is what
``open Orbital.app`` does. Asking WindowServer directly
(``NSRunningApplication.activateWithOptions_``) is refused for an app started
in the background with ``open -g`` whose window is not on screen yet
("CPS: ... presents 0 windows ... Denying the request"), and the request
thread always gets there before the main thread has shown the window.

AppKit is faked here, so the choice of route is pinned on every host; the
real behaviour is checked on the CI ``.dmg`` in a macOS VM.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

from agent_os.desktop import main


def _fake_appkit(bundle_id: str | None, path: str = "/Applications/Orbital.app"):
    appkit = types.ModuleType("AppKit")
    bundle = MagicMock()
    bundle.bundleIdentifier.return_value = bundle_id
    url = MagicMock(name="bundleURL")
    url.path.return_value = path
    bundle.bundleURL.return_value = url
    appkit.NSBundle = MagicMock()
    appkit.NSBundle.mainBundle.return_value = bundle
    config = MagicMock(name="config")
    appkit.NSWorkspaceOpenConfiguration = MagicMock()
    appkit.NSWorkspaceOpenConfiguration.configuration.return_value = config
    workspace = MagicMock(name="workspace")
    appkit.NSWorkspace = MagicMock()
    appkit.NSWorkspace.sharedWorkspace.return_value = workspace
    running = MagicMock(name="running")
    appkit.NSRunningApplication = MagicMock()
    appkit.NSRunningApplication.currentApplication.return_value = running
    appkit.NSApplicationActivateIgnoringOtherApps = 2
    return appkit, url, config, workspace, running


@pytest.fixture
def darwin(monkeypatch):
    monkeypatch.setattr(main.sys, "platform", "darwin")


def test_the_packaged_app_asks_launchservices_to_open_its_own_bundle(darwin, monkeypatch):
    appkit, url, config, workspace, running = _fake_appkit("com.orbital.desktop")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    main._bring_to_front()
    config.setActivates_.assert_called_once_with(True)
    workspace.openApplicationAtURL_configuration_completionHandler_.assert_called_once()
    args = workspace.openApplicationAtURL_configuration_completionHandler_.call_args.args
    assert args[0] is url and args[1] is config
    # Not the WindowServer route macOS refuses for a background-started app.
    running.activateWithOptions_.assert_not_called()


def test_a_dev_run_keeps_the_old_self_activation(darwin, monkeypatch):
    # A dev daemon runs inside python (Python.app or none): opening that
    # bundle could start another program, so only the packaged app uses it.
    appkit, _url, _config, workspace, running = _fake_appkit(
        "org.python.python", "/Library/Frameworks/Python.framework/Resources/Python.app")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    main._bring_to_front()
    workspace.openApplicationAtURL_configuration_completionHandler_.assert_not_called()
    running.activateWithOptions_.assert_called_once_with(2)


def test_no_bundle_id_keeps_the_old_self_activation(darwin, monkeypatch):
    appkit, _url, _config, workspace, running = _fake_appkit(None)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    main._bring_to_front()
    workspace.openApplicationAtURL_configuration_completionHandler_.assert_not_called()
    running.activateWithOptions_.assert_called_once_with(2)


def test_a_failing_appkit_call_never_raises(darwin, monkeypatch):
    appkit, _url, _config, workspace, _running = _fake_appkit("com.orbital.desktop")
    workspace.openApplicationAtURL_configuration_completionHandler_.side_effect = RuntimeError("x")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    main._bring_to_front()  # no exception


def test_elsewhere_it_touches_nothing(monkeypatch):
    monkeypatch.setattr(main.sys, "platform", "win32")
    appkit, _url, _config, workspace, running = _fake_appkit("com.orbital.desktop")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    main._bring_to_front()
    workspace.openApplicationAtURL_configuration_completionHandler_.assert_not_called()
    running.activateWithOptions_.assert_not_called()


def test_the_window_hook_activates_through_it():
    # The Reveal the shell registers brings the window forward with this
    # function (not pywebview's show alone, which macOS refuses here).
    import inspect
    src = inspect.getsource(main.open_window)
    assert "activate=_bring_to_front" in src
