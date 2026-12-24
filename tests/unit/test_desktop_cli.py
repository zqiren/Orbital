# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test --setup-sandbox and --teardown-sandbox CLI flag handling."""

import subprocess
import sys
from unittest.mock import Mock

import pytest


class TestSetupSandboxFlag:
    """Tests for --setup-sandbox CLI entry point."""

    def test_flag_exits_cleanly(self):
        """--setup-sandbox exits 0 (NullProvider on non-admin Windows skips setup)."""
        result = subprocess.run(
            [sys.executable, "-m", "agent_os.desktop.main", "--setup-sandbox"],
            capture_output=True, text=True, timeout=30,
            env={**__import__("os").environ, "AGENT_OS_NO_SANDBOX": "1"},
        )
        assert result.returncode == 0

    def test_no_window_opens(self):
        """--setup-sandbox should NOT start daemon or open pywebview window.

        The subprocess should exit quickly (< 10 seconds).
        If it hangs, it means daemon/window started incorrectly.
        """
        result = subprocess.run(
            [sys.executable, "-m", "agent_os.desktop.main", "--setup-sandbox"],
            capture_output=True, text=True, timeout=10,
            env={**__import__("os").environ, "AGENT_OS_NO_SANDBOX": "1"},
        )
        assert result.returncode == 0

    def test_idempotent(self):
        """Running --setup-sandbox twice should succeed both times."""
        for _ in range(2):
            result = subprocess.run(
                [sys.executable, "-m", "agent_os.desktop.main", "--setup-sandbox"],
                capture_output=True, text=True, timeout=30,
                env={**__import__("os").environ, "AGENT_OS_NO_SANDBOX": "1"},
            )
            assert result.returncode == 0


class TestTeardownSandboxFlag:
    """Tests for --teardown-sandbox CLI entry point."""

    def test_flag_exits_cleanly(self):
        """--teardown-sandbox exits 0."""
        result = subprocess.run(
            [sys.executable, "-m", "agent_os.desktop.main", "--teardown-sandbox"],
            capture_output=True, text=True, timeout=30,
            env={**__import__("os").environ, "AGENT_OS_NO_SANDBOX": "1"},
        )
        assert result.returncode == 0

    def test_never_fails(self):
        """Teardown must NEVER return non-zero, even if sandbox doesn't exist."""
        result = subprocess.run(
            [sys.executable, "-m", "agent_os.desktop.main", "--teardown-sandbox"],
            capture_output=True, text=True, timeout=30,
            env={**__import__("os").environ, "AGENT_OS_NO_SANDBOX": "1"},
        )
        assert result.returncode == 0


class TestNormalLaunch:
    """Verify normal launch (no flags) doesn't accidentally run sandbox setup."""

    def test_no_flag_does_not_run_setup(self, monkeypatch):
        """A plain launch goes to daemon boot, never to sandbox setup/teardown.

        In-process with boot mocked: a real launch probes port 8000, opens a
        window on whatever answers there and downloads Chromium, in a child
        process that outlives a kill of the launcher.
        """
        from agent_os.desktop import main as desktop
        from agent_os.desktop import migration

        # Guards: what a real launch would do if a mock below went missing.
        # Checked at the end too, because parts of the launch path swallow
        # exceptions and would hide the raise.
        guards = {}
        for owner, name in (
            (subprocess, "Popen"),
            (migration, "provision_browsers_background"),
            (desktop, "_local_opener"),  # the port 8000 probe
            (desktop, "boot_daemon_with_retry"),
            (desktop, "_show_boot_failure"),
            (desktop, "open_window"),
            (desktop, "_exit_app"),
        ):
            guards[name] = Mock(
                side_effect=AssertionError(f"the launch test reached {name}"))
            monkeypatch.setattr(owner, name, guards[name])

        monkeypatch.setattr(sys, "argv", ["orbital"])
        monkeypatch.setattr(migration, "run_migrations", lambda: None)
        for name in ("_inherit_shell_path", "_disable_app_nap",
                     "_prepare_bundled_ripgrep"):
            monkeypatch.setattr(desktop, name, lambda: None)
        monkeypatch.setattr(desktop, "_acquire_single_instance", lambda: True)
        monkeypatch.setattr(desktop, "is_already_running", lambda port: False)
        setup, teardown = Mock(), Mock()
        boot = Mock(return_value=None)  # main() returns right after this
        monkeypatch.setattr(desktop, "run_sandbox_setup", setup)
        monkeypatch.setattr(desktop, "run_sandbox_teardown", teardown)
        monkeypatch.setattr(desktop, "_boot_or_report", boot)

        desktop.main()

        setup.assert_not_called()
        teardown.assert_not_called()
        boot.assert_called_once()
        assert [name for name, guard in guards.items() if guard.called] == []
