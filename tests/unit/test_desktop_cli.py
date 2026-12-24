# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test --setup-sandbox and --teardown-sandbox CLI flag handling."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock


REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_child(home, *args, timeout=30):
    """Run python in a child that sees only the scratch home.

    Call only from tests that use the ``scratch_user_home`` fixture: the
    child inherits the environment it set up.
    """
    assert os.environ["HOME"] == str(home.home)
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True, text=True, timeout=timeout, cwd=str(home.home),
        env={**os.environ, "AGENT_OS_NO_SANDBOX": "1",
             "PYTHONPATH": str(REPO_ROOT)},
    )


def _run_flag(home, flag, timeout=30):
    return _run_child(home, "-m", "agent_os.desktop.main", flag, timeout=timeout)


class TestSetupSandboxFlag:
    """Tests for --setup-sandbox CLI entry point."""

    def test_flag_exits_cleanly(self, scratch_user_home):
        """--setup-sandbox exits 0 (NullProvider on non-admin Windows skips setup)."""
        assert _run_flag(scratch_user_home, "--setup-sandbox").returncode == 0

    def test_no_window_opens(self, scratch_user_home):
        """--setup-sandbox should NOT start daemon or open pywebview window.

        The subprocess should exit quickly (< 10 seconds).
        If it hangs, it means daemon/window started incorrectly.
        """
        result = _run_flag(scratch_user_home, "--setup-sandbox", timeout=10)
        assert result.returncode == 0

    def test_idempotent(self, scratch_user_home):
        """Running --setup-sandbox twice should succeed both times."""
        for _ in range(2):
            assert _run_flag(scratch_user_home, "--setup-sandbox").returncode == 0


class TestTeardownSandboxFlag:
    """Tests for --teardown-sandbox CLI entry point.

    Teardown deletes the user's saved API key and website logins, so it only
    ever runs against the scratch home.
    """

    def test_flag_exits_cleanly(self, scratch_user_home):
        """--teardown-sandbox exits 0."""
        assert _run_flag(scratch_user_home, "--teardown-sandbox").returncode == 0

    def test_never_fails(self, scratch_user_home):
        """Teardown must NEVER return non-zero, even if sandbox doesn't exist."""
        assert _run_flag(scratch_user_home, "--teardown-sandbox").returncode == 0

    def test_teardown_acts_on_the_scratch_home_only(self, scratch_user_home):
        """The logins teardown erases are the scratch ones, not the user's."""
        # What the child resolves, checked before anything is deleted.
        probe = _run_child(scratch_user_home, "-c", (
            "import json, keyring\n"
            "from agent_os.desktop.migration import DATA_DIR\n"
            "k = type(keyring.get_keyring())\n"
            "print(json.dumps([DATA_DIR, k.__module__]))"
        ))
        assert probe.returncode == 0, probe.stderr
        assert json.loads(probe.stdout) == [
            str(scratch_user_home.data_dir), "keyring.backends.null"]

        meta = scratch_user_home.data_dir / "credential-meta.json"
        meta.write_text(json.dumps({"example": {
            "domain": "example.com", "fields": ["password"],
            "created": "2026-01-01T00:00:00+00:00",
            "use_count": 0, "last_used": None,
        }}), encoding="utf-8")

        result = _run_flag(scratch_user_home, "--teardown-sandbox")

        assert result.returncode == 0
        assert json.loads(meta.read_text(encoding="utf-8")) == {}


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
