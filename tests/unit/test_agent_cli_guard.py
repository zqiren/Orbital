# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The guard in ``tests/agent_cli_guard.py``: no test runs an agent CLI that is
installed on this machine; a stand-in in ``tmp_path`` still runs.

The "installed" agent here is a harmless script with a made-up name in a temp
folder the guard is told to treat as installed. It leaves a mark when it runs.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent_os.agents.handshake import acp_handshake
from agent_os.agents.manifest import AgentManifest, ManifestRuntime, ManifestSetup
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from tests import agent_cli_guard as guard

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="shell-script stand-ins")


def _agent(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path, ran = folder / name, folder / f"{name}.ran"
    path.write_text(f"#!/bin/sh\necho x >> '{ran}'\necho 4.5.6\n", encoding="utf-8")
    path.chmod(0o755)
    return SimpleNamespace(path=str(path), ran=ran.exists)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    installed = _agent(tmp_path / "opt" / "bin", "orbtest-installed")
    stand_in = _agent(tmp_path / "fake" / "bin", "orbtest-standin")
    monkeypatch.setattr(guard, "treat_as_installed", [str(tmp_path / "opt")])
    monkeypatch.setenv("PATH", os.pathsep.join(
        [str(tmp_path / "opt" / "bin"), str(tmp_path / "fake" / "bin"), "/usr/bin", "/bin"]))
    return SimpleNamespace(installed=installed, stand_in=stand_in, tmp=tmp_path)


def _registry(*commands):
    registry = AgentRegistry()
    for command in commands:
        registry.register(AgentManifest(
            manifest_version="1", name=command, slug=command, description="", author="t",
            version="1", runtime=ManifestRuntime(adapter="cli", command=command),
            setup=ManifestSetup(check_command=f"{command} --version")))
    return registry


def _run(coro):
    async def go():
        proc = await coro
        await proc.communicate()
    asyncio.run(go())


ROUTES = {
    "subprocess": lambda p: subprocess.run([p, "--version"], capture_output=True),
    "bare name": lambda p: subprocess.run([os.path.basename(p)], capture_output=True),
    "shell string": lambda p: subprocess.run(f"cd / && {p} login status", shell=True),
    "asyncio exec": lambda p: _run(asyncio.create_subprocess_exec(p, "models")),
    "asyncio shell": lambda p: _run(asyncio.create_subprocess_shell(f'"{p}" auth status')),
    "os.system": lambda p: os.system(f"{p} --version"),
    "os.posix_spawn": lambda p: os.waitpid(os.posix_spawn(p, [p], dict(os.environ)), 0),
    "acp_handshake": lambda p: acp_handshake([p, "acp"], timeout=5),
}


@posix_only
@pytest.mark.parametrize("route", ROUTES)
def test_an_installed_agent_is_stopped_by_every_route(rig, route):
    error = None
    with guard.expected() as refused:
        try:
            ROUTES[route](rig.installed.path)
        except guard.AgentCliBlocked as exc:
            error = exc
    assert not rig.installed.ran(), "the installed agent ran"
    assert error is not None and rig.installed.path in str(error)
    assert len(refused) == 1 and "command: " in refused[0]


@posix_only
def test_a_status_check_of_an_installed_agent_is_stopped(rig):
    engine = SetupEngine(_registry("orbtest-installed"))
    with guard.expected() as refused:
        try:
            engine.check_agent("orbtest-installed")
        except guard.AgentCliBlocked:
            pass
    assert not rig.installed.ran(), "the installed agent ran"
    assert "orbtest-installed --version" in refused[0]


@posix_only
def test_the_real_app_finds_the_stand_in_and_not_the_installed_agent(rig):
    from agent_os.api import app

    engine = app.SetupEngine(_registry("orbtest-installed", "orbtest-standin"))
    status = {s.slug: s for s in engine.check_all()}
    assert not rig.installed.ran(), "the installed agent ran"
    assert rig.stand_in.ran()
    assert (status["orbtest-standin"].installed, status["orbtest-standin"].version) == (True, "4.5.6")
    assert status["orbtest-installed"].installed is False


@posix_only
def test_a_refusal_the_code_swallowed_still_fails_the_test(rig):
    try:
        subprocess.run([rig.installed.path])
    except Exception:
        pass
    assert not rig.installed.ran(), "the installed agent ran"
    with pytest.raises(pytest.fail.Exception, match="orbtest-installed"):
        guard.fail_on_refusals()
    guard.fail_on_refusals()  # reported once


@posix_only
def test_a_mocked_which_does_not_blind_the_guard(rig, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda *a, **k: None)
    assert guard.refused_program(["orbtest-installed"]) == rig.installed.path


@posix_only
@pytest.mark.parametrize("argv", [
    ["sandbox-exec", "-p", "(version 1)", "{p}", "--version"],
    ["/usr/bin/env", "A=1", "{p}"],
    ["bash", "-lc", "x=$({p} --version); echo $x"],
    ["sh", "-c", "if true; then A=1 '{p}' status; fi"],
    ["sh", "-c", 'echo "now $({p} models)"'],
    ["node", "{p}", "acp"],
])
def test_an_agent_behind_another_program_is_seen(rig, argv):
    argv = [a.replace("{p}", rig.installed.path) for a in argv]
    assert guard.refused_program(argv) == rig.installed.path


@posix_only
def test_a_link_to_an_installed_agent_is_no_stand_in(rig):
    link = rig.tmp / "fake" / "bin" / "linked"
    link.symlink_to(rig.installed.path)
    assert guard.refused_program([str(link)]) == str(link)


@posix_only
@pytest.mark.parametrize("argv", [
    ["git", "status"], ["{s}", "acp"], [sys.executable, "-c", "print(1)"],
    ["bash", "-c", "command -v orbtest-installed"], ["sh", "-c", "orbtest-missing --version"],
    ["sh", "-c", 'echo hi; sleep 0 | cat && "{s}" x'],
])
def test_ordinary_programs_and_stand_ins_are_let_through(rig, argv):
    assert guard.refused_program([a.replace("{s}", rig.stand_in.path) for a in argv]) is None


@pytest.fixture
def other_python(rig, monkeypatch):
    """A Python outside this one's folder and outside every allowed folder:
    CI's ``/usr/local/bin/python3``. A link to the running interpreter; the
    temp folder stops being an allowed place for it."""
    folder = rig.tmp / "usr-local" / "bin"
    folder.mkdir(parents=True)
    python = folder / "python3"
    python.symlink_to(sys.executable)
    monkeypatch.setattr(guard, "_temp_roots", {str(rig.tmp / "fake")})
    monkeypatch.setattr(guard, "REPO", rig.tmp / "no-repo")
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    return str(python)


@posix_only
def test_a_python_outside_the_venv_runs_and_may_run_a_stand_in(rig, other_python):
    script = rig.tmp / "fake" / "agent.py"
    script.write_text("print('stand-in ran')\n", encoding="utf-8")
    for command in ("python3 --version", 'python3 -u -c "print(1)"'):
        assert subprocess.run(command, shell=True, capture_output=True).returncode == 0
    out = subprocess.run([other_python, str(script)], capture_output=True, text=True)
    assert out.stdout == "stand-in ran\n"


@posix_only
@pytest.mark.parametrize("args", [
    ["{p}", "acp"], ["-u", "{p}"], ["-X", "utf8", "{p}"], ["-m", "someagent"], ["-Im", "someagent"],
])
def test_an_installed_agent_started_through_python_is_refused(rig, other_python, args):
    args = [a.replace("{p}", rig.installed.path) for a in args]
    with guard.expected() as refused, pytest.raises(guard.AgentCliBlocked):
        subprocess.run([other_python, *args])
    assert len(refused) == 1 and not rig.installed.ran()


@posix_only
@pytest.mark.parametrize("command", [
    "python3 {p} acp", "bash {p}", "env python3 {p}", "node {p}", "node --no-warnings {p} acp",
])
def test_an_installed_agent_started_through_a_shell_is_refused(rig, other_python, command):
    assert guard.refused_in_shell(command.replace("{p}", rig.installed.path)) == rig.installed.path


@posix_only
def test_only_the_browser_driver_is_allowed_in_site_packages(rig, monkeypatch):
    site = rig.tmp / "site-packages"
    driver = _agent(site / "patchright" / "driver" / "package", "cli.js").path
    others = [_agent(site / "someagent" / "driver", "cli.js").path,
              _agent(site / "patchright" / "elsewhere", "cli.js").path]
    bundled = _agent(site / "claude_agent_sdk" / "_bundled", "claude").path
    link = site / "patchright" / "driver" / "linked.js"
    link.symlink_to(others[0])
    monkeypatch.setattr(guard, "_temp_roots", set())
    monkeypatch.setattr(guard, "_drivers", guard._both(site / "patchright" / "driver"))
    assert guard.refused_program(["node", driver, "run-driver"]) is None
    for script in [*others, str(link)]:
        assert guard.refused_program(["node", script]) == script
    assert guard.refused_program([bundled, "--version"]) == bundled


def test_the_driver_folder_is_the_one_this_python_uses():
    patchright = pytest.importorskip("patchright")
    folder = os.path.join(os.path.dirname(os.path.realpath(patchright.__file__)), "driver")
    assert folder in guard._drivers


class TestSettingsRoutesForgetTheLastApp:
    """In file order: the first test leaves an engine behind, the second must
    not find it."""

    left = object()

    def test_a_test_configures_the_settings_routes(self):
        from agent_os.api.routes import settings
        settings._setup_engine = self.left

    def test_the_next_test_does_not_see_it(self):
        from agent_os.api.routes import settings
        assert settings._setup_engine is not self.left
