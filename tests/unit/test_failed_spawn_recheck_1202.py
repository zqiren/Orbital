# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1202: events spec 200 missed.

  - A spawn refused with "not installed or binary not found" while the cached
    status still says installed re-checks that one agent (cause
    "spawn_failed"), off the event loop, so the pin menu and Settings stop
    saying installed. Never a full sweep, and not again once the cache agrees.
  - A send the user started straight to a worker (the pin, a queue item, an
    automation) asks for the same no-process file lookup a management turn
    start does; before, only management turns did.
  - The Settings agents page opening while a single-agent re-check held the
    probe lock lost its sweep; it now runs once the re-check is done.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from agent_os.agents.manifest import (
    AgentManifest,
    ManifestPermissions,
    ManifestRuntime,
    ManifestSetup,
)
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.agents.setup_types import AgentSetupStatus
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

LOGGER = "agent_os.agents.setup_engine"
NOT_FOUND = "Agent 'pi' not installed or binary not found"


def _status(slug, *, installed=True, binary="/x/pi"):
    return AgentSetupStatus(
        slug=slug, name=slug.title(), installed=installed,
        binary_path=binary if installed else None, version="1",
        dependencies_met=True, missing_dependencies=[],
        credentials_configured=True, missing_credentials=[])


def _manager(engine):
    registry = MagicMock()
    registry.get.return_value = SimpleNamespace(
        name="Pi", runtime=SimpleNamespace(adapter="cli"))
    return SubAgentManager(process_manager=MagicMock(), registry=registry,
                           setup_engine=engine)


def _mock_engine(cached):
    engine = MagicMock()
    engine.get_adapter_config.side_effect = ValueError(NOT_FOUND)
    engine.cached_status.return_value = cached
    return engine


def _start(mgr, handle="pi"):
    return asyncio.run(mgr._start_from_registry("p", handle, session_id="s"))


# ---------------------------------------------------------------------------
# a failed spawn re-checks the one agent the cache was wrong about
# ---------------------------------------------------------------------------

class TestFailedSpawnRecheck:
    def test_a_missing_binary_the_cache_calls_installed_is_rechecked(self):
        engine = _mock_engine(_status("pi"))
        mgr = _manager(engine)
        assert _start(mgr) == f"Error: {NOT_FOUND}"
        engine.refresh_agent.assert_called_once_with("pi", cause="spawn_failed")
        engine.check_all.assert_not_called()

    def test_the_recheck_runs_off_the_event_loop(self):
        engine = _mock_engine(_status("pi"))
        on_main = []
        engine.refresh_agent.side_effect = lambda slug, *, cause: on_main.append(
            threading.current_thread() is threading.main_thread())
        _start(_manager(engine))
        assert on_main == [False]

    def test_a_cache_that_already_says_not_installed_is_left_alone(self):
        engine = _mock_engine(_status("pi", installed=False))
        assert _start(_manager(engine)).startswith("Error:")
        engine.refresh_agent.assert_not_called()

    def test_no_cached_status_means_no_recheck(self):
        engine = _mock_engine(None)
        assert _start(_manager(engine)).startswith("Error:")
        engine.refresh_agent.assert_not_called()

    def test_a_recheck_that_crashes_still_returns_the_refusal(self):
        engine = _mock_engine(_status("pi"))
        engine.refresh_agent.side_effect = RuntimeError("probe crashed")
        assert _start(_manager(engine)) == f"Error: {NOT_FOUND}"

    def test_the_real_engine_stops_saying_installed(self, tmp_path, monkeypatch, caplog):
        command = "orbital-test-1202-alpha"
        bindir = tmp_path / "bin"
        bindir.mkdir()
        binary = bindir / (command + (".cmd" if os.name == "nt" else ""))
        binary.write_text("#!/bin/sh\necho 1.0\n")
        os.chmod(binary, 0o755)
        monkeypatch.setenv("PATH", str(bindir))
        registry = AgentRegistry()
        registry.register(AgentManifest(
            manifest_version="1", name="Alpha", slug="alpha", description="",
            author="tester", version="1.0.0",
            runtime=ManifestRuntime(adapter="cli", command=command, args=[],
                                    interactive=False, output_format="stream-json"),
            setup=ManifestSetup(dependencies=[], install_command=None,
                                check_command=f"{command} --version",
                                auto_detect={}, credentials=[]),
            permissions=ManifestPermissions(network_domains=[])))
        engine = SetupEngine(registry, data_dir=str(tmp_path / "data"))
        engine._starts = lambda *a, **k: True
        engine._version_for = lambda *a, **k: "1.0"
        engine.check_all()
        assert engine.cached_status("alpha").installed is True

        os.remove(binary)
        mgr = SubAgentManager(process_manager=MagicMock(), registry=registry,
                              setup_engine=engine)
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()
            result = _start(mgr, "alpha")
        assert "not installed or binary not found" in result
        assert engine.cached_status("alpha").installed is False
        messages = [r.getMessage() for r in caplog.records]
        assert not [m for m in messages if m.startswith("check_all sweep")]
        assert len([m for m in messages
                    if m.startswith("agent re-check (spawn_failed)")]) == 1


# ---------------------------------------------------------------------------
# a send the user started runs the turn-start file lookup
# ---------------------------------------------------------------------------

def _send(mgr, initiator):
    mgr.start = AsyncMock(return_value="Error: refused before any spawn")
    return asyncio.run(mgr.send("p", "pi", "hello", session_id="s",
                                initiator=initiator))


class TestDirectSendFileLookup:
    def test_a_pinned_send_asks_for_the_file_lookup(self):
        engine = MagicMock()
        assert _send(_manager(engine), "user_pinned").startswith("Error")
        engine.notice_file_changes.assert_called_once_with()

    def test_an_automation_or_queue_send_asks_too(self):
        engine = MagicMock()
        _send(_manager(engine), "queue_item")
        engine.notice_file_changes.assert_called_once_with()

    def test_the_managers_own_dispatch_does_not_ask_again(self):
        # Its turn start already asked (agent_manager).
        engine = MagicMock()
        _send(_manager(engine), "management_agent")
        engine.notice_file_changes.assert_not_called()

    def test_a_lookup_that_fails_to_start_never_fails_the_send(self):
        engine = MagicMock()
        engine.notice_file_changes.side_effect = RuntimeError("no threads left")
        assert _send(_manager(engine), "user_pinned") == "Error: refused before any spawn"

    def test_an_engine_without_the_lookup_is_fine(self):
        engine = MagicMock(spec=["check_all"])
        assert _send(_manager(engine), "user_pinned").startswith("Error")


# ---------------------------------------------------------------------------
# Settings opening during a single-agent re-check still gets its sweep
# ---------------------------------------------------------------------------

def _counting_engine(tmp_path, gate=None):
    registry = MagicMock()
    registry.list_all.return_value = [SimpleNamespace(slug=s) for s in ("a", "b")]
    registry.get.return_value = None
    engine = SetupEngine(registry, data_dir=str(tmp_path))
    probes: list[str] = []

    def check_agent(slug, **_kw):
        probes.append(slug)
        if gate is not None and threading.current_thread().name == "single":
            gate.wait(5)
        return _status(slug)

    engine.check_agent = check_agent
    return engine, probes


def _sweeps(caplog):
    return [r.getMessage() for r in caplog.records
            if r.getMessage().startswith("check_all sweep")]


def _wait_for(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


class TestSettingsSweepDuringRecheck:
    def test_the_sweep_runs_once_the_single_agent_recheck_is_done(self, tmp_path, caplog):
        gate = threading.Event()
        engine, probes = _counting_engine(tmp_path, gate)
        engine.check_all()
        single = threading.Thread(target=engine.refresh_agent, args=("a",),
                                  kwargs={"cause": "file"}, name="single")
        single.start()
        assert _wait_for(lambda: probes.count("a") == 2)  # holds the probe lock
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()
            started = time.monotonic()
            engine.check_all(cause="settings")
            engine.check_all(cause="settings")  # StrictMode double mount
            assert time.monotonic() - started < 0.5  # never waits on the lock
            assert _sweeps(caplog) == []
            gate.set()
            single.join(3)
            assert _wait_for(lambda: len(_sweeps(caplog)) == 1)
            engine._refresh_thread.join(3)
        assert len(_sweeps(caplog)) == 1 and "(settings)" in _sweeps(caplog)[0]

    def test_a_named_sweep_while_a_sweep_runs_still_starts_no_second(self, tmp_path, caplog):
        engine, probes = _counting_engine(tmp_path)
        engine.check_all()
        release = threading.Event()
        real = engine.check_agent
        engine.check_agent = lambda slug, **kw: (release.wait(5), real(slug, **kw))[1]
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()
            engine.check_all(cause="settings")
            assert _wait_for(lambda: engine._probe_lock.locked())
            engine.check_all(cause="settings")
            engine.check_all(cause="settings")
            release.set()
            engine._refresh_thread.join(3)
            time.sleep(0.2)
        assert len(_sweeps(caplog)) == 1
