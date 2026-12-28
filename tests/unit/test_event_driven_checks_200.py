# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 200 — Orbital checks the agents when something happened, not on a clock.

The cached sweep used to expire after 60 s, and every reader that found it
expired (each turn start, the composer, Workbench) started a sweep of about 10
CLI launches: ~480 launches an hour while a session was in use. These tests pin
the event-driven rule:

  - a filled sweep never goes stale by age; only an event replaces it (daemon
    start, the Settings agents page opening, Refresh, an install/login, an
    invalidation);
  - the Settings agents page asks on mount (``?check=1``); a plain read of the
    same route (composer, Workbench, the page's own refetch) starts nothing;
  - at turn start a lookup that launches nothing re-checks only the agent whose
    file appeared or changed;
  - a dispatch about to be refused for "not installed / not signed in / missing
    key" re-checks that one agent and decides on the fresh answer;
  - each sweep and single-agent re-check names its cause in the log.
"""

import asyncio
import logging
import os
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent_os.agents.manifest import (
    AgentManifest,
    ManifestCredential,
    ManifestPermissions,
    ManifestRuntime,
    ManifestSetup,
)
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.agents.setup_types import AgentSetupStatus

LOGGER = "agent_os.agents.setup_engine"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _status(slug, *, installed=True, signed_in=True, binary=None, version="1"):
    return AgentSetupStatus(
        slug=slug, name=slug.title(), installed=installed,
        binary_path=binary if installed else None, version=version,
        dependencies_met=True, missing_dependencies=[],
        credentials_configured=signed_in,
        missing_credentials=[] if signed_in else [f"{slug}_auth"])


def _stub_engine(tmp_path, slugs=("a", "b"), delay=0.0):
    """A real engine whose per-agent probe is a counted stub."""
    registry = MagicMock()
    registry.list_all.return_value = [SimpleNamespace(slug=s) for s in slugs]
    engine = SetupEngine(registry, data_dir=str(tmp_path))
    probes: list[str] = []
    lock = threading.Lock()
    state = {"version": "1"}

    def check_agent(slug, **_kw):
        with lock:
            probes.append(slug)
        time.sleep(delay)
        return _status(slug, version=state["version"])

    engine.check_agent = check_agent
    return engine, probes, state


def _age(engine, seconds=3600.0):
    """Make the cached sweep look ``seconds`` old (it carries when it ran)."""
    results, _ = engine._check_all_cache
    engine._check_all_cache = (results, time.monotonic() - seconds)


def _wait_for(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def _sweep_lines(caplog):
    return [r.getMessage() for r in caplog.records
            if r.getMessage().startswith("check_all sweep")]


def _exe(path, text="#!/bin/sh\necho 1.0\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.chmod(path, 0o755)
    return str(path)


def _bin(bindir, slug):
    """A fake agent's file. Windows finds a command on PATH only with an
    extension in PATHEXT, so the file carries one there; the manifest's
    command stays bare, as real manifests are."""
    return bindir / f"orbital-test-200-{slug}{'.cmd' if os.name == 'nt' else ''}"


def _manifest(slug, *, command=None, auto_detect=None, credentials=None):
    command = command or f"orbital-test-200-{slug}"
    return AgentManifest(
        manifest_version="1", name=slug.title(), slug=slug, description="",
        author="tester", version="1.0.0",
        runtime=ManifestRuntime(adapter="cli", command=command, args=[],
                                interactive=False, output_format="stream-json"),
        setup=ManifestSetup(dependencies=[], install_command=None,
                            check_command=f"{command} --version",
                            auto_detect=auto_detect or {},
                            credentials=credentials or []),
        permissions=ManifestPermissions(network_domains=[]),
    )


# ---------------------------------------------------------------------------
# 5.1 no age expiry
# ---------------------------------------------------------------------------

class TestNoAgeExpiry:
    def test_an_old_filled_cache_starts_no_sweep_from_any_reader(self, tmp_path):
        engine, probes, _ = _stub_engine(tmp_path)
        first = engine.check_all()
        _age(engine, 24 * 3600)
        engine._refresh_in_background = lambda *a, **k: pytest.fail(
            "a reader started a background sweep because of age")
        assert engine.check_all(allow_stale=True) is first   # turn start
        assert engine.check_all() is first                    # plain readers
        assert engine.check_all_cached() is first             # must-answer routes
        assert engine.check_all(allow_stale=True, refresh_if_stale=False) is first
        assert probes == ["a", "b"]  # the one sweep that filled it

    def test_a_never_filled_cache_still_probes(self, tmp_path):
        engine, probes, _ = _stub_engine(tmp_path)
        assert [s.slug for s in engine.check_all(allow_stale=True)] == ["a", "b"]
        assert probes == ["a", "b"]

    def test_an_invalidated_cache_still_probes_before_returning(self, tmp_path):
        engine, probes, state = _stub_engine(tmp_path)
        engine.check_all()
        state["version"] = "2"
        engine.invalidate_cache()
        assert {s.version for s in engine.check_all(allow_stale=True)} == {"2"}
        assert len(probes) == 4

    def test_check_all_cached_on_an_empty_cache_sweeps_in_the_background(self, tmp_path):
        engine, probes, _ = _stub_engine(tmp_path, delay=0.05)
        assert engine.check_all_cached() is None
        assert _wait_for(lambda: engine.check_all_cached() is not None)
        assert probes == ["a", "b"] or sorted(probes) == ["a", "b"]

    def test_a_missing_binary_is_looked_for_afresh_by_every_sweep(self, tmp_path):
        """The miss record no longer outlives its sweep: sweeps are rare now,
        and each one is an event that may follow an outside install."""
        registry = AgentRegistry()
        registry.register(_manifest("ghost"))
        engine = SetupEngine(registry, data_dir=str(tmp_path))
        calls = []
        engine._run_check_command = lambda cmd: calls.append(cmd) and None
        engine.check_all()
        engine.invalidate_cache()
        engine.check_all()
        assert len(calls) == 2


# ---------------------------------------------------------------------------
# 5.2 / 5.6 existing events still fire, and each sweep names its cause
# ---------------------------------------------------------------------------

class TestSweepCauses:
    def test_warm_sweeps_once_and_says_start(self, tmp_path, caplog):
        engine, probes, _ = _stub_engine(tmp_path, delay=0.02)
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            engine.warm()
            assert _wait_for(lambda: engine._check_all_cache is not None)
            engine._refresh_thread.join(2)
        assert len(probes) == 2
        [line] = _sweep_lines(caplog)
        assert "(start)" in line

    def test_a_sweep_after_an_invalidation_says_invalidated(self, tmp_path, caplog):
        engine, _, _ = _stub_engine(tmp_path)
        engine.check_all()
        engine.invalidate_cache()
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            engine.check_all(allow_stale=True)
        [line] = _sweep_lines(caplog)
        assert "(invalidated)" in line

    def test_an_install_invalidation_says_install(self, tmp_path, caplog):
        engine, _, _ = _stub_engine(tmp_path)
        engine.check_all()
        engine.invalidate_cache(cause="install")
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            engine.check_all()
        [line] = _sweep_lines(caplog)
        assert "(install)" in line

    def test_a_named_sweep_on_a_filled_cache_serves_it_and_sweeps_in_the_background(
            self, tmp_path, caplog):
        engine, probes, state = _stub_engine(tmp_path, delay=0.3)
        first = engine.check_all()
        state["version"] = "2"
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            started = time.monotonic()
            served = engine.check_all(allow_stale=True, cause="settings")
            assert time.monotonic() - started < 0.2
            assert served is first
            assert _wait_for(lambda: engine._check_all_cache[0][0].version == "2")
        assert len(probes) == 4
        [line] = _sweep_lines(caplog)
        assert "(settings)" in line

    def test_a_named_sweep_on_an_empty_cache_is_this_calls_own_probe(self, tmp_path, caplog):
        engine, probes, _ = _stub_engine(tmp_path)
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            result = engine.check_all(cause="refresh")
        assert [s.slug for s in result] == ["a", "b"]
        assert len(probes) == 2
        [line] = _sweep_lines(caplog)
        assert "(refresh)" in line

    def test_a_named_sweep_while_one_runs_starts_no_second(self, tmp_path):
        engine, probes, _ = _stub_engine(tmp_path, delay=0.3)
        engine.check_all()
        engine.check_all(allow_stale=True, cause="settings")
        engine.check_all(allow_stale=True, cause="settings")  # StrictMode double mount
        engine._refresh_thread.join(3)
        assert len(probes) == 4  # the first sweep + ONE settings sweep

    def test_refresh_agent_logs_one_line_with_its_cause(self, tmp_path, caplog):
        engine, _, _ = _stub_engine(tmp_path)
        engine.check_all()
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            engine.refresh_agent("b", cause="dispatch")
        lines = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith("agent re-check")]
        assert len(lines) == 1 and "(dispatch)" in lines[0] and " b " in lines[0]

    def test_note_auth_failure_still_flips_an_old_cached_entry(self, tmp_path):
        engine, probes, _ = _stub_engine(tmp_path)
        engine.check_all()
        _age(engine)
        assert engine.note_auth_failure("a", "Failed to authenticate. 401") is True
        [a, _b] = engine.check_all(allow_stale=True)
        assert a.auth_expired is True
        assert len(probes) == 2  # patched, not re-swept


# ---------------------------------------------------------------------------
# 5.1 / spec 136: a handshake verdict landing after its sweep is patched in
# ---------------------------------------------------------------------------

def test_a_late_handshake_verdict_is_patched_into_the_cached_sweep(tmp_path):
    """The routine sweep reports a running ACP handshake as pending
    ("unknown", reads ready). With no expiry to make the next read re-probe,
    the verdict that lands later is written into the cached entry at once,
    and announced."""
    manifest = AgentManifest(
        manifest_version="1", name="Acpy", slug="acpy", description="",
        author="t", version="1",
        runtime=ManifestRuntime(adapter="cli", command="acpy", transport="acp-sdk",
                                args=["acp"]),
        setup=ManifestSetup(check_command="acpy --version"),
    )
    registry = AgentRegistry()
    registry.register(manifest)
    engine = SetupEngine(registry, data_dir=str(tmp_path))
    binary = _exe(tmp_path / "bin" / "acpy")
    engine._resolved_paths["acpy"] = binary
    gate = threading.Event()

    def slow_handshake(argv, **kw):
        gate.wait(10)
        return {"state": "failed", "detail": "EOF", "agent_name": None,
                "agent_version": None}

    heard = []
    engine.set_status_listener(lambda results: heard.append(results))
    with patch("agent_os.agents.handshake.acp_handshake", slow_handshake), \
            patch.object(engine, "_run_check_command", lambda cmd: "acpy 1.0"):
        [status] = engine.check_all()
        assert status.handshake["state"] == "unknown"
        engine._refresh_in_background = lambda *a, **k: pytest.fail("re-swept")
        engine._probe_all = lambda *a, **k: pytest.fail("re-swept")
        gate.set()
        assert _wait_for(
            lambda: engine.check_all()[0].handshake["state"] == "failed")
    assert heard, "the verdict must reach the WS (sub_agents.updated)"


# ---------------------------------------------------------------------------
# 5.3 the Settings agents page asks on mount; plain reads start nothing
# ---------------------------------------------------------------------------

@pytest.fixture
def settings_env(monkeypatch, tmp_path):
    from agent_os.api.routes import settings as routes

    engine, probes, state = _stub_engine(tmp_path, delay=0.05)
    monkeypatch.setattr(routes, "_setup_engine", engine)
    monkeypatch.setattr(routes, "_sub_agent_config_store", None)
    # An earlier test's app leaves its own behind, with that app's engine.
    monkeypatch.setattr(routes, "_agent_updates", None)

    async def no_models(*_a, **_kw):
        return None

    monkeypatch.setattr(routes, "_codex_live_models", no_models)
    monkeypatch.setattr(routes, "_claude_live_models", no_models)
    monkeypatch.setattr(routes, "_acp_live_options", no_models)
    monkeypatch.setattr(routes, "_build_sub_agent_status_entry",
                        lambda s: {"slug": s.slug, "version": s.version})
    return SimpleNamespace(routes=routes, engine=engine, probes=probes, state=state)


def test_a_plain_list_read_of_an_old_sweep_starts_nothing(settings_env):
    env = settings_env
    env.engine.check_all()
    _age(env.engine)
    entries = asyncio.run(env.routes.list_sub_agent_settings())
    assert [e["slug"] for e in entries] == ["a", "b"]
    time.sleep(0.2)
    assert len(env.probes) == 2  # composer / Workbench / refetch: no sweep


def test_the_settings_mount_starts_one_background_sweep(settings_env, caplog):
    env = settings_env
    env.engine.check_all()
    env.state["version"] = "2"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        caplog.clear()  # only this block (an earlier test may leave INFO on)
        entries = asyncio.run(env.routes.list_sub_agent_settings(check=True))
        assert {e["version"] for e in entries} == {"1"}  # the cached list at once
        assert _wait_for(lambda: env.engine._check_all_cache[0][0].version == "2")
    assert len(env.probes) == 4
    [line] = _sweep_lines(caplog)
    assert "(settings)" in line
    # The refetch the sweep's sub_agents.updated push causes asks nothing.
    asyncio.run(env.routes.list_sub_agent_settings())
    time.sleep(0.2)
    assert len(env.probes) == 4


# ---------------------------------------------------------------------------
# 5.4 turn start: a file lookup that launches nothing
# ---------------------------------------------------------------------------

def _file_engine(tmp_path, monkeypatch, *, installed=("alpha",), missing=("ghost",)):
    """Real manifests and a real resolver. ``alpha`` is on PATH; ``ghost``
    has an auto_detect path with no file yet. The version check is stubbed,
    and the sign-in probe never runs (no credentials)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    registry = AgentRegistry()
    for slug in installed:
        _exe(_bin(bindir, slug))
        registry.register(_manifest(slug))
    from agent_os.daemon_v2.models import detect_os
    for slug in missing:
        registry.register(_manifest(slug, auto_detect={
            detect_os(): [str(tmp_path / "later" / slug)]}))
    engine = SetupEngine(registry, data_dir=str(tmp_path / "data"))
    engine._run_check_command = lambda cmd: None
    engine._starts = lambda *a, **k: True
    engine._version_for = lambda *a, **k: "1.0"
    engine.check_all()
    for slug in installed:  # a fixture the OS cannot find fails here, by name
        assert engine.cached_status(slug).installed is True, slug
    rechecks: list[tuple[str, str]] = []
    real_refresh = engine.refresh_agent

    def counting_refresh(slug, *, cause="change"):
        rechecks.append((slug, cause))
        return real_refresh(slug, cause=cause)

    engine.refresh_agent = counting_refresh
    return engine, bindir, rechecks


def _no_processes():
    def fail(*a, **k):
        raise AssertionError(f"the turn-start lookup launched a process: {a!r}")
    return [patch("subprocess.run", fail), patch("subprocess.Popen", fail),
            patch("os.system", fail)]


class TestTurnStartLookup:
    def test_nothing_changed_rechecks_nothing(self, tmp_path, monkeypatch):
        engine, _bindir, rechecks = _file_engine(tmp_path, monkeypatch)
        patches = _no_processes()
        for p in patches:
            p.start()
        try:
            assert engine.changed_agent_files() == []
        finally:
            for p in patches:
                p.stop()
        engine.notice_file_changes()
        engine._file_lookup_thread.join(3)
        assert rechecks == []

    def test_a_changed_binary_rechecks_that_agent_alone(self, tmp_path, monkeypatch):
        engine, bindir, rechecks = _file_engine(tmp_path, monkeypatch,
                                                installed=("alpha", "beta"))
        target = _bin(bindir, "alpha")
        target.write_text("#!/bin/sh\necho 2.0 updated in place\n")
        os.utime(target, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
        patches = _no_processes()
        for p in patches:
            p.start()
        try:
            assert engine.changed_agent_files() == ["alpha"]
        finally:
            for p in patches:
                p.stop()
        engine.notice_file_changes()
        engine._file_lookup_thread.join(3)
        assert rechecks == [("alpha", "file")]
        # Re-checked: the mark now matches, so the next turn does nothing.
        assert engine.changed_agent_files() == []

    def test_a_removed_binary_rechecks_that_agent(self, tmp_path, monkeypatch):
        engine, bindir, rechecks = _file_engine(tmp_path, monkeypatch)
        os.remove(_bin(bindir, "alpha"))
        assert engine.changed_agent_files() == ["alpha"]
        engine.notice_file_changes()
        engine._file_lookup_thread.join(3)
        assert rechecks == [("alpha", "file")]
        assert engine.cached_status("alpha").installed is False

    def test_a_missing_agents_file_appearing_rechecks_that_agent_alone(
            self, tmp_path, monkeypatch):
        engine, _bindir, rechecks = _file_engine(tmp_path, monkeypatch)
        assert engine.cached_status("ghost").installed is False
        _exe(tmp_path / "later" / "ghost")
        patches = _no_processes()
        for p in patches:
            p.start()
        try:
            assert engine.changed_agent_files() == ["ghost"]
        finally:
            for p in patches:
                p.stop()
        engine.notice_file_changes()
        engine._file_lookup_thread.join(3)
        assert rechecks == [("ghost", "file")]
        assert engine.cached_status("ghost").installed is True
        assert engine.changed_agent_files() == []

    def test_an_agent_on_path_appearing_is_found(self, tmp_path, monkeypatch):
        engine, bindir, rechecks = _file_engine(tmp_path, monkeypatch, missing=())
        registry = engine._registry
        registry.register(_manifest("late"))
        engine.invalidate_cache()
        engine.check_all()
        assert engine.cached_status("late").installed is False
        _exe(_bin(bindir, "late"))
        assert engine.changed_agent_files() == ["late"]

    def test_the_agents_own_credential_file_appearing_rechecks_it(
            self, tmp_path, monkeypatch):
        """dsh reads its key from a file the manifest names (agent_store):
        that sign-in state is readable without launching anything."""
        home = tmp_path / "dsh-home"
        monkeypatch.setenv("DSH_HOME", str(home))
        cred = ManifestCredential(
            key="DEEPSEEK_API_KEY", label="DeepSeek", type="secret", required=True,
            agent_store={"file": "~/.dsh/.credentials.yaml", "home_env": "DSH_HOME",
                         "key": "refs.DEEPSEEK_API_KEY"})
        bindir = tmp_path / "bin"
        bindir.mkdir()
        monkeypatch.setenv("PATH", str(bindir))
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        _exe(_bin(bindir, "dsh"))
        registry = AgentRegistry()
        registry.register(_manifest("dsh", credentials=[cred]))
        engine = SetupEngine(registry, data_dir=str(tmp_path / "data"))
        engine._starts = lambda *a, **k: True
        engine._version_for = lambda *a, **k: "1.0"
        engine.check_all()
        assert engine.cached_status("dsh").credentials_configured is False
        home.mkdir()
        (home / ".credentials.yaml").write_text("refs:\n  DEEPSEEK_API_KEY: sk-x\n")
        assert engine.changed_agent_files() == ["dsh"]
        engine.notice_file_changes()
        engine._file_lookup_thread.join(3)
        assert engine.cached_status("dsh").credentials_configured is True

    def test_the_lookup_does_nothing_without_a_cached_sweep(self, tmp_path, monkeypatch):
        engine, _bindir, rechecks = _file_engine(tmp_path, monkeypatch)
        engine.invalidate_cache()
        _exe(tmp_path / "later" / "ghost")
        assert engine.changed_agent_files() == []

    def test_the_lookup_never_holds_the_caller(self, tmp_path, monkeypatch):
        engine, _bindir, _rechecks = _file_engine(tmp_path, monkeypatch)
        release = threading.Event()
        engine.changed_agent_files = lambda: (release.wait(5), [])[1]
        started = time.monotonic()
        engine.notice_file_changes()
        engine.notice_file_changes()  # a second turn while the first lookup runs
        assert time.monotonic() - started < 0.1
        release.set()
        engine._file_lookup_thread.join(3)

    def test_an_agent_being_rechecked_is_not_rechecked_again(self, tmp_path, monkeypatch):
        engine, bindir, rechecks = _file_engine(tmp_path, monkeypatch)
        os.remove(_bin(bindir, "alpha"))
        gate = threading.Event()
        real = engine.refresh_agent

        def slow(slug, *, cause="change"):
            gate.wait(5)
            return real(slug, cause=cause)

        engine.refresh_agent = slow
        engine.notice_file_changes()
        first = engine._file_lookup_thread
        engine.notice_file_changes()
        assert engine._file_lookup_thread is first  # single-flight
        gate.set()
        first.join(3)
        assert rechecks == [("alpha", "file")]

    def test_the_recheck_logs_its_cause(self, tmp_path, monkeypatch, caplog):
        engine, bindir, _rechecks = _file_engine(tmp_path, monkeypatch)
        os.remove(_bin(bindir, "alpha"))
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()  # only this block (an earlier test may leave INFO on)
            engine.notice_file_changes()
            engine._file_lookup_thread.join(3)
        assert not _sweep_lines(caplog)  # one agent, no full sweep
        lines = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith("agent re-check")]
        assert len(lines) == 1 and "(file)" in lines[0]


# ---------------------------------------------------------------------------
# 5.5 a dispatch the cache would refuse re-checks that one agent
# ---------------------------------------------------------------------------

def _gate_manager(cached, fresh):
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

    mgr = SubAgentManager(process_manager=MagicMock())
    engine = MagicMock()
    engine.cached_status.return_value = cached
    engine.refresh_agent.return_value = fresh
    engine.last_auth_probe.return_value = None
    mgr._setup_engine = engine
    manifest = SimpleNamespace(name="Cursor", setup=SimpleNamespace(credentials=[
        ManifestCredential(key="cursor_auth", label="Cursor", type="oauth_cli",
                           required=True, check_command="agent status")]))
    return mgr, engine, manifest


def _gate(mgr, manifest):
    return asyncio.run(mgr._pre_dispatch_gate("p", "cursor", manifest, started=0.0))


class TestDispatchGate:
    def test_cached_signed_out_but_fresh_signed_in_proceeds(self):
        cached = _status("cursor", signed_in=False, binary="/x/agent")
        cached.missing_credentials = ["cursor_auth"]
        fresh = _status("cursor", signed_in=True, binary="/x/agent")
        mgr, engine, manifest = _gate_manager(cached, fresh)
        assert _gate(mgr, manifest) is None
        engine.refresh_agent.assert_called_once_with("cursor", cause="dispatch")

    def test_cached_not_installed_but_fresh_installed_proceeds(self):
        cached = _status("cursor", installed=False, signed_in=False)
        fresh = _status("cursor", binary="/x/agent")
        mgr, engine, manifest = _gate_manager(cached, fresh)
        assert _gate(mgr, manifest) is None
        engine.refresh_agent.assert_called_once()

    def test_still_signed_out_after_the_recheck_is_refused(self):
        cached = _status("cursor", signed_in=False, binary="/x/agent")
        cached.missing_credentials = ["cursor_auth"]
        fresh = _status("cursor", signed_in=False, binary="/x/agent")
        fresh.missing_credentials = ["cursor_auth"]
        mgr, engine, manifest = _gate_manager(cached, fresh)
        assert "not signed in" in _gate(mgr, manifest)
        engine.refresh_agent.assert_called_once()  # once, not in a loop

    def test_a_ready_cached_status_is_trusted_without_a_probe(self):
        cached = _status("cursor", binary="/x/agent")
        mgr, engine, manifest = _gate_manager(cached, None)
        assert _gate(mgr, manifest) is None
        engine.refresh_agent.assert_not_called()
        engine.check_agent.assert_not_called()

    def test_a_recheck_that_fails_keeps_the_cached_answer(self):
        cached = _status("cursor", signed_in=False, binary="/x/agent")
        cached.missing_credentials = ["cursor_auth"]
        mgr, engine, manifest = _gate_manager(cached, None)
        engine.refresh_agent.side_effect = RuntimeError("probe crashed")
        assert "not signed in" in _gate(mgr, manifest)

    def test_the_recheck_runs_off_the_event_loop(self):
        cached = _status("cursor", signed_in=False, binary="/x/agent")
        fresh = _status("cursor", binary="/x/agent")
        mgr, engine, manifest = _gate_manager(cached, fresh)
        threads = []

        def recheck(slug, *, cause):
            threads.append(threading.current_thread() is threading.main_thread())
            return fresh

        engine.refresh_agent.side_effect = recheck
        assert _gate(mgr, manifest) is None
        assert threads == [False]
