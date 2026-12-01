# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1202: two events.

Window focus. A sign-in changed outside Orbital (``claude auth logout`` in a
terminal) is invisible to every file lookup, and since spec 200 nothing
re-checks on a timer. The web app asks for a check when its window comes back
from being away; the daemon runs one background sweep (cause "focus") unless
a sweep of any cause finished, or a focus check was started, less than
``FOCUS_RECHECK_MIN_INTERVAL_SECONDS`` ago. The limit is the daemon's, so
several windows cannot stack sweeps. Settings-open and Refresh are unchanged.

file_watch. Creating a file reports "created" and then, up to a second or so
later on Windows, "modified" for the same write. With a short debounce the
second report landed after the flush and fired the automation again. A report
for a file that is byte-for-byte as it was when it was last flushed is that
echo and is dropped.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_os.agents import setup_engine as engine_mod
from agent_os.agents.setup_engine import SetupEngine
from agent_os.agents.setup_types import AgentSetupStatus
from agent_os.daemon_v2.trigger_manager import TriggerManager

LOGGER = "agent_os.agents.setup_engine"


def _status(slug):
    return AgentSetupStatus(
        slug=slug, name=slug.title(), installed=True, binary_path="/x/" + slug,
        version="1", dependencies_met=True, missing_dependencies=[],
        credentials_configured=True, missing_credentials=[])


def _engine(tmp_path, delay=0.0):
    registry = MagicMock()
    registry.list_all.return_value = [SimpleNamespace(slug=s) for s in ("a", "b")]
    registry.get.return_value = None
    engine = SetupEngine(registry, data_dir=str(tmp_path))
    probes: list[str] = []

    def check_agent(slug, **_kw):
        probes.append(slug)
        time.sleep(delay)
        return _status(slug)

    engine.check_agent = check_agent
    return engine, probes


def _age(engine, seconds):
    results, _ = engine._check_all_cache
    engine._check_all_cache = (results, time.monotonic() - seconds)
    if getattr(engine, "_last_focus_check", None) is not None:
        engine._last_focus_check -= seconds


def _wait_for(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def _sweeps(caplog):
    return [r.getMessage() for r in caplog.records
            if r.getMessage().startswith("check_all sweep")]


def _join(engine):
    thread = engine._refresh_thread
    if thread is not None:
        thread.join(3)


# ---------------------------------------------------------------------------
# the engine: one background sweep per interval
# ---------------------------------------------------------------------------

class TestFocusCheck:
    def test_the_interval_is_a_named_constant_of_a_few_minutes(self):
        assert 120 <= engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS <= 300

    def test_a_focus_after_the_interval_starts_one_background_sweep(self, tmp_path, caplog):
        engine, probes = _engine(tmp_path)
        engine.check_all()
        _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
        with caplog.at_level(logging.INFO, logger=LOGGER):
            caplog.clear()
            assert engine.check_on_focus() is True
            _join(engine)
        assert len(probes) == 4
        [line] = _sweeps(caplog)
        assert "(focus)" in line

    def test_a_second_focus_within_the_interval_starts_nothing(self, tmp_path):
        engine, probes = _engine(tmp_path)
        engine.check_all()
        _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
        assert engine.check_on_focus() is True
        _join(engine)
        assert engine.check_on_focus() is False
        assert engine.check_on_focus() is False
        time.sleep(0.1)
        assert len(probes) == 4

    def test_a_recent_sweep_of_any_cause_counts(self, tmp_path):
        # Settings was just opened, or the daemon just started: nothing to add.
        engine, probes = _engine(tmp_path)
        engine.check_all()
        assert engine.check_on_focus() is False
        time.sleep(0.1)
        assert len(probes) == 2

    def test_several_windows_focusing_at_once_start_one_sweep(self, tmp_path):
        engine, probes = _engine(tmp_path, delay=0.1)
        engine.check_all()
        _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
        answers = []
        threads = [threading.Thread(target=lambda: answers.append(engine.check_on_focus()))
                   for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(3)
        _join(engine)
        assert answers.count(True) == 1
        assert len(probes) == 4

    def test_it_returns_at_once_and_never_probes_on_the_caller(self, tmp_path):
        engine, probes = _engine(tmp_path, delay=0.4)
        engine.check_all()
        _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
        caller = threading.current_thread()
        seen = []
        real = engine.check_agent
        engine.check_agent = lambda slug, **kw: (seen.append(
            threading.current_thread() is caller), real(slug, **kw))[1]
        started = time.monotonic()
        assert engine.check_on_focus() is True
        assert time.monotonic() - started < 0.2
        _join(engine)
        assert seen and not any(seen)

    def test_the_interval_runs_again_after_it_passes(self, tmp_path):
        engine, probes = _engine(tmp_path)
        engine.check_all()
        _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
        assert engine.check_on_focus() is True
        _join(engine)
        _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
        assert engine.check_on_focus() is True
        _join(engine)
        assert len(probes) == 6

    def test_settings_open_is_not_rate_limited(self, tmp_path):
        engine, probes = _engine(tmp_path)
        engine.check_all()
        engine.check_all(cause="settings")
        _join(engine)
        engine.check_all(cause="settings")
        _join(engine)
        assert len(probes) == 6


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------

@pytest.fixture
def routes(monkeypatch, tmp_path):
    from agent_os.api.routes import settings as routes

    engine, probes = _engine(tmp_path, delay=0.3)
    monkeypatch.setattr(routes, "_setup_engine", engine)
    return SimpleNamespace(routes=routes, engine=engine, probes=probes)


def test_the_focus_route_answers_at_once_and_says_whether_it_started(routes):
    engine = routes.engine
    engine.check_all()
    _age(engine, engine_mod.FOCUS_RECHECK_MIN_INTERVAL_SECONDS + 1)
    started = time.monotonic()
    first = asyncio.run(routes.routes.focus_check_sub_agents())
    assert time.monotonic() - started < 0.2
    assert first == {"started": True}
    assert asyncio.run(routes.routes.focus_check_sub_agents()) == {"started": False}
    _join(engine)
    assert len(routes.probes) == 4


def test_the_focus_route_without_an_engine_starts_nothing(monkeypatch):
    from agent_os.api.routes import settings as routes

    monkeypatch.setattr(routes, "_setup_engine", None)
    assert asyncio.run(routes.focus_check_sub_agents()) == {"started": False}


def test_the_focus_route_tolerates_an_engine_without_the_check(monkeypatch):
    from agent_os.api.routes import settings as routes

    monkeypatch.setattr(routes, "_setup_engine", MagicMock(spec=["check_all"]))
    assert asyncio.run(routes.focus_check_sub_agents()) == {"started": False}


# ---------------------------------------------------------------------------
# file_watch: the late "modified" of a write already flushed is not a change
# ---------------------------------------------------------------------------

def _trigger_manager(loop):
    tm = TriggerManager(project_store=MagicMock(), agent_manager=MagicMock())
    tm._running = True
    tm._loop = loop
    fires: list[list[str]] = []

    async def fire(project_id, trigger_id, changed_files=None):
        fires.append(list(changed_files or []))

    tm._fire_trigger = fire
    return tm, fires


def _run(scenario):
    async def main():
        tm, fires = _trigger_manager(asyncio.get_running_loop())
        await scenario(tm)
        return fires
    return asyncio.run(main())


def test_the_late_modified_report_of_a_new_file_does_not_fire_again(tmp_path):
    target = tmp_path / "new.txt"

    async def scenario(tm):
        target.write_text("x")
        tm._on_file_event("t1", "p", str(target), 0.05)        # created
        await asyncio.sleep(0.25)                              # flushed, fired
        await asyncio.to_thread(tm._on_file_event, "t1", "p", str(target), 0.05)  # late modified
        await asyncio.sleep(0.25)

    assert _run(scenario) == [[str(target)]]


def test_a_real_second_change_still_fires(tmp_path):
    target = tmp_path / "new.txt"

    async def scenario(tm):
        target.write_text("x")
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)
        target.write_text("x and more")
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)

    assert _run(scenario) == [[str(target)], [str(target)]]


def test_a_touch_that_only_moves_the_mtime_still_fires(tmp_path):
    target = tmp_path / "new.txt"

    async def scenario(tm):
        target.write_text("x")
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)
        later = time.time_ns() + 5_000_000_000
        os.utime(target, ns=(later, later))
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)

    assert len(_run(scenario)) == 2


def test_another_file_in_the_echo_window_still_fires(tmp_path):
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"

    async def scenario(tm):
        first.write_text("x")
        tm._on_file_event("t1", "p", str(first), 0.05)
        await asyncio.sleep(0.25)
        second.write_text("y")
        tm._on_file_event("t1", "p", str(first), 0.05)   # echo of a.txt
        tm._on_file_event("t1", "p", str(second), 0.05)  # a new file
        await asyncio.sleep(0.25)

    assert _run(scenario) == [[str(first)], [str(second)]]


def test_a_deleted_file_fires_once(tmp_path):
    target = tmp_path / "gone.txt"

    async def scenario(tm):
        target.write_text("x")
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)
        os.remove(target)
        tm._on_file_event("t1", "p", str(target), 0.05)   # deleted
        await asyncio.sleep(0.25)
        tm._on_file_event("t1", "p", str(target), 0.05)   # a repeat report
        await asyncio.sleep(0.25)

    assert len(_run(scenario)) == 2


def test_two_triggers_watching_one_file_each_fire(tmp_path):
    target = tmp_path / "shared.txt"

    async def scenario(tm):
        target.write_text("x")
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)
        tm._on_file_event("t2", "p", str(target), 0.05)
        await asyncio.sleep(0.25)

    assert len(_run(scenario)) == 2


def test_unregistering_a_trigger_forgets_what_it_flushed(tmp_path):
    target = tmp_path / "new.txt"

    async def scenario(tm):
        target.write_text("x")
        tm._on_file_event("t1", "p", str(target), 0.05)
        await asyncio.sleep(0.25)
        tm.unregister_trigger("t1")
        assert "t1" not in tm._flushed_marks

    _run(scenario)
