# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A dependency check that runs out of time is "unknown", not "missing".

Windows fresh install, CI run 51646415262: a signed-in Codex showed "Missing
dependency: Node.js" and Start stayed off, on a machine that had Node.
"""

import logging
import subprocess
from types import SimpleNamespace

import pytest

from agent_os.agents import setup_engine
from agent_os.agents.setup_engine import SetupEngine


@pytest.fixture
def engine(tmp_path):
    return SetupEngine(SimpleNamespace(list_all=lambda: []), data_dir=str(tmp_path))


def _run(monkeypatch, outcome):
    def run(cmd, **kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(returncode=outcome[0], stdout=outcome[1], stderr="")
    monkeypatch.setattr(setup_engine.subprocess, "run", run)


def test_a_timed_out_check_does_not_count_as_missing_and_is_logged(engine, monkeypatch, caplog):
    _run(monkeypatch, subprocess.TimeoutExpired("node --version", 10))
    with caplog.at_level(logging.WARNING, logger=setup_engine.logger.name):
        assert engine._check_single_dependency("node --version", "18.0.0") is True
    assert "node --version" in caplog.text and "timed out" in caplog.text


@pytest.mark.parametrize("outcome", [
    (1, ""), (127, ""), (0, "v16.20.0"), FileNotFoundError("node"), OSError("no")])
def test_a_check_that_answered_no_is_still_missing_and_is_logged(
        engine, monkeypatch, caplog, outcome):
    _run(monkeypatch, outcome)
    with caplog.at_level(logging.INFO, logger=setup_engine.logger.name):
        assert engine._check_single_dependency("node --version", "18.0.0") is False
    assert "node --version" in caplog.text


def test_a_good_answer_passes(engine, monkeypatch):
    _run(monkeypatch, (0, "v20.11.0"))
    assert engine._check_single_dependency("node --version", "18.0.0") is True
