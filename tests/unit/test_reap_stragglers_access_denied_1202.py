# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stopping a worker must not fail because one of its processes cannot be
waited on.

On Windows ``psutil.wait_procs`` raises ``AccessDenied`` for a process the
daemon may not open for waiting. Seen live on 2026-12-02 while a Codex worker
was mid-tool: the stop raised out of ``_reap_stragglers``, the route answered
500, and the messages queued behind the turn were lost with it.
"""

import psutil
import pytest

from agent_os.daemon_v2.sub_agent_manager import SubAgentManager


class _Proc:
    def __init__(self, dies_on: str | None):
        self.dies_on = dies_on          # None: already gone; "never": survives
        self.alive = dies_on is not None
        self.calls: list[str] = []

    def is_running(self):
        return self.alive

    def status(self):
        return psutil.STATUS_RUNNING

    def terminate(self):
        self.calls.append("terminate")
        if self.dies_on == "terminate":
            self.alive = False

    def kill(self):
        self.calls.append("kill")
        if self.dies_on == "kill":
            self.alive = False


@pytest.fixture
def wait_denied(monkeypatch):
    def _raise(procs, timeout=None, callback=None):
        raise psutil.AccessDenied(pid=1234)
    monkeypatch.setattr(psutil, "wait_procs", _raise)


def test_access_denied_while_waiting_does_not_abort_the_stop(wait_denied):
    gone, soft, hard = _Proc(None), _Proc("terminate"), _Proc("kill")
    assert SubAgentManager._reap_stragglers([gone, soft, hard], 0.05) is True
    assert gone.calls == []
    assert soft.calls == ["terminate"]
    assert hard.calls == ["terminate", "kill"]


def test_a_survivor_is_reported_not_raised(wait_denied):
    stuck = _Proc("never")
    assert SubAgentManager._reap_stragglers([stuck], 0.05) is False
    assert stuck.calls == ["terminate", "kill"]


def test_a_process_whose_state_cannot_be_read_counts_as_alive(wait_denied):
    class _Opaque(_Proc):
        def is_running(self):
            raise psutil.AccessDenied(pid=1)

    assert SubAgentManager._reap_stragglers([_Opaque("never")], 0.05) is False


def test_the_ordinary_path_still_uses_wait_procs(monkeypatch):
    seen = []

    def _wait(procs, timeout=None, callback=None):
        seen.append(list(procs))
        return [], [p for p in procs if p.alive]

    monkeypatch.setattr(psutil, "wait_procs", _wait)
    soft = _Proc("terminate")
    assert SubAgentManager._reap_stragglers([soft], 0.05) is True
    assert len(seen) == 3 and soft.calls == ["terminate"]
