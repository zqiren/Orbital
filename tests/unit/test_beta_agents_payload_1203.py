# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Batch 1203: the manifest's ``beta`` reaches both agent lists the UI reads —
GET /settings/sub-agents (the Settings cards, Welcome tiles) and
GET /agents/available (the pin menu, the Workbench picker) — so each can tag
the name "Beta". Built against the bundled registry, nothing is probed."""

import os
from types import SimpleNamespace

import pytest

from agent_os.agents.registry import AgentRegistry
from agent_os.api.routes import agents_v2
from agent_os.api.routes import settings as settings_routes

MANIFESTS = os.path.join(os.path.dirname(__file__), "..", "..",
                         "agent_os", "agents", "manifests")
BETA = {"auggie", "cline", "devin", "droid", "goose", "grok", "kiro", "omp",
        "qwen-code"}
NOT_BETA = {"claude-code", "codex", "opencode", "copilot-cli"}


def _status(slug, installed):
    return SimpleNamespace(
        slug=slug, name=slug, installed=installed,
        binary_path=f"/bin/{slug}" if installed else None,
        version="1" if installed else None,
        dependencies_met=True, missing_dependencies=[],
        credentials_configured=installed, missing_credentials=[],
        setup_actions=[])


class _Engine:
    def __init__(self, statuses):
        self._registry = AgentRegistry()
        self._registry.load_directory(MANIFESTS)
        self.statuses = statuses

    def check_all(self, **_kw):
        return self.statuses


@pytest.fixture
def engine(monkeypatch):
    # Not-installed betas sit beside installed agents: neither breaks a list.
    statuses = ([_status(s, False) for s in sorted(BETA)]
                + [_status(s, True) for s in sorted(NOT_BETA)])
    eng = _Engine(statuses)
    monkeypatch.setattr(settings_routes, "_setup_engine", eng)
    monkeypatch.setattr(settings_routes, "_sub_agent_config_store", None)
    monkeypatch.setattr(agents_v2, "_setup_engine", eng)
    monkeypatch.setattr(agents_v2, "_sub_agent_manager", None)
    return eng


def test_settings_entry_carries_beta(engine):
    out = {s.slug: settings_routes._build_sub_agent_status_entry(s)
           for s in engine.statuses}
    assert {slug for slug, e in out.items() if e["beta"] is True} == BETA
    for slug in NOT_BETA:
        assert out[slug]["beta"] is False
    assert out["grok"]["installed"] is False


def test_unregistered_slug_is_not_beta(engine):
    entry = settings_routes._build_sub_agent_status_entry(_status("nope", True))
    assert entry["beta"] is False


@pytest.mark.asyncio
async def test_available_agents_carries_beta(engine):
    out = {e["slug"]: e for e in await agents_v2.available_agents()}
    assert {slug for slug, e in out.items() if e["beta"] is True} == BETA
    for slug in NOT_BETA:
        assert out[slug]["beta"] is False


@pytest.mark.asyncio
async def test_available_agents_says_who_can_dispatch_once_known(engine, monkeypatch):
    class _Manager:
        def seat_can_dispatch(self, slug):
            return {"codex": True, "claude-code": False}.get(slug)
    monkeypatch.setattr(agents_v2, "_sub_agent_manager", _Manager())
    out = {e["slug"]: e for e in await agents_v2.available_agents()}
    assert out["codex"]["can_dispatch"] is True
    assert out["claude-code"]["can_dispatch"] is False
    assert "can_dispatch" not in out["opencode"]
