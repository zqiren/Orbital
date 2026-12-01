# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The prompt follows a model-card switch on a live session (2026-12-02).

Switching Orbital's card from the composer (``PUT /projects/{id}`` with a
``card_id``) takes effect on the next turn of every live session:
``AgentManager._start_loop`` rebuilds the LLM clients from the project's
current config. The session's ``ContextManager`` kept what it was built
with, so the first turn after the switch went to the new model while its
prompt still said ``Runtime: … | Model: <old model>`` and compaction was
still sized for the old model's context window.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent.context import ContextManager
from agent_os.agent.prompt_builder import Autonomy, PromptBuilder, PromptContext
from agent_os.agent.session import Session
from agent_os.agent.workspace_files import WorkspaceFileManager
from agent_os.daemon_v2 import agent_manager as agent_manager_mod
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.models import make_session_key
from tests.card_doubles import FakeCardStore

PID = "proj_a"
SID = "proj_a_sess1"
OLD_MODEL = "gpt-4o"
NEW_MODEL = "deepseek-chat"


def _context_manager(workspace: str, *, model: str, limit: int) -> ContextManager:
    wfm = WorkspaceFileManager(workspace)
    wfm.ensure_dir()
    session = Session.new("card-switch-1202", workspace)
    session.append({"role": "user", "content": "hello", "source": "user"})
    ctx = PromptContext(
        workspace=workspace, model=model, autonomy=Autonomy.HANDS_OFF,
        enabled_agents=[], tool_names=["read", "write"], os_type="windows",
        datetime_now="2026-12-02T10:00", context_usage_pct=0.0,
        project_name="p", project_id=PID,
    )
    return ContextManager(
        session, PromptBuilder(workspace), ctx,
        model_context_limit=limit, workspace_files=wfm,
    )


def _prompt_text(cm: ContextManager) -> str:
    out = []
    for m in cm.prepare():
        content = m.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.extend(p.get("text", "") for p in content if isinstance(p, dict))
    return "\n".join(out)


def _runtime_lines(cm: ContextManager) -> list[str]:
    return [ln for ln in _prompt_text(cm).splitlines() if ln.startswith("Runtime: ")]


# ── the context manager can be told the model changed ─────────────────────


class TestRebindModel:
    def test_the_runtime_line_names_the_new_model(self, tmp_path):
        cm = _context_manager(str(tmp_path), model=OLD_MODEL, limit=128_000)
        assert _runtime_lines(cm) == [f"Runtime: windows | Model: {OLD_MODEL}"]

        cm.rebind_model(NEW_MODEL, model_context_limit=64_000)

        assert _runtime_lines(cm) == [f"Runtime: windows | Model: {NEW_MODEL}"]
        assert OLD_MODEL not in _prompt_text(cm)

    def test_the_context_window_follows(self, tmp_path):
        cm = _context_manager(str(tmp_path), model=OLD_MODEL, limit=1_000_000)
        big = cm.compaction_threshold_tokens

        cm.rebind_model(NEW_MODEL, model_context_limit=64_000)

        assert cm.model_context_limit == 64_000
        assert cm.compaction_threshold_tokens < big
        assert cm.compaction_threshold_tokens < 64_000

    def test_an_unknown_window_keeps_the_one_it_had(self, tmp_path):
        cm = _context_manager(str(tmp_path), model=OLD_MODEL, limit=128_000)
        for unknown in (None, 0, -1):
            cm.rebind_model(NEW_MODEL, model_context_limit=unknown)
            assert cm.model_context_limit == 128_000
        assert _runtime_lines(cm) == [f"Runtime: windows | Model: {NEW_MODEL}"]

    def test_everything_else_in_the_prompt_context_is_kept(self, tmp_path):
        cm = _context_manager(str(tmp_path), model=OLD_MODEL, limit=128_000)
        before = _prompt_text(cm)
        cm.rebind_model(NEW_MODEL, model_context_limit=128_000)
        after = _prompt_text(cm)
        strip = lambda text: "\n".join(
            ln for ln in text.splitlines()
            if not ln.startswith(("Runtime: ", "Current time: "))
        )
        assert strip(after) == strip(before)


# ── the hot resume tells it ───────────────────────────────────────────────


def _manager(tmp_path):
    project = {"project_id": PID, "name": "A", "workspace": str(tmp_path),
               "card_id": "card_old"}
    project_store = MagicMock()
    project_store.get_project = MagicMock(
        side_effect=lambda pid: project if pid == PID else None)
    project_store.list_projects = MagicMock(return_value=[project])
    credential_store = MagicMock()
    credential_store.get_api_key = MagicMock(return_value=None)
    cards = FakeCardStore.with_default(
        card_id="card_old", provider="openai", model=OLD_MODEL, key="k-old")
    cards.add(card_id="card_new", provider="deepseek", model=NEW_MODEL, key="k-new")
    mgr = AgentManager(
        project_store=project_store,
        ws_manager=MagicMock(),
        sub_agent_manager=MagicMock(),
        activity_translator=MagicMock(),
        process_manager=MagicMock(),
        settings_store=cards,
        credential_store=credential_store,
        setup_engine=None,
    )
    mgr._touch_card = MagicMock()
    mgr._broadcast = MagicMock()
    mgr._on_loop_done = MagicMock(return_value=lambda task: None)
    mgr._note_goals_state_at_run_start = MagicMock()
    return mgr, project


async def _live_handle(mgr, tmp_path):
    """A session started on the project's current card, now idle."""
    cfg = await mgr._abuild_agent_config_from_project(PID)
    provider, fallbacks, utility, info = mgr._build_llm_providers(cfg)
    cm = _context_manager(str(tmp_path), model=cfg.model, limit=info.context_window)
    handle = MagicMock()
    handle.task = None
    handle.provider = provider
    handle.session = cm._session
    handle.config_snapshot = {
        "model": cfg.model, "provider": cfg.provider, "sdk": cfg.sdk,
        "card_id": cfg.card_id, "card_name": cfg.card_name, "fallback_models": [],
    }
    handle.loop.run = AsyncMock()
    handle.loop._provider = provider
    handle.loop._utility_provider = utility
    handle.loop._fallback_providers = fallbacks
    handle.loop._auth_fallback_provider = mgr._build_auth_fallback_provider(cfg)
    handle.loop._context_manager = cm
    mgr._handles[make_session_key(PID, SID)] = handle
    return handle, cm, info


@pytest.mark.asyncio
async def test_first_turn_after_a_card_switch_names_the_new_model(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_manager_mod, "_is_memory_session", lambda s: False)
    mgr, project = _manager(tmp_path)
    handle, cm, _old_info = await _live_handle(mgr, tmp_path)
    assert _runtime_lines(cm) == [f"Runtime: windows | Model: {OLD_MODEL}"]

    # The composer's model picker: PUT /projects/{id} {"card_id": "card_new"}.
    project["card_id"] = "card_new"
    await mgr._start_loop(PID, session_id=SID)
    await handle.task

    # The request goes to the new model…
    assert handle.loop._provider.model == NEW_MODEL
    assert handle.config_snapshot["model"] == NEW_MODEL
    # …and the prompt it carries says so.
    assert _runtime_lines(cm) == [f"Runtime: windows | Model: {NEW_MODEL}"]


@pytest.mark.asyncio
async def test_the_context_window_follows_the_card(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_manager_mod, "_is_memory_session", lambda s: False)
    mgr, project = _manager(tmp_path)
    handle, cm, _old_info = await _live_handle(mgr, tmp_path)
    project["card_id"] = "card_new"
    new_cfg = await mgr._abuild_agent_config_from_project(PID)
    new_info = mgr._build_llm_providers(new_cfg)[3]
    # Force a visible difference whatever the two catalog windows are.
    cm._model_context_limit = new_info.context_window + 12_345

    await mgr._start_loop(PID, session_id=SID)
    await handle.task

    assert cm.model_context_limit == new_info.context_window


@pytest.mark.asyncio
async def test_a_turn_with_no_switch_leaves_the_prompt_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_manager_mod, "_is_memory_session", lambda s: False)
    mgr, _project = _manager(tmp_path)
    handle, cm, old_info = await _live_handle(mgr, tmp_path)
    cm.rebind_model = MagicMock(wraps=getattr(cm, "rebind_model", None))

    await mgr._start_loop(PID, session_id=SID)
    await handle.task

    cm.rebind_model.assert_not_called()
    assert _runtime_lines(cm) == [f"Runtime: windows | Model: {OLD_MODEL}"]
    assert cm.model_context_limit == old_info.context_window


@pytest.mark.asyncio
async def test_switching_back_restores_the_first_model(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_manager_mod, "_is_memory_session", lambda s: False)
    mgr, project = _manager(tmp_path)
    handle, cm, old_info = await _live_handle(mgr, tmp_path)
    project["card_id"] = "card_new"
    await mgr._start_loop(PID, session_id=SID)
    await handle.task
    handle.task = None
    project["card_id"] = "card_old"
    await mgr._start_loop(PID, session_id=SID)
    await handle.task

    assert _runtime_lines(cm) == [f"Runtime: windows | Model: {OLD_MODEL}"]
    assert cm.model_context_limit == old_info.context_window
